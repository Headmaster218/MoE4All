//! Backend-neutral expert supply and ordered execution across routed FFN boundaries.
//! Uses the existing HostPager/BlockIo; RAM capacity changes neither model semantics
//! nor the compute backend. A file-backed weight is metadata, never a whole-bank alloc.
use crate::{
    backend::Bindings,
    blockio::{BlockDesc, BlockExtent, BlockIo},
    hostpager::HostPager,
    Backend, Buffer, BufferUsage, DType, Error, Graph, Op, Plan, Result, TensorId, TensorKind,
};
use std::{
    any::Any,
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

#[derive(Clone, Debug)]
pub struct ExpertSource {
    pub name: String,
    pub dtype: DType,
    /// GGUF inner-first matrix dimensions, excluding the expert dimension.
    pub input: usize,
    pub output: usize,
    pub experts: usize,
    pub extents: Vec<BlockExtent>,
}
impl ExpertSource {
    pub fn bytes(&self) -> usize {
        self.extents.iter().map(|e| e.len).sum()
    }
    pub fn expert_bytes(&self) -> usize {
        self.bytes() / self.experts
    }
    /// Tensor roles, not model or vendor names. Shared experts are ordinary fixed weights.
    pub fn is_routed(name: &str) -> bool {
        [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_gate_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    }
}
/// The model's numerical dtype stays unchanged; only its backend storage layout
/// may differ. The format is frozen at session initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertEncoding {
    Canonical,
    Prepared(&'static str),
}
/// Optional weight-layout preparation. It runs in the existing
/// BlockIo/HostPager fill, so every backend uses the same cache and error rules.
pub trait ExpertCodec: Send + Sync {
    fn encoding(&self, source: &ExpertSource) -> ExpertEncoding;
    fn encoded_bytes(&self, source: &ExpertSource) -> usize;
    fn encode(&self, source: &ExpertSource, raw: &[u8], dst: &mut [u8]) -> Result<()>;
}
struct EncodedIo {
    raw: Arc<dyn BlockIo>,
    codec: Arc<dyn ExpertCodec>,
    sources: Vec<(u32, u32, ExpertSource, ExpertEncoding)>,
    raw_bytes: AtomicU64,
}
impl BlockIo for EncodedIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        let index = self
            .sources
            .partition_point(|(_, end, _, _)| *end <= desc.id);
        let (first, end, source, encoding) = self
            .sources
            .get(index)
            .ok_or_else(|| Error::backend("unknown encoded expert block"))?;
        if desc.id < *first || desc.id >= *end {
            return Err(Error::backend("encoded expert identity mismatch"));
        }
        let raw_desc = source_block(source, desc.id, (desc.id - first) as usize)?;
        if *encoding == ExpertEncoding::Canonical {
            self.raw.read_block(&raw_desc, dst)?;
            self.raw_bytes
                .fetch_add(raw_desc.nbytes() as u64, Ordering::Relaxed);
        } else {
            let mut raw = vec![0; source.expert_bytes()];
            self.raw.read_block(&raw_desc, &mut raw)?;
            self.raw_bytes
                .fetch_add(raw_desc.nbytes() as u64, Ordering::Relaxed);
            self.codec.encode(source, &raw, dst)?;
        }
        Ok(())
    }
}
fn source_block(source: &ExpertSource, id: u32, expert: usize) -> Result<BlockDesc> {
    let begin = expert * source.expert_bytes();
    let end = begin + source.expert_bytes();
    let mut cursor = 0;
    let mut extents = Vec::new();
    for extent in &source.extents {
        let lo = begin.max(cursor);
        let hi = end.min(cursor + extent.len);
        if lo < hi {
            extents.push(BlockExtent {
                offset: extent
                    .offset
                    .checked_add((lo - cursor) as u64)
                    .ok_or_else(|| Error::backend("expert file offset overflow"))?,
                len: hi - lo,
            });
        }
        cursor += extent.len;
    }
    Ok(BlockDesc { id, extents })
}
struct Entry {
    source: ExpertSource,
    pool: usize,
    first: u32,
    encoding: ExpertEncoding,
}
struct Pool {
    pager: HostPager,
    count: usize,
}
pub struct ExpertStore {
    entries: Vec<Entry>,
    names: HashMap<String, usize>,
    pools: Vec<Pool>,
    encoded_io: Option<Arc<EncodedIo>>,
}
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ExpertStoreStats {
    pub cache_bytes: u64,
    pub payload_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub reads: u64,
    pub bytes_read: u64,
    pub prepared_cache_limit_bytes: u64,
    pub prepared_cache_bytes: u64,
    pub prepared_hits: u64,
    pub prepared_misses: u64,
}
impl ExpertStore {
    pub fn new(sources: Vec<ExpertSource>, io: Arc<dyn BlockIo>, budget: u64) -> Result<Arc<Self>> {
        Self::with_codec(sources, io, budget, None)
    }
    pub fn with_codec(
        sources: Vec<ExpertSource>,
        mut io: Arc<dyn BlockIo>,
        budget: u64,
        codec: Option<Arc<dyn ExpertCodec>>,
    ) -> Result<Arc<Self>> {
        let mut classes = BTreeMap::<usize, usize>::new();
        let mut total = 0u64;
        for source in &sources {
            if source.experts == 0
                || source.bytes() == 0
                || !source.bytes().is_multiple_of(source.experts)
            {
                return Err(Error::backend("invalid expert source geometry"));
            }
            let (block, bytes) = crate::decode_spec::block_layout(source.dtype);
            let elements = source
                .input
                .checked_mul(source.output)
                .ok_or_else(|| Error::backend("expert geometry overflow"))?;
            if !elements.is_multiple_of(block) || elements / block * bytes != source.expert_bytes()
            {
                return Err(Error::backend(
                    "expert source does not match quantized matrix size",
                ));
            }
            let size = codec
                .as_ref()
                .map_or(source.expert_bytes(), |c| c.encoded_bytes(source));
            if size == 0
                || (codec
                    .as_ref()
                    .is_none_or(|c| c.encoding(source) == ExpertEncoding::Canonical)
                    && size != source.expert_bytes())
            {
                return Err(Error::backend("invalid encoded expert size"));
            }
            *classes.entry(size).or_default() += source.experts;
            total = total
                .checked_add(
                    (size as u64)
                        .checked_mul(source.experts as u64)
                        .ok_or_else(|| Error::backend("encoded expert payload overflow"))?,
                )
                .ok_or_else(|| Error::backend("expert payload overflow"))?;
        }
        let budget = budget.min(total);
        let mut encoded_io = None;
        if let Some(codec) = &codec {
            let mut first = 0u32;
            let mut ranges = Vec::new();
            for source in &sources {
                let count = u32::try_from(source.experts)
                    .map_err(|_| Error::backend("expert count exceeds identity range"))?;
                let end = first
                    .checked_add(count)
                    .filter(|n| *n < u32::MAX)
                    .ok_or_else(|| Error::backend("too many encoded expert blocks"))?;
                ranges.push((first, end, source.clone(), codec.encoding(source)));
                first = end;
            }
            let encoded = Arc::new(EncodedIo {
                raw: io,
                codec: codec.clone(),
                sources: ranges,
                raw_bytes: AtomicU64::new(0),
            });
            io = encoded.clone();
            encoded_io = Some(encoded);
        }
        let class_list = classes
            .iter()
            .map(|(&size, &count)| (size, count))
            .collect::<Vec<_>>();
        let slots = crate::hostpager::plan_slots(
            usize::try_from(budget).unwrap_or(usize::MAX),
            &class_list,
        );
        let mut pools = Vec::new();
        let mut indices = BTreeMap::new();
        for ((&size, &count), n) in classes.iter().zip(slots) {
            indices.insert(size, pools.len());
            pools.push(Pool {
                pager: if n == 0 {
                    HostPager::stream_only(size, io.clone())?
                } else {
                    HostPager::new(n, size, io.clone())?
                },
                count,
            });
        }
        let mut entries = Vec::new();
        let mut names = HashMap::new();
        let mut next = 0u32;
        for source in sources {
            if names.insert(source.name.clone(), entries.len()).is_some() {
                return Err(Error::backend("duplicate expert source"));
            }
            let size = codec
                .as_ref()
                .map_or(source.expert_bytes(), |c| c.encoded_bytes(&source));
            let pool = indices[&size];
            let first = next;
            for expert in 0..source.experts {
                let desc = if codec.is_some() {
                    // Logical cache extent; EncodedIo reconstructs the original
                    // file extents before reading. Never pass it to raw I/O.
                    BlockDesc {
                        id: next,
                        extents: vec![BlockExtent {
                            offset: 0,
                            len: size,
                        }],
                    }
                } else {
                    source_block(&source, next, expert)?
                };
                pools[pool].pager.register(desc)?;
                next = next
                    .checked_add(1)
                    .filter(|n| *n != u32::MAX)
                    .ok_or_else(|| Error::backend("too many expert blocks"))?;
            }
            let encoding = codec
                .as_ref()
                .map_or(ExpertEncoding::Canonical, |codec| codec.encoding(&source));
            entries.push(Entry {
                source,
                pool,
                first,
                encoding,
            });
        }
        // Fully cached classes are loaded once. Partial classes remain demand-driven;
        // do not sweep the model just to warm the OS page cache.
        for entry in &entries {
            let pool = &pools[entry.pool];
            if pool.pager.n_slots() == pool.count {
                for e in 0..entry.source.experts {
                    drop(
                        pool.pager
                            .pin(entry.first + e as u32, crate::pager::Insert::Mru)?,
                    );
                }
            }
        }
        Ok(Arc::new(Self {
            entries,
            names,
            pools,
            encoded_io,
        }))
    }
    pub fn buffer(self: &Arc<Self>, name: &str, owner: u64) -> Option<Box<dyn Buffer>> {
        let index = *self.names.get(name)?;
        Some(Box::new(ExpertBuffer {
            store: self.clone(),
            index,
            owner,
        }))
    }
    pub fn stats(&self) -> ExpertStoreStats {
        let mut s = ExpertStoreStats::default();
        for p in &self.pools {
            let n = p.pager.stats();
            s.cache_bytes += p.pager.arena_bytes() as u64;
            s.hits += n.pager.hits;
            s.misses += n.pager.misses;
            s.reads += n.reads;
            s.bytes_read += n.bytes_read;
        }
        s.payload_bytes = self.entries.iter().map(|e| e.source.bytes() as u64).sum();
        if let Some(io) = &self.encoded_io {
            s.bytes_read = io.raw_bytes.load(Ordering::Relaxed);
        }
        s
    }
}
pub struct ExpertBuffer {
    store: Arc<ExpertStore>,
    index: usize,
    pub owner: u64,
}
impl ExpertBuffer {
    pub fn encoding(&self) -> ExpertEncoding {
        self.store.entries[self.index].encoding
    }
    pub fn source(&self) -> &ExpertSource {
        &self.store.entries[self.index].source
    }
    pub fn read(&self, expert: usize) -> Result<Vec<u8>> {
        let e = &self.store.entries[self.index];
        if expert >= e.source.experts {
            return Err(Error::backend("expert index exceeds source"));
        }
        let pager = &self.store.pools[e.pool].pager;
        let id = e.first + expert as u32;
        let mut bytes = vec![
            0;
            pager
                .block_bytes(id)
                .ok_or_else(|| Error::backend("unregistered expert"))?
        ];
        if pager.n_slots() == 0 {
            pager.fill(id, &mut bytes)?;
        } else {
            // Routed access is sparse and changes with the input. `fill` is the
            // sweep/no-eviction policy; it leaves a partial MoE cache stale.
            let pin = pager.pin(id, crate::pager::Insert::Mru)?;
            bytes.copy_from_slice(&pin);
        }
        Ok(bytes)
    }
}
impl Buffer for ExpertBuffer {
    fn len_bytes(&self) -> usize {
        self.source().bytes()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub enum RoutedPart {
    Graph(Box<dyn Plan>),
    Expert(Op),
}
pub struct RoutedPlan {
    pub owner: u64,
    pub graph: Graph,
    parts: Vec<RoutedPart>,
    cross: Vec<(TensorId, Box<dyn Buffer>)>,
    /// Internal cross-stage storage belongs to this plan, not to bindings.
    /// Preserve the ordinary plan's atomic execution when callers share it.
    serial: std::sync::Mutex<()>,
}
impl Plan for RoutedPlan {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn retarget_independent_decode(&mut self, positions: &[usize]) -> Result<bool> {
        let [position] = positions else {
            return Ok(false);
        };
        if self.graph.retarget_single_decode.is_none() {
            return Ok(false);
        }
        let Ok(position) = u32::try_from(*position) else {
            return Ok(false);
        };
        if position == u32::MAX {
            return Ok(false);
        }
        for part in &mut self.parts {
            match part {
                RoutedPart::Graph(plan) => {
                    if !plan.retarget_independent_decode(positions)? {
                        return Ok(false);
                    }
                }
                RoutedPart::Expert(Op::MoeFfn { x, ne, .. })
                    if self.graph.desc(*x).numel() != *ne as usize =>
                {
                    return Ok(false)
                }
                _ => {}
            }
        }
        for op in &mut self.graph.ops {
            match op {
                Op::WriteKv { pos, .. } => *pos = position,
                Op::Attention { pos, kv_len, .. } => {
                    *pos = position;
                    *kv_len = position + 1;
                }
                _ => {}
            }
        }
        self.graph.retarget_single_decode = Some(position);
        Ok(true)
    }
}
impl RoutedPlan {
    pub fn compile(backend: &dyn Backend, graph: &Graph, owner: u64) -> Result<Self> {
        let mut sections = Vec::new();
        let mut begin = 0;
        for (i, op) in graph.ops.iter().enumerate() {
            if matches!(op, Op::MoeFfn { .. }) {
                if begin < i {
                    sections.push(begin..i);
                }
                sections.push(i..i + 1);
                begin = i + 1;
            }
        }
        if begin < graph.ops.len() {
            sections.push(begin..graph.ops.len());
        }
        let mut uses = vec![None; graph.tensors.len()];
        let mut shared = vec![false; graph.tensors.len()];
        for (section, range) in sections.iter().enumerate() {
            for op in &graph.ops[range.clone()] {
                let (read, write) = op.io();
                for id in read.iter().chain(&write) {
                    let i = id.0 as usize;
                    if i >= uses.len() {
                        return Err(Error::backend("routed graph tensor outside declarations"));
                    }
                    if uses[i].is_some_and(|old| old != section) {
                        shared[i] = true;
                    }
                    uses[i] = Some(section);
                }
            }
        }
        let mut base = graph.with_ops(Vec::new());
        let mut cross = Vec::new();
        for (i, t) in base.tensors.iter_mut().enumerate() {
            if t.kind == TensorKind::Internal && shared[i] {
                let (block, bytes) = crate::decode_spec::block_layout(t.desc.dtype);
                let count = t.desc.numel();
                if !count.is_multiple_of(block) {
                    return Err(Error::backend("cross-stage tensor block shape"));
                }
                let b = backend.alloc(count / block * bytes, BufferUsage::Activations)?;
                t.kind = TensorKind::Input;
                base.inputs.push(TensorId(i as u32));
                cross.push((TensorId(i as u32), b));
            }
        }
        let mut parts = Vec::new();
        for range in sections {
            let ops = graph.ops[range].to_vec();
            if ops.len() == 1 && matches!(ops[0], Op::MoeFfn { .. }) {
                parts.push(RoutedPart::Expert(ops[0].clone()));
            } else {
                parts.push(RoutedPart::Graph(backend.compile(&base.with_ops(ops))?));
            }
        }
        Ok(Self {
            owner,
            graph: graph.clone(),
            parts,
            cross,
            serial: std::sync::Mutex::new(()),
        })
    }
    pub fn execute(
        &self,
        backend: &dyn Backend,
        bindings: &Bindings,
        mut expert: impl FnMut(&Op, &Bindings) -> Result<()>,
    ) -> Result<()> {
        self.execute_parts(bindings, |part, all| match part {
            RoutedPart::Graph(p) => backend.execute(p.as_ref(), all),
            RoutedPart::Expert(op) => expert(op, all),
        })
    }
    /// Ordered stages with the same shared storage and serialization. A backend
    /// can queue stages on one device, retaining all leases until its readback or
    /// final completion boundary. This does not authorize independent execution.
    pub fn execute_parts(
        &self,
        bindings: &Bindings,
        mut execute: impl FnMut(&RoutedPart, &Bindings) -> Result<()>,
    ) -> Result<()> {
        let _serial = self
            .serial
            .lock()
            .map_err(|_| Error::backend("routed plan execution poisoned"))?;
        let mut all = bindings.clone();
        for (id, b) in &self.cross {
            all.bind(*id, b.as_ref());
        }
        for part in &self.parts {
            execute(part, &all)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    struct Io {
        bytes: Vec<u8>,
        calls: AtomicU64,
        fail: AtomicBool,
    }
    impl BlockIo for Io {
        fn read_block(&self, d: &BlockDesc, out: &mut [u8]) -> Result<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.fail.load(Ordering::Relaxed) {
                return Err(Error::backend("injected read failure"));
            }
            let mut at = 0;
            for e in &d.extents {
                out[at..at + e.len]
                    .copy_from_slice(&self.bytes[e.offset as usize..e.offset as usize + e.len]);
                at += e.len;
            }
            Ok(())
        }
    }
    fn source() -> ExpertSource {
        ExpertSource {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dtype: DType::F32,
            input: 4,
            output: 2,
            experts: 4,
            extents: vec![
                BlockExtent { offset: 0, len: 45 },
                BlockExtent {
                    offset: 45,
                    len: 83,
                },
            ],
        }
    }
    fn io() -> Arc<Io> {
        Arc::new(Io {
            bytes: (0..128).collect(),
            calls: AtomicU64::new(0),
            fail: AtomicBool::new(false),
        })
    }
    #[test]
    fn full_partial_and_stream_only_supply_identical_bytes() {
        for budget in [0, 32, 64, 127, 128, 1024] {
            let io = io();
            let store = ExpertStore::new(vec![source()], io.clone(), budget).unwrap();
            assert!(store.stats().cache_bytes <= budget.min(128));
            let before = store.stats().reads;
            let b = store.buffer("blk.0.ffn_gate_exps.weight", 7).unwrap();
            let b = b.as_any().downcast_ref::<ExpertBuffer>().unwrap();
            for _ in 0..3 {
                for e in [3, 0, 1, 2, 1, 0] {
                    assert_eq!(b.read(e).unwrap(), io.bytes[e * 32..(e + 1) * 32]);
                }
            }
            assert!(b.read(4).is_err());
            if budget >= 128 {
                assert_eq!(before, 4);
                assert_eq!(store.stats().reads, before);
            }
            if budget == 0 {
                assert_eq!(before, 0);
                assert_eq!(store.stats().reads, 18);
            }
        }
    }
    #[test]
    fn failed_supply_is_not_admitted_and_retries_read() {
        let io = io();
        let store = ExpertStore::new(vec![source()], io.clone(), 64).unwrap();
        let b = store.buffer("blk.0.ffn_gate_exps.weight", 1).unwrap();
        let b = b.as_any().downcast_ref::<ExpertBuffer>().unwrap();
        io.fail.store(true, Ordering::Relaxed);
        assert!(b.read(0).is_err());
        assert!(b.read(0).is_err());
        io.fail.store(false, Ordering::Relaxed);
        assert_eq!(b.read(0).unwrap(), io.bytes[..32]);
        assert_eq!(b.read(0).unwrap(), io.bytes[..32]);
    }
    #[test]
    fn partial_routed_cache_admits_first_access_and_replaces_cold_experts() {
        let io = io();
        let store = ExpertStore::new(vec![source()], io.clone(), 64).unwrap();
        let b = store.buffer("blk.0.ffn_gate_exps.weight", 1).unwrap();
        let b = b.as_any().downcast_ref::<ExpertBuffer>().unwrap();
        for expert in [0, 1, 0, 2, 0, 2] {
            assert_eq!(
                b.read(expert).unwrap(),
                io.bytes[expert * 32..(expert + 1) * 32]
            );
        }
        assert_eq!(store.stats().reads, 3);
        assert_eq!(b.read(1).unwrap(), io.bytes[32..64]);
        assert_eq!(store.stats().reads, 4);
        assert_eq!(store.stats().cache_bytes, 64);
    }
    #[test]
    fn invalid_sources_are_rejected_before_io() {
        let io = io();
        let mut bad = source();
        bad.output = 3;
        assert!(ExpertStore::new(vec![bad], io.clone(), 128).is_err());
        assert!(ExpertStore::new(vec![source(), source()], io.clone(), 128).is_err());
        assert_eq!(io.calls.load(Ordering::Relaxed), 0);
    }
    #[test]
    fn prepared_layout_uses_the_same_ram_cache_and_failed_fills_are_not_ready() {
        struct Codec {
            calls: AtomicU64,
            fail: AtomicBool,
        }
        impl ExpertCodec for Codec {
            fn encoding(&self, _: &ExpertSource) -> ExpertEncoding {
                ExpertEncoding::Prepared("test-layout")
            }
            fn encoded_bytes(&self, s: &ExpertSource) -> usize {
                s.expert_bytes() * 2
            }
            fn encode(&self, _: &ExpertSource, raw: &[u8], bytes: &mut [u8]) -> Result<()> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if self.fail.load(Ordering::Relaxed) {
                    return Err(Error::backend("injected layout error"));
                }
                bytes.fill(0);
                for (dst, src) in bytes.iter_mut().zip(raw) {
                    *dst = *src ^ 0x55;
                }
                Ok(())
            }
        }
        let io = io();
        let codec = Arc::new(Codec {
            calls: AtomicU64::new(0),
            fail: AtomicBool::new(true),
        });
        let store =
            ExpertStore::with_codec(vec![source()], io.clone(), 64, Some(codec.clone())).unwrap();
        let b = store.buffer("blk.0.ffn_gate_exps.weight", 1).unwrap();
        let b = b.as_any().downcast_ref::<ExpertBuffer>().unwrap();
        assert_eq!(b.encoding(), ExpertEncoding::Prepared("test-layout"));
        assert!(b.read(0).is_err());
        codec.fail.store(false, Ordering::Relaxed);
        let mut expected = io.bytes[..32].iter().map(|b| b ^ 0x55).collect::<Vec<_>>();
        expected.resize(64, 0);
        assert_eq!(b.read(0).unwrap(), expected);
        assert_eq!(b.read(0).unwrap(), expected);
        assert_eq!(codec.calls.load(Ordering::Relaxed), 2);
    }
    #[test]
    fn graph_slice_does_not_retain_old_mutation_summary() {
        let mut g = Graph::new();
        let x = g.input(crate::TensorDesc::new(vec![4], DType::F32));
        g.push(Op::WriteKv {
            src: x,
            cache: x,
            rows: 1,
            row_stride: 4,
            pos: 0,
        });
        assert!(g.in_place_inputs().contains(&x));
        assert!(g.with_ops(Vec::new()).in_place_inputs().is_empty());
    }
}
