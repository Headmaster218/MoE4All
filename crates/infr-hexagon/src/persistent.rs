//! Stateful IR lowering. GGML is used as an operator runtime, never as a model
//! loader, sampler, scheduler or cross-device fallback.
use super::*;
use crate::profile::Phase;
use std::ptr::null_mut;
#[path = "expert_codec.rs"]
mod expert_codec;
#[path = "expert_weights.rs"]
mod expert_weights;
#[path = "moe.rs"]
mod moe;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum StateLayout {
    #[default]
    Canonical,
    Transposed {
        rows: usize,
        cols: usize,
        batches: usize,
    },
}
impl StateLayout {
    fn elements(self) -> Option<usize> {
        match self {
            Self::Canonical => None,
            Self::Transposed {
                rows,
                cols,
                batches,
            } => rows.checked_mul(cols)?.checked_mul(batches),
        }
    }
    fn convert(self, source: &[u8], to_native: bool) -> Vec<u8> {
        let Self::Transposed {
            rows,
            cols,
            batches,
        } = self
        else {
            return source.to_vec();
        };
        let mut target = vec![0; source.len()];
        for b in 0..batches {
            for row in 0..rows {
                for col in 0..cols {
                    let canonical = ((b * rows + row) * cols + col) * 4;
                    let native = ((b * cols + col) * rows + row) * 4;
                    let (from, to) = if to_native {
                        (canonical, native)
                    } else {
                        (native, canonical)
                    };
                    target[to..to + 4].copy_from_slice(&source[from..from + 4]);
                }
            }
        }
        target
    }
}

// Static tensors retain their bank independently of graph metadata and sibling
// tensor handles. Mutable state/workspace never shares a weight bank.
struct WeightBank {
    api: Arc<Api>,
    buffer: Handle,
}
unsafe impl Send for WeightBank {}
unsafe impl Sync for WeightBank {}
impl Drop for WeightBank {
    fn drop(&mut self) {
        unsafe { (self.api.ggml_backend_buffer_free)(self.buffer) }
    }
}
struct Allocation {
    api: Arc<Api>,
    context: Handle,
    buffer: Handle,
    bank: Option<Arc<WeightBank>>,
    tensor: Handle,
    format: DType,
    shape: Vec<i64>,
    layout: StateLayout,
}
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            self.bank.take();
            if !self.buffer.is_null() {
                (self.api.ggml_backend_buffer_free)(self.buffer);
            }
            if !self.context.is_null() {
                (self.api.ggml_free)(self.context);
            }
        }
    }
}
struct Data {
    pending: Vec<u8>,
    pending_tiled: bool,
    native: Option<Arc<Allocation>>,
}

#[cfg(test)]
#[path = "persistent_execution_tests.rs"]
mod execution_tests;
struct PersistentBuffer {
    owner: Arc<Shared>,
    len: usize,
    usage: BufferUsage,
    id: u64,
    revision: AtomicU64,
    data: Mutex<Data>,
}
impl Buffer for PersistentBuffer {
    fn len_bytes(&self) -> usize {
        self.len
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
// Destruction is serialized with native compute and allocation. A plan retains
// every external allocation until its native graph is no longer in use.
impl Drop for PersistentBuffer {
    fn drop(&mut self) {
        let _gate = self.owner.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.data
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .native
            .take();
    }
}
struct Executable {
    // Return the single-device workspace BEFORE dropping graph metadata and
    // external leaves. No multi-backend scheduler or CPU sentinel is needed.
    workspace: NativeWorkspace,
    _scratch: Allocation,
    graph: Handle,
    _leaves: Vec<Arc<Allocation>>,
    ids: Vec<(u64, u64)>,
    position: Option<u32>,
    views: Vec<PositionView>,
    constants: Vec<(Handle, Vec<u8>)>,
    preparation: crate::native_cache::Policy,
    native_uid: u64,
    position_index: Option<Handle>,
    kv_tails: Vec<(Handle, usize)>,
    zero_tail: Vec<u8>,
    argmax_checks: Vec<(Handle, Handle, usize, usize)>,
}
enum PositionView {
    Write {
        target: Handle,
        copy: Handle,
        bytes: usize,
        row_bytes: usize,
        extent: i64,
    },
    Attention {
        view: Handle,
        bytes: usize,
    },
    Mask {
        view: Handle,
        base: Handle,
        capacity: usize,
        window: usize,
    },
}
impl Executable {
    unsafe fn retarget(&mut self, position: u32) -> Result<()> {
        use crate::native_cache::Policy;
        if self.position == Some(position) {
            return Ok(());
        }
        let old_position = self.position;
        let positioned = matches!(self.preparation, Policy::Positioned { .. });
        let bucket = self.preparation.bucket(position);
        if positioned && bucket.is_none() {
            return Err(fail("prepared NPU position exceeds KV capacity"));
        }
        let visible = bucket.unwrap_or(position as usize + 1);
        let previous_bucket = old_position.and_then(|p| self.preparation.bucket(p));
        for view in &self.views {
            let ok = match *view {
                PositionView::Write {
                    target,
                    copy,
                    bytes,
                    row_bytes,
                    extent,
                } => {
                    if positioned {
                        return Err(fail("prepared NPU cache retained a moving copy view"));
                    }
                    let offset = position as usize * row_bytes;
                    ffi::m4a_npu_retarget_view(target, bytes, offset, 0, extent)
                        && ffi::m4a_npu_retarget_view(copy, bytes, offset, 0, extent)
                }
                PositionView::Attention { view, bytes } => {
                    ffi::m4a_npu_retarget_view(view, bytes, 0, 1, visible as i64)
                }
                PositionView::Mask { view, capacity, .. } => {
                    ffi::m4a_npu_retarget_view(view, capacity * 2, 0, 0, visible as i64)
                }
            };
            if !ok {
                return Err(fail("NPU decode view retarget outside persistent KV"));
            }
        }
        // Mask content is dynamic; its allocated shape stays stable inside one native bucket.
        for view in &self.views {
            if let PositionView::Mask { base, window, .. } = *view {
                let (_, data) = self
                    .constants
                    .iter_mut()
                    .find(|(tensor, _)| *tensor == base)
                    .ok_or_else(|| fail("NPU replay mask missing"))?;
                let end = position as usize + 1;
                let begin = if positioned && window == 0 {
                    0
                } else {
                    end.saturating_sub(window)
                };
                for (row, value) in data.chunks_exact_mut(2).take(visible).enumerate() {
                    value.copy_from_slice(
                        &if row >= begin && row < end {
                            0u16
                        } else {
                            0xfc00u16
                        }
                        .to_le_bytes(),
                    );
                }
                (self.workspace.api.ggml_backend_tensor_set)(
                    base,
                    data.as_ptr().cast(),
                    0,
                    visible * 2,
                );
            }
        }
        if let Some(index) = self.position_index {
            let data = (position as i32).to_le_bytes();
            (self.workspace.api.ggml_backend_tensor_set)(
                index,
                data.as_ptr().cast(),
                0,
                data.len(),
            );
        }
        if positioned
            && (bucket != previous_bucket || old_position.is_none_or(|old| position < old))
        {
            // Future masked values can otherwise contain NaNs from uninitialized/reused KV.
            // Clear only the invalid tail, never the valid prefix or another slot's storage.
            for &(tensor, row_bytes) in &self.kv_tails {
                let mut offset = (position as usize + 1) * row_bytes;
                let limit = visible * row_bytes;
                while offset < limit {
                    let count = (limit - offset).min(self.zero_tail.len());
                    (self.workspace.api.ggml_backend_tensor_set)(
                        tensor,
                        self.zero_tail.as_ptr().cast(),
                        offset,
                        count,
                    );
                    offset += count;
                }
            }
            let next = crate::native_cache::next_uid()?;
            if !self
                .workspace
                .api
                .graph_uid(self.graph, self.native_uid, next)
            {
                return Err(fail("prepared native graph identity changed"));
            }
            self.native_uid = next;
        }
        self.position = Some(position);
        Ok(())
    }
}

struct NativeWorkspace {
    api: Arc<Api>,
    handle: Handle,
    pool: Arc<WorkspacePool>,
}
#[derive(Default)]
struct WorkspacePool {
    cached: Mutex<Option<(Arc<Api>, Handle)>>,
}
unsafe impl Send for WorkspacePool {}
unsafe impl Sync for WorkspacePool {}
impl Drop for WorkspacePool {
    fn drop(&mut self) {
        if let Some((api, handle)) = self
            .cached
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            unsafe {
                (api.ggml_gallocr_free)(handle);
            }
        }
    }
}
impl Drop for NativeWorkspace {
    fn drop(&mut self) {
        unsafe {
            let mut cached = self.pool.cached.lock().unwrap_or_else(|e| e.into_inner());
            if cached.as_ref().is_none_or(|(api, handle)| {
                (api.ggml_gallocr_get_buffer_size)(*handle, 0)
                    < (self.api.ggml_gallocr_get_buffer_size)(self.handle, 0)
            }) {
                if let Some((api, handle)) = cached.take() {
                    (api.ggml_gallocr_free)(handle);
                }
                *cached = Some((self.api.clone(), self.handle));
            } else {
                (self.api.ggml_gallocr_free)(self.handle);
            }
        }
    }
}
unsafe impl Send for Executable {}
struct PersistentPlan {
    owner: Arc<Shared>,
    graph: Graph,
    ffn_regions: Vec<infr_core::ffn::Region>,
    native_preparation: bool,
    native: Mutex<Option<Executable>>,
}
impl Plan for PersistentPlan {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn retarget_independent_decode(&mut self, positions: &[usize]) -> Result<bool> {
        let [position] = positions else {
            return Ok(false);
        };
        let Some(previous) = self.graph.retarget_single_decode else {
            return Ok(false);
        };
        if previous == u32::MAX {
            return Ok(false);
        }
        let Ok(position) = u32::try_from(*position) else {
            return Ok(false);
        };
        if position == u32::MAX {
            return Ok(false);
        }
        for op in &self.graph.ops {
            match *op {
                Op::WriteKv {
                    cache,
                    rows,
                    row_stride,
                    pos,
                    ..
                } => {
                    if rows != 1
                        || pos != previous
                        || (position as usize + 1) * row_stride as usize
                            > elements(&self.graph, cache)?
                    {
                        return Ok(false);
                    }
                }
                Op::Attention {
                    rows,
                    pos,
                    kv_len,
                    mask: infr_core::AttnMask::Causal | infr_core::AttnMask::SlidingWindow(_),
                    k_cache,
                    v_cache,
                    n_kv,
                    head_dim,
                    ..
                } if rows == 1 && pos == previous && kv_len == previous + 1 => {
                    let count = (position as usize + 1) * n_kv as usize * head_dim as usize;
                    if count > elements(&self.graph, k_cache)?
                        || count > elements(&self.graph, v_cache)?
                    {
                        return Ok(false);
                    }
                }
                Op::Attention { .. } => return Ok(false),
                Op::Linear { m, .. }
                | Op::Conv1dSilu { rows: m, .. }
                | Op::DeltaNet { rows: m, .. }
                    if m != 1 =>
                {
                    return Ok(false);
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
impl Drop for PersistentPlan {
    fn drop(&mut self) {
        let _gate = self.owner.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.native
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }
}

pub struct PersistentHexagonBackend {
    // Covers the whole public execution, including the final routed drain.
    // The native gate below protects individual FFI operations, not a forward.
    execution: Mutex<()>,
    workspace: Arc<WorkspacePool>,
    profile: NpuProfiler,
    inner: HexagonBackend,
    expert_sources: Mutex<Option<Arc<infr_core::routed_experts::ExpertStore>>>,
    expert_weights: Arc<Mutex<expert_weights::ExpertWeights>>,
    prepared_expert_limit: Option<u64>,
    queue_routed: bool,
    prepare_host_experts: bool,
    recognize_ffn: bool,
    prepare_native: bool,
    verify_argmax: bool,
}
impl PersistentHexagonBackend {
    /// Small known-answer operator execution, distinct from device discovery and
    /// full-model warmup. CPU arithmetic here checks the answer, never substitutes
    /// for a failed NPU operation.
    pub fn qualify(&self) -> Result<f32> {
        use infr_core::TensorDesc;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, 256], DType::F32));
        let norm = g.weight(TensorDesc::new(vec![256], DType::F32));
        let w = g.weight(TensorDesc::new(vec![128, 256], DType::F16));
        let hn = g.internal(TensorDesc::new(vec![1, 256], DType::F32));
        let projected = g.internal(TensorDesc::new(vec![1, 128], DType::F32));
        let out = g.output(TensorDesc::new(vec![1, 128], DType::F32));
        g.push(Op::RmsNorm {
            x,
            weight: norm,
            dst: hn,
            rows: 1,
            dim: 256,
            eps: 1e-6,
        });
        g.push(Op::Linear {
            x: hn,
            weight: w,
            dst: projected,
            m: 1,
            in_f: 256,
            out_f: 128,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate: projected,
            up: projected,
            dst: out,
            rows: 1,
            nff: 128,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        let input = self.alloc(1024, BufferUsage::Activations)?;
        let scale = self.alloc(1024, BufferUsage::Weights)?;
        let weights = self.alloc(128 * 256 * 2, BufferUsage::Weights)?;
        let output = self.alloc(128 * 4, BufferUsage::Readback)?;
        self.upload(input.as_ref(), &0.5f32.to_le_bytes().repeat(256))?;
        self.upload(scale.as_ref(), &1f32.to_le_bytes().repeat(256))?;
        self.upload(weights.as_ref(), &0x2000u16.to_le_bytes().repeat(128 * 256))?;
        let p = self.compile(&g)?;
        let mut bindings = Bindings::new();
        for (id, buffer) in [
            (x, input.as_ref()),
            (norm, scale.as_ref()),
            (w, weights.as_ref()),
            (out, output.as_ref()),
        ] {
            bindings.bind(id, buffer);
        }
        self.execute(p.as_ref(), &bindings)?;
        let mut bytes = vec![0u8; 512];
        self.download(output.as_ref(), &mut bytes)?;
        let value = 2f32 / (1f32 + 4e-6).sqrt();
        let expected = value * value / (1. + (-value).exp());
        let mut max = 0f32;
        for chunk in bytes.chunks_exact(4) {
            let actual = f32::from_le_bytes(chunk.try_into().unwrap());
            if !actual.is_finite() {
                return Err(fail("NPU known-answer test returned a non-finite value"));
            }
            max = max.max((actual - expected).abs());
        }
        if max > 0.02 {
            return Err(fail(format!(
                "NPU known-answer test failed: max_abs_error={max}"
            )));
        }
        Ok(max)
    }
    pub fn open(directory: &Path, index: usize) -> Result<Self> {
        Ok(Self {
            execution: Mutex::new(()),
            prepared_expert_limit: None,
            queue_routed: true,
            prepare_host_experts: true,
            workspace: Arc::default(),
            profile: NpuProfiler::default(),
            inner: HexagonBackend::open(directory, index)?,
            expert_sources: Mutex::new(None),
            expert_weights: Arc::new(Mutex::new(expert_weights::ExpertWeights::default())),
            recognize_ffn: true,
            prepare_native: false,
            verify_argmax: false,
        })
    }
    /// Initialization-time diagnostic control. Disabling regions retains the original operator
    /// lowering on this same device; it does not introduce runtime device fallback.
    pub fn with_ffn_regions(mut self, enabled: bool) -> Self {
        self.recognize_ffn = enabled;
        self
    }
    /// Experimental, default-off initialization-time native preparation control. Positioned graphs
    /// qualify their complete KV/update geometry before using cached native parameters.
    pub fn with_native_preparation(mut self, enabled: bool) -> Self {
        self.prepare_native = enabled;
        self
    }
    /// Explicit diagnostic opt-in: preserve and download the native Argmax input.
    /// Ordinary debug logging must not change graph lifetimes or readback work.
    pub fn with_argmax_verification(mut self, enabled: bool) -> Self {
        self.verify_argmax = enabled;
        self
    }
    /// Initialization-only controls for isolating queueing and prepared-weight
    /// reuse on the same device. Neither changes placement or model semantics.
    pub fn with_routed_queueing(mut self, enabled: bool) -> Self {
        self.queue_routed = enabled;
        self
    }
    pub fn with_prepared_expert_limit(mut self, bytes: Option<u64>) -> Self {
        self.prepared_expert_limit = bytes;
        self
    }
    pub fn with_prepared_host_experts(mut self, enabled: bool) -> Self {
        self.prepare_host_experts = enabled;
        self
    }
    pub fn device_name(&self) -> &str {
        &self.inner.name
    }
    pub fn runtime_commit(&self) -> &str {
        &self.inner.runtime_commit
    }
    pub fn profiler(&self) -> NpuProfiler {
        self.profile.clone()
    }
    #[cfg(test)]
    fn cpu_reference(directory: &Path) -> Result<Self> {
        Ok(Self {
            execution: Mutex::new(()),
            prepared_expert_limit: None,
            queue_routed: true,
            prepare_host_experts: true,
            workspace: Arc::default(),
            profile: NpuProfiler::default(),
            recognize_ffn: true,
            prepare_native: false,
            verify_argmax: false,
            inner: HexagonBackend::open_plugin(
                directory,
                0,
                if cfg!(windows) {
                    "ggml-cpu-x64.dll"
                } else {
                    "libggml-cpu.so"
                },
                "CPU",
            )?,
            expert_sources: Mutex::new(None),
            expert_weights: Arc::new(Mutex::new(expert_weights::ExpertWeights::default())),
        })
    }
    fn own<'a>(&self, b: &'a dyn Buffer) -> Result<&'a PersistentBuffer> {
        b.as_any()
            .downcast_ref::<PersistentBuffer>()
            .filter(|b| b.owner.id == self.inner.shared.id)
            .ok_or_else(|| fail("foreign persistent NPU buffer"))
    }
    fn healthy(&self) -> Result<()> {
        if self.inner.shared.failed.load(Ordering::Acquire) {
            Err(fail("NPU session failed; reinitialize before reuse"))
        } else {
            Ok(())
        }
    }
    unsafe fn materialize(
        &self,
        b: &PersistentBuffer,
        d: DType,
        shape: &[i64],
        layout: StateLayout,
    ) -> Result<Arc<Allocation>> {
        let mut data = b
            .data
            .lock()
            .map_err(|_| fail("NPU buffer lock poisoned"))?;
        if let Some(a) = &data.native {
            if a.format != d {
                return Err(fail("persistent NPU buffer cannot change dtype"));
            }
            return Ok(a.clone());
        }
        let a = &self.inner.shared.api;
        let mut allocation = self.tensor_metadata(b, d, shape, layout)?;
        allocation.buffer = nonnull(
            a.alloc_context(allocation.context, self.inner.shared.backend),
            "persistent NPU storage",
        )?;
        if matches!(b.usage, BufferUsage::Weights | BufferUsage::HostWeights) {
            (a.ggml_backend_buffer_set_usage)(allocation.buffer, 1);
        }
        self.initialize_tensor(&mut data, allocation)
    }
    unsafe fn tensor_metadata(
        &self,
        b: &PersistentBuffer,
        d: DType,
        shape: &[i64],
        layout: StateLayout,
    ) -> Result<Allocation> {
        let a = &self.inner.shared.api;
        let ctx = nonnull(
            (a.ggml_init)(InitParams {
                mem_size: (a.ggml_tensor_overhead)() * 8,
                mem_buffer: null_mut(),
                no_alloc: true,
            }),
            "persistent context",
        )?;
        let mut allocation = Allocation {
            api: a.clone(),
            context: ctx,
            buffer: null_mut(),
            bank: None,
            tensor: null_mut(),
            format: d,
            shape: Vec::new(),
            layout,
        };
        let (block, bytes) = infr_core::decode_spec::block_layout(d);
        if !b.len.is_multiple_of(bytes) {
            return Err(fail("NPU logical allocation is not dtype aligned"));
        }
        let shape = if shape.len() == 1 {
            vec![(b.len / bytes * block) as i64]
        } else {
            shape.to_vec()
        };
        allocation.shape = shape.clone();
        allocation.tensor = nonnull(
            (a.ggml_new_tensor)(ctx, native_dtype(d)?, shape.len() as i32, shape.as_ptr()),
            "persistent tensor",
        )?;
        if (a.ggml_nbytes)(allocation.tensor) > b.len {
            return Err(fail("native tensor exceeds logical allocation"));
        }
        Ok(allocation)
    }
    unsafe fn initialize_tensor(
        &self,
        data: &mut Data,
        allocation: Allocation,
    ) -> Result<Arc<Allocation>> {
        let a = &self.inner.shared.api;
        let layout = allocation.layout;
        let bytes = (a.ggml_nbytes)(allocation.tensor);
        // A zero-filled buffer is a real initialized state, including KV and GDN.
        // Do not retain a second host copy after the first native upload.
        if !data.pending.is_empty() {
            if data.pending_tiled {
                let buft = (a.ggml_backend_get_default_buffer_type)(self.inner.shared.backend);
                if layout != StateLayout::Canonical
                    || !a.write_packed(buft, allocation.tensor, &data.pending)
                {
                    return Err(fail("prepared expert initialization mismatch"));
                }
            } else if layout == StateLayout::Canonical {
                (a.ggml_backend_tensor_set)(
                    allocation.tensor,
                    data.pending.as_ptr().cast(),
                    0,
                    bytes,
                );
            } else {
                let native = layout.convert(&data.pending, true);
                (a.ggml_backend_tensor_set)(allocation.tensor, native.as_ptr().cast(), 0, bytes);
            }
        } else {
            let zero = vec![0u8; bytes.min(1024 * 1024)];
            for off in (0..bytes).step_by(zero.len().max(1)) {
                (a.ggml_backend_tensor_set)(
                    allocation.tensor,
                    zero.as_ptr().cast(),
                    off,
                    zero.len().min(bytes - off),
                );
            }
        }
        data.pending = Vec::new();
        data.pending_tiled = false;
        let allocation = Arc::new(allocation);
        data.native = Some(allocation.clone());
        Ok(allocation)
    }

    // A separate FastRPC buffer per weight exceeds the DSP's 64-entry mapping
    // cache. Group newly used static weights in graph order, using native tiled
    // sizes/alignment rather than GGUF bytes. A large tensor gets its own bank;
    // this cap is not a capacity reservation and never splits a tensor.
    unsafe fn materialize_weights(
        &self,
        g: &Graph,
        bindings: &Bindings,
        active: &[bool],
        widths: &[Option<u32>],
    ) -> Result<()> {
        const BANK_BYTES: usize = 128 * 1024 * 1024;
        let a = &self.inner.shared.api;
        let buft = (a.ggml_backend_get_default_buffer_type)(self.inner.shared.backend);
        let alignment = (a.ggml_backend_buft_get_alignment)(buft);
        if alignment == 0 {
            return Err(fail("invalid NPU weight alignment"));
        }
        let mut seen = std::collections::HashSet::new();
        let mut pending = Vec::new();
        let mut sizes = Vec::new();
        for (i, t) in g.tensors.iter().enumerate() {
            if !active[i] || t.kind != TensorKind::Weight {
                continue;
            }
            let id = TensorId(i as u32);
            let b = self.own(bindings.get(id).ok_or_else(|| fail("unbound NPU weight"))?)?;
            if !matches!(b.usage, BufferUsage::Weights | BufferUsage::HostWeights)
                || !seen.insert(b.id)
            {
                continue;
            }
            if b.data
                .lock()
                .map_err(|_| fail("NPU buffer lock poisoned"))?
                .native
                .is_some()
            {
                continue;
            }
            let count = elements(g, id)?;
            if storage(t.desc.dtype, count)? > b.len {
                return Err(fail("NPU binding shorter than declaration"));
            }
            let shape = if let Some(width) = widths[i] {
                if width == 0 || count % width as usize != 0 {
                    return Err(fail("invalid native weight row"));
                }
                storage(t.desc.dtype, width as usize)?;
                vec![width as i64, (count / width as usize) as i64]
            } else {
                vec![count as i64]
            };
            let allocation =
                self.tensor_metadata(b, t.desc.dtype, &shape, StateLayout::Canonical)?;
            let size = (a.ggml_backend_buft_get_alloc_size)(buft, allocation.tensor);
            let padded = size
                .checked_add(alignment - 1)
                .and_then(|s| (s / alignment).checked_mul(alignment))
                .ok_or_else(|| fail("NPU weight size overflow"))?;
            sizes.push(padded);
            pending.push((b, allocation));
        }
        let mut offset = 0;
        for count in weight_bank_counts(&sizes, BANK_BYTES) {
            let group = pending.drain(..count).collect::<Vec<_>>();
            let mut tensors = group.iter().map(|(_, a)| a.tensor).collect::<Vec<_>>();
            let bank = Arc::new(WeightBank {
                api: a.clone(),
                buffer: nonnull(a.alloc_batch(buft, &mut tensors), "NPU weight bank")?,
            });
            (a.ggml_backend_buffer_set_usage)(bank.buffer, 1);
            tracing::debug!(
                weights = count,
                bytes = (a.ggml_backend_buffer_get_size)(bank.buffer),
                first_weight = offset,
                "NPU packed weight bank"
            );
            for (b, mut allocation) in group {
                allocation.bank = Some(bank.clone());
                let mut data = b
                    .data
                    .lock()
                    .map_err(|_| fail("NPU buffer lock poisoned"))?;
                self.initialize_tensor(&mut data, allocation)?;
            }
            offset += count;
        }
        Ok(())
    }
}
fn weight_bank_counts(sizes: &[usize], cap: usize) -> Vec<usize> {
    let mut result = Vec::new();
    let (mut bytes, mut count) = (0usize, 0);
    for &size in sizes {
        if count != 0 && size > cap.saturating_sub(bytes) {
            result.push(count);
            bytes = 0;
            count = 0;
        }
        bytes = bytes.saturating_add(size);
        count += 1;
    }
    if count != 0 {
        result.push(count);
    }
    result
}
fn native_dtype(d: DType) -> Result<i32> {
    match d {
        DType::I32 | DType::U32 => Ok(26),
        DType::Bf16 => Ok(30),
        _ => dtype(d),
    }
}
fn elements(g: &Graph, id: TensorId) -> Result<usize> {
    g.tensors
        .get(id.0 as usize)
        .ok_or_else(|| fail("NPU tensor id out of range"))?
        .desc
        .shape
        .iter()
        .try_fold(1usize, |n, &s| {
            n.checked_mul(s).ok_or_else(|| fail("NPU shape overflow"))
        })
}
fn storage(d: DType, n: usize) -> Result<usize> {
    let (block, bytes) = infr_core::decode_spec::block_layout(d);
    if n == 0 || !n.is_multiple_of(block) {
        return Err(fail("invalid NPU block shape"));
    }
    n.checked_div(block)
        .and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| fail("NPU storage overflow"))
}
fn supported(op: &Op) -> bool {
    matches!(
        op,
        Op::Linear { .. }
            | Op::Argmax { .. }
            | Op::RmsNorm { .. }
            | Op::LayerNorm { .. }
            | Op::QkNorm { .. }
            | Op::Rope {
                backward: false,
                ..
            }
            | Op::QkNormRope { .. }
            | Op::QkNormMrope { .. }
            | Op::GatedAct { .. }
            | Op::GatedActFused { .. }
            | Op::MoeSharedExpertAdd { .. }
            | Op::Add { .. }
            | Op::AddBias { .. }
            | Op::Scale { .. }
            | Op::Silu { .. }
            | Op::Gelu { .. }
            | Op::MulVec { .. }
            | Op::HeadwiseSigmoidMul { .. }
            | Op::Copy { .. }
            | Op::CopyStrided { .. }
            | Op::WriteKv { .. }
            | Op::Attention { .. }
            | Op::Conv1dSilu {
                state_trace: None,
                ..
            }
            | Op::DeltaNet {
                state_trace: None,
                src_stride: 0,
                ..
            }
            | Op::Softmax {
                scale_buf: None,
                ..
            }
    )
}
impl Backend for PersistentHexagonBackend {
    fn accepts_expert_sources(&self) -> bool {
        true
    }
    fn expert_source_codec(
        &self,
    ) -> Result<Option<Arc<dyn infr_core::routed_experts::ExpertCodec>>> {
        Ok(
            (self.prepare_host_experts && self.inner.shared.api.host_packing_enabled()).then(
                || {
                    Arc::new(expert_codec::NativeCodec {
                        shared: self.inner.shared.clone(),
                    }) as Arc<dyn infr_core::routed_experts::ExpertCodec>
                },
            ),
        )
    }
    fn reserve_prepared_expert_cache(&self, bytes: u64) -> Result<u64> {
        let bytes = bytes.min(self.prepared_expert_limit.unwrap_or(u64::MAX));
        self.expert_weights
            .lock()
            .map_err(|_| fail("prepared expert cache poisoned"))?
            .configure(bytes)?;
        Ok(bytes)
    }
    fn set_expert_sources(
        &self,
        sources: Arc<infr_core::routed_experts::ExpertStore>,
    ) -> Result<()> {
        let mut current = self
            .expert_sources
            .lock()
            .map_err(|_| fail("expert source lock poisoned"))?;
        if current.is_some() {
            return Err(fail("expert sources already configured"));
        }
        *current = Some(sources);
        Ok(())
    }
    fn bind_expert_source(&self, name: &str) -> Result<Option<Box<dyn Buffer>>> {
        Ok(self
            .expert_sources
            .lock()
            .map_err(|_| fail("expert source lock poisoned"))?
            .as_ref()
            .and_then(|s| s.buffer(name, self.inner.shared.id)))
    }
    fn expert_source_stats(&self) -> Option<infr_core::routed_experts::ExpertStoreStats> {
        let mut stats = self.expert_sources.lock().ok()?.as_ref()?.stats();
        self.expert_weights.lock().ok()?.stats(&mut stats);
        Some(stats)
    }
    fn release_transient_runtime(&self) {
        let _gate = self
            .inner
            .shared
            .gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cached = self
            .workspace
            .cached
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((api, handle)) = cached {
            unsafe { (api.ggml_gallocr_free)(handle) }
        }
    }
    fn supports_decode_retarget(&self) -> bool {
        true
    }
    fn name(&self) -> &str {
        "hexagon"
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: self.inner.name.clone(),
            integrated: true,
            unified_memory: true,
            graph_input_inplace: true,
            ..Default::default()
        }
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        self.healthy()?;
        if bytes == 0 {
            return Err(fail("empty NPU allocation"));
        }
        Ok(Box::new(PersistentBuffer {
            owner: self.inner.shared.clone(),
            len: bytes,
            usage,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            revision: AtomicU64::new(0),
            data: Mutex::new(Data {
                pending: Vec::new(),
                pending_tiled: false,
                native: None,
            }),
        }))
    }
    fn upload(&self, b: &dyn Buffer, src: &[u8]) -> Result<()> {
        self.upload_range(b, 0, src)
    }
    fn download(&self, b: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        self.download_range(b, 0, dst)
    }
    fn upload_range(&self, b: &dyn Buffer, off: usize, src: &[u8]) -> Result<()> {
        let b = self.own(b)?;
        if off.checked_add(src.len()).is_none_or(|e| e > b.len) {
            return Err(fail("NPU upload range exceeds buffer"));
        }
        let _gate = self
            .inner
            .shared
            .gate
            .lock()
            .map_err(|_| fail("NPU execution lock poisoned"))?;
        self.healthy()?;
        let mut data = b
            .data
            .lock()
            .map_err(|_| fail("NPU buffer lock poisoned"))?;
        if let Some(n) = &data.native {
            unsafe {
                if n.layout == StateLayout::Canonical {
                    let mut canonical = None;
                    if matches!(b.usage, BufferUsage::Weights | BufferUsage::HostWeights) {
                        (n.api.ggml_backend_synchronize)(self.inner.shared.backend);
                        if off != 0 || src.len() != b.len {
                            let mut bytes = vec![0u8; b.len];
                            (n.api.ggml_backend_tensor_get)(
                                n.tensor,
                                bytes.as_mut_ptr().cast(),
                                0,
                                b.len,
                            );
                            bytes[off..off + src.len()].copy_from_slice(src);
                            canonical = Some(bytes);
                        }
                        // The pinned native setter retains its old TILED bit.
                        // A canonical overwrite must reset that per-tensor
                        // state, or subsequent kernels interpret raw bytes as
                        // the previous packed representation.
                        if n.api.reinit_tensor(n.tensor) != 0 {
                            self.inner.shared.failed.store(true, Ordering::Release);
                            return Err(fail("native weight layout reset failed"));
                        }
                    }
                    let (bytes, offset) =
                        canonical.as_deref().map_or((src, off), |bytes| (bytes, 0));
                    (n.api.ggml_backend_tensor_set)(
                        n.tensor,
                        bytes.as_ptr().cast(),
                        offset,
                        bytes.len(),
                    );
                } else {
                    let mut canonical = vec![0; b.len];
                    if off != 0 || src.len() != b.len {
                        (n.api.ggml_backend_tensor_get)(
                            n.tensor,
                            canonical.as_mut_ptr().cast(),
                            0,
                            b.len,
                        );
                        canonical = n.layout.convert(&canonical, false);
                    }
                    canonical[off..off + src.len()].copy_from_slice(src);
                    let native = n.layout.convert(&canonical, true);
                    (n.api.ggml_backend_tensor_set)(n.tensor, native.as_ptr().cast(), 0, b.len);
                }
            }
        } else {
            if data.pending_tiled && (off != 0 || src.len() != b.len) {
                return Err(fail(
                    "partial canonical update of an unmaterialized prepared expert",
                ));
            }
            if data.pending_tiled {
                data.pending = Vec::new();
                data.pending_tiled = false;
            }
            if data.pending.is_empty() {
                data.pending.try_reserve_exact(b.len).map_err(fail)?;
                data.pending.resize(b.len, 0);
            }
            data.pending[off..off + src.len()].copy_from_slice(src);
        }
        b.revision.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn download_range(&self, b: &dyn Buffer, off: usize, dst: &mut [u8]) -> Result<()> {
        let b = self.own(b)?;
        if off.checked_add(dst.len()).is_none_or(|e| e > b.len) {
            return Err(fail("NPU download range exceeds buffer"));
        }
        let _gate = self
            .inner
            .shared
            .gate
            .lock()
            .map_err(|_| fail("NPU execution lock poisoned"))?;
        self.healthy()?;
        let data = b
            .data
            .lock()
            .map_err(|_| fail("NPU buffer lock poisoned"))?;
        if let Some(n) = &data.native {
            unsafe {
                if n.layout == StateLayout::Canonical {
                    (n.api.ggml_backend_tensor_get)(
                        n.tensor,
                        dst.as_mut_ptr().cast(),
                        off,
                        dst.len(),
                    );
                } else {
                    let mut native = vec![0; b.len];
                    (n.api.ggml_backend_tensor_get)(n.tensor, native.as_mut_ptr().cast(), 0, b.len);
                    let canonical = n.layout.convert(&native, false);
                    dst.copy_from_slice(&canonical[off..off + dst.len()]);
                }
            }
        } else if data.pending.is_empty() {
            dst.fill(0);
        } else if data.pending_tiled {
            return Err(fail(
                "prepared expert must be materialized before canonical readback",
            ));
        } else {
            dst.copy_from_slice(&data.pending[off..off + dst.len()]);
        }
        if dst.len() >= 4096 && data.native.as_ref().is_some_and(|n| n.format == DType::F32) {
            crate::profile::trace_f32_download(b.id, off, dst);
        }
        Ok(())
    }
    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }
    fn compile(&self, g: &Graph) -> Result<Box<dyn Plan>> {
        let _timer = self.profile.timer(Phase::Compile);
        self.healthy()?;
        if g.ops.is_empty() || g.ops.len() > 32768 || g.tensors.len() > 65536 {
            return Err(fail("NPU graph size outside supported bounds"));
        }
        for t in &g.tensors {
            native_dtype(t.desc.dtype)?;
        }
        for (i, t) in g.tensors.iter().enumerate() {
            if t.desc.shape.is_empty() || t.desc.shape.len() > 4 {
                return Err(fail("invalid NPU tensor rank"));
            }
            storage(t.desc.dtype, elements(g, TensorId(i as u32))?)?;
        }
        for op in &g.ops {
            if let Op::MoeFfn { .. } = op {
                moe::validate(op)?;
            } else if !supported(op) {
                return Err(fail(format!("NPU operator not implemented: {op:?}")));
            }
            let (read, write) = op.io();
            for id in read.iter().chain(&write) {
                elements(g, *id)?;
            }
        }
        if g.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })) {
            return Ok(Box::new(infr_core::routed_experts::RoutedPlan::compile(
                self,
                g,
                self.inner.shared.id,
            )?));
        }
        Ok(Box::new(PersistentPlan {
            owner: self.inner.shared.clone(),
            graph: g.clone(),
            ffn_regions: if self.recognize_ffn {
                infr_core::ffn::regions(g)
            } else {
                Vec::new()
            },
            native_preparation: self.prepare_native,
            native: Mutex::new(None),
        }))
    }
    fn execute(&self, p: &dyn Plan, b: &Bindings) -> Result<()> {
        let _execution = self
            .execution
            .lock()
            .map_err(|_| fail("NPU execution scope poisoned"))?;
        if let Some(p) = p
            .as_any()
            .downcast_ref::<infr_core::routed_experts::RoutedPlan>()
        {
            if p.owner != self.inner.shared.id {
                return Err(fail("foreign routed plan"));
            }
            self.healthy()?;
            let mut flight = moe::RoutedFlight::new(self);
            let result = p.execute_parts(b, |part, bindings| match part {
                infr_core::routed_experts::RoutedPart::Graph(plan) => {
                    flight.queued();
                    self.execute_native(plan.as_ref(), bindings, self.queue_routed)
                }
                infr_core::routed_experts::RoutedPart::Expert(op) => {
                    self.execute_moe(op, &p.graph, bindings, &mut flight)
                }
            });
            let completed = flight.finish();
            // Prefixes may already have updated KV/recurrent state. A supply
            // or native error cannot authorize replay of that partial forward.
            if result.is_err() || completed.is_err() {
                self.inner.shared.failed.store(true, Ordering::Release);
            }
            return result.and(completed);
        }
        self.execute_native(p, b, false)
    }
}
impl PersistentHexagonBackend {
    /// Queueing is private to a routed execution scope whose flight guard keeps
    /// resources alive and drains before the public execute call returns.
    fn execute_native(&self, p: &dyn Plan, b: &Bindings, queued: bool) -> Result<()> {
        let p = p
            .as_any()
            .downcast_ref::<PersistentPlan>()
            .filter(|p| p.owner.id == self.inner.shared.id)
            .ok_or_else(|| fail("foreign NPU plan"))?;
        let _gate = self
            .inner
            .shared
            .gate
            .lock()
            .map_err(|_| fail("NPU execution lock poisoned"))?;
        self.healthy()?;
        let mut native = p
            .native
            .lock()
            .map_err(|_| fail("NPU plan lock poisoned"))?;
        let mut active = vec![false; p.graph.tensors.len()];
        for op in &p.graph.ops {
            let (read, write) = op.io();
            for id in read.iter().chain(&write) {
                active[id.0 as usize] = true;
            }
        }
        let ids = p
            .graph
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if t.kind == TensorKind::Internal || !active[i] {
                    Ok((0, 0))
                } else {
                    b.get(TensorId(i as u32))
                        .ok_or_else(|| fail(format!("unbound NPU tensor {i}: {:?}", t.label)))
                        .and_then(|b| {
                            self.own(b).map(|b| {
                                (
                                    b.id,
                                    if t.kind == TensorKind::Weight {
                                        b.revision.load(Ordering::Relaxed)
                                    } else {
                                        0
                                    },
                                )
                            })
                        })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if native.as_ref().is_none_or(|n| n.ids != ids) {
            *native = None;
            *native = Some(unsafe {
                self.lower(&p.graph, b, ids, &p.ffn_regions, p.native_preparation)?
            });
        }
        let n = native.as_mut().unwrap();
        if let Some(position) = p.graph.retarget_single_decode {
            if n.position != Some(position) {
                let _timer = self.profile.timer(Phase::Retarget);
                if let Err(error) = unsafe { n.retarget(position) } {
                    self.inner.shared.failed.store(true, Ordering::Release);
                    return Err(error);
                }
            }
        }
        let _timer = self.profile.timer(Phase::Compute);
        let status = unsafe {
            let a = &self.inner.shared.api;
            if queued {
                a.compute_async(self.inner.shared.backend, n.graph)
            } else {
                a.compute(self.inner.shared.backend, n.graph)
            }
        };
        if status != 0 {
            self.inner.shared.failed.store(true, Ordering::Release);
            return Err(fail(format!(
                "NPU graph failed ({status}): {}; no CPU fallback was attempted",
                ffi::native_error()
            )));
        }
        for &(source, target, width, rows) in &n.argmax_checks {
            let a = &self.inner.shared.api;
            let mut logits = vec![0u8; width * rows * 4];
            let mut tokens = vec![0u8; rows * 4];
            unsafe {
                (a.ggml_backend_tensor_get)(source, logits.as_mut_ptr().cast(), 0, logits.len());
                (a.ggml_backend_tensor_get)(target, tokens.as_mut_ptr().cast(), 0, tokens.len());
            }
            for (row, token) in tokens.chunks_exact(4).enumerate() {
                crate::profile::trace_argmax(
                    u32::from_ne_bytes(token.try_into().unwrap()),
                    &logits[row * width * 4..(row + 1) * width * 4],
                );
            }
        }
        Ok(())
    }
}

struct Lower<'a> {
    a: &'a Api,
    device: Handle,
    c: Handle,
    g: Handle,
    ir: &'a Graph,
    values: Vec<Handle>,
    leaves: Vec<Handle>,
    roots: Vec<Handle>,
    matrix_views: std::cell::RefCell<std::collections::HashMap<(usize, u32, u32), Handle>>,
    constants: Vec<(Handle, Vec<u8>)>,
    views: Vec<PositionView>,
    layouts: Vec<StateLayout>,
    aliasable: Vec<bool>,
    ffn_activation: bool,
    preparation: crate::native_cache::Policy,
    position_index: Option<Handle>,
    kv_tails: Vec<(Handle, usize)>,
    argmax_checks: Vec<(Handle, Handle, usize, usize)>,
    verify_argmax: bool,
}
impl Lower<'_> {
    unsafe fn qualify_preparation(&mut self) -> Result<()> {
        use crate::native_cache::Policy;
        let Policy::Positioned { caches, .. } = &self.preparation else {
            return Ok(());
        };
        let caches = caches.clone();
        let index = (self.a.ggml_new_tensor)(self.c, native_dtype(DType::I32)?, 1, [1i64].as_ptr());
        for shape in &caches {
            let source = (self.a.ggml_new_tensor)(self.c, 0, 1, [shape.width as i64].as_ptr());
            let target = self.matrix(shape.id, shape.width, shape.capacity as u32)?;
            let write = (self.a.ggml_set_rows)(self.c, target, source, index);
            if !(self.a.ggml_backend_dev_supports_op)(self.device, write) {
                self.preparation = Policy::Disabled;
                return Ok(());
            }
        }
        self.position_index = Some(index);
        self.constants.push((
            index,
            (self.ir.retarget_single_decode.unwrap() as i32)
                .to_le_bytes()
                .to_vec(),
        ));
        self.kv_tails = caches
            .iter()
            .map(|shape| (self.leaves[shape.id.0 as usize], shape.width as usize * 2))
            .collect();
        Ok(())
    }

    fn get(&self, id: TensorId) -> Result<Handle> {
        let value = self.raw(id)?;
        unsafe { Ok(self.relayout(value, self.layouts[id.0 as usize], false)) }
    }
    fn raw(&self, id: TensorId) -> Result<Handle> {
        self.values
            .get(id.0 as usize)
            .copied()
            .filter(|p| !p.is_null())
            .ok_or_else(|| fail(format!("NPU read before write: {id:?}")))
    }
    unsafe fn relayout(&self, value: Handle, layout: StateLayout, to_native: bool) -> Handle {
        let StateLayout::Transposed {
            rows,
            cols,
            batches,
        } = layout
        else {
            return value;
        };
        let (x, y) = if to_native {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let value = (self.a.ggml_reshape_3d)(self.c, value, x as i64, y as i64, batches as i64);
        self.contiguous((self.a.ggml_permute)(self.c, value, 1, 0, 2, 3))
    }
    unsafe fn flat(&self, id: TensorId, n: usize, off: usize) -> Result<Handle> {
        if off
            .checked_add(n)
            .is_none_or(|e| e > elements(self.ir, id).unwrap_or(0))
        {
            return Err(fail("NPU view exceeds tensor"));
        }
        let t = self.get(id)?;
        if off == 0 && ffi::m4a_npu_same_shape(t, n as i64, 1) {
            return Ok(t);
        }
        let d = self.ir.tensors[id.0 as usize].desc.dtype;
        let offset = if off == 0 { 0 } else { storage(d, off)? };
        Ok((self.a.ggml_view_1d)(self.c, t, n as i64, offset))
    }
    unsafe fn matrix(&self, id: TensorId, cols: u32, rows: u32) -> Result<Handle> {
        if cols == 0 || rows == 0 {
            return Err(fail("empty NPU matrix"));
        }
        let value = self.get(id)?;
        if ffi::m4a_npu_same_shape(value, cols as i64, rows as i64) {
            return Ok(value);
        }
        let key = (value as usize, cols, rows);
        if let Some(view) = self.matrix_views.borrow().get(&key) {
            return Ok(*view);
        }
        let t = self.flat(id, cols as usize * rows as usize, 0)?;
        let view = (self.a.ggml_reshape_2d)(self.c, t, cols as i64, rows as i64);
        // Equal data addresses are insufficient for HTP projection stacking:
        // sibling projections must reference the same ggml_tensor object.
        self.matrix_views.borrow_mut().insert(key, view);
        Ok(view)
    }
    unsafe fn contiguous(&self, t: Handle) -> Handle {
        if (self.a.ggml_is_contiguous)(t) {
            t
        } else {
            (self.a.ggml_cont)(self.c, t)
        }
    }
    unsafe fn value(&mut self, dst: TensorId, t: Handle) -> Result<()> {
        let n = elements(self.ir, dst)?;
        let target = self.ir.tensors[dst.0 as usize].desc.dtype;
        let t = if (self.a.ggml_element_size)(t) != storage(target, 1)? {
            (self.a.ggml_cast)(self.c, t, native_dtype(target)?)
        } else {
            t
        };
        if (self.a.ggml_nbytes)(t) != storage(self.ir.tensors[dst.0 as usize].desc.dtype, n)? {
            return Err(fail(format!("NPU output shape mismatch for {dst:?}")));
        }
        let t = self.relayout(t, self.layouts[dst.0 as usize], true);
        // Preserve the producer's shape/identity. Consumers request a flat or
        // matrix view only when needed; single-use producer chains stay visible
        // to native RMSNorm/MUL/GLU and convolution/SiLU fusion matching.
        self.values[dst.0 as usize] = self.contiguous(t);
        Ok(())
    }
    unsafe fn copy_to(&self, src: Handle, dst: Handle) -> Handle {
        let c = (self.a.ggml_cpy)(self.c, src, dst);
        (self.a.ggml_build_forward_expand)(self.g, c);
        c
    }
    unsafe fn activation(&self, x: Handle, act: Activation) -> Handle {
        match act {
            Activation::Silu => (self.a.ggml_silu)(self.c, x),
            Activation::Gelu => (self.a.ggml_gelu)(self.c, x),
            Activation::Sigmoid => (self.a.ggml_sigmoid)(self.c, x),
        }
    }
    unsafe fn gated_product(&self, gate: Handle, up: Handle, act: Activation) -> Handle {
        // Choose the implementation once at lowering. In particular, preserve a split
        // implementation if the native device cannot execute this shape as a GLU.
        let fused = if self.ffn_activation {
            match act {
                Activation::Silu => (self.a.ggml_swiglu_split)(self.c, gate, up),
                Activation::Gelu => (self.a.ggml_geglu_split)(self.c, gate, up),
                Activation::Sigmoid => null_mut(),
            }
        } else {
            null_mut()
        };
        if !fused.is_null() && (self.a.ggml_backend_dev_supports_op)(self.device, fused) {
            fused
        } else {
            (self.a.ggml_mul)(self.c, self.activation(gate, act), up)
        }
    }
    #[allow(clippy::too_many_arguments)] // Mirrors the semantic IR operation.
    unsafe fn norm(
        &self,
        x: TensorId,
        w: Option<TensorId>,
        rows: u32,
        heads: u32,
        dim: u32,
        eps: f32,
        stride: u32,
    ) -> Result<Handle> {
        let x = if stride == 0 {
            self.matrix(
                x,
                dim,
                rows.checked_mul(heads)
                    .ok_or_else(|| fail("norm size overflow"))?,
            )?
        } else {
            if stride != heads * 2 * dim
                || (rows as usize - 1) * stride as usize
                    + (heads as usize - 1) * 2 * dim as usize
                    + dim as usize
                    > elements(self.ir, x)?
            {
                return Err(fail("invalid interleaved norm view"));
            }
            let t = (self.a.ggml_view_3d)(
                self.c,
                self.get(x)?,
                dim as i64,
                heads as i64,
                rows as i64,
                dim as usize * 8,
                stride as usize * 4,
                0,
            );
            (self.a.ggml_reshape_2d)(
                self.c,
                self.contiguous(t),
                dim as i64,
                (rows * heads) as i64,
            )
        };
        let mut x = (self.a.ggml_rms_norm)(self.c, x, eps);
        if let Some(w) = w {
            x = (self.a.ggml_mul)(self.c, x, self.flat(w, dim as usize, 0)?);
        }
        Ok(x)
    }
    #[allow(clippy::too_many_arguments)] // Mirrors the semantic IR operation.
    unsafe fn rope(
        &self,
        t: Handle,
        positions: TensorId,
        factors: Option<TensorId>,
        rows: u32,
        heads: u32,
        dim: u32,
        rd: u32,
        theta: f32,
        neox: bool,
    ) -> Result<Handle> {
        if rd == 0 || rd > dim || !rd.is_multiple_of(2) {
            return Err(fail("invalid NPU RoPE dimensions"));
        }
        let t = (self.a.ggml_reshape_3d)(
            self.c,
            self.contiguous(t),
            dim as i64,
            heads as i64,
            rows as i64,
        );
        Ok((self.a.ggml_rope_ext)(
            self.c,
            t,
            self.get(positions)?,
            factors
                .map(|id| self.get(id))
                .transpose()?
                .unwrap_or(null_mut()),
            rd as i32,
            if neox { 2 } else { 0 },
            0,
            theta,
            1.,
            0.,
            1.,
            32.,
            1.,
        ))
    }
}
impl PersistentHexagonBackend {
    unsafe fn lower(
        &self,
        g: &Graph,
        b: &Bindings,
        ids: Vec<(u64, u64)>,
        ffn: &[infr_core::ffn::Region],
        prepare_native: bool,
    ) -> Result<Executable> {
        let _timer = self.profile.timer(Phase::Lower);
        let a = &self.inner.shared.api;
        let capacity = g.ops.len() * 48 + g.tensors.len() * 3 + 256;
        let c = nonnull(
            (a.ggml_init)(InitParams {
                mem_size: (a.ggml_tensor_overhead)() * capacity
                    + (a.ggml_graph_overhead_custom)(capacity, false),
                mem_buffer: null_mut(),
                no_alloc: true,
            }),
            "stateful graph context",
        )?;
        let scratch = Allocation {
            api: a.clone(),
            context: c,
            buffer: null_mut(),
            bank: None,
            tensor: null_mut(),
            format: DType::F32,
            shape: Vec::new(),
            layout: StateLayout::Canonical,
        };
        let graph = nonnull(
            (a.ggml_new_graph_custom)(c, capacity, false),
            "stateful graph",
        )?;
        let mut preparation =
            crate::native_cache::Policy::from_graph(g, prepare_native, self.runtime_commit());
        if !matches!(preparation, crate::native_cache::Policy::Disabled)
            && !a.graph_uid(graph, 0, 0)
        {
            preparation = crate::native_cache::Policy::Disabled;
        }
        let mut l = Lower {
            a,
            device: self.inner.shared.device,
            c,
            g: graph,
            ir: g,
            values: vec![null_mut(); g.tensors.len()],
            leaves: vec![null_mut(); g.tensors.len()],
            roots: vec![null_mut(); g.tensors.len()],
            matrix_views: Default::default(),
            constants: Vec::new(),
            views: Vec::new(),
            layouts: vec![StateLayout::Canonical; g.tensors.len()],
            aliasable: g
                .tensors
                .iter()
                .map(|t| t.kind == TensorKind::Internal)
                .collect(),
            ffn_activation: false,
            preparation,
            position_index: None,
            kv_tails: Vec::new(),
            argmax_checks: Vec::new(),
            verify_argmax: self.verify_argmax,
        };
        let mut held = Vec::new();
        let mut active = vec![false; g.tensors.len()];
        let mut weight_widths = vec![None; g.tensors.len()];
        let mut integer_outputs = vec![false; g.tensors.len()];
        let mut layouts = vec![StateLayout::Canonical; g.tensors.len()];
        for op in &g.ops {
            match *op {
                Op::CopyStrided { dst, .. } => l.aliasable[dst.0 as usize] = false,
                Op::Copy {
                    dst, dst_off, n, ..
                } if dst_off != 0 || n as usize != elements(g, dst)? => {
                    l.aliasable[dst.0 as usize] = false
                }
                _ => {}
            }
        }
        for op in &g.ops {
            let (read, write) = op.io();
            for id in read.iter().chain(&write) {
                active[id.0 as usize] = true;
            }
            match *op {
                Op::Linear { weight, in_f, .. } => {
                    let width = &mut weight_widths[weight.0 as usize];
                    if width.is_some_and(|old| old != in_f) {
                        return Err(fail("NPU weight has conflicting projection layouts"));
                    }
                    *width = Some(in_f);
                }
                Op::Argmax { dst, .. } => integer_outputs[dst.0 as usize] = true,
                Op::DeltaNet {
                    state,
                    head_k,
                    head_v,
                    n_vhead,
                    ..
                } => {
                    layouts[state.0 as usize] = StateLayout::Transposed {
                        rows: head_k as usize,
                        cols: head_v as usize,
                        batches: n_vhead as usize,
                    }
                }
                Op::Conv1dSilu {
                    state,
                    channels,
                    kernel,
                    ..
                } => {
                    layouts[state.0 as usize] = StateLayout::Transposed {
                        rows: kernel.saturating_sub(1) as usize,
                        cols: channels as usize,
                        batches: 1,
                    }
                }
                _ => {}
            }
        }
        self.materialize_weights(g, b, &active, &weight_widths)?;
        for (i, t) in g.tensors.iter().enumerate() {
            // Shared model graphs declare weights for all phases. In a headless
            // Prefill chunk the LM head is unused and its matrix width is not
            // known here. Materializing it as a flat quantized tensor makes HTP
            // reserve 32 padded rows and permanently loses its matrix layout.
            // Leave unused bindings pending until an actual consumer defines
            // their layout; they have no role in this executable's lifetime.
            if t.kind == TensorKind::Internal || !active[i] {
                continue;
            }
            let id = TensorId(i as u32);
            let buf = self.own(b.get(id).ok_or_else(|| fail("unbound NPU storage"))?)?;
            let count = elements(g, id)?;
            if storage(t.desc.dtype, count)? > buf.len {
                return Err(fail("NPU binding shorter than declaration"));
            }
            let mut shape = vec![count as i64];
            if let Some(in_f) = weight_widths[i] {
                if in_f == 0 || count % in_f as usize != 0 {
                    return Err(fail("invalid native weight row"));
                }
                storage(t.desc.dtype, in_f as usize)?;
                shape = vec![in_f as i64, (count / in_f as usize) as i64];
            }
            let native_format = if integer_outputs[i] {
                DType::I32
            } else {
                t.desc.dtype
            };
            let layout = layouts[i];
            if layout != StateLayout::Canonical
                && (native_format != DType::F32
                    || buf.len != count * 4
                    || layout.elements() != Some(count))
            {
                return Err(fail(
                    "NPU recurrent state must have an exact F32 allocation",
                ));
            }
            let allocation = self.materialize(buf, native_format, &shape, layout)?;
            l.layouts[i] = allocation.layout;
            l.roots[i] = if allocation.shape == shape {
                allocation.tensor
            } else {
                null_mut()
            };
            // A persistent buffer can appear with a different logical view in a later graph.
            l.values[i] = if (a.ggml_nbytes)(allocation.tensor) == storage(native_format, count)? {
                (a.ggml_reshape_1d)(c, allocation.tensor, count as i64)
            } else {
                // A shorter tail chunk can bind the same larger input/output
                // allocation. It is a prefix VIEW, never a smaller reshape.
                (a.ggml_view_1d)(c, allocation.tensor, count as i64, 0)
            };
            l.leaves[i] = l.values[i];
            held.push(allocation);
        }
        l.qualify_preparation()?;
        let ffn_activations: std::collections::HashSet<_> =
            ffn.iter().filter_map(|r| r.activation_op).collect();
        for (index, op) in g.ops.iter().enumerate() {
            l.ffn_activation = ffn_activations.contains(&index);
            l.op(op)?;
        }
        for (i, t) in g.tensors.iter().enumerate() {
            if (t.kind == TensorKind::Output || t.kind == TensorKind::Input)
                && l.values[i] != l.leaves[i]
                && !ffi::m4a_npu_aliases_whole_tensor(l.values[i], l.leaves[i])
            {
                l.copy_to(l.values[i], l.leaves[i]);
            }
        }
        for i in 0..(a.ggml_graph_n_nodes)(graph) {
            let node = (a.ggml_graph_node)(graph, i);
            if !(a.ggml_backend_dev_supports_op)(self.inner.shared.device, node) {
                if !matches!(l.preparation, crate::native_cache::Policy::Disabled) {
                    self.profile
                        .preparation(false, g.retarget_single_decode.is_some());
                    tracing::debug!(
                        node = i,
                        "native preparation geometry declined before execution"
                    );
                    // No commands have run and no live KV has been changed. A backend which
                    // rejects the optional prepared geometry retains the original lowering.
                    drop(l);
                    drop(held);
                    drop(scratch);
                    return self.lower(g, b, ids, ffn, false);
                }
                let op = CStr::from_ptr((a.ggml_op_desc)(node)).to_string_lossy();
                return Err(fail(format!(
                    "{} rejects native node {i} ({op}); graph was not executed",
                    self.device_name()
                )));
            }
        }
        // Constants are uploaded after allocation and must survive until their
        // consumers run. Mark them as inputs to the graph liveness allocator.
        for (tensor, _) in &l.constants {
            (a.ggml_set_input)(*tensor);
        }
        let cached = self
            .workspace
            .cached
            .lock()
            .map_err(|_| fail("NPU workspace pool poisoned"))?
            .take();
        let handle = match cached {
            Some((_, handle)) => handle,
            None => nonnull(a.workspace(self.inner.shared.backend), "NPU workspace")?,
        };
        let workspace = NativeWorkspace {
            api: a.clone(),
            handle,
            pool: self.workspace.clone(),
        };
        if !a.allocate_graph(workspace.handle, graph) {
            return Err(fail(format!(
                "NPU workspace allocation failed: {}",
                ffi::native_error()
            )));
        }
        self.profile
            .workspace((a.ggml_gallocr_get_buffer_size)(workspace.handle, 0));
        for (tensor, bytes) in &l.constants {
            (a.ggml_backend_tensor_set)(*tensor, bytes.as_ptr().cast(), 0, bytes.len());
        }
        let positioned = matches!(
            l.preparation,
            crate::native_cache::Policy::Positioned { .. }
        );
        let zero_bytes = l
            .kv_tails
            .iter()
            .map(|(_, width)| *width)
            .max()
            .unwrap_or(0)
            .saturating_mul(crate::native_cache::KV_BUCKET_ROWS)
            .min(64 * 1024);
        let mut executable = Executable {
            workspace,
            _scratch: scratch,
            graph,
            _leaves: held,
            ids,
            position: if positioned {
                None
            } else {
                g.retarget_single_decode
            },
            views: l.views,
            constants: l.constants,
            preparation: l.preparation,
            native_uid: 0,
            position_index: l.position_index,
            kv_tails: l.kv_tails,
            zero_tail: vec![0u8; zero_bytes],
            argmax_checks: l.argmax_checks,
        };
        if positioned {
            executable.retarget(g.retarget_single_decode.unwrap())?;
        } else if matches!(executable.preparation, crate::native_cache::Policy::Static) {
            let uid = crate::native_cache::next_uid()?;
            if !a.graph_uid(graph, 0, uid) {
                return Err(fail("native graph preparation identity failed"));
            }
            executable.native_uid = uid;
        }
        if prepare_native {
            self.profile.preparation(
                executable.native_uid != 0,
                g.retarget_single_decode.is_some(),
            );
            tracing::debug!(mode = ?executable.preparation, uid = executable.native_uid,
                position = ?g.retarget_single_decode, "native preparation eligibility resolved");
        }
        Ok(executable)
    }
}
impl Lower<'_> {
    unsafe fn op(&mut self, op: &Op) -> Result<()> {
        let a = self.a;
        let c = self.c;
        match *op {
            Op::Linear {
                x,
                weight,
                dst,
                m,
                in_f,
                out_f,
                w_off,
            } => {
                // HTP quantized matmul requires an original contiguous weight,
                // not a reshape/view, so it can safely tile/repack the allocation.
                let w = if w_off == 0
                    && elements(self.ir, weight)? == in_f as usize * out_f as usize
                    && !self.roots[weight.0 as usize].is_null()
                {
                    self.roots[weight.0 as usize]
                } else {
                    if self.ir.tensors[weight.0 as usize].desc.dtype.is_quant() {
                        return Err(fail(format!(
                            "NPU quantized submatrix requires an independently prepared weight: tensor={weight:?}, dtype={:?}, elements={}, requested=[{out_f},{in_f}], offset={w_off}, original_matrix={}; no runtime fallback",
                            self.ir.tensors[weight.0 as usize].desc.dtype,
                            elements(self.ir, weight)?,
                            !self.roots[weight.0 as usize].is_null(),
                        )));
                    }
                    let w = self.flat(weight, in_f as usize * out_f as usize, w_off as usize)?;
                    (a.ggml_reshape_2d)(c, w, in_f as i64, out_f as i64)
                };
                self.value(dst, (a.ggml_mul_mat)(c, w, self.matrix(x, in_f, m)?))?;
                // Preserve engine order for sibling projections (Q/K/V,
                // Gate/Up). HTP's native compute can then stack adjacent
                // matmuls sharing the exact input tensor, without a scheduler.
                (a.ggml_build_forward_expand)(self.g, self.values[dst.0 as usize]);
            }
            Op::RmsNorm {
                x,
                weight,
                dst,
                rows,
                dim,
                eps,
            } => {
                let x = self.norm(x, Some(weight), rows, 1, dim, eps, 0)?;
                self.value(dst, x)?;
            }
            Op::LayerNorm {
                x,
                weight,
                bias,
                dst,
                rows,
                dim,
                eps,
            } => {
                let x = (a.ggml_norm)(c, self.matrix(x, dim, rows)?, eps);
                let x = (a.ggml_mul)(c, x, self.flat(weight, dim as usize, 0)?);
                self.value(dst, (a.ggml_add)(c, x, self.flat(bias, dim as usize, 0)?))?;
            }
            Op::QkNorm {
                x,
                weight,
                dst,
                rows,
                n_head,
                head_dim,
                eps,
                x_stride,
            } => {
                let x = self.norm(x, weight, rows, n_head, head_dim, eps, x_stride)?;
                self.value(dst, x)?;
            }
            Op::Rope {
                x,
                positions,
                dst,
                rows,
                n_head,
                head_dim,
                rope_dim,
                theta,
                freq_factors,
                x_stride: 0,
                neox,
                backward: false,
            } => {
                let x = self.rope(
                    self.get(x)?,
                    positions,
                    freq_factors,
                    rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    neox,
                )?;
                self.value(dst, x)?;
            }
            Op::QkNormRope {
                x,
                weight,
                positions,
                dst,
                rows,
                n_head,
                head_dim,
                rope_dim,
                theta,
                eps,
                freq_factors,
                x_stride,
            } => {
                let x = self.norm(x, Some(weight), rows, n_head, head_dim, eps, x_stride)?;
                let x = self.rope(
                    x,
                    positions,
                    freq_factors,
                    rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    true,
                )?;
                self.value(dst, x)?;
            }
            Op::QkNormMrope {
                x,
                weight,
                positions4,
                dst,
                rows,
                n_head,
                head_dim,
                rope_dim,
                theta,
                eps,
                sections,
                x_stride,
            } => {
                let x = self.norm(x, Some(weight), rows, n_head, head_dim, eps, x_stride)?;
                let x = (a.ggml_reshape_3d)(
                    c,
                    self.contiguous(x),
                    head_dim as i64,
                    n_head as i64,
                    rows as i64,
                );
                // Engine positions are token-major [rows,4]; GGML expects four planes.
                let p = self.matrix(positions4, 4, rows)?;
                let p = self.contiguous((a.ggml_permute)(c, p, 1, 0, 2, 3));
                let p = (a.ggml_reshape_1d)(c, p, rows as i64 * 4);
                let sections = sections.map(|v| v as i32);
                let x = (a.ggml_rope_multi)(
                    c,
                    x,
                    p,
                    null_mut(),
                    rope_dim as i32,
                    sections.as_ptr(),
                    24,
                    0,
                    theta,
                    1.,
                    0.,
                    1.,
                    32.,
                    1.,
                );
                self.value(dst, x)?;
            }
            Op::Add { a: x, b: y, dst, n } => {
                self.value(
                    dst,
                    (a.ggml_add)(
                        c,
                        self.flat(x, n as usize, 0)?,
                        self.flat(y, n as usize, 0)?,
                    ),
                )?;
            }
            Op::AddBias {
                x,
                bias,
                dst,
                rows,
                n,
            } => {
                self.value(
                    dst,
                    (a.ggml_add)(c, self.matrix(x, n, rows)?, self.flat(bias, n as usize, 0)?),
                )?;
            }
            Op::MoeSharedExpertAdd {
                moe,
                shexp,
                gate,
                dst,
                rows,
                n,
            } => {
                let shared = (a.ggml_mul)(
                    c,
                    self.matrix(shexp, n, rows)?,
                    (a.ggml_sigmoid)(c, self.matrix(gate, 1, rows)?),
                );
                self.value(dst, (a.ggml_add)(c, self.matrix(moe, n, rows)?, shared))?;
            }
            Op::MulVec {
                x,
                vec,
                dst,
                rows,
                n,
            } => {
                self.value(
                    dst,
                    (a.ggml_mul)(c, self.matrix(x, n, rows)?, self.flat(vec, n as usize, 0)?),
                )?;
            }
            Op::Scale { x, dst, s, n } => {
                self.value(dst, (a.ggml_scale)(c, self.flat(x, n as usize, 0)?, s))?;
            }
            Op::Silu { x, dst, n, scale } => {
                self.value(
                    dst,
                    (a.ggml_silu)(c, (a.ggml_scale)(c, self.flat(x, n as usize, 0)?, scale)),
                )?;
            }
            Op::Gelu {
                x,
                dst,
                rows,
                cols,
                approximate,
            } => {
                let input = self.matrix(x, cols, rows)?;
                self.value(
                    dst,
                    if approximate {
                        (a.ggml_gelu)(c, input)
                    } else {
                        (a.ggml_gelu_erf)(c, input)
                    },
                )?;
            }
            Op::Softmax {
                x,
                dst,
                rows,
                dim,
                scale,
                scale_buf: None,
            } => {
                self.value(
                    dst,
                    (a.ggml_soft_max)(c, (a.ggml_scale)(c, self.matrix(x, dim, rows)?, scale)),
                )?;
            }
            Op::Argmax { x, dst, n, rows } => {
                let source = self.matrix(x, n, rows)?;
                let t = (a.ggml_argmax)(c, source);
                // Engine F32 token slots carry raw u32 bits, not float-converted IDs.
                // Preserve that representation through an I32 alias of the output.
                let root = self.leaves[dst.0 as usize];
                if root.is_null() {
                    return Err(fail("NPU Argmax needs a bound token output"));
                }
                let target = (a.ggml_view_1d)(c, root, rows as i64, 0);
                if self.verify_argmax {
                    // Preserve the exact source consumed by the native reduction; the
                    // check adds no graph operation and does not select a different token.
                    (a.ggml_set_output)(source);
                    self.argmax_checks
                        .push((source, target, n as usize, rows as usize));
                }
                // ggml_cpy converts numeric types. Bind the token output as I32
                // at allocation instead, and retain the integer result unchanged.
                self.copy_to(t, target);
                self.values[dst.0 as usize] = root;
            }
            Op::GatedAct {
                gate,
                up,
                dst,
                rows,
                nff,
                act,
                up_off,
                up_stride,
                gate_stride,
                gate_block_width,
                swiglu_clamp,
            } => {
                let mut ga = if gate_block_width == 0 {
                    self.matrix(gate, nff, rows)?
                } else {
                    let width = gate_block_width / 2;
                    if width == 0 || nff % width != 0 || gate_stride != 2 * nff {
                        return Err(fail("invalid interleaved gate"));
                    }
                    let ga = (a.ggml_view_3d)(
                        c,
                        self.get(gate)?,
                        width as i64,
                        (nff / width) as i64,
                        rows as i64,
                        gate_block_width as usize * 4,
                        gate_stride as usize * 4,
                        width as usize * 4,
                    );
                    (a.ggml_reshape_2d)(c, self.contiguous(ga), nff as i64, rows as i64)
                };
                if (gate_block_width == 0 && gate_stride != 0 && gate_stride != nff)
                    || (up_stride != 0 && up_stride != nff)
                {
                    return Err(fail("invalid NPU gated stride"));
                }
                let mut u = (a.ggml_reshape_2d)(
                    c,
                    self.flat(up, rows as usize * nff as usize, up_off as usize)?,
                    nff as i64,
                    rows as i64,
                );
                if let Some(limit) = swiglu_clamp {
                    if matches!(act, Activation::Sigmoid) {
                        return Err(fail("invalid sigmoid clamp"));
                    }
                    ga = (a.ggml_clamp)(c, ga, f32::NEG_INFINITY, limit);
                    u = (a.ggml_clamp)(c, u, -limit, limit);
                }
                self.value(dst, self.gated_product(ga, u, act))?;
            }
            Op::GatedActFused {
                gu,
                dst,
                rows,
                nff,
                act,
                swiglu_clamp,
            } => {
                let input = self.matrix(gu, 2 * nff, rows)?;
                let stride = 2 * nff as usize * 4;
                let mut gate = (a.ggml_view_2d)(c, input, nff as i64, rows as i64, stride, 0);
                let mut up =
                    (a.ggml_view_2d)(c, input, nff as i64, rows as i64, stride, nff as usize * 4);
                if let Some(limit) = swiglu_clamp {
                    if matches!(act, Activation::Sigmoid) {
                        return Err(fail("invalid sigmoid clamp"));
                    }
                    gate = (a.ggml_clamp)(c, gate, f32::NEG_INFINITY, limit);
                    up = (a.ggml_clamp)(c, up, -limit, limit);
                }
                self.value(dst, self.gated_product(gate, up, act))?;
            }
            Op::HeadwiseSigmoidMul {
                x,
                gate,
                dst,
                rows,
                n_head,
                head_dim,
            } => {
                let x = self.matrix(x, head_dim, rows * n_head)?;
                let ga = self.matrix(gate, 1, rows * n_head)?;
                self.value(dst, (a.ggml_mul)(c, x, (a.ggml_sigmoid)(c, ga)))?;
            }
            Op::Copy {
                src,
                src_off,
                dst,
                dst_off,
                n,
            } => {
                let source = self.flat(src, n as usize, src_off as usize)?;
                if self.aliasable[src.0 as usize]
                    && self.aliasable[dst.0 as usize]
                    && dst_off == 0
                    && n as usize == elements(self.ir, dst)?
                    && self.ir.tensors[dst.0 as usize].kind == TensorKind::Internal
                {
                    // Alias complete internal assignments; external and partial
                    // mutations keep their ordered physical copy.
                    self.value(dst, source)?;
                    return Ok(());
                }
                let target = self.partial_target(dst)?;
                let target = (a.ggml_view_1d)(
                    c,
                    target,
                    n as i64,
                    storage(self.ir.tensors[dst.0 as usize].desc.dtype, dst_off as usize)
                        .unwrap_or(0),
                );
                self.copy_to(source, target);
            }
            Op::CopyStrided {
                src,
                src_off,
                src_stride,
                dst,
                dst_off,
                dst_stride,
                rows,
                n,
            } => {
                let mut target = self.partial_target(dst)?;
                let source = self.get(src)?;
                if rows == 0 || n == 0 {
                    return Err(fail("empty strided copy"));
                }
                if (src_off as usize + (rows as usize - 1) * src_stride as usize + n as usize)
                    > elements(self.ir, src)?
                    || (dst_off as usize + (rows as usize - 1) * dst_stride as usize + n as usize)
                        > elements(self.ir, dst)?
                {
                    return Err(fail("strided copy outside tensor"));
                }
                let ss = storage(
                    self.ir.tensors[src.0 as usize].desc.dtype,
                    src_stride as usize,
                )?;
                let ds = storage(
                    self.ir.tensors[dst.0 as usize].desc.dtype,
                    dst_stride as usize,
                )?;
                let source =
                    (a.ggml_view_2d)(c, source, n as i64, rows as i64, ss, src_off as usize * 4);
                target =
                    (a.ggml_view_2d)(c, target, n as i64, rows as i64, ds, dst_off as usize * 4);
                self.copy_to(source, target);
            }
            Op::WriteKv {
                src,
                cache,
                rows,
                row_stride,
                pos,
            } => {
                if rows == 0 || row_stride == 0 {
                    return Err(fail("empty NPU KV write"));
                }
                let cache_elements = elements(self.ir, cache)?;
                let capacity = cache_elements / row_stride as usize;
                let end = pos
                    .checked_add(rows)
                    .ok_or_else(|| fail("KV index overflow"))?;
                if !cache_elements.is_multiple_of(row_stride as usize)
                    || capacity > i32::MAX as usize
                    || end as usize > capacity
                {
                    return Err(fail("NPU KV write exceeds cache rows"));
                }
                if rows > 1 {
                    // A row update returns the WHOLE cache with a producer dependency. A
                    // standalone partial CPY root does not make Attention depend on the
                    // write: its input is still the original leaf and native scheduling
                    // may reuse intermediates before all asynchronous consumers drain.
                    let source = (a.ggml_cast)(c, self.matrix(src, row_stride, rows)?, 0);
                    let target = self.matrix(cache, row_stride, capacity as u32)?;
                    let index = (a.ggml_new_tensor)(
                        c,
                        native_dtype(DType::I32)?,
                        1,
                        [rows as i64].as_ptr(),
                    );
                    let indices = (pos..end).flat_map(|p| (p as i32).to_le_bytes()).collect();
                    self.constants.push((index, indices));
                    let update = (a.ggml_set_rows)(c, target, source, index);
                    (a.ggml_build_forward_expand)(self.g, update);
                    self.values[cache.0 as usize] = update;
                    return Ok(());
                }
                if let Some(index) = self.position_index {
                    // The shared model builder normally supplies F16 RoPE output. SET_ROWS
                    // requires F32 input on HTP and converts it back to the F16 cache itself.
                    let source = (a.ggml_cast)(c, self.matrix(src, row_stride, 1)?, 0);
                    let target = self.matrix(cache, row_stride, capacity as u32)?;
                    let update = (a.ggml_set_rows)(c, target, source, index);
                    (a.ggml_build_forward_expand)(self.g, update);
                    self.values[cache.0 as usize] = update;
                    return Ok(());
                }
                let count = rows as usize * row_stride as usize;
                let off = pos as usize * row_stride as usize;
                let source = self.matrix(src, row_stride, rows)?;
                let target = self.flat(cache, count, off)?;
                let copy = self.copy_to(source, target);
                if self.ir.retarget_single_decode.is_some() {
                    self.views.push(PositionView::Write {
                        target,
                        copy,
                        bytes: storage(self.ir.desc(cache).dtype, elements(self.ir, cache)?)?,
                        row_bytes: storage(self.ir.desc(cache).dtype, row_stride as usize)?,
                        extent: row_stride as i64,
                    });
                }
            }
            Op::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                rows,
                kv_len,
                n_head,
                n_kv,
                head_dim,
                scale,
                mask,
                pos,
                sinks,
            } => {
                if rows == 0 || n_kv == 0 || n_head % n_kv != 0 || kv_len == 0 {
                    return Err(fail("invalid NPU attention shape"));
                }
                let prepared_len = self.preparation.bucket(pos);
                let view_len = prepared_len.unwrap_or(kv_len as usize);
                let q = (a.ggml_cast)(c, self.get(q)?, 0);
                let q = (a.ggml_reshape_3d)(c, q, head_dim as i64, n_head as i64, rows as i64);
                let q = (a.ggml_permute)(c, q, 0, 2, 1, 3);
                let mut cache = |id: TensorId| -> Result<Handle> {
                    let bytes = storage(self.ir.desc(id).dtype, elements(self.ir, id)?)?;
                    let element = storage(self.ir.desc(id).dtype, 1)?;
                    let t = (a.ggml_view_3d)(
                        c,
                        self.get(id)?,
                        head_dim as i64,
                        view_len as i64,
                        n_kv as i64,
                        head_dim as usize * n_kv as usize * element,
                        head_dim as usize * element,
                        0,
                    );
                    if !ffi::m4a_npu_retarget_view(t, bytes, 0, 1, view_len as i64) {
                        return Err(fail("NPU attention view exceeds persistent KV"));
                    }
                    if self.ir.retarget_single_decode.is_some() {
                        self.views.push(PositionView::Attention { view: t, bytes });
                    }
                    Ok(t)
                };
                let key = cache(k_cache)?;
                let value = cache(v_cache)?;
                let mask_tensor = if let Some(visible) = prepared_len {
                    let capacity = match &self.preparation {
                        crate::native_cache::Policy::Positioned { capacity, .. } => *capacity,
                        _ => unreachable!(),
                    };
                    let window = match mask {
                        infr_core::AttnMask::Causal => 0,
                        infr_core::AttnMask::SlidingWindow(window) => window,
                        _ => return Err(fail("unqualified prepared attention mask")),
                    };
                    let base = (a.ggml_new_tensor)(c, 1, 1, [capacity as i64].as_ptr());
                    let mut data = vec![0u8; capacity * 2];
                    let end = pos as usize + 1;
                    let begin = if window == 0 {
                        0
                    } else {
                        end.saturating_sub(window)
                    };
                    for (row, value) in data.chunks_exact_mut(2).take(visible).enumerate() {
                        value.copy_from_slice(
                            &if row >= begin && row < end {
                                0u16
                            } else {
                                0xfc00u16
                            }
                            .to_le_bytes(),
                        );
                    }
                    let view = (a.ggml_view_2d)(c, base, visible as i64, 1, visible * 2, 0);
                    self.constants.push((base, data));
                    self.views.push(PositionView::Mask {
                        view,
                        base,
                        capacity,
                        window,
                    });
                    view
                } else if rows == 1
                    && matches!(mask, infr_core::AttnMask::Causal)
                    && kv_len == pos + 1
                {
                    null_mut()
                } else if rows == 1
                    && self.ir.retarget_single_decode.is_some()
                    && matches!(mask, infr_core::AttnMask::SlidingWindow(_))
                {
                    let capacity =
                        elements(self.ir, k_cache)? / (n_kv as usize * head_dim as usize);
                    let window = match mask {
                        infr_core::AttnMask::SlidingWindow(window) => window,
                        _ => unreachable!(),
                    };
                    let dims = [capacity as i64];
                    let base = (a.ggml_new_tensor)(c, 1, 1, dims.as_ptr());
                    let mut data = vec![0u8; capacity * 2];
                    let begin = (pos as usize + 1).saturating_sub(window);
                    for value in data.chunks_exact_mut(2).take(begin) {
                        value.copy_from_slice(&0xfc00u16.to_le_bytes());
                    }
                    let view = (a.ggml_view_2d)(c, base, kv_len as i64, 1, kv_len as usize * 2, 0);
                    self.constants.push((base, data));
                    self.views.push(PositionView::Mask {
                        view,
                        base,
                        capacity,
                        window,
                    });
                    view
                } else {
                    let dims = [kv_len as i64, rows as i64];
                    let t = (a.ggml_new_tensor)(c, 1, 2, dims.as_ptr());
                    let mut data = Vec::with_capacity(kv_len as usize * rows as usize * 2);
                    for row in 0..rows {
                        let query = (pos + row) as usize;
                        let (lo, hi) = match mask {
                            infr_core::AttnMask::Causal => (0, query + 1),
                            infr_core::AttnMask::SlidingWindow(window) => {
                                ((query + 1).saturating_sub(window), query + 1)
                            }
                            infr_core::AttnMask::Canvas { lo } => (lo, kv_len as usize),
                        };
                        for key in 0..kv_len as usize {
                            data.extend_from_slice(
                                &if (lo..hi).contains(&key) {
                                    0u16
                                } else {
                                    0xfc00u16
                                }
                                .to_le_bytes(),
                            );
                        }
                    }
                    self.constants.push((t, data));
                    t
                };
                let out = (a.ggml_flash_attn_ext)(c, q, key, value, mask_tensor, scale, 0., 0.);
                if let Some(s) = sinks {
                    (a.ggml_flash_attn_ext_add_sinks)(out, self.get(s)?);
                }
                self.value(dst, out)?;
            }
            Op::Conv1dSilu {
                x,
                weight,
                state,
                dst,
                rows,
                channels,
                kernel,
                state_trace: None,
            } => {
                if rows == 0 || kernel < 2 {
                    return Err(fail(
                        "NPU convolution requires positive rows and at least two taps",
                    ));
                }
                let layout = StateLayout::Transposed {
                    rows: (kernel - 1) as usize,
                    cols: channels as usize,
                    batches: 1,
                };
                let native = self.layouts[state.0 as usize] == layout;
                let st = if native {
                    (a.ggml_reshape_2d)(c, self.raw(state)?, (kernel - 1) as i64, channels as i64)
                } else {
                    self.contiguous((a.ggml_permute)(
                        c,
                        self.matrix(state, channels, kernel - 1)?,
                        1,
                        0,
                        2,
                        3,
                    ))
                };
                let xt = self.matrix(x, channels, rows)?;
                let xt = self.contiguous((a.ggml_permute)(c, xt, 1, 0, 2, 3));
                let window = (a.ggml_concat)(c, st, xt, 0);
                let time = kernel - 1 + rows;
                let window = (a.ggml_reshape_3d)(c, window, time as i64, channels as i64, 1);
                let w = self.matrix(weight, kernel, channels)?;
                let out = (a.ggml_silu)(c, (a.ggml_ssm_conv)(c, window, w));
                self.value(dst, out)?;
                let next = (a.ggml_view_2d)(
                    c,
                    window,
                    (kernel - 1) as i64,
                    channels as i64,
                    time as usize * 4,
                    rows as usize * 4,
                );
                if native {
                    self.values[state.0 as usize] = (a.ggml_reshape_1d)(
                        c,
                        self.contiguous(next),
                        elements(self.ir, state)? as i64,
                    );
                } else {
                    let next = self.contiguous((a.ggml_permute)(c, next, 1, 0, 2, 3));
                    self.value(state, next)?;
                }
            }
            Op::DeltaNet {
                q,
                k,
                v,
                b,
                a: alpha,
                a_coef,
                dt_bias,
                state,
                dst,
                rows,
                n_vhead,
                n_khead,
                head_k,
                head_v,
                eps,
                src_stride: 0,
                state_trace: None,
                ..
            } => {
                if rows == 0 || head_k != head_v || n_khead == 0 || n_vhead % n_khead != 0 {
                    return Err(fail("unsupported NPU GDN shape"));
                }
                let normal = |id: TensorId| -> Result<Handle> {
                    let t = self.matrix(id, head_k, n_khead * rows)?;
                    let t = (a.ggml_rms_norm)(c, t, eps / head_k as f32);
                    Ok((a.ggml_scale)(c, t, 1. / (head_k as f32).sqrt()))
                };
                // The upstream GDN primitive applies 1/sqrt(head_k) itself.
                let q = normal(q)?;
                let k = normal(k)?;
                let q = (a.ggml_reshape_4d)(c, q, head_k as i64, n_khead as i64, rows as i64, 1);
                let k = (a.ggml_reshape_4d)(c, k, head_k as i64, n_khead as i64, rows as i64, 1);
                let v = (a.ggml_reshape_4d)(
                    c,
                    self.get(v)?,
                    head_v as i64,
                    n_vhead as i64,
                    rows as i64,
                    1,
                );
                let beta = (a.ggml_sigmoid)(c, self.get(b)?);
                let beta = (a.ggml_reshape_4d)(c, beta, 1, n_vhead as i64, rows as i64, 1);
                let decay = (a.ggml_add)(c, self.matrix(alpha, n_vhead, rows)?, self.get(dt_bias)?);
                let decay = (a.ggml_softplus)(c, decay);
                let decay = (a.ggml_mul)(c, decay, self.get(a_coef)?);
                let decay = (a.ggml_reshape_4d)(c, decay, 1, n_vhead as i64, rows as i64, 1);
                // Engine: [head,key,value]. Native GDN stores S transposed,
                // so one value column is contiguous. Keep conversion on device.
                let native = self.layouts[state.0 as usize]
                    == StateLayout::Transposed {
                        rows: head_k as usize,
                        cols: head_v as usize,
                        batches: n_vhead as usize,
                    };
                let st = (a.ggml_reshape_4d)(
                    c,
                    if native {
                        self.raw(state)?
                    } else {
                        self.get(state)?
                    },
                    if native { head_k } else { head_v } as i64,
                    if native { head_v } else { head_k } as i64,
                    n_vhead as i64,
                    1,
                );
                let st = if native {
                    st
                } else {
                    self.contiguous((a.ggml_permute)(c, st, 1, 0, 2, 3))
                };
                let out = (a.ggml_gated_delta_net)(c, q, k, v, decay, beta, st, 1);
                let head_count = head_v as usize * n_vhead as usize;
                let count = head_count * rows as usize;
                let value = (a.ggml_view_1d)(c, out, count as i64, 0);
                self.value(dst, value)?;
                let state_count = head_count * head_k as usize;
                let st = (a.ggml_view_1d)(c, out, state_count as i64, count * 4);
                if native {
                    // Adjacent writeback enables the native GDN_CPY fusion.
                    self.copy_to(st, self.leaves[state.0 as usize]);
                    self.values[state.0 as usize] = self.leaves[state.0 as usize];
                } else {
                    let st =
                        (a.ggml_reshape_3d)(c, st, head_k as i64, head_v as i64, n_vhead as i64);
                    let st = self.contiguous((a.ggml_permute)(c, st, 1, 0, 2, 3));
                    self.value(state, st)?;
                }
            }
            _ => return Err(fail(format!("unsupported NPU operator semantics: {op:?}"))),
        }
        Ok(())
    }
    unsafe fn partial_target(&mut self, id: TensorId) -> Result<Handle> {
        if self.values[id.0 as usize].is_null() {
            let n = elements(self.ir, id)?;
            let dims = [n as i64];
            let t = (self.a.ggml_new_tensor)(
                self.c,
                native_dtype(self.ir.tensors[id.0 as usize].desc.dtype)?,
                1,
                dims.as_ptr(),
            );
            self.values[id.0 as usize] = t;
        }
        Ok(self.values[id.0 as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::TensorDesc;
    pub(super) fn runtime() -> PersistentHexagonBackend {
        PersistentHexagonBackend::cpu_reference(Path::new(
            &std::env::var_os("INFR_GGML_ABI_TEST_DIR").expect("explicit CPU ABI oracle directory"),
        ))
        .unwrap()
    }
    pub(super) fn compare(g: &Graph, initial: &[(TensorId, Vec<f32>)], steps: usize) {
        let npu = runtime();
        let cpu = infr_cpu::CpuBackend::new_with(Arc::new(infr_core::config::Config::default()));
        let mut answers = Vec::new();
        for be in [&npu as &dyn Backend, &cpu as &dyn Backend] {
            let mut buffers = Vec::new();
            for (i, t) in g
                .tensors
                .iter()
                .enumerate()
                .filter(|(_, t)| t.kind != TensorKind::Internal)
            {
                let buf = be
                    .alloc(
                        storage(t.desc.dtype, t.desc.numel()).unwrap(),
                        if t.kind == TensorKind::Weight {
                            BufferUsage::Weights
                        } else {
                            BufferUsage::Activations
                        },
                    )
                    .unwrap();
                if let Some((_, data)) = initial.iter().find(|(id, _)| id.0 == i as u32) {
                    be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
                }
                buffers.push((TensorId(i as u32), buf));
            }
            let mut bindings = Bindings::new();
            for (id, buf) in &buffers {
                bindings.bind(*id, buf.as_ref());
            }
            let mut out = Vec::new();
            for _ in 0..steps {
                // Recompile: recurrent state must survive across independent plans.
                let p = be.compile(g).unwrap();
                be.execute(p.as_ref(), &bindings).unwrap();
                for id in g.outputs.iter().chain(
                    g.inputs
                        .iter()
                        .filter(|id| g.in_place_inputs().contains(id)),
                ) {
                    let mut values = vec![0f32; g.desc(*id).numel()];
                    be.download(
                        bindings.get(*id).unwrap(),
                        bytemuck::cast_slice_mut(&mut values),
                    )
                    .unwrap();
                    out.extend(values);
                }
            }
            answers.push(out);
        }
        let max = answers[0]
            .iter()
            .zip(&answers[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            answers[0].iter().all(|v| v.is_finite()) && max < 0.002,
            "native ABI max error={max}"
        );
    }
    #[test]
    #[ignore = "requires pinned CPU ABI oracle; this is not an NPU hardware test"]
    fn persistent_convolution_and_gdn() {
        let mut g = Graph::new();
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let x = g.input(f(24));
        let w = g.weight(f(96));
        let hist = g.input(f(72));
        let conv = g.internal(f(24));
        let q = g.internal(f(8));
        let k = g.internal(f(8));
        let v = g.internal(f(8));
        let beta = g.input(f(2));
        let alpha = g.input(f(2));
        let coef = g.weight(f(2));
        let bias = g.weight(f(2));
        let state = g.input(f(32));
        let out = g.output(f(8));
        g.push(Op::Conv1dSilu {
            x,
            weight: w,
            state: hist,
            state_trace: None,
            dst: conv,
            rows: 1,
            channels: 24,
            kernel: 4,
        });
        for (off, dst) in [(0, q), (8, k), (16, v)] {
            g.push(Op::Copy {
                src: conv,
                src_off: off,
                dst,
                dst_off: 0,
                n: 8,
            });
        }
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b: beta,
            a: alpha,
            a_coef: coef,
            dt_bias: bias,
            state,
            state_trace: None,
            dst: out,
            rows: 1,
            n_vhead: 2,
            n_khead: 2,
            head_k: 4,
            head_v: 4,
            eps: 1e-6,
            src_stride: 0,
        });
        compare(
            &g,
            &[
                (x, (0..24).map(|i| i as f32 / 32. - 0.3).collect()),
                (w, (0..96).map(|i| (i % 7) as f32 / 20. - 0.2).collect()),
                (beta, vec![0.2, -0.3]),
                (alpha, vec![-0.5, 0.3]),
                (coef, vec![-0.7, -1.2]),
                (bias, vec![0.1, -0.2]),
            ],
            3,
        );
    }
    #[test]
    #[ignore = "requires pinned CPU ABI oracle; this is not an NPU hardware test"]
    fn kv_write_attention_and_inplace() {
        let mut g = Graph::new();
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let q = g.input(f(64));
        let k = g.input(f(32));
        let v = g.input(f(32));
        let kc = g.input(f(128));
        let vc = g.input(f(128));
        let out = g.output(f(64));
        g.push(Op::WriteKv {
            src: k,
            cache: kc,
            rows: 1,
            row_stride: 32,
            pos: 0,
        });
        g.push(Op::WriteKv {
            src: v,
            cache: vc,
            rows: 1,
            row_stride: 32,
            pos: 0,
        });
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst: out,
            rows: 1,
            kv_len: 1,
            n_head: 2,
            n_kv: 1,
            head_dim: 32,
            scale: 0.1767767,
            mask: infr_core::AttnMask::Causal,
            pos: 0,
            sinks: None,
        });
        g.push(Op::Add {
            a: out,
            b: q,
            dst: out,
            n: 64,
        });
        compare(
            &g,
            &[
                (q, vec![0.2; 64]),
                (k, vec![0.3; 32]),
                (v, (0..32).map(|i| i as f32 / 32.).collect()),
            ],
            2,
        );
    }
    #[test]
    #[ignore = "requires pinned CPU ABI oracle; headless-first quantized matrix lifetime"]
    fn headless_prefill_defers_unused_quantized_matrix() {
        // The same quantized weight is declared but unused in the first graph,
        // then becomes a matrix in a later graph (the real model's LM head).
        // Eager flattening reproduces the old failure even on the CPU ABI oracle.
        for eager_flat in [true, false] {
            let native = runtime();
            let mut headless = Graph::new();
            let x = headless.input(TensorDesc::new(vec![256], DType::F32));
            let w = headless.weight(TensorDesc::new(vec![32 * 256], DType::Q4_0));
            let out = headless.output(TensorDesc::new(vec![32], DType::F32));
            headless.push(Op::Scale {
                x,
                dst: x,
                s: 1.,
                n: 256,
            });
            let input = native.alloc(256 * 4, BufferUsage::Activations).unwrap();
            let weights = native
                .alloc(32 * 256 / 32 * 18, BufferUsage::Weights)
                .unwrap();
            let output = native.alloc(32 * 4, BufferUsage::Readback).unwrap();
            native
                .upload(input.as_ref(), &0.5f32.to_le_bytes().repeat(256))
                .unwrap();
            let mut encoded = Vec::new();
            for _ in 0..256 {
                encoded.extend_from_slice(&half::f16::ONE.to_bits().to_le_bytes());
                encoded.extend_from_slice(&[0x99; 16]);
            }
            native.upload(weights.as_ref(), &encoded).unwrap();
            let mut bindings = Bindings::new();
            bindings.bind(x, input.as_ref());
            bindings.bind(w, weights.as_ref());
            bindings.bind(out, output.as_ref());
            let first = native.compile(&headless).unwrap();
            native.execute(first.as_ref(), &bindings).unwrap();
            let weight = native.own(weights.as_ref()).unwrap();
            assert!(weight.data.lock().unwrap().native.is_none());
            assert_eq!(weight.data.lock().unwrap().pending, encoded);
            assert!(native
                .own(output.as_ref())
                .unwrap()
                .data
                .lock()
                .unwrap()
                .native
                .is_none());
            if eager_flat {
                let _gate = native.inner.shared.gate.lock().unwrap();
                unsafe {
                    native
                        .materialize(weight, DType::Q4_0, &[32 * 256], StateLayout::Canonical)
                        .unwrap();
                }
            }
            let mut tail = headless.clone();
            tail.ops.clear();
            tail.push(Op::Linear {
                x,
                weight: w,
                dst: out,
                m: 1,
                in_f: 256,
                out_f: 32,
                w_off: 0,
            });
            let last = native.compile(&tail).unwrap();
            if eager_flat {
                let error = native
                    .execute(last.as_ref(), &bindings)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("quantized submatrix"), "{error}");
                continue;
            }
            native.execute(last.as_ref(), &bindings).unwrap();
            let data = weight.data.lock().unwrap();
            assert_eq!(data.native.as_ref().unwrap().shape, [256, 32]);
            assert!(data.pending.is_empty());
            drop(data);
            let mut answer = [0f32; 32];
            native
                .download(output.as_ref(), bytemuck::cast_slice_mut(&mut answer))
                .unwrap();
            // Native Q4_0 GEMV may quantize the activation to Q8_0 with an
            // fp16 scale. Bound that scale's rounding error analytically rather
            // than requiring equality with an unquantized f32 dot product.
            let exact_scale = 0.5f32 / 127.;
            let stored_scale = half::f16::from_f32(exact_scale).to_f32();
            let rounding_bound = 256. * 127. * (stored_scale - exact_scale).abs() + 1e-5;
            assert!(answer.iter().all(|a| (a - 128.).abs() <= rounding_bound));
            // Returning to a headless graph must not replace the matrix allocation.
            native.execute(first.as_ref(), &bindings).unwrap();
            native.execute(last.as_ref(), &bindings).unwrap();
            assert_eq!(
                weight.data.lock().unwrap().native.as_ref().unwrap().shape,
                [256, 32]
            );
        }
    }
    #[test]
    #[ignore = "requires actual Qwen3.5 2B file and pinned CPU ABI oracle"]
    fn full_qwen35_model_matches_shared_cpu_runner() {
        let path = std::env::var_os("INFR_NPU_MODEL_TEST").expect("explicit model path");
        let mut cfg = infr_core::config::Config::default();
        cfg.device.ubatch = Some(4);
        cfg.device.dev = Some("NPU0".into());
        cfg.device.ubatch_specified = true;
        cfg.sampling.temp = 0.;
        let cfg = Arc::new(cfg);
        let mut outputs = Vec::new();
        let native = runtime();
        native.qualify().unwrap();
        let prepared = runtime().with_native_preparation(true);
        let preparation_profile = prepared.profiler();
        preparation_profile.enable(true);
        for be in [
            Box::new(native) as Box<dyn Backend>,
            Box::new(prepared) as Box<dyn Backend>,
            Box::new(infr_cpu::CpuBackend::new_with(cfg.clone())),
        ] {
            let model =
                infr_llama::SeamModel::load_with(Path::new(&path), None, cfg.clone()).unwrap();
            let mut session = model.backend_session(be, 128).unwrap();
            let mut runs = Vec::new();
            for prompt in [
                "Explain why the sky is blue in one short sentence:",
                "Hello",
                "Explain why the sky is blue in one short sentence:",
            ] {
                let ids = model.encode(prompt).unwrap();
                let (out, _) = model
                    .generate_backend_ids(&mut session, &ids, 3, None, |_| {})
                    .unwrap();
                runs.push(out);
            }
            outputs.push(runs);
        }
        for output in &outputs[1..] {
            assert_eq!(&outputs[0], output, "full model greedy token mismatch");
        }
        let prepared = preparation_profile.snapshot();
        assert!(
            prepared.prepared_serial_plans > 0,
            "full model never entered prepared Decode: {prepared:?}"
        );
    }
    #[test]
    #[ignore = "requires pinned CPU ABI oracle; batched causal attention and GDN qualification"]
    fn batched_attention_conv_and_gqa_state() {
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let mut g = Graph::new();
        let q = g.input(f(3 * 64));
        let k = g.input(f(3 * 32));
        let v = g.input(f(3 * 32));
        let kc = g.input(f(8 * 32));
        let vc = g.input(f(8 * 32));
        let out = g.output(f(3 * 64));
        g.push(Op::WriteKv {
            src: k,
            cache: kc,
            rows: 3,
            row_stride: 32,
            pos: 0,
        });
        g.push(Op::WriteKv {
            src: v,
            cache: vc,
            rows: 3,
            row_stride: 32,
            pos: 0,
        });
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst: out,
            rows: 3,
            kv_len: 3,
            n_head: 2,
            n_kv: 1,
            head_dim: 32,
            scale: 0.1767767,
            mask: infr_core::AttnMask::Causal,
            pos: 0,
            sinks: None,
        });
        compare(
            &g,
            &[
                (q, (0..192).map(|i| (i % 19) as f32 / 20. - 0.3).collect()),
                (k, (0..96).map(|i| (i % 23) as f32 / 24. - 0.5).collect()),
                (v, (0..96).map(|i| i as f32 / 96.).collect()),
            ],
            1,
        );
        let mut g = Graph::new();
        let x = g.input(f(3 * 32));
        let w = g.weight(f(32 * 4));
        let history = g.input(f(3 * 32));
        let convolved = g.internal(f(3 * 32));
        let q = g.internal(f(3 * 8));
        let k = g.internal(f(3 * 8));
        let v = g.internal(f(3 * 16));
        let beta = g.input(f(3 * 4));
        let alpha = g.input(f(3 * 4));
        let coef = g.weight(f(4));
        let bias = g.weight(f(4));
        let state = g.input(f(4 * 4 * 4));
        let out = g.output(f(3 * 16));
        g.push(Op::Conv1dSilu {
            x,
            weight: w,
            state: history,
            state_trace: None,
            dst: convolved,
            rows: 3,
            channels: 32,
            kernel: 4,
        });
        for (offset, width, dst) in [(0, 8, q), (8, 8, k), (16, 16, v)] {
            g.push(Op::CopyStrided {
                src: convolved,
                src_off: offset,
                src_stride: 32,
                dst,
                dst_off: 0,
                dst_stride: width,
                rows: 3,
                n: width,
            });
        }
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b: beta,
            a: alpha,
            a_coef: coef,
            dt_bias: bias,
            state,
            state_trace: None,
            dst: out,
            rows: 3,
            n_vhead: 4,
            n_khead: 2,
            head_k: 4,
            head_v: 4,
            eps: 1e-6,
            src_stride: 0,
        });
        compare(
            &g,
            &[
                (x, (0..96).map(|i| (i % 31) as f32 / 32. - 0.3).collect()),
                (w, (0..128).map(|i| (i % 7) as f32 / 20. - 0.2).collect()),
                (beta, vec![0.2; 12]),
                (alpha, vec![-0.5; 12]),
                (coef, vec![-0.7; 4]),
                (bias, vec![0.1; 4]),
            ],
            3,
        );
    }
    #[test]
    #[ignore = "requires pinned CPU ABI oracle; this qualifies cross-backend mediation, not NPU hardware"]
    fn fixed_pipeline_reuses_device_and_stateful_executor() {
        use infr_core::fixed_runtime::{
            Boundary, DeviceIdentity, ExecutionDevice, FixedRuntime, SegmentSpec,
        };
        let id = |backend: &str, instance: &str| DeviceIdentity {
            backend: backend.into(),
            instance: instance.into(),
            physical: instance.into(),
            memory_domain: "one-physical-ram".into(),
        };
        let cpu = Arc::new(infr_cpu::CpuBackend::new_with(Arc::new(
            infr_core::config::Config::default(),
        )));
        let native = Arc::new(runtime());
        let mut graphs = Vec::new();
        let mut handles = Vec::new();
        for scale in [1.5f32, 1.25, 0.5] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![128], DType::F32));
            let y = g.output(TensorDesc::new(vec![128], DType::F32));
            g.push(Op::Scale {
                x,
                dst: y,
                s: scale,
                n: 128,
            });
            handles.push((x, y));
            graphs.push(g);
        }
        let segments = graphs
            .into_iter()
            .enumerate()
            .map(|(i, graph)| SegmentSpec {
                device: usize::from(i == 1),
                graph,
            })
            .collect();
        let mut runtime = FixedRuntime::prepare(
            vec![
                ExecutionDevice {
                    identity: id("cpu", "host-cpu"),
                    backend: cpu,
                },
                ExecutionDevice {
                    identity: id("native-cpu-oracle", "npu-abi-oracle"),
                    backend: native,
                },
            ],
            segments,
            vec![
                Boundary {
                    producer: 0,
                    output: handles[0].1,
                    consumer: 1,
                    input: handles[1].0,
                },
                Boundary {
                    producer: 1,
                    output: handles[1].1,
                    consumer: 2,
                    input: handles[2].0,
                },
            ],
        )
        .unwrap();
        for step in 0..4 {
            let input = (0..128)
                .map(|i| (i + step) as f32 / 128.)
                .collect::<Vec<_>>();
            runtime
                .upload(0, handles[0].0, bytemuck::cast_slice(&input))
                .unwrap();
            runtime.execute().unwrap();
            let mut out = vec![0f32; 128];
            runtime
                .download(2, handles[2].1, bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            for (x, y) in input.iter().zip(out) {
                assert!((x * 0.9375 - y).abs() < 1e-5);
            }
        }
    }
}
