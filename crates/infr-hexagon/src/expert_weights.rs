//! Native prepared-weight storage over the shared core expert Pager. Pack routed
//! batches into banks; count physical bytes until their last resident releases.
use super::*;
use infr_core::routed_experts::{ExpertBuffer, ExpertEncoding};
use std::collections::HashMap;

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
enum BankKey {
    Source(String),
    Buffer(u64, u64),
}
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct Key {
    gate: BankKey,
    up: Option<BankKey>,
    down: BankKey,
    expert: u32,
    ne: u32,
    nff: u32,
    count: u32,
    fused: bool,
    dtypes: [DType; 3],
}
impl Key {
    fn same_storage_class(&self, other: &Self) -> bool {
        self.ne == other.ne
            && self.nff == other.nff
            && self.fused == other.fused
            && self.dtypes == other.dtypes
    }
}
pub(super) struct PreparedExpert {
    pub weights: Vec<Arc<dyn Buffer>>,
    bank: usize,
    bytes: u64,
}
type PendingGroup = (u32, Key, Vec<Arc<dyn Buffer>>, Vec<Allocation>);

use infr_core::pager::{BlockId, Insert, Pager, PagerSnapshot, Resolution};
use std::sync::Weak;

/// Native allocation lease only. Residency, pinning and replacement belong to
/// the same core Pager used by Vulkan, not another backend-specific LRU.
pub(super) struct PreparedLease {
    value: Arc<PreparedExpert>,
    cache: Weak<Mutex<ExpertWeights>>,
    block: Option<BlockId>,
}
impl std::ops::Deref for PreparedLease {
    type Target = PreparedExpert;
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}
impl Drop for PreparedLease {
    fn drop(&mut self) {
        if let (Some(cache), Some(block)) = (self.cache.upgrade(), self.block) {
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pager
                .unpin(block);
        }
    }
}
struct Entry {
    block: BlockId,
    value: Arc<PreparedExpert>,
}
pub(super) struct ExpertWeights {
    pub limit: u64,
    used: u64,
    hits: u64,
    misses: u64,
    next: BlockId,
    pager: Pager,
    entries: HashMap<Key, Entry>,
    identities: HashMap<BlockId, Key>,
    // Byte accounting for shared native allocations, not an eviction policy.
    banks: HashMap<usize, (u64, usize)>,
}
impl Default for ExpertWeights {
    fn default() -> Self {
        Self {
            limit: 0,
            used: 0,
            hits: 0,
            misses: 0,
            next: 0,
            pager: Pager::new(1),
            entries: HashMap::new(),
            identities: HashMap::new(),
            banks: HashMap::new(),
        }
    }
}
impl ExpertWeights {
    #[cfg(test)]
    pub(super) fn first_cached_weight(&self) -> Arc<dyn Buffer> {
        self.entries.values().next().unwrap().value.weights[0].clone()
    }
    pub fn stats(&self, out: &mut infr_core::routed_experts::ExpertStoreStats) {
        out.prepared_cache_limit_bytes = self.limit;
        out.prepared_cache_bytes = self.used;
        out.prepared_hits = self.hits;
        out.prepared_misses = self.misses;
    }
    pub fn configure(&mut self, bytes: u64) -> Result<()> {
        if self.used != 0 {
            return Err(fail("prepared expert cache configured after execution"));
        }
        self.limit = bytes;
        Ok(())
    }
    fn ensure_capacity(&mut self, n: usize) -> Result<()> {
        if n <= self.pager.n_slots() {
            return Ok(());
        }
        let snapshot = self
            .pager
            .snapshot_for_handoff()
            .map_err(|e| fail(e.to_string()))?;
        let mut disabled = snapshot.disabled().to_vec();
        disabled.resize(n, false);
        let free = (self.pager.n_slots()..n)
            .rev()
            .map(|i| i as u32)
            .chain(snapshot.free().iter().copied())
            .collect();
        let snapshot = PagerSnapshot::from_parts(
            disabled,
            free,
            snapshot.resident_lru().to_vec(),
            snapshot.stats(),
        );
        let mut pager = Pager::new(n);
        pager
            .restore_handoff(&snapshot)
            .map_err(|e| fail(e.to_string()))?;
        self.pager = pager;
        Ok(())
    }
    fn lease(
        value: Arc<PreparedExpert>,
        owner: &Arc<Mutex<Self>>,
        block: Option<BlockId>,
    ) -> PreparedLease {
        PreparedLease {
            value,
            cache: Arc::downgrade(owner),
            block,
        }
    }
    fn get(&mut self, key: &Key, owner: &Arc<Mutex<Self>>) -> Option<PreparedLease> {
        if let Some(entry) = self.entries.get(key) {
            self.pager
                .pin_resident(entry.block, Insert::Mru)
                .expect("cached expert must be resident");
            self.hits += 1;
            Some(Self::lease(entry.value.clone(), owner, Some(entry.block)))
        } else {
            self.misses += 1;
            None
        }
    }
    fn remove(&mut self, block: BlockId) -> Arc<PreparedExpert> {
        let key = self
            .identities
            .remove(&block)
            .expect("resident expert identity");
        let entry = self.entries.remove(&key).expect("resident expert value");
        self.pager.evict(block);
        let bank = self
            .banks
            .get_mut(&entry.value.bank)
            .expect("native bank accounting");
        bank.1 -= 1;
        if bank.1 == 0 {
            self.used -= bank.0;
            self.banks.remove(&entry.value.bank);
        }
        entry.value
    }
    /// Refill an existing compatible slot rather than allocate/map a new one.
    /// Hits have already been pinned as a batch; the shared Pager selects only
    /// an eligible cold victim. The new identity is published after upload.
    fn reuse_slot(&mut self, key: &Key, incoming_bytes: u64) -> Option<Arc<PreparedExpert>> {
        if self.used.saturating_add(incoming_bytes) <= self.limit {
            return None;
        }
        let victim = self
            .pager
            .replacement_slots()
            .find_map(|(id, _)| id.filter(|id| self.identities[id].same_storage_class(key)))?;
        Some(self.remove(victim))
    }
    fn insert(
        &mut self,
        key: Key,
        value: Arc<PreparedExpert>,
        owner: &Arc<Mutex<Self>>,
    ) -> Result<PreparedLease> {
        if self.entries.contains_key(&key) {
            return Ok(self.get(&key, owner).unwrap());
        }
        if value.bytes > self.limit {
            return Ok(Self::lease(value, owner, None));
        }
        let extra = if self.banks.contains_key(&value.bank) {
            0
        } else {
            value.bytes
        };
        while self.used.saturating_add(extra) > self.limit {
            let victim = self.pager.replacement_slots().find_map(|(id, _)| id);
            if let Some(block) = victim {
                self.remove(block);
            } else {
                return Ok(Self::lease(value, owner, None));
            }
        }
        let block = self.next;
        let next = block
            .checked_add(1)
            .filter(|&id| id != u32::MAX)
            .ok_or_else(|| fail("prepared expert identity exhausted"))?;
        let Some(resolution) = self.pager.resolve_and_pin(block, Insert::Mru) else {
            return Ok(Self::lease(value, owner, None));
        };
        if let Resolution::Miss {
            evicted: Some(old), ..
        } = resolution
        {
            self.remove(old);
        }
        self.next = next;
        let bank = self.banks.entry(value.bank).or_insert_with(|| {
            self.used += value.bytes;
            (value.bytes, 0)
        });
        bank.1 += 1;
        self.identities.insert(block, key.clone());
        self.entries.insert(
            key,
            Entry {
                block,
                value: value.clone(),
            },
        );
        Ok(Self::lease(value, owner, Some(block)))
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    fn key(expert: u32) -> Key {
        Key {
            gate: BankKey::Buffer(1, 0),
            up: None,
            down: BankKey::Buffer(2, 0),
            expert,
            ne: 32,
            nff: 32,
            count: 8,
            fused: true,
            dtypes: [DType::F32; 3],
        }
    }
    fn value(bank: usize, bytes: u64) -> Arc<PreparedExpert> {
        Arc::new(PreparedExpert {
            weights: vec![],
            bank,
            bytes,
        })
    }
    fn cache(bytes: u64) -> Arc<Mutex<ExpertWeights>> {
        let mut c = ExpertWeights::default();
        c.configure(bytes).unwrap();
        c.ensure_capacity(8).unwrap();
        Arc::new(Mutex::new(c))
    }
    fn insert(c: &Arc<Mutex<ExpertWeights>>, k: u32, bank: usize, bytes: u64) -> PreparedLease {
        c.lock()
            .unwrap()
            .insert(key(k), value(bank, bytes), c)
            .unwrap()
    }
    fn get(c: &Arc<Mutex<ExpertWeights>>, k: u32) -> Option<PreparedLease> {
        c.lock().unwrap().get(&key(k), c)
    }
    #[test]
    fn shared_pager_drives_expert_lru_and_shared_bank_accounting() {
        let c = cache(64);
        drop(insert(&c, 0, 1, 32));
        drop(insert(&c, 1, 1, 32));
        assert_eq!(c.lock().unwrap().used, 32);
        drop(insert(&c, 2, 2, 32));
        drop(get(&c, 0));
        drop(insert(&c, 3, 3, 32));
        // Expert 1 is cold, but its bank also holds hot expert 0. Eviction
        // continues in the common expert order until a bank can be released.
        assert!(get(&c, 1).is_none() && get(&c, 2).is_none());
        assert!(get(&c, 0).is_some());
        assert_eq!(c.lock().unwrap().used, 64);
    }
    #[test]
    fn shared_pins_protect_inflight_readers_and_keep_bytes_bounded() {
        let c = cache(32);
        let held = insert(&c, 0, 1, 32);
        let bypass = insert(&c, 1, 2, 32);
        assert!(bypass.block.is_none());
        assert!(get(&c, 1).is_none());
        drop(bypass);
        assert_eq!(c.lock().unwrap().used, 32);
        drop(held);
        drop(insert(&c, 1, 2, 32));
        assert!(get(&c, 0).is_none());
        assert!(get(&c, 1).is_some());
        assert_eq!(c.lock().unwrap().used, 32);
    }
    #[test]
    fn pressure_reuses_only_an_unpinned_compatible_slot() {
        let c = cache(32);
        let held = insert(&c, 0, 7, 32);
        assert!(c.lock().unwrap().reuse_slot(&key(1), 32).is_none());
        let native = held.value.clone();
        drop(held);
        let reused = c.lock().unwrap().reuse_slot(&key(1), 32).unwrap();
        assert!(Arc::ptr_eq(&native, &reused));
        assert!(get(&c, 0).is_none());
        let lease = c.lock().unwrap().insert(key(1), reused, &c).unwrap();
        drop(lease);
        let mut incompatible = key(2);
        incompatible.dtypes = [DType::F16; 3];
        assert!(c.lock().unwrap().reuse_slot(&incompatible, 32).is_none());
        assert!(get(&c, 1).is_some());
    }
}

impl PersistentHexagonBackend {
    pub(super) fn expert_weight_groups(
        &self,
        ir: &Graph,
        bindings: &Bindings,
        op: &Op,
        experts: &[u32],
    ) -> Result<HashMap<u32, PreparedLease>> {
        let Op::MoeFfn {
            gate_exps,
            up_exps,
            down_exps,
            ne,
            n_ff_exp: nff,
            fused_gate_up: fused,
            n_expert,
            ep_band,
            ..
        } = *op
        else {
            return Err(fail("expected routed FFN"));
        };
        let ids = [gate_exps, up_exps, down_exps];
        let count = ep_band.map_or(n_expert, |(_, n)| n);
        let bank_key = |id: TensorId| -> Result<BankKey> {
            let b = bindings
                .get(id)
                .ok_or_else(|| fail("unbound expert bank"))?;
            if let Some(b) = b.as_any().downcast_ref::<ExpertBuffer>() {
                if b.owner != self.inner.shared.id {
                    return Err(fail("foreign expert source"));
                }
                Ok(BankKey::Source(b.source().name.clone()))
            } else {
                let b = self.own(b)?;
                Ok(BankKey::Buffer(b.id, b.revision.load(Ordering::Relaxed)))
            }
        };
        if experts.iter().any(|&local| local >= count) {
            return Err(fail("expert index exceeds bound bank"));
        }
        let template = Key {
            gate: bank_key(ids[0])?,
            up: if fused { None } else { Some(bank_key(ids[1])?) },
            down: bank_key(ids[2])?,
            expert: 0,
            ne,
            nff,
            count,
            fused,
            dtypes: ids.map(|id| ir.desc(id).dtype),
        };
        let mut result = HashMap::new();
        let mut misses = Vec::new();
        let shapes = if fused {
            vec![(ids[0], ne, 2 * nff), (ids[2], nff, ne)]
        } else {
            vec![(ids[0], ne, nff), (ids[1], ne, nff), (ids[2], nff, ne)]
        };
        let incoming_bytes = shapes
            .iter()
            .try_fold(0u64, |sum, &(id, cols, out)| {
                let bytes = storage(ir.desc(id).dtype, cols as usize * out as usize)? as u64;
                sum.checked_add(bytes)
                    .ok_or_else(|| fail("routed batch bytes overflow"))
            })?
            .saturating_mul(experts.len() as u64);
        let mut reservations = Vec::new();
        {
            let mut cache = self
                .expert_weights
                .lock()
                .map_err(|_| fail("prepared expert cache poisoned"))?;
            let capacity = ir.ops.iter().try_fold(0usize, |sum, op| {
                let count = if let Op::MoeFfn {
                    n_expert, ep_band, ..
                } = op
                {
                    ep_band.map_or(*n_expert, |(_, n)| n) as usize
                } else {
                    0
                };
                sum.checked_add(count)
                    .ok_or_else(|| fail("expert identity capacity overflow"))
            })?;
            if capacity >= u32::MAX as usize {
                return Err(fail("expert identity capacity exceeds pager range"));
            }
            cache.ensure_capacity(capacity.max(1))?;
            cache.pager.begin_batch();
            for &local in experts {
                let mut key = template.clone();
                key.expert = local;
                if let Some(hit) = cache.get(&key, &self.expert_weights) {
                    tracing::debug!(expert = local, bank = ?key.gate, "reusing prepared expert weight");
                    result.insert(local, hit);
                } else {
                    misses.push((local, key));
                }
            }
            for (local, key) in misses.drain(..) {
                let reuse = cache.reuse_slot(&key, incoming_bytes);
                reservations.push((local, key, reuse));
            }
        }
        let mut pending = Vec::new();
        let mut prepared = Vec::new();
        for (local, key, reuse) in reservations {
            let mut weights = Vec::<Arc<dyn Buffer>>::new();
            for (index, &(id, cols, out)) in shapes.iter().enumerate() {
                let b = bindings
                    .get(id)
                    .ok_or_else(|| fail("unbound expert bank"))?;
                let dtype = ir.desc(id).dtype;
                let bytes = storage(dtype, cols as usize * out as usize)?;
                let (data, encoding) =
                    if let Some(source) = b.as_any().downcast_ref::<ExpertBuffer>() {
                        if source.source().input != cols as usize
                            || source.source().output != out as usize
                            || source.source().experts != count as usize
                            || source.source().dtype != dtype
                        {
                            return Err(fail("expert source geometry mismatch"));
                        }
                        (source.read(local as usize)?, source.encoding())
                    } else {
                        let mut data = vec![0; bytes];
                        self.download_range(b, local as usize * bytes, &mut data)?;
                        (data, ExpertEncoding::Canonical)
                    };
                if encoding == ExpertEncoding::Canonical && data.len() != bytes {
                    return Err(fail("expert source byte size mismatch"));
                }
                let buffer: Arc<dyn Buffer> = if let Some(old) = &reuse {
                    old.weights[index].clone()
                } else {
                    Arc::from(self.alloc(bytes, BufferUsage::Weights)?)
                };
                self.upload_expert(buffer.as_ref(), &data, encoding)?;
                weights.push(buffer);
            }
            if let Some(old) = reuse {
                prepared.push((local, key, old));
            } else {
                pending.push((local, key, weights));
            }
        }
        // All reads succeeded before admitting anything. Shape metadata is the
        // same full-matrix contract used by ordinary Linear lowering.
        let _gate = self
            .inner
            .shared
            .gate
            .lock()
            .map_err(|_| fail("expert preparation poisoned"))?;
        let a = &self.inner.shared.api;
        let buft = unsafe { (a.ggml_backend_get_default_buffer_type)(self.inner.shared.backend) };
        let alignment = unsafe { (a.ggml_backend_buft_get_alignment)(buft) };
        if alignment == 0 {
            return Err(fail("invalid expert bank alignment"));
        }
        let mut groups = Vec::new();
        let mut bank_size = 0usize;
        let mut finish = |groups: &mut Vec<PendingGroup>| -> Result<()> {
            if groups.is_empty() {
                return Ok(());
            }
            let mut tensors = groups
                .iter()
                .flat_map(|(_, _, _, v)| v.iter().map(|a| a.tensor))
                .collect::<Vec<_>>();
            let bank = Arc::new(WeightBank {
                api: a.clone(),
                buffer: unsafe {
                    nonnull(a.alloc_batch(buft, &mut tensors), "prepared expert bank")?
                },
            });
            unsafe {
                (a.ggml_backend_buffer_set_usage)(bank.buffer, 1);
            }
            let bytes = unsafe { (a.ggml_backend_buffer_get_size)(bank.buffer) } as u64;
            for (local, key, weights, allocations) in groups.drain(..) {
                for (weight, mut allocation) in weights.iter().zip(allocations) {
                    allocation.bank = Some(bank.clone());
                    let mut data = self
                        .own(weight.as_ref())?
                        .data
                        .lock()
                        .map_err(|_| fail("expert weight lock poisoned"))?;
                    unsafe {
                        self.initialize_tensor(&mut data, allocation)?;
                    }
                }
                prepared.push((
                    local,
                    key,
                    Arc::new(PreparedExpert {
                        weights,
                        bank: bank.buffer as usize,
                        bytes,
                    }),
                ));
            }
            Ok(())
        };
        for (local, key, weights) in pending {
            let mut allocations = Vec::new();
            let mut size = 0usize;
            for (weight, &(id, cols, out)) in weights.iter().zip(&shapes) {
                let allocation = unsafe {
                    self.tensor_metadata(
                        self.own(weight.as_ref())?,
                        ir.desc(id).dtype,
                        &[cols as i64, out as i64],
                        StateLayout::Canonical,
                    )?
                };
                let bytes =
                    unsafe { (a.ggml_backend_buft_get_alloc_size)(buft, allocation.tensor) };
                size = size
                    .checked_add(bytes.div_ceil(alignment) * alignment)
                    .ok_or_else(|| fail("expert bank size overflow"))?;
                allocations.push(allocation);
            }
            if !groups.is_empty() && bank_size.saturating_add(size) > 128 * 1024 * 1024 {
                finish(&mut groups)?;
                bank_size = 0;
            }
            bank_size = bank_size.saturating_add(size);
            groups.push((local, key, weights, allocations));
        }
        finish(&mut groups)?;
        drop(_gate);
        let mut cache = self
            .expert_weights
            .lock()
            .map_err(|_| fail("prepared expert cache poisoned"))?;
        for (local, key, value) in prepared {
            let lease = cache.insert(key, value, &self.expert_weights)?;
            result.insert(local, lease);
        }
        Ok(result)
    }
}
