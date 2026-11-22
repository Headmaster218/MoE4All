//! Immutable, temporary spill bytes at a drained Prefill/Decode boundary.
//! This is neither a second replacement policy nor an extension of the sealed GPU RAM arena.
use super::*;

#[derive(Clone)]
pub(super) struct PhaseBlock {
    allocation: Arc<AlignedHostBuffer>,
    offset: usize,
    len: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockio::BlockExtent;
    pub(super) struct Io(pub(super) AtomicU64);
    impl BlockIo for Io {
        fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            dst[..desc.nbytes()].fill(desc.id as u8);
            Ok(())
        }
    }
    pub(super) fn fixture() -> (InclusiveHostCache, Arc<Io>) {
        let io = Arc::new(Io(AtomicU64::new(0)));
        let cache = InclusiveHostCache::new(2, 16, io.clone()).unwrap();
        for id in 0..4 {
            cache
                .register(BlockDesc {
                    id,
                    extents: vec![BlockExtent {
                        offset: id as u64 * 16,
                        len: 16,
                    }],
                })
                .unwrap();
        }
        (cache, io)
    }
    pub(super) fn install(
        cache: &InclusiveHostCache,
        block: BlockId,
    ) -> std::sync::Weak<AlignedHostBuffer> {
        let buffer = AlignedHostBuffer::new(16).unwrap();
        let weak = Arc::downgrade(&buffer);
        unsafe {
            std::ptr::write_bytes(buffer.as_ptr(), block as u8, 16);
            cache.install_phase_blocks(buffer, &[(block, 0)]).unwrap();
        }
        weak
    }
    #[test]
    fn phase_loan_serves_prefill_and_bootstrap_with_partial_ssd_fallback() {
        let (cache, io) = fixture();
        cache.preload(&[0]).unwrap();
        let weak = install(&cache, 1);
        let mut bank = [255u8; 48];
        cache.materialize_stream(0, 3, 16, &mut bank).unwrap();
        assert_eq!(&bank[..16], &[0; 16]);
        assert_eq!(&bank[16..32], &[1; 16]);
        assert_eq!(&bank[32..], &[2; 16]);
        assert_eq!(io.0.load(Ordering::Relaxed), 2);
        let snapshot = cache.stats();
        assert_eq!(snapshot.ssd_reads, 1);
        assert_eq!(snapshot.ram_hits, 2);
        cache
            .prepare_exclusive_gpu_owner(&HashSet::from([2, 3]))
            .unwrap();
        assert_eq!(
            io.0.load(Ordering::Relaxed),
            2,
            "bootstrap uses the retained bytes"
        );
        assert_eq!(cache.block_state(1).unwrap(), InclusiveBlockState::Ready);
        assert!(!cache.has_phase_block(1));
        assert!(
            weak.upgrade().is_none(),
            "temporary slab released after handoff"
        );
        let mut restored = [255u8; 32];
        cache.materialize_stream(0, 2, 16, &mut restored).unwrap();
        assert_eq!(&restored[16..], &[1; 16]);
    }
    #[test]
    fn invalid_phase_ranges_are_rejected_before_any_publication() {
        let (cache, _) = fixture();
        let buffer = AlignedHostBuffer::new(16).unwrap();
        assert!(unsafe { cache.install_phase_blocks(buffer.clone(), &[(0, 0), (1, 1)]) }.is_err());
        assert!(!cache.has_phase_block(0));
        assert!(unsafe { cache.install_phase_blocks(buffer, &[(99, 0)]) }.is_err());
    }
}
#[cfg(test)]
mod retention_tests {
    use super::tests::{fixture, install};
    use super::*;
    #[test]
    fn full_arena_keeps_uncovered_loan_for_gpu_miss_service() {
        let (cache, io) = fixture();
        cache.preload(&[0, 1]).unwrap();
        let weak = install(&cache, 2);
        cache
            .prepare_exclusive_gpu_owner(&HashSet::from([3]))
            .unwrap();
        assert!(cache.has_phase_block(2));
        let snapshot = cache.gpu_owner_snapshot().unwrap();
        cache.claim_gpu_owner(7, &snapshot).unwrap();
        let mut output = Vec::new();
        cache
            .service_gpu_stream(7, 2, |src| {
                output.extend_from_slice(src);
                Ok(())
            })
            .unwrap();
        assert_eq!(output, vec![2; 16]);
        assert_eq!(io.0.load(Ordering::Relaxed), 2);
        assert!(!cache.has_phase_block(2));
        assert!(weak.upgrade().is_none());
        unsafe {
            cache.restore_gpu_handoff(7, &snapshot).unwrap();
        }
    }
    #[test]
    fn empty_arena_admission_is_bounded_and_rolls_back_declined_fills() {
        let (cache, io) = fixture();
        cache.preload(&[0]).unwrap();
        assert_eq!(
            cache
                .fill_empty_phase_slots(&[1, 2], 32, |_| Ok(false))
                .unwrap(),
            (0, 0)
        );
        assert_eq!(cache.block_state(1).unwrap(), InclusiveBlockState::Absent);
        assert_eq!(
            cache
                .fill_empty_phase_slots(&[1, 2], 32, |blocks| {
                    assert_eq!(blocks.len(), 1);
                    blocks[0].1.fill(1);
                    Ok(true)
                })
                .unwrap(),
            (1, 16)
        );
        assert_eq!(cache.block_state(1).unwrap(), InclusiveBlockState::Ready);
        assert_eq!(cache.block_state(2).unwrap(), InclusiveBlockState::Absent);
        assert_eq!(io.0.load(Ordering::Relaxed), 1);
    }
}
impl PhaseBlock {
    pub(super) fn copy_into(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() < self.len {
            return Err(Error::backend("phase loan destination is too short"));
        }
        // SAFETY: installation follows a completed transfer. The allocation stays immutable
        // and alive through this Arc; disjoint phase blocks may be read concurrently.
        dst[..self.len].copy_from_slice(unsafe {
            std::slice::from_raw_parts(self.allocation.as_ptr().add(self.offset), self.len)
        });
        Ok(())
    }
}

impl InclusiveHostCache {
    /// Fill unused bounded-arena slots at a drained CPU boundary. Existing residents and pins
    /// are untouched. The callback must finish its writes and must not re-enter this cache.
    pub fn fill_empty_phase_slots(
        &self,
        ids: &[BlockId],
        max_bytes: usize,
        fill: impl FnOnce(&mut [(BlockId, &mut [u8])]) -> Result<bool>,
    ) -> Result<(usize, usize)> {
        let mut inner = self.inner.lock().unwrap();
        Self::require_cpu_owner(&inner)?;
        for &id in ids {
            if !inner.descs.contains_key(&id) {
                return Err(Error::backend("unknown phase arena block"));
            }
        }
        let mut selected = Vec::new();
        let mut bytes = 0usize;
        for &id in ids {
            if inner.state.contains_key(&id) {
                continue;
            }
            let len = inner
                .descs
                .get(&id)
                .ok_or_else(|| Error::backend("unknown phase arena block"))?
                .nbytes();
            if len > max_bytes.saturating_sub(bytes)
                || inner
                    .pager
                    .as_ref()
                    .is_none_or(|p| p.resident_count() >= self.n_slots())
            {
                break;
            }
            let Resolution::Miss {
                slot,
                evicted: None,
            } = inner.pager.as_mut().unwrap().touch(id)
            else {
                return Err(Error::backend(
                    "phase arena admission unexpectedly replaced a resident",
                ));
            };
            inner.state.insert(id, SlotState::Loading);
            selected.push((id, slot, len));
            bytes += len;
        }
        if selected.is_empty() {
            return Ok((0, 0));
        }
        let result = {
            let mut destinations = selected
                .iter()
                .map(|&(id, slot, len)| {
                    // SAFETY: distinct newly Loading slots, protected by the cache lock. Existing
                    // pinned readers reference other slots. No slice escapes the fill callback.
                    (id, unsafe {
                        std::slice::from_raw_parts_mut(self.arena.slot_ptr(slot, len), len)
                    })
                })
                .collect::<Vec<_>>();
            fill(&mut destinations)
        };
        let complete = matches!(result, Ok(true));
        for &(id, _, _) in &selected {
            if complete {
                inner.state.insert(id, SlotState::Ready);
            } else {
                inner.state.remove(&id);
                inner.pager.as_mut().unwrap().evict(id);
            }
        }
        drop(inner);
        self.ready.notify_all();
        result.map(|ok| if ok { (selected.len(), bytes) } else { (0, 0) })
    }

    pub(super) fn prune_phase_blocks(&self, gpu: &HashSet<BlockId>) -> (usize, usize) {
        let inner = self.inner.lock().unwrap();
        let mut phase = self.phase.lock().unwrap();
        let mut released = 0;
        phase.retain(|id, block| {
            let keep = !gpu.contains(id) && inner.state.get(id) != Some(&SlotState::Ready);
            if !keep {
                released += block.len;
            }
            keep
        });
        (released, phase.values().map(|b| b.len).sum())
    }

    pub(super) fn read_gpu_phase_or_disk(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        if let Some(loan) = self.phase_block(desc.id) {
            loan.copy_into(dst)?;
            self.ram_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.io.read_block(desc, dst)?;
            self.ssd_reads.fetch_add(1, Ordering::Relaxed);
            self.bytes_read
                .fetch_add(desc.nbytes() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(super) fn consume_phase_block(&self, block: BlockId) {
        self.phase.lock().unwrap().remove(&block);
    }
    pub fn has_phase_block(&self, id: BlockId) -> bool {
        self.phase.lock().unwrap().contains_key(&id)
    }

    /// Publish already-filled immutable bytes. The caller must own the session execution gate
    /// and finish every device write before calling this; no outstanding mutable alias may remain.
    ///
    /// # Safety
    /// The allocation, including non-published portions, must remain immutable until all users drop.
    pub unsafe fn install_phase_blocks(
        &self,
        allocation: Arc<AlignedHostBuffer>,
        blocks: &[(BlockId, usize)],
    ) -> Result<()> {
        let inner = self.inner.lock().unwrap();
        Self::require_cpu_owner(&inner)?;
        for &(id, offset) in blocks {
            let len = inner
                .descs
                .get(&id)
                .ok_or_else(|| Error::backend("unknown phase block"))?
                .nbytes();
            if offset
                .checked_add(len)
                .is_none_or(|end| end > allocation.len())
            {
                return Err(Error::backend("phase block exceeds its allocation"));
            }
        }
        let mut phase = self.phase.lock().unwrap();
        for &(id, offset) in blocks {
            phase.insert(
                id,
                PhaseBlock {
                    allocation: allocation.clone(),
                    offset,
                    len: inner.descs[&id].nbytes(),
                },
            );
        }
        Ok(())
    }

    pub fn clear_phase_blocks(&self) -> usize {
        let mut phase = self.phase.lock().unwrap();
        let bytes = phase.values().map(|b| b.len).sum();
        phase.clear();
        bytes
    }

    pub(super) fn phase_block(&self, id: BlockId) -> Option<PhaseBlock> {
        self.phase.lock().unwrap().get(&id).cloned()
    }
}
