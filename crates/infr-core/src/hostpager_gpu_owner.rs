//! Explicit RAM ownership for device-managed Decode. The device chooses all slots;
//! CPU service is only an exact-range I/O executor, never a second pager.
use super::*;
use crate::pager::PagerSnapshot;

#[cfg(test)]
#[path = "hostpager_gpu_owner_tests.rs"]
mod tests;

impl InclusiveHostCache {
    /// At a drained CPU ownership boundary, discard duplicate GPU copies and fill
    /// the remaining RAM capacity. No residency decisions are made by CPU service
    /// workers once the directory has been handed to the device.
    pub fn prepare_exclusive_gpu_owner(
        &self,
        gpu: &std::collections::HashSet<BlockId>,
    ) -> Result<(usize, usize)> {
        let wanted = {
            let mut inner = self.inner.lock().unwrap();
            Self::require_cpu_owner(&inner)?;
            if !inner.shadows.is_empty() || inner.state.values().any(|s| *s != SlotState::Ready) {
                return Err(Error::backend(
                    "exclusive RAM bootstrap requires drained readers",
                ));
            }
            for &block in gpu {
                if let Some(pager) = inner.pager.as_mut() {
                    pager.evict(block);
                }
                inner.state.remove(&block);
            }
            let mut wanted = inner
                .descs
                .keys()
                .copied()
                .filter(|b| !gpu.contains(b))
                .collect::<Vec<_>>();
            // Keep the already-resident subset if the complete model does not fit.
            wanted.sort_unstable_by_key(|b| (!inner.state.contains_key(b), *b));
            wanted.truncate(self.n_slots());
            wanted
        };
        let before = self.stats();
        let result = self.preload(&wanted)?;
        let after = self.stats();
        let (released, retained) = self.prune_phase_blocks(gpu);
        tracing::info!(
            released_bytes = released,
            retained_bytes = retained,
            ssd_blocks = after.preload_reads.saturating_sub(before.preload_reads),
            ssd_bytes = after.bytes_preloaded.saturating_sub(before.bytes_preloaded),
            loan_blocks = after.ram_hits.saturating_sub(before.ram_hits),
            "[infr] Exclusive bootstrap sources; uncovered Prefill loans remain for async misses"
        );
        Ok(result)
    }

    /// Execute a device-selected RAM relocation after the incoming upload source
    /// has been detached. Both slots stay unavailable to other readers until ACK.
    ///
    /// # Safety
    /// Caller certifies unique, same-class slots, the current generation, and no
    /// outstanding DMA reader of `destination`.
    pub unsafe fn service_gpu_relocation(
        &self,
        generation: u64,
        source: u32,
        destination: u32,
        len: usize,
    ) -> Result<()> {
        let inner = self.inner.lock().unwrap();
        if inner.gpu_generation != Some(generation)
            || source == destination
            || source as usize >= self.n_slots()
            || destination as usize >= self.n_slots()
            || len != self.arena.slot_bytes
        {
            return Err(Error::backend("invalid sealed RAM relocation"));
        }
        drop(inner);
        std::ptr::copy_nonoverlapping(
            self.arena.slot_ptr(source, len),
            self.arena.slot_ptr(destination, len),
            len,
        );
        Ok(())
    }

    pub(super) fn require_cpu_owner(inner: &InclusiveInner) -> Result<()> {
        if inner.gpu_generation.is_some() {
            return Err(Error::backend(
                "RAM cache is owned by Decode; hand it back before CPU paging",
            ));
        }
        Ok(())
    }

    /// Inspect a quiescent RAM layout before handing it to a device domain.
    pub fn gpu_owner_snapshot(&self) -> Result<PagerSnapshot> {
        let inner = self.inner.lock().unwrap();
        Self::require_cpu_owner(&inner)?;
        if !inner.shadows.is_empty() || inner.state.values().any(|s| *s != SlotState::Ready) {
            return Err(Error::backend(
                "RAM ownership requires drained reads and released GPU shadows",
            ));
        }
        inner
            .pager
            .as_ref()
            .ok_or_else(|| Error::backend("RAM ownership needs nonzero capacity"))?
            .snapshot_for_handoff()
            .map_err(|e| Error::backend(format!("RAM owner snapshot: {e}")))
    }

    /// Claim exactly the layout used to seed GPU links. No slot or LRU is changed.
    pub fn claim_gpu_owner(&self, generation: u64, expected: &PagerSnapshot) -> Result<()> {
        if generation == 0 {
            return Err(Error::backend("RAM ownership generation must be nonzero"));
        }
        let mut inner = self.inner.lock().unwrap();
        Self::require_cpu_owner(&inner)?;
        if !inner.shadows.is_empty() || inner.state.values().any(|s| *s != SlotState::Ready) {
            return Err(Error::backend("RAM cache still has outstanding reads"));
        }
        let actual = inner
            .pager
            .as_ref()
            .ok_or_else(|| Error::backend("RAM ownership needs capacity"))?
            .snapshot_for_handoff()
            .map_err(|e| Error::backend(format!("RAM claim: {e}")))?;
        if &actual != expected {
            return Err(Error::backend("RAM layout changed before GPU claim"));
        }
        inner.gpu_generation = Some(generation);
        Ok(())
    }

    /// Roll back a claim only when GPU execution has not started.
    ///
    /// # Safety
    /// No device or CPU service operation may have started using this claim.
    pub unsafe fn cancel_gpu_claim(&self, generation: u64) {
        let mut inner = self.inner.lock().unwrap();
        if inner.gpu_generation == Some(generation) {
            inner.gpu_generation = None;
        }
    }

    /// CPU's frozen handoff baseline, for accumulating device-side statistics.
    pub fn gpu_owner_base(&self, generation: u64) -> Result<PagerSnapshot> {
        let inner = self.inner.lock().unwrap();
        if inner.gpu_generation != Some(generation) {
            return Err(Error::backend("stale RAM snapshot generation"));
        }
        inner
            .pager
            .as_ref()
            .ok_or_else(|| Error::backend("RAM owner has no slots"))?
            .snapshot_for_handoff()
            .map_err(|e| Error::backend(format!("RAM owner baseline: {e}")))
    }

    /// SSD-through service when a layer's request union exceeds the bounded RAM
    /// capacity. The temporary bytes are never installed by a CPU eviction policy.
    pub fn service_gpu_stream<U>(&self, generation: u64, block: BlockId, upload: U) -> Result<()>
    where
        U: FnOnce(&[u8]) -> Result<()>,
    {
        let desc = {
            let inner = self.inner.lock().unwrap();
            if inner.gpu_generation != Some(generation) {
                return Err(Error::backend("stale RAM stream generation"));
            }
            inner
                .descs
                .get(&block)
                .cloned()
                .ok_or_else(|| Error::backend("RAM stream block is not registered"))?
        };
        let mut data = vec![0u8; desc.nbytes()];
        self.read_gpu_phase_or_disk(&desc, &mut data)?;
        upload(&data)?;
        self.consume_phase_block(block);
        Ok(())
    }

    /// Validate before either RAM or VRAM state is imported. The caller drains all
    /// device reads and CPU I/O before this ownership boundary.
    pub fn validate_gpu_handoff(&self, generation: u64, snapshot: &PagerSnapshot) -> Result<()> {
        let inner = self.inner.lock().unwrap();
        Self::validate_gpu_snapshot(&inner, generation, snapshot)
    }

    fn validate_gpu_snapshot(
        inner: &InclusiveInner,
        generation: u64,
        snapshot: &PagerSnapshot,
    ) -> Result<()> {
        if inner.gpu_generation != Some(generation) {
            return Err(Error::backend("stale RAM ownership handoff"));
        }
        for &(block, _) in snapshot.resident_lru() {
            if !inner.descs.contains_key(&block) {
                return Err(Error::backend("RAM handoff contains an unknown block"));
            }
        }
        inner
            .pager
            .as_ref()
            .ok_or_else(|| Error::backend("RAM handoff has no arena"))?
            .validate_handoff(snapshot)
            .map_err(|e| Error::backend(format!("RAM handoff: {e}")))
    }

    /// Restore a validated, drained device domain.
    ///
    /// # Safety
    /// All GPU and CPU reads/writes of this arena must be complete, including
    /// asynchronous upload readers. No new device work may use the old claim.
    pub unsafe fn restore_gpu_handoff(
        &self,
        generation: u64,
        snapshot: &PagerSnapshot,
    ) -> Result<()> {
        let mut inner = self.inner.lock().unwrap();
        Self::validate_gpu_snapshot(&inner, generation, snapshot)?;
        let evictions = snapshot
            .stats()
            .evictions
            .checked_sub(inner.pager.as_ref().unwrap().stats().evictions)
            .ok_or_else(|| Error::backend("RAM handoff eviction counter moved backwards"))?;
        inner
            .pager
            .as_mut()
            .unwrap()
            .restore_handoff(snapshot)
            .map_err(|e| Error::backend(format!("RAM restore: {e}")))?;
        inner.state.clear();
        for &(block, _) in snapshot.resident_lru() {
            inner.state.insert(block, SlotState::Ready);
        }
        inner.gpu_generation = None;
        self.ram_evictions.fetch_add(evictions, Ordering::Relaxed);
        Ok(())
    }

    /// Execute a sealed GPU assignment without resolving or touching the CPU LRU.
    ///
    /// # Safety
    /// The backend must certify this assignment against its immutable RAM geometry
    /// and current GPU mailbox generation. No other GPU/CPU access may overlap this
    /// slot until the upload is complete. A failed read must abort the forward;
    /// publishing Ready after failure is forbidden. The owning arena must outlive
    /// all asynchronous reads recorded by `upload`.
    pub unsafe fn service_gpu_slot<U>(
        &self,
        generation: u64,
        block: BlockId,
        slot: u32,
        fill: bool,
        upload: U,
    ) -> Result<()>
    where
        U: FnOnce(&[u8]) -> Result<()>,
    {
        let desc = {
            let inner = self.inner.lock().unwrap();
            if inner.gpu_generation != Some(generation) || slot as usize >= self.n_slots() {
                return Err(Error::backend(
                    "RAM upload has a stale generation or invalid slot",
                ));
            }
            inner
                .descs
                .get(&block)
                .cloned()
                .ok_or_else(|| Error::backend("RAM upload block is not registered"))?
        };
        let len = desc.nbytes();
        if fill {
            let dst = std::slice::from_raw_parts_mut(self.arena.slot_ptr(slot, len), len);
            self.read_gpu_phase_or_disk(&desc, dst)?;
        } else {
            self.ram_hits.fetch_add(1, Ordering::Relaxed);
        }
        let src = self.arena.slot_ref(slot, len);
        upload(src)?;
        if fill {
            self.consume_phase_block(block);
        }
        self.bytes_promoted.fetch_add(len as u64, Ordering::Relaxed);
        Ok(())
    }
}
