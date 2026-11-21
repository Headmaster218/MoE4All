//! Best-effort immutable RAM loans only at a drained arena ownership boundary.
use super::*;

const BATCH_BYTES: usize = 64 << 20;

fn loan_batch_limit(physical: Option<u64>, commit: Option<u64>, reserve: u64) -> usize {
    // The output slab and a transport readback slab coexist during the batch.
    // Unknown physical availability declines this optional optimization.
    physical
        .unwrap_or(0)
        .min(commit.unwrap_or(u64::MAX))
        .saturating_sub(reserve)
        .saturating_div(2)
        .min(BATCH_BYTES as u64) as usize
}

impl MoePagerSession {
    pub(super) fn preserve_prefill_victims<E: TransferExecutor>(
        &self,
        executor: &E,
        loans: &[PreparedSlotLoan],
    ) -> Result<()> {
        if !executor.phase_readback_supported() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let mut saved_bytes = 0usize;
        let mut saved_blocks = 0usize;
        let mut arena_saved_bytes = 0usize;
        let mut fallback_bytes = 0usize;
        for (pool, loan) in self.pools.iter().zip(loans) {
            let Some(host) = &pool.host else { continue };
            let mut pending = Vec::new();
            for &block in loan.retirement.evicted.iter().rev() {
                if host.block_state(block)? == InclusiveBlockState::Ready
                    || host.has_phase_block(block)
                {
                    continue;
                }
                let slot = pool
                    .pager
                    .pager
                    .slot_of(block)
                    .ok_or_else(|| be("Prefill retirement lost its GPU source"))?;
                pending.push((block, pool.pager.slot_copy_target(slot)?));
            }
            // Reuse already committed, imported empty RAM slots first. This does not increase
            // process commit or copy an existing RAM resident out of the way.
            let targets = pending
                .iter()
                .map(|(b, t)| (*b, t))
                .collect::<HashMap<_, _>>();
            let ids = pending.iter().map(|(b, _)| *b).collect::<Vec<_>>();
            loop {
                let (count, bytes) =
                    host.fill_empty_phase_slots(&ids, BATCH_BYTES, |destinations| {
                        let mut copies = Vec::new();
                        for (block, dst) in destinations {
                            let Some(ranges) = self.transfer_plan.imported_ranges(dst) else {
                                return Ok(false);
                            };
                            let mut offset = 0;
                            for range in ranges {
                                let src = targets[block].subtarget(offset, range.len)?;
                                let dest = DeviceTransferTarget::new(
                                    range.buffer,
                                    range.offset,
                                    range.len,
                                )?;
                                copies.push((src, dest));
                                offset += range.len;
                            }
                            if offset != dst.len() {
                                return Err(be("phase RAM import coverage differs"));
                            }
                        }
                        executor.relocate_device_ranges_now(&copies)?;
                        Ok(true)
                    })?;
                if count == 0 {
                    break;
                }
                saved_blocks += count;
                saved_bytes += bytes;
                arena_saved_bytes += bytes;
            }
            drop(targets);
            let mut remaining = Vec::new();
            for item in pending {
                if host.block_state(item.0)? != InclusiveBlockState::Ready {
                    remaining.push(item);
                }
            }
            let pending = remaining;
            let mut first = 0;
            while first < pending.len() {
                let limit = loan_batch_limit(
                    infr_core::hostmem::available_bytes(),
                    infr_core::hostmem::commit_available_bytes(),
                    self.prefill_ram_loan_reserve,
                );
                let mut bytes = 0usize;
                let mut end = first;
                while end < pending.len() && pending[end].1.len() <= limit.saturating_sub(bytes) {
                    bytes += pending[end].1.len();
                    end += 1;
                }
                if end == first {
                    break;
                }
                let allocation = match AlignedHostBuffer::new(bytes) {
                    Ok(buffer) => buffer,
                    Err(error) => {
                        tracing::warn!(%error, "Prefill RAM loan unavailable; retaining SSD fallback");
                        break;
                    }
                };
                let sources = pending[first..end]
                    .iter()
                    .map(|(_, t)| t.clone())
                    .collect::<Vec<_>>();
                // SAFETY: this newly allocated slab has no published reader. All writes finish
                // before installation; thereafter every alias is immutable.
                let copied = executor.read_device_ranges_now(&sources, unsafe {
                    std::slice::from_raw_parts_mut(allocation.as_ptr(), bytes)
                })?;
                if !copied {
                    break;
                }
                let mut offset = 0;
                let blocks = pending[first..end]
                    .iter()
                    .map(|(block, target)| {
                        let entry = (*block, offset);
                        offset += target.len();
                        entry
                    })
                    .collect::<Vec<_>>();
                unsafe {
                    host.install_phase_blocks(allocation, &blocks)?;
                }
                saved_bytes += bytes;
                saved_blocks += end - first;
                first = end;
            }
            fallback_bytes += pending[first..].iter().map(|(_, t)| t.len()).sum::<usize>();
        }
        tracing::info!(
            saved_blocks,
            saved_bytes,
            arena_saved_bytes,
            borrowed_bytes = saved_bytes - arena_saved_bytes,
            fallback_bytes,
            elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
            reserve_bytes = self.prefill_ram_loan_reserve,
            "[infr] Prefill temporary RAM loan; uncovered experts retain SSD fallback"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loan_declines_unknown_or_insufficient_headroom_and_accounts_both_slabs() {
        assert_eq!(loan_batch_limit(None, Some(u64::MAX), 4096), 0);
        assert_eq!(loan_batch_limit(Some(4096), None, 4096), 0);
        assert_eq!(loan_batch_limit(Some(8192), Some(6144), 4096), 1024);
        assert_eq!(loan_batch_limit(Some(u64::MAX), None, 4096), BATCH_BYTES);
    }

    #[test]
    #[ignore = "explicit idle GPU; real batched device readback at nonzero offsets"]
    fn phase_readback_batch_preserves_sparse_source_ranges() {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        let mut owners = Vec::new();
        let mut sources = Vec::new();
        let mut expected = Vec::new();
        for i in 0..3 {
            let bytes = (0..256)
                .map(|x| (x as u8).wrapping_add(i * 31))
                .collect::<Vec<_>>();
            let buffer: Arc<dyn Buffer> =
                Arc::from(be.alloc(bytes.len(), BufferUsage::Activations).unwrap());
            be.upload(buffer.as_ref(), &bytes).unwrap();
            for (offset, len) in [(64, 32), (128, 96)] {
                sources.push(DeviceTransferTarget::new(buffer.clone(), offset, len).unwrap());
                expected.extend_from_slice(&bytes[offset..offset + len]);
            }
            owners.push(buffer);
        }
        let mut out = vec![0xa5; expected.len()];
        assert!(be.read_device_ranges_now(&sources, &mut out).unwrap());
        assert_eq!(out, expected);
        assert!(be.read_device_ranges_now(&sources, &mut [0; 4]).is_err());
    }
}
