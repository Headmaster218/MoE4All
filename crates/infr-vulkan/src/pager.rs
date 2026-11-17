//! GPU-resident paged weight caches. MoE owns one CPU-only layer-major expert store and a
//! device-local VRAM arena: Prefill uploads complete layers into a dynamic ring, while Decode
//! resolves `(layer, expert)` offsets into the same store and uploads misses into expert-LRU slots.
//! The full payload exists in physical RAM once and is never exposed as a GPU-visible HostWeights
//! mirror. The frozen session transfer plan owns every physical upload decision; the pager only
//! submits source slices and device targets. Dense streaming retains its independent staging ring
//! because its sources and scheduling contract are different.
//!
//! # Design (block-agnostic core, MoE plugs in today)
//! [`GpuPager`] only knows about uniform `slot_bytes`-sized blocks keyed by an opaque
//! `infr_core::pager::BlockId` — it has no idea a block is "an expert". The MoE integration
//! (`infr-llama`'s seam / this crate's `adapter.rs`) packs a `BlockId` from `(layer, role,
//! expert_id)`. The MoE session calls `plan_host_dma` from its permanent store before dispatching
//! the id-indexed GEMV/GEMM through the LUT hop (the `PAGED` branch in
//! `shaders/native_gemv_id.comp` / `native_gemv_id_multi.comp`: `slot = lut[ids[slot]]`, scaled
//! onto the arena's 64-bit device address as `arena_addr + slot * slot_bytes` — see the `lut_host`
//! field's doc and `shaders/native_weight_addr.glsl`). Dense layer streaming below reuses the
//! same arena bookkeeping with schedule-driven rather than LRU placement.
//!
//! # LUT
//! The host keeps an `n_blocks`-entry mirror of per-block resident SLOT INDICES
//! (`infr_core::pager::NOT_RESIDENT` for an absent block). The paged EXECUTION path never reads a
//! live device LUT: each (layer, role) batch freezes its `n_expert`-entry window into the
//! session's append-only LUT tape ([`MoePagerSession::lut_window`]) at record time, so staging
//! for later layers can keep mutating the mirror while earlier recorded-but-in-flight segments
//! read a consistent view. The classic per-pager device LUT + [`GpuPager::flush_lut`] remain for
//! the standalone [`GpuPager::ensure_resident`] surface (parity tests / future non-MoE users).
//!
//! # Eviction policy
//! Classic LRU for recency-driven touches (decode's routed-only path) plus the scan-resistant
//! cold-end insertion (`infr_core::pager::Pager::touch_cold`) for the batched prefill's
//! full-set sweeps — see that method's doc for why plain LRU is pathological there. llama.cpp
//! issue #20757's SLRU-with-admission remains the documented upgrade if these thrash on an
//! adversarial pattern.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use ash::vk;
use indicatif::ProgressBar;

use infr_core::backend::{Buffer, BufferUsage};
use infr_core::blockio::{BlockDesc, BlockIo};
use infr_core::error::Result;
use infr_core::hostpager::{
    AlignedHostBuffer, HostPager, InclusiveBlockState, InclusiveHostCache, InclusiveHostTier,
};
use infr_core::pager::{BlockId, Pager, PagerStats, Resolution, NOT_RESIDENT};
use infr_core::pager_profile;
use infr_core::Backend;

use super::{as_vk_buf, be, VulkanBackend};
use crate::transfer::{
    parallel_copy_to_mapped as par_copy_to_mapped, BackgroundTransferExecutor,
    DeviceTransferTarget, PreparedTransfer, SessionTransferPlan, TransferExecutor,
};
use crate::unified::{
    ExpertSlotId, UnifiedAllocationHandle, UnifiedClaimPlan, UnifiedRange, UnifiedVramClass,
    UnifiedVramPool, UnitAllocationRequest, UnitAllocationSpan,
};

const MIB_F64: f64 = (1u64 << 20) as f64;
const GIB_F64: f64 = (1u64 << 30) as f64;

/// Validate [`GpuPager::new`]'s block dimensions. Pure (no GPU) so it can be unit-tested and so a
/// bad seam budget (0 slots) or sizing bug (misaligned stride) returns `Err` before any allocation.
fn validate_pager_dims(n_slots: usize, slot_bytes: usize) -> Result<()> {
    if n_slots == 0 {
        return Err(be("GpuPager needs at least one slot"));
    }
    if !slot_bytes.is_multiple_of(4) {
        return Err(be(
            "GpuPager slot_bytes must be u32-aligned (the arena is read as u32 words)",
        ));
    }
    Ok(())
}

/// Apply one LUT-mirror placement to `lut_host`: clear an evicted block's entry to `NOT_RESIDENT`,
/// then record the newly-resident block's SLOT INDEX. Pure over the mirror slice (no `lut_dirty`,
/// no GPU) so the eviction/insert bookkeeping — the one place a wrong LUT entry becomes silent-zero
/// MoE output — is unit-testable. Out-of-range ids are ignored (mirrors the old inline
/// `get_mut(..)` guards). See [`GpuPager::record_placement`].
fn apply_placement(lut_host: &mut [u32], id: BlockId, slot: u32, evicted: Option<u32>) {
    if let Some(e) = evicted {
        if let Some(v) = lut_host.get_mut(e as usize) {
            *v = NOT_RESIDENT;
        }
    }
    if let Some(v) = lut_host.get_mut(id as usize) {
        // Slot index — the shader scales it onto the arena's 64-bit base address (see the
        // `lut_host` field's doc).
        *v = slot;
    }
}

fn protect_routed_lut_slots(
    protected: &mut HashSet<ExpertSlotId>,
    pool: usize,
    slots: &[u32],
    ids: &[u32],
) -> Result<()> {
    for &expert in ids {
        let expert = expert as usize;
        let &slot = slots.get(expert).ok_or_else(|| {
            be(format!(
                "moe pager: routed expert {expert} is outside a {}-expert LUT window",
                slots.len()
            ))
        })?;
        if slot == NOT_RESIDENT {
            return Err(be(format!(
                "moe pager: routed expert {expert} is not resident while freezing its LUT window"
            )));
        }
        protected.insert(ExpertSlotId {
            pool,
            slot: slot as usize,
        });
    }
    Ok(())
}

/// Fixed-budget evictable VRAM cache of uniform `slot_bytes` blocks. See the module doc.
struct ArenaShard {
    buffer: Arc<dyn Buffer>,
    addr: u64,
    /// Byte offset of `first_slot` in `buffer`. Legacy arenas start at zero; unified pager runs
    /// may begin in the middle of a service-level physical shard.
    buffer_offset: usize,
    first_slot: u32,
    n_slots: u32,
}

struct UnifiedSlot {
    range: UnifiedRange,
    allocation: Option<Arc<UnifiedAllocationHandle>>,
}

struct UnifiedPagerBacking {
    pool: Arc<UnifiedVramPool>,
    slots: Vec<UnifiedSlot>,
}

pub struct GpuPager {
    pager: Pager,
    slot_bytes: usize,
    /// One GLOBAL Pager owns every slot; these are only physical backing segments. A slot can be
    /// assigned to any layer/role regardless of which arena contains it.
    arenas: Vec<ArenaShard>,
    /// Present only for MoE pools participating in the service-level elastic VRAM arena. Dense
    /// streaming and standalone pager tests keep their established dedicated arena path.
    unified: Option<UnifiedPagerBacking>,
    /// Host-visible LUT mirror (mutated in place, re-uploaded on change) + the device buffer it's
    /// pushed to. `n_blocks` entries, each the resident block's SLOT INDEX
    /// (`infr_core::pager::NOT_RESIDENT` for an absent block). The paged MoE kernels read this slot
    /// index (through the session's frozen tape window) and compute the slot's byte address as
    /// `arena_addr + uint64_t(slot) * slot_bytes` in 64-bit — the multiply that used to wrap u32 in
    /// element space (Scout: 41.9M elements/expert overflowed at slot ≥ ~102, the original
    /// coherent-but-wrong bug) is now done on the device address, so no arena size overflows it.
    /// The dense-streaming pool keeps this mirror coherent but never reads it (its dispatch bakes
    /// the slot into a weight element offset instead).
    lut_host: Vec<u32>,
    lut_dev: Box<dyn Buffer>,
    lut_dirty: bool,
}

struct CpuPushPlan {
    target: DeviceTransferTarget,
    evicted: Option<BlockId>,
}

struct InclusiveCpuPushPlan {
    target: DeviceTransferTarget,
    evicted: Option<BlockId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotRelocation {
    block: BlockId,
    from: u32,
    to: u32,
    evicted: Option<BlockId>,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SlotRetirementPlan {
    /// Exactly the globally coldest resident blocks that disappear when the target slots are
    /// loaned. Entries stay in LRU order so host-tier accounting sees deterministic victims.
    evicted: Vec<BlockId>,
    /// Hot residents physically blocking the target range, paired with cold same-size slots
    /// outside it. The pager has one instance per size class, so every pair is byte-compatible.
    relocations: Vec<SlotRelocation>,
}

struct PreparedSlotLoan {
    slots: Vec<usize>,
    retirement: SlotRetirementPlan,
    copies: Vec<(DeviceTransferTarget, DeviceTransferTarget)>,
}

/// Select the same victims an ideal LRU cache resize would choose, independently of which physical
/// slots a higher-priority owner happens to cover. A selected victim already inside `targets` is
/// retired in place. Every other target resident is moved into an existing free cell or one
/// selected cold slot outside the target, preserving that resident's exact LRU node while making
/// its old cell reclaimable.
fn plan_slot_retirement(
    resident_lru: &[(BlockId, u32)],
    free_outside: &[u32],
    targets: &HashSet<usize>,
) -> SlotRetirementPlan {
    let target_residents = resident_lru
        .iter()
        .filter(|(_, slot)| targets.contains(&(*slot as usize)))
        .count();
    let retire_count = target_residents.saturating_sub(free_outside.len());
    if target_residents == 0 {
        return SlotRetirementPlan::default();
    }

    let selected = &resident_lru[..retire_count];
    let evicted: Vec<_> = selected.iter().map(|&(id, _)| id).collect();
    let selected_ids: HashSet<_> = evicted.iter().copied().collect();
    let free_destinations = target_residents - retire_count;
    let destinations: Vec<_> = free_outside
        .iter()
        .copied()
        .take(free_destinations)
        .map(|slot| (None, slot))
        .chain(
            selected
                .iter()
                .copied()
                .filter(|(_, slot)| !targets.contains(&(*slot as usize)))
                .map(|(id, slot)| (Some(id), slot)),
        )
        .collect();
    let movers: Vec<_> = resident_lru
        .iter()
        .copied()
        .filter(|(id, slot)| targets.contains(&(*slot as usize)) && !selected_ids.contains(id))
        .collect();
    debug_assert_eq!(movers.len(), destinations.len());

    let relocations = movers
        .into_iter()
        .zip(destinations)
        .map(|((block, from), (evicted, to))| SlotRelocation {
            block,
            from,
            to,
            evicted,
        })
        .collect();
    SlotRetirementPlan {
        evicted,
        relocations,
    }
}

impl GpuPager {
    /// `n_blocks`: total distinct `BlockId`s that can ever be named (the LUT's fixed size — for
    /// MoE, `n_paged_layers * n_roles * n_experts`). `n_slots`: the VRAM budget in blocks
    /// (`budget_bytes / slot_bytes`, computed by the caller from remaining VRAM — see the
    /// within-batch sizing note on `infr_core::pager::Pager::new`, which applies unchanged here).
    /// `slot_bytes`: one block's PADDED byte size (the largest block the model will ever page —
    /// MoE experts of one model are uniform per role, so this is exact, not a worst-case pad).
    /// Must be u32-aligned (`% 4 == 0`) — the arena is read back a word at a time (see
    /// `shaders/native_weight_addr.glsl`'s `arena_word`).
    ///
    /// The arena always allocates as a `bufferDeviceAddress` buffer, read through a 64-bit
    /// pointer, so it may be as large as VRAM allows — no `maxStorageBufferRange` cap (both the
    /// MoE pools and the dense-streaming pool have taken this path since `36bcbf5`).
    pub fn new(
        vk: &VulkanBackend,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        // Both are reachable from a too-small seam VRAM budget (0 slots) or a sizing bug, i.e.
        // recoverable input — return `Err` rather than aborting the process.
        validate_pager_dims(n_slots, slot_bytes)?;
        // Pointer-addressed: no per-arena binding cap — a pool spans as much VRAM as the budget
        // allows (the alloc-time VRAM budget guard is the only backstop).
        let (arena, arena_addr) = vk.alloc_arena_bda(n_slots * slot_bytes)?;
        Self::new_in_arenas(
            vk,
            n_blocks,
            n_slots,
            slot_bytes,
            vec![ArenaShard {
                buffer: Arc::from(arena),
                addr: arena_addr,
                buffer_offset: 0,
                first_slot: 0,
                n_slots: n_slots as u32,
            }],
        )
    }

    /// MoE twin of [`Self::new`] whose final cache allocation is mapped ReBAR VRAM. Each pool gets
    /// one allocation so Windows AMD never has to map the whole multi-GiB logical cache as one
    /// `VkDeviceMemory`; the shader already consumes a per-pool BDA base.
    fn new_mapped(
        vk: &VulkanBackend,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        validate_pager_dims(n_slots, slot_bytes)?;
        const WINDOWS_MAX_MAPPED_ARENA: usize = 3 * 1024 * 1024 * 1024;
        let max_slots = if cfg!(target_os = "windows") {
            (WINDOWS_MAX_MAPPED_ARENA / slot_bytes).max(1)
        } else {
            n_slots
        };
        let mut arenas = Vec::new();
        let mut first_slot = 0usize;
        while first_slot < n_slots {
            let shard_slots = (n_slots - first_slot).min(max_slots);
            let (arena, addr) = vk.alloc_mapped_arena_bda(shard_slots * slot_bytes)?;
            arenas.push(ArenaShard {
                buffer: Arc::from(arena),
                addr,
                buffer_offset: 0,
                first_slot: first_slot as u32,
                n_slots: shard_slots as u32,
            });
            first_slot += shard_slots;
        }
        Self::new_in_arenas(vk, n_blocks, n_slots, slot_bytes, arenas)
    }

    fn new_in_arenas(
        vk: &VulkanBackend,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
        arenas: Vec<ArenaShard>,
    ) -> Result<Self> {
        validate_pager_dims(n_slots, slot_bytes)?;
        if arenas.is_empty()
            || arenas
                .iter()
                .map(|arena| arena.n_slots as usize)
                .sum::<usize>()
                != n_slots
        {
            return Err(be(
                "pager physical arenas do not cover the global slot space",
            ));
        }
        let lut_dev = vk.alloc_uninit(n_blocks.max(1) * 8, BufferUsage::Staging)?;
        let lut_host = vec![NOT_RESIDENT; n_blocks.max(1)];
        let empty_lut = vec![0u64; n_blocks.max(1)];
        vk.upload(lut_dev.as_ref(), bytemuck::cast_slice(&empty_lut))?;
        Ok(Self {
            pager: Pager::new(n_slots),
            slot_bytes,
            arenas,
            unified: None,
            lut_host,
            lut_dev,
            lut_dirty: false,
        })
    }

    fn new_unified(
        vk: &VulkanBackend,
        pool: Arc<UnifiedVramPool>,
        pool_index: usize,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        validate_pager_dims(n_slots, slot_bytes)?;
        let placements = pool
            .expert_layout()
            .and_then(|layout| layout.slots(pool_index))
            .ok_or_else(|| be(format!("unified VRAM has no expert pool {pool_index}")))?;
        if placements.len() != n_slots
            || placements
                .iter()
                .any(|placement| placement.len != slot_bytes)
        {
            return Err(be(format!(
                "unified expert pool {pool_index} layout does not match {n_slots} x {slot_bytes} bytes"
            )));
        }
        let mut slots: Vec<UnifiedSlot> = Vec::with_capacity(n_slots);
        let mut arenas: Vec<ArenaShard> = Vec::with_capacity(n_slots);
        for (slot, placement) in placements.iter().enumerate() {
            let allocation = pool
                .claim_expert_slot(ExpertSlotId {
                    pool: pool_index,
                    slot,
                })
                .ok_or_else(|| be("unified VRAM arena cannot claim a planned expert slot"))?;
            let range = allocation.range();
            if (range.shard, range.offset, range.len)
                != (placement.shard, placement.offset, placement.len)
            {
                return Err(be(
                    "claimed expert slot differs from its frozen arena layout",
                ));
            }
            // One logical entry per slot keeps slot->address lookup O(1) even though size classes
            // are physically interleaved. These entries share the arena's handful of Vulkan
            // buffers; they are not independent device allocations.
            arenas.push(ArenaShard {
                buffer: allocation.buffer_arc(),
                addr: allocation.base_addr(),
                buffer_offset: range.offset,
                first_slot: slot as u32,
                n_slots: 1,
            });
            slots.push(UnifiedSlot {
                range,
                allocation: Some(allocation),
            });
        }
        let mut pager = Self::new_in_arenas(vk, n_blocks, n_slots, slot_bytes, arenas)?;
        pager.unified = Some(UnifiedPagerBacking { pool, slots });
        Ok(pager)
    }

    /// The arena's 64-bit `VkDeviceAddress`. The paged kernels take this as a push constant and
    /// add `lut_slot * slot_bytes` to reach an expert.
    pub fn arena_addr(&self) -> u64 {
        self.arenas[0].addr + self.arenas[0].buffer_offset as u64
    }

    pub fn n_slots(&self) -> usize {
        self.pager.n_slots()
    }

    pub fn enabled_slots(&self) -> usize {
        self.pager.enabled_slots()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn stats(&self) -> PagerStats {
        self.pager.stats()
    }

    pub fn arena_buffer(&self) -> &dyn Buffer {
        self.arenas[0].buffer.as_ref()
    }

    fn slot_location(&self, slot: u32) -> Result<(usize, usize)> {
        if self.unified.is_some() {
            let arena_idx = slot as usize;
            let arena = self
                .arenas
                .get(arena_idx)
                .filter(|arena| arena.first_slot == slot && arena.n_slots == 1)
                .ok_or_else(|| be(format!("global pager slot {slot} has no physical arena")))?;
            return Ok((arena_idx, arena.buffer_offset));
        }
        let (arena_idx, arena) = self
            .arenas
            .iter()
            .enumerate()
            .find(|(_, arena)| slot >= arena.first_slot && slot < arena.first_slot + arena.n_slots)
            .ok_or_else(|| be(format!("global pager slot {slot} has no physical arena")))?;
        Ok((
            arena_idx,
            arena.buffer_offset + (slot - arena.first_slot) as usize * self.slot_bytes,
        ))
    }

    fn slot_addr(&self, slot: u32) -> Result<u64> {
        let (arena, offset) = self.slot_location(slot)?;
        Ok(self.arenas[arena].addr + offset as u64)
    }

    fn slot_copy_target(&self, slot: u32) -> Result<DeviceTransferTarget> {
        let (arena, offset) = self.slot_location(slot)?;
        let buffer = Arc::clone(&self.arenas[arena].buffer);
        DeviceTransferTarget::new(buffer, offset, self.slot_bytes)
    }

    fn supports_prefill_uploader(
        &self,
        plan: &SessionTransferPlan,
        background_dma: bool,
    ) -> Result<bool> {
        for arena in &self.arenas {
            let len = arena.n_slots as usize * self.slot_bytes;
            let target =
                DeviceTransferTarget::new(Arc::clone(&arena.buffer), arena.buffer_offset, len)?;
            if !plan.supports_prefill_uploader(&target, background_dma) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Build one pool's physical compaction without changing residency. The session combines the
    /// copy lists from every size class and executes them as one device transaction before any
    /// pool commits its LRU/LUT changes.
    fn plan_slot_loan(
        &self,
        slots: &[usize],
        min_enabled_slots: usize,
    ) -> Result<PreparedSlotLoan> {
        let unified = self
            .unified
            .as_ref()
            .ok_or_else(|| be("cannot loan a slot from a legacy pager arena"))?;
        let loan_count = slots
            .iter()
            .filter(|&&slot| {
                unified.slots[slot].allocation.is_some() && self.pager.slot_enabled(slot as u32)
            })
            .count();
        if loan_count != 0
            && !loan_preserves_pool_floor(self.pager.enabled_slots(), loan_count, min_enabled_slots)
        {
            return Err(be(format!(
                "unified VRAM loan of {loan_count} slot(s) would shrink an expert pool from {} \
                 below its {min_enabled_slots}-slot dispatch-batch safety floor",
                self.pager.enabled_slots(),
            )));
        }
        if self.pager.pinned_blocks() != 0 {
            return Err(be(
                "unified VRAM cannot relocate expert slots while a pager read is pinned",
            ));
        }

        let targets: HashSet<_> = slots
            .iter()
            .copied()
            .filter(|&slot| {
                unified
                    .slots
                    .get(slot)
                    .is_some_and(|backing| backing.allocation.is_some())
            })
            .collect();
        let resident_lru = self.pager.resident_slots_lru();
        let occupied: HashSet<_> = resident_lru.iter().map(|&(_, slot)| slot).collect();
        let free_outside: Vec<_> = (0..self.pager.n_slots() as u32)
            .filter(|slot| {
                self.pager.slot_enabled(*slot)
                    && !occupied.contains(slot)
                    && !targets.contains(&(*slot as usize))
            })
            .collect();
        let retirement = plan_slot_retirement(&resident_lru, &free_outside, &targets);
        let copies: Vec<_> = retirement
            .relocations
            .iter()
            .map(|relocation| {
                Ok((
                    self.slot_copy_target(relocation.from)?,
                    self.slot_copy_target(relocation.to)?,
                ))
            })
            .collect::<Result<_>>()?;

        Ok(PreparedSlotLoan {
            slots: slots.to_vec(),
            retirement,
            copies,
        })
    }

    /// Publish a previously prepared loan after every device copy in the cross-pool transaction
    /// has completed. The session mutex and unified execution gate keep this plan current, so the
    /// remaining operations are infallible bookkeeping over the state it just validated.
    fn commit_slot_loan(&mut self, plan: PreparedSlotLoan) -> Vec<BlockId> {
        let PreparedSlotLoan {
            slots,
            retirement,
            copies: _,
        } = plan;
        for relocation in &retirement.relocations {
            let evicted = self.pager.disable_slot(relocation.to);
            debug_assert_eq!(evicted, relocation.evicted);
            let old = self
                .pager
                .rotate_resident_to_spare(relocation.block, relocation.to);
            debug_assert_eq!(old, relocation.from);
            apply_placement(
                &mut self.lut_host,
                relocation.block,
                relocation.to,
                relocation.evicted,
            );
            self.lut_dirty = true;
        }

        let mut retired_in_place = Vec::new();
        let unified = self
            .unified
            .as_mut()
            .expect("unified backing was validated before relocation");
        for slot in slots {
            if unified.slots[slot].allocation.is_none() {
                continue;
            }
            if self.pager.slot_enabled(slot as u32) {
                if let Some(evicted) = self.pager.disable_slot(slot as u32) {
                    retired_in_place.push(evicted);
                    if let Some(entry) = self.lut_host.get_mut(evicted as usize) {
                        *entry = NOT_RESIDENT;
                    }
                    self.lut_dirty = true;
                }
            }
            unified.slots[slot].allocation.take();
        }
        debug_assert_eq!(
            retired_in_place.len()
                + retirement
                    .relocations
                    .iter()
                    .filter(|relocation| relocation.evicted.is_some())
                    .count(),
            retirement.evicted.len()
        );
        debug_assert!(retired_in_place
            .iter()
            .all(|id| retirement.evicted.contains(id)));
        retirement.evicted
    }

    fn try_restore_loaned_slots(&mut self) -> usize {
        let Some(unified) = self.unified.as_mut() else {
            return 0;
        };
        let mut restored = 0;
        for (slot, backing) in unified.slots.iter_mut().enumerate() {
            if backing.allocation.is_some() {
                continue;
            }
            let range = backing.range;
            let Some(allocation) = unified.pool.try_claim_exact(
                range.shard,
                range.offset,
                range.len,
                UnifiedVramClass::Expert,
            ) else {
                continue;
            };
            backing.range = allocation.range();
            backing.allocation = Some(allocation);
            self.pager.enable_slot(slot as u32);
            restored += 1;
        }
        restored
    }

    pub fn lut_buffer(&self) -> &dyn Buffer {
        self.lut_dev.as_ref()
    }

    /// Already-resident check with NO mutation (for a caller that wants to decide whether it even
    /// needs `bytes` in hand before calling `ensure_resident` — e.g. skip a host dequant/gather on
    /// a hit).
    pub fn is_resident(&self, id: BlockId) -> bool {
        self.pager.slot_of(id).is_some()
    }

    /// [`Self::ensure_resident`]'s RECORDED twin: on a miss, memcpy `bytes` into the caller's
    /// staging ring at `ring_off` (a host-mapped write) and record the ring→arena slot copy
    /// through `rec` instead of submitting an immediate one-shot — the caller batches many
    /// misses (and whole layers of compute) into one submission. Contract: the ring region
    /// `[ring_off, ring_off + slot_bytes)` must stay untouched until that recording's submit
    /// completes (the adapter's fenced ring-half rotation enforces this). The HOST LUT mirror is
    /// updated exactly like `ensure_resident`; the device-visible copy is the caller's frozen
    /// tape window (see [`MoePagerSession::lut_window`]) — `flush_lut` is NOT required on this
    /// path. Returns the ring bytes consumed (0 on a hit).
    pub fn touch_staged(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        ring: &dyn Buffer,
        ring_off: usize,
        id: BlockId,
        bytes: &[u8],
        scan: bool,
    ) -> Result<usize> {
        debug_assert_eq!(
            bytes.len(),
            self.slot_bytes,
            "block byte size must match the arena's slot size"
        );
        let Some(dst) = self.plan_staged(rec, ring, ring_off, id, scan)? else {
            return Ok(0);
        };
        let copy_t0 = pager_profile::active().then(std::time::Instant::now);
        par_copy_to_mapped(bytes, dst as *mut u8);
        if let Some(t0) = copy_t0 {
            pager_profile::record_memcpy(bytes.len(), t0.elapsed());
        }
        Ok(self.slot_bytes)
    }

    /// Resolve and record one staged upload without copying its host bytes yet. The MoE session
    /// uses this to collect a whole layer/role's independent expert copies and execute them in one
    /// rayon batch; [`Self::touch_staged`] remains the one-copy wrapper for other callers.
    fn plan_staged(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        ring: &dyn Buffer,
        ring_off: usize,
        id: BlockId,
        scan: bool,
    ) -> Result<Option<usize>> {
        // `scan`: full-set sweep (batched prefill's touch-all) → the scan-resistant cold-end
        // policy; otherwise classic LRU (decode's routed-only touches). See
        // `infr_core::pager::Pager::touch_cold`.
        let prof = pager_profile::active();
        let lookup_t0 = prof.then(std::time::Instant::now);
        let resolution = if scan {
            self.pager.touch_cold(id)
        } else {
            self.pager.touch(id)
        };
        if let Some(t0) = lookup_t0 {
            let (hit, evicted) = match resolution {
                Resolution::Hit { .. } => (true, false),
                Resolution::Miss { evicted, .. } => (false, evicted.is_some()),
            };
            pager_profile::record_gpu_cache_lookup(hit, evicted, t0.elapsed());
        }
        match resolution {
            Resolution::Hit { .. } => Ok(None),
            Resolution::Miss { slot, evicted } => {
                let base = as_vk_buf(ring)?
                    .mapped_ptr()
                    .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
                let (arena_idx, arena_offset) = self.slot_location(slot)?;
                rec.copy(
                    ring,
                    ring_off,
                    self.arenas[arena_idx].buffer.as_ref(),
                    arena_offset,
                    self.slot_bytes,
                );
                if prof {
                    pager_profile::record_gpu_copy(self.slot_bytes);
                }
                self.record_placement(id, slot, evicted);
                Ok(Some(unsafe { base.add(ring_off) } as usize))
            }
        }
    }

    /// Resolve one block and return its final device-arena LRU destination on a miss. The transfer
    /// layer decides whether that byte range is written directly or through Vulkan staging.
    fn plan_cpu_push(&mut self, id: BlockId, scan: bool) -> Result<Option<CpuPushPlan>> {
        let prof = pager_profile::active();
        let lookup_t0 = prof.then(std::time::Instant::now);
        let resolution = if scan {
            self.pager.touch_cold(id)
        } else {
            self.pager.touch(id)
        };
        if let Some(t0) = lookup_t0 {
            let (hit, evicted) = match resolution {
                Resolution::Hit { .. } => (true, false),
                Resolution::Miss { evicted, .. } => (false, evicted.is_some()),
            };
            pager_profile::record_gpu_cache_lookup(hit, evicted, t0.elapsed());
        }
        match resolution {
            Resolution::Hit { .. } => Ok(None),
            Resolution::Miss { slot, evicted } => {
                self.record_placement(id, slot, evicted);
                Ok(Some(CpuPushPlan {
                    target: self.slot_copy_target(slot)?,
                    evicted,
                }))
            }
        }
    }

    /// Speculative counterpart of [`Self::plan_cpu_push`]. It does not count as a demand lookup,
    /// keeps resident predictions in place, and refuses admission when the current compute batch
    /// protects every possible victim.
    fn plan_prefetch_cpu_push(&mut self, id: BlockId) -> Result<Option<CpuPushPlan>> {
        match self.pager.prefetch_cold(id) {
            None | Some(Resolution::Hit { .. }) => Ok(None),
            Some(Resolution::Miss { slot, evicted }) => {
                self.record_placement(id, slot, evicted);
                Ok(Some(CpuPushPlan {
                    target: self.slot_copy_target(slot)?,
                    evicted,
                }))
            }
        }
    }

    /// Permanently reserve one physical slot as this size class's exchange destination. The slot
    /// stays allocated in the unified arena but is disabled in the ordinary VRAM LRU until a
    /// promotion rotates into it; the evicted slot then becomes the next disabled spare.
    fn reserve_exchange_slot(&mut self) -> Result<u32> {
        if self.pager.n_slots() < 2 {
            return Err(be("tiered MoE cache needs at least two physical slots"));
        }
        let slot = (self.pager.n_slots() - 1) as u32;
        let resident = self.pager.disable_slot(slot);
        debug_assert!(
            resident.is_none(),
            "exchange slot reserved before first touch"
        );
        Ok(slot)
    }

    /// Prefill may temporarily borrow the disabled exchange cell together with the Decode floor.
    /// Releasing the ring restores that cell as enabled/free; turn it back into the same empty
    /// spare before Decode can issue another inclusive-cache promotion.
    fn restore_exchange_slot(&mut self, slot: u32) -> Option<BlockId> {
        if !self.pager.slot_enabled(slot) {
            return None;
        }
        let evicted = self.pager.disable_slot(slot);
        if let Some(id) = evicted {
            if let Some(entry) = self.lut_host.get_mut(id as usize) {
                *entry = NOT_RESIDENT;
            }
            self.lut_dirty = true;
        }
        evicted
    }

    /// Keep the bounded-host exchange spare out of a higher-priority ownership claim. The old
    /// spare contains no live block, so make it an enabled/free slot for the imminent loan and
    /// disable the coldest surviving floor slot in its place. This performs the one resident
    /// eviction that shrinking the physical cache by this slot already requires, without copying
    /// bytes or changing ordinary promotion/LRU behavior.
    fn park_exchange_for_claim(
        &mut self,
        exchange_slot: &mut u32,
        floor_slots: &[usize],
        claimed_slots: &HashSet<usize>,
    ) -> Result<Option<BlockId>> {
        let old_exchange = *exchange_slot as usize;
        if !claimed_slots.contains(&old_exchange) {
            return Ok(None);
        }
        let unified = self
            .unified
            .as_ref()
            .ok_or_else(|| be("cannot park an exchange slot outside a unified arena"))?;
        let eligible: HashSet<u32> = floor_slots
            .iter()
            .copied()
            .filter(|slot| {
                !claimed_slots.contains(slot)
                    && unified
                        .slots
                        .get(*slot)
                        .is_some_and(|backing| backing.allocation.is_some())
            })
            .map(|slot| slot as u32)
            .collect();
        let replacement = self
            .pager
            .resident_slots_lru()
            .into_iter()
            .find_map(|(_, slot)| eligible.contains(&slot).then_some(slot))
            .or_else(|| {
                eligible
                    .iter()
                    .copied()
                    .find(|&slot| self.pager.slot_enabled(slot))
            })
            .ok_or_else(|| {
                be("unified VRAM claim cannot park its rotating host-tier exchange slot in the protected expert floor")
            })?;

        let evicted = self.pager.disable_slot(replacement);
        if let Some(id) = evicted {
            if let Some(entry) = self.lut_host.get_mut(id as usize) {
                *entry = NOT_RESIDENT;
            }
            self.lut_dirty = true;
        }
        self.pager.enable_slot(*exchange_slot);
        *exchange_slot = replacement;
        Ok(evicted)
    }

    /// Resolve one inclusive VRAM/RAM promotion. A full-cache miss is written into the currently
    /// disabled exchange slot, then the old LRU slot immediately becomes the next spare. The host
    /// tier already retains immutable shadow bytes, so only the victim id crosses this boundary.
    fn plan_inclusive_cpu_push(
        &mut self,
        id: BlockId,
        exchange_slot: &mut u32,
        scan: bool,
    ) -> Result<Option<InclusiveCpuPushPlan>> {
        let prof = pager_profile::active();
        let lookup_t0 = prof.then(std::time::Instant::now);
        let resolution = if scan {
            self.pager.touch_cold(id)
        } else {
            self.pager.touch(id)
        };
        if let Some(t0) = lookup_t0 {
            let (hit, evicted) = match resolution {
                Resolution::Hit { .. } => (true, false),
                Resolution::Miss { evicted, .. } => (false, evicted.is_some()),
            };
            pager_profile::record_gpu_cache_lookup(hit, evicted, t0.elapsed());
        }
        match resolution {
            Resolution::Hit { .. } => Ok(None),
            Resolution::Miss {
                slot,
                evicted: None,
            } => {
                self.record_placement(id, slot, None);
                Ok(Some(InclusiveCpuPushPlan {
                    target: self.slot_copy_target(slot)?,
                    evicted: None,
                }))
            }
            Resolution::Miss {
                slot,
                evicted: Some(victim),
            } => {
                let promoted_slot = *exchange_slot;
                let old_slot = self.pager.rotate_resident_to_spare(id, promoted_slot);
                debug_assert_eq!(old_slot, slot);
                *exchange_slot = old_slot;
                self.record_placement(id, promoted_slot, Some(victim));
                Ok(Some(InclusiveCpuPushPlan {
                    target: self.slot_copy_target(promoted_slot)?,
                    evicted: Some(victim),
                }))
            }
        }
    }

    /// Inclusive-RAM form of [`Self::plan_prefetch_cpu_push`]. The rotating spare keeps GPU
    /// eviction metadata-only exactly as on the demand path; only LRU insertion/statistics differ.
    fn plan_inclusive_prefetch_cpu_push(
        &mut self,
        id: BlockId,
        exchange_slot: &mut u32,
    ) -> Result<Option<InclusiveCpuPushPlan>> {
        match self.pager.prefetch_cold(id) {
            None | Some(Resolution::Hit { .. }) => Ok(None),
            Some(Resolution::Miss {
                slot,
                evicted: None,
            }) => {
                self.record_placement(id, slot, None);
                Ok(Some(InclusiveCpuPushPlan {
                    target: self.slot_copy_target(slot)?,
                    evicted: None,
                }))
            }
            Some(Resolution::Miss {
                slot,
                evicted: Some(victim),
            }) => {
                let promoted_slot = *exchange_slot;
                let old_slot = self.pager.rotate_resident_to_spare(id, promoted_slot);
                debug_assert_eq!(old_slot, slot);
                *exchange_slot = old_slot;
                self.record_placement(id, promoted_slot, Some(victim));
                Ok(Some(InclusiveCpuPushPlan {
                    target: self.slot_copy_target(promoted_slot)?,
                    evicted: Some(victim),
                }))
            }
        }
    }

    /// [`Self::touch_staged`]'s twin for a block whose bytes are READ rather than copied — the
    /// arena-less host tier a unified-memory device gets (`HostPager::stream_only`).
    ///
    /// Same residency decision and the same ring→arena copy; only the source differs, so the two
    /// cannot drift on policy. Kept separate rather than folded behind a closure because the copy
    /// they perform is genuinely different work: the mmap path memcpys a slice with
    /// [`par_copy_to_mapped`] (many threads over one already-resident buffer), while this issues a
    /// positioned read straight into the ring — one copy instead of the read-then-copy that going
    /// through a host arena would cost.
    pub fn touch_staged_read(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        ring: &dyn Buffer,
        ring_off: usize,
        id: BlockId,
        host: &HostPager,
        scan: bool,
    ) -> Result<usize> {
        let prof = pager_profile::active();
        let lookup_t0 = prof.then(std::time::Instant::now);
        let resolution = if scan {
            self.pager.touch_cold(id)
        } else {
            self.pager.touch(id)
        };
        if let Some(t0) = lookup_t0 {
            let (hit, evicted) = match resolution {
                Resolution::Hit { .. } => (true, false),
                Resolution::Miss { evicted, .. } => (false, evicted.is_some()),
            };
            pager_profile::record_gpu_cache_lookup(hit, evicted, t0.elapsed());
        }
        match resolution {
            Resolution::Hit { .. } => Ok(0),
            Resolution::Miss { slot, evicted } => {
                let n = host.block_bytes(id).ok_or_else(|| {
                    be(format!("moe pager: block {id} is unknown to the host tier"))
                })?;
                debug_assert!(
                    n <= self.slot_bytes,
                    "block bytes ({n}) exceed the arena's slot stride ({})",
                    self.slot_bytes
                );
                let base = as_vk_buf(ring)?
                    .mapped_ptr()
                    .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
                // SAFETY: `[ring_off, ring_off + n)` is this caller's own region of the
                // persistently-mapped ring — reserved by the cursor before this call and not
                // reused until the recording that reads it completes (the caller's ring
                // contract). No other thread holds a reference to it.
                let dst = unsafe { std::slice::from_raw_parts_mut(base.add(ring_off), n) };
                host.fill(id, dst)?;
                let (arena_idx, arena_offset) = self.slot_location(slot)?;
                rec.copy(
                    ring,
                    ring_off,
                    self.arenas[arena_idx].buffer.as_ref(),
                    arena_offset,
                    self.slot_bytes,
                );
                if prof {
                    pager_profile::record_gpu_copy(self.slot_bytes);
                }
                self.record_placement(id, slot, evicted);
                Ok(self.slot_bytes)
            }
        }
    }

    /// `n` host-mirror LUT words starting at block id `base` — the source a frozen tape window
    /// copies from (see [`MoePagerSession::lut_window`]).
    fn lut_words(&self, base: usize, n: usize) -> &[u32] {
        &self.lut_host[base..base + n]
    }

    fn lut_addresses(&self) -> Result<Vec<u64>> {
        self.lut_host
            .iter()
            .map(|&slot| {
                if slot == NOT_RESIDENT {
                    Ok(0)
                } else {
                    self.slot_addr(slot)
                }
            })
            .collect()
    }

    /// Mirror one miss's placement into the host LUT and mark it dirty — the shared
    /// eviction-then-insert bookkeeping formerly triplicated across [`Self::touch_staged`],
    /// [`Self::schedule_staged`] and [`Self::ensure_resident`]. Byte-for-byte the same writes those
    /// inline blocks made (see [`apply_placement`]); the one place a wrong LUT entry becomes
    /// silent-zero MoE output, so it lives in exactly one function now.
    fn record_placement(&mut self, id: BlockId, slot: u32, evicted: Option<u32>) {
        apply_placement(&mut self.lut_host, id, slot, evicted);
        self.lut_dirty = true;
    }

    /// [`Self::touch_staged`]'s DENSE-STREAMING twin: residency via the exact cyclic-sweep policy
    /// (`infr_core::pager::Pager::schedule` — dense layer order is deterministic, so every miss
    /// is known in advance and no LUT/readback machinery is involved) and the block's bytes given
    /// as SEGMENTS (a fused qkv/gate_up block keeps its component tensors' zero-copy mmap slices;
    /// materializing the concat would double the streamed model's host RAM). Returns
    /// `(slot, ring_bytes_consumed)` — 0 consumed on a hit; a miss memcpys the segments
    /// back-to-back into the ring at `ring_off` and records the ring→arena slot copy, exactly
    /// like `touch_staged` (same ring-region-lifetime contract). The segments' total may be up to
    /// `slot_bytes - 3` short of the slot (the stride is padded to the pool's block/word
    /// alignment); the pad tail is never read by a dispatch (every kernel read stays within the
    /// block's `numel`). The caller must have verified the current ring half fits `slot_bytes`
    /// BEFORE calling (a miss here always consumes a full slot stride of ring accounting).
    ///
    /// The host LUT mirror is kept coherent (eviction/insert) so a pager can't be silently
    /// half-adopted by a LUT-reading path later, but dense dispatch never reads it — the slot
    /// index returned here is baked into the dispatch's weight element offset instead.
    ///
    /// `host` is the pool's tier below, required exactly when `bytes` is [`DenseBytes::Host`]. That
    /// is the case that makes this three-tiered: a VRAM miss resolves against DRAM, which either
    /// hits (a memcpy out of its arena) or reads the model file into it first.
    pub fn schedule_staged(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        ring: &dyn Buffer,
        ring_off: usize,
        id: BlockId,
        bytes: &DenseBytes,
        host: Option<&HostPager>,
    ) -> Result<(u32, usize)> {
        let prof = pager_profile::active();
        let lookup_t0 = prof.then(std::time::Instant::now);
        let resolution = self.pager.schedule(id);
        if let Some(t0) = lookup_t0 {
            let (hit, evicted) = match resolution {
                Resolution::Hit { .. } => (true, false),
                Resolution::Miss { evicted, .. } => (false, evicted.is_some()),
            };
            pager_profile::record_gpu_cache_lookup(hit, evicted, t0.elapsed());
        }
        match resolution {
            Resolution::Hit { slot } => Ok((slot, 0)),
            Resolution::Miss { slot, evicted } => {
                let slot_bytes = self.slot_bytes;
                let fits = |total: usize| {
                    debug_assert!(
                        total <= slot_bytes,
                        "dense block bytes ({total}) exceed the pool's slot stride ({slot_bytes})"
                    );
                };
                let base = as_vk_buf(ring)?
                    .mapped_ptr()
                    .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
                let total = match bytes {
                    DenseBytes::Mmap(segments) => {
                        let total: usize = segments.iter().map(|s| expert_bytes(s).len()).sum();
                        fits(total);
                        let copy_t0 = prof.then(std::time::Instant::now);
                        let mut off = ring_off;
                        for s in segments {
                            let seg = expert_bytes(s);
                            par_copy_to_mapped(seg, unsafe { base.add(off) });
                            off += seg.len();
                        }
                        if let Some(t0) = copy_t0 {
                            let elapsed = t0.elapsed();
                            pager_profile::record_memcpy(total, elapsed);
                            pager_profile::record_mmap_fallback(total, elapsed);
                        }
                        total
                    }
                    DenseBytes::Host => {
                        let host = host.ok_or_else(|| {
                            be(format!(
                                "dense pager: block {id} has no host tier to read from"
                            ))
                        })?;
                        let n = host.block_bytes(id).ok_or_else(|| {
                            be(format!(
                                "dense pager: block {id} is unknown to the host tier"
                            ))
                        })?;
                        fits(n);
                        // Delivered STRAIGHT into the ring. `HostPager::fill` copies out of its
                        // arena on a hit and reads into a free slot while one remains, but once the
                        // arena is full it reads the block into this buffer directly — one copy on
                        // the streaming majority instead of two, which is the cost
                        // `docs/perf/results.md` measured the pin-then-memcpy shape paying.
                        //
                        // SAFETY: `[ring_off, ring_off + n)` is this caller's own region of the
                        // persistently-mapped ring — reserved by the cursor before this call, and
                        // not reused until the recording that reads it completes (the fn's ring
                        // contract). No other thread can hold a reference to it.
                        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(ring_off), n) };
                        host.fill(id, dst)?;
                        n
                    }
                };
                // Word-align the copy length (the ring pad bytes it may carry are never read —
                // see the fn doc); `total <= slot_bytes` and `slot_bytes % 4 == 0` keep it in
                // the slot.
                let (arena_idx, arena_offset) = self.slot_location(slot)?;
                rec.copy(
                    ring,
                    ring_off,
                    self.arenas[arena_idx].buffer.as_ref(),
                    arena_offset,
                    total.next_multiple_of(4),
                );
                if prof {
                    pager_profile::record_gpu_copy(total.next_multiple_of(4));
                }
                self.record_placement(id, slot, evicted);
                Ok((slot, self.slot_bytes))
            }
        }
    }

    /// Open a touch batch — see `infr_core::pager::Pager::begin_batch`. One batch = one
    /// (layer, role) residency resolution; blocks it touches are eviction-protected until the
    /// next batch opens.
    pub fn begin_batch(&mut self) {
        self.pager.begin_batch();
    }

    /// Ensure `id` is resident, uploading `bytes` (exactly `slot_bytes`) through `staging` if it's
    /// a miss. Updates the HOST lut mirror immediately; the device copy is deferred to
    /// [`flush_lut`](Self::flush_lut) so a caller resolving several ids for one batch (see
    /// `infr_core::pager`'s within-batch note, which applies here unchanged) pays for exactly one
    /// LUT upload per batch, not one per id.
    pub fn ensure_resident(
        &mut self,
        vk: &VulkanBackend,
        staging: &dyn Buffer,
        id: BlockId,
        bytes: &[u8],
    ) -> Result<u32> {
        debug_assert_eq!(
            bytes.len(),
            self.slot_bytes,
            "block byte size must match the arena's slot size"
        );
        let prof = pager_profile::active();
        let lookup_t0 = prof.then(std::time::Instant::now);
        let resolution = self.pager.touch(id);
        if let Some(t0) = lookup_t0 {
            let (hit, evicted) = match resolution {
                Resolution::Hit { .. } => (true, false),
                Resolution::Miss { evicted, .. } => (false, evicted.is_some()),
            };
            pager_profile::record_gpu_cache_lookup(hit, evicted, t0.elapsed());
        }
        match resolution {
            Resolution::Hit { slot } => Ok(slot),
            Resolution::Miss { slot, evicted } => {
                let upload_t0 = prof.then(std::time::Instant::now);
                vk.upload(staging, bytes)?;
                if let Some(t0) = upload_t0 {
                    pager_profile::record_memcpy(bytes.len(), t0.elapsed());
                }
                let sync_t0 = prof.then(std::time::Instant::now);
                let (arena_idx, arena_offset) = self.slot_location(slot)?;
                copy_into_slot(
                    vk,
                    staging,
                    self.arenas[arena_idx].buffer.as_ref(),
                    arena_offset,
                    self.slot_bytes,
                )?;
                if let Some(t0) = sync_t0 {
                    pager_profile::record_gpu_copy(self.slot_bytes);
                    pager_profile::record_paging_sync_wait(t0.elapsed());
                }
                self.record_placement(id, slot, evicted);
                Ok(slot)
            }
        }
    }

    /// Push the host LUT mirror to the device if anything changed since the last flush. Callers
    /// resolving a whole batch of ids must call this exactly once, AFTER every `ensure_resident`
    /// for that batch and BEFORE recording any dispatch that reads the LUT — the within-batch
    /// eviction-safety argument on `infr_core::pager::Pager` only holds if the LUT a dispatch
    /// reads reflects EVERY id that batch touched, not a partial prefix.
    pub fn flush_lut(&mut self, vk: &VulkanBackend) -> Result<()> {
        if self.lut_dirty {
            let addresses = self.lut_addresses()?;
            vk.upload(self.lut_dev.as_ref(), bytemuck::cast_slice(&addresses))?;
            self.lut_dirty = false;
        }
        Ok(())
    }
}

/// One independent host-side staging copy planned by the pager.
#[derive(Clone, Copy)]
struct StagingCopy {
    src: usize,
    dst: usize,
    len: usize,
}

/// Copy independent expert blocks with one rayon entry per staged layer/role. Parallelizing
/// *inside* each sub-MiB expert costs more scheduler time than it saves; batching experts exposes
/// tens to hundreds of naturally independent, coarse jobs at once.
fn run_staging_copies(copies: &[StagingCopy]) {
    use rayon::prelude::*;
    copies.par_iter().for_each(|job| unsafe {
        std::ptr::copy_nonoverlapping(job.src as *const u8, job.dst as *mut u8, job.len);
    });
}

/// Device-to-device copy of `len` bytes from `src[0..len]` into `dst[slot*len .. (slot+1)*len]` —
/// the pager's slot placement, which the shared `Backend::copy_buffer` can't express (it always
/// copies `[0, bytes)` on both sides). Internal to this crate: raw `ash` calls mirroring
/// `VulkanBackend::upload`'s device-copy branch exactly, just with a nonzero destination offset.
fn copy_into_slot(
    vk: &VulkanBackend,
    src: &dyn Buffer,
    dst: &dyn Buffer,
    dst_offset: usize,
    len: usize,
) -> Result<()> {
    let (s, d) = (as_vk_buf(src)?, as_vk_buf(dst)?);
    let (sb, db) = (s.buffer, d.buffer);
    let dst_offset = dst_offset as u64;
    let shared = Arc::clone(&vk.shared);
    vk.one_shot(move |cmd| unsafe {
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset,
            size: len as u64,
        };
        shared.device.cmd_copy_buffer(cmd, sb, db, &[region]);
    })
}

// ─── MoE expert-bank paging session (slice 2: wiring into the execution path) ─────────────────
//
// The pieces above are the block-agnostic host<->VRAM cache; everything below is the MoE-specific
// glue: one [`GpuPager`] POOL per logical uniform expert-byte size, a table mapping a
// bound weight BUFFER's identity to its offset in the unique CPU-only layer-major store, and the
// layer-granular Prefill interpretation of the same VRAM arena.
//
// Why pools remain separated by `slot_bytes` even when compatible roles merge: every
// block sharing an arena to have the SAME byte size (fixed slot offsets + a word-base LUT), and
// the GEMV/GEMM kernels additionally assume the layer's dtype when decoding a slot's bytes. Two
// shapes break a naive per-role pager:
//   - MIXED-dtype roles: unsloth-dynamic (UD) quants bump a SUBSET of layers' banks to a wider
//     format for quality (gemma-4-MoE: down = Q5_1 on 29 layers + Q8_0 on 1; DiffusionGemma:
//     down = Q5_0/Q8_0 16/14; Qwen3.6-UD: down mixes Q4_K/Q6_K). Slot sizes differ per dtype, so
//     one arena can't hold both — but a pool PER byte-size can: each layer registers into the
//     pool matching its own per-expert byte size, and a dispatch only ever reads ids of ONE
//     layer (whose dtype it knows statically from the graph), so blocks of different dtypes that
//     happen to share a byte size may even share a pool safely.
//   - FUSED gate_up banks (gemma-4 MoE / DiffusionGemma `ffn_gate_up_exps`): a fused expert is
//     just a BIGGER uniform block ([ne, 2*n_ff_exp] instead of [ne, n_ff_exp]) — it pages under
//     `Role::Gate` with its own slot size, and the model simply has no `Role::Up` pool.
// Every pool shares the same GLOBAL block-id space (`layer_index * n_expert + local_id`), so the
// paged kernels' `lut[layer_base + expert]` hop is unchanged — a pool's LUT just holds
// NOT_RESIDENT for the layers that live in other pools (they are never asked for).
//
// Design note (see the task doc): `Op::MoeFfn` carries NO `paged` flag. A paged layer's graph is
// byte-for-byte the same shape as a resident one (same tensor roles, same op) — only the ACTUAL
// buffer bound at `gate_exps`/`up_exps`/`down_exps` differs (a tiny placeholder vs the full
// upload). Threading a per-layer paging flag through `generate_dense_backend` (~20 parameters, 16
// call sites shared by CPU/Vulkan/Metal) to recompute at every graph-build call is a much bigger,
// riskier diff than keying off the buffer ACTUALLY bound at execute time — which the adapter
// already has in hand via `Bindings`. So the placement decision lives entirely on this side: the
// seam registers each paged layer's source bytes once at weight-load time, keyed by the stable
// identity of the (tiny, otherwise-unread) placeholder buffer it bound in place of a real upload;
// `execute_static` looks up that identity when it meets a `MoeFfn` op, and only diverts to the
// segmented paged path on a hit. CPU and Metal never call any of this — zero changes there.
use std::sync::Mutex;

/// One paged expert role. A FUSED gate_up bank registers under `Gate` (see the module-section doc
/// above); a fused model simply has no `Up` sources. Roles with mixed per-expert byte sizes
/// across layers span several pools — the (role, slot_bytes) pair, not the role alone, names a
/// pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Gate,
    Up,
    Down,
}

impl Role {
    fn index(self) -> usize {
        match self {
            Role::Gate => 0,
            Role::Up => 1,
            Role::Down => 2,
        }
    }

    fn trace_name(self) -> &'static str {
        match self {
            Role::Gate => "gate",
            Role::Up => "up",
            Role::Down => "down",
        }
    }
}

const TRACE_NO_EVICTION: u32 = u32::MAX;

/// One compact hot-path record. Human-readable CSV formatting is deliberately deferred until the
/// request completes: a 2K Decode is millions of expert touches, so synchronous text output here
/// would measure the filesystem rather than the pager.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PagerTraceRecord {
    call: u32,
    pool: u32,
    layer: u32,
    expert: u32,
    block_id: u32,
    bytes: u32,
    evicted: u32,
    role: Role,
    gpu_hit: bool,
}

struct PagerTrace {
    path: PathBuf,
    calls: u32,
    records: Vec<PagerTraceRecord>,
}

impl PagerTrace {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            calls: 0,
            records: Vec::with_capacity(1 << 20),
        }
    }

    fn begin_call(&mut self) -> u32 {
        let call = self.calls;
        self.calls = self.calls.saturating_add(1);
        call
    }

    fn write_csv(&self, out: &mut dyn Write) -> std::io::Result<()> {
        writeln!(
            out,
            "seq,call,pool,role,layer,expert,block_id,bytes,gpu_hit,evicted"
        )?;
        for (seq, record) in self.records.iter().enumerate() {
            write!(
                out,
                "{seq},{},{},{},{},{},{},{},{}",
                record.call,
                record.pool,
                record.role.trace_name(),
                record.layer,
                record.expert,
                record.block_id,
                record.bytes,
                u8::from(record.gpu_hit),
            )?;
            if record.evicted != TRACE_NO_EVICTION {
                write!(out, ",{}", record.evicted)?;
            } else {
                write!(out, ",")?;
            }
            writeln!(out)?;
        }
        Ok(())
    }

    fn flush(&self) -> std::io::Result<()> {
        let file = File::create(&self.path)?;
        let mut out = BufWriter::with_capacity(4 << 20, file);
        self.write_csv(&mut out)?;
        out.flush()
    }
}

/// Stable identity of a bound `&dyn Buffer` — a thin-pointer cast of the trait object's data
/// pointer, which Box/heap allocation guarantees stable for the buffer's whole lifetime (the
/// model's `SeamWeights::wbufs` never reallocates the Boxes themselves once loaded, only the Vec
/// that briefly held them during construction). Used to recognize "the SAME placeholder buffer
/// bound at this TensorId, across however many differently-shaped Graphs reuse it" without
/// depending on `TensorId` staying numerically stable across graphs (it doesn't — see the module
/// doc's design note).
pub fn buffer_identity(b: &dyn Buffer) -> usize {
    std::ptr::from_ref(b) as *const () as usize
}

/// One expert/segment source's bytes. `Arc<T>` itself implements `AsRef<T>`, so a bare
/// `arc.as_ref()` would resolve to THAT (returning the fat `&(dyn AsRef<[u8]> + Send + Sync)`)
/// instead of the inner `AsRef<[u8]>::as_ref` every caller needs — force the deref-to-trait-object
/// FIRST so only the trait object's own impl is a candidate. Factored so every call site shares
/// this one guarded deref (a copy that omits it compiles but resolves wrong).
fn expert_bytes(arc: &Arc<dyn AsRef<[u8]> + Send + Sync>) -> &[u8] {
    let inner: &(dyn AsRef<[u8]> + Send + Sync) = &**arc;
    inner.as_ref()
}

/// The shared `hits/misses/evictions/hit_rate` fragment of both sessions' `paging.stats` lines
/// (each session prepends its own label + slot size and appends its own slot-count suffix).
fn stats_suffix(s: &PagerStats) -> String {
    format!(
        "hits={} misses={} evictions={} hit_rate={:.3}",
        s.hits,
        s.misses,
        s.evictions,
        s.hit_rate(),
    )
}

/// Load-time description of one paged layer's per-role expert bank. In full-RAM mode `register`
/// reads its file descriptor directly into the session's CPU-only layer-major store. In
/// bounded-RAM mode the seam registers the individual block descriptors after fixed GPU uploads
/// and before calling `register` here.
pub struct ExpertSource {
    pub bank: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub stride_bytes: usize,
    /// This layer's offset into the role's shared LUT/arena block-id space
    /// (`layer_index * n_expert`) — turns a per-layer LOCAL expert id (what the router/top-k
    /// produces, `0..n_expert`) into a GLOBAL `BlockId` unique across every paged layer of this
    /// role, so one `Pager`/LUT can hold experts from many layers at once.
    pub layer_base: u32,
    /// Byte offset assigned by the seam's layer-major permanent host-store plan.
    pub host_offset: usize,
    /// Exact file descriptor of this whole role bank. The full store reads it directly rather than
    /// faulting GGUF mmap pages; bounded mode validates it against the per-expert descriptors used
    /// to assemble Prefill banks from RAM plus SSD misses.
    pub file: Option<BlockDesc>,
}

/// Runtime metadata for one registered bank. `host_chunk` names the permanent full-RAM source;
/// `None` selects the bounded inclusive RAM/SSD tier through `block_base` and `stride_bytes`.
#[derive(Clone, Debug)]
struct RegisteredExpertSource {
    stride_bytes: usize,
    layer_base: u32,
    block_base: u32,
    host_chunk: Option<usize>,
    host_offset: usize,
    bank_bytes: usize,
}

struct HostStoreChunk {
    base_offset: usize,
    /// Ordinary CPU-owned memory. It has no VkBuffer, device address, GPU VA, shared-VRAM
    /// accounting, or second staging allocation. Chunks only avoid one enormous virtual address
    /// reservation; together they are the sole owned copy of the complete expert payload.
    bytes: Arc<AlignedHostBuffer>,
}

impl HostStoreChunk {
    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn range(&self, offset: usize, len: usize) -> Option<&[u8]> {
        (offset.checked_add(len)? <= self.bytes.len())
            .then(|| unsafe { self.bytes.slice(offset, len) })
    }

    fn read_block(&self, offset: usize, desc: &BlockDesc, io: &dyn BlockIo) -> Result<()> {
        let len = desc.nbytes();
        let dst_end = offset
            .checked_add(len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| be("host-store file-read range out of bounds"))?;
        debug_assert_eq!(dst_end - offset, len);
        // Registration is single-threaded before graph construction, and the seam assigns every
        // expert bank a disjoint destination range. Reading directly into that final range avoids
        // faulting the same bank through GGUF mmap while a second anonymous copy is being built.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.bytes.as_ptr().add(offset), len) };
        io.read_block(desc, dst)
    }
}

/// One already-resolved pager promotion batch. LRU/LUT state is committed before this is returned;
/// the caller must either record its copies in the ambient command stream or complete them
/// explicitly when no recorder exists.
#[must_use = "pager promotions must be recorded or explicitly completed"]
pub struct PreparedHostPush {
    requested: usize,
    bytes: usize,
    transfer: PreparedTransfer,
}

impl PreparedHostPush {
    pub(crate) fn background_compatible(&self) -> bool {
        self.transfer.background_compatible()
    }

    pub(crate) fn record(self, rec: &crate::Recorder<'_>) -> Result<usize> {
        self.transfer.record(rec)?;
        Ok(self.requested)
    }

    pub(crate) fn complete_without_recorder<E: TransferExecutor>(
        self,
        executor: &E,
    ) -> Result<usize> {
        self.transfer.complete_now(executor)?;
        Ok(self.requested)
    }

    pub(crate) fn submit_background(
        self,
        executor: &BackgroundTransferExecutor,
    ) -> Result<Option<u64>> {
        self.transfer.submit_background(executor)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Source tier for one complete predicted logical expert after filtering role blocks already in
/// VRAM. Classification is read-only; only the `Ram` arm may proceed to GPU admission.
pub(crate) enum ExpertPrefetchSource {
    Resident,
    Ram { bytes: usize },
    Loading,
    Ssd(PreparedHostPrefetch),
}

/// One best-effort SSD-to-RAM job. A job may contain Gate/Up/Down blocks from different size
/// classes, but represents only one predicted logical expert.
pub(crate) struct PreparedHostPrefetch {
    blocks: Vec<(Arc<InclusiveHostCache>, BlockId)>,
}

impl PreparedHostPrefetch {
    pub(crate) fn execute(self) -> Result<usize> {
        use rayon::prelude::*;

        let outcomes: Vec<Result<bool>> = self
            .blocks
            .into_par_iter()
            .map(|(cache, id)| cache.prefetch_cold(id))
            .collect();
        let mut loaded = 0usize;
        for outcome in outcomes {
            loaded += usize::from(outcome?);
        }
        Ok(loaded)
    }
}

/// One logical arena pool: every block in it shares `slot_bytes`. Compatible Gate/Up/Down banks
/// use this one global Pager/LRU/free-list; role is source/dispatch metadata, never cache identity.
struct Pool {
    slot_bytes: usize,
    pager: GpuPager,
    /// Minimum enabled residency needed to resolve one widest dispatch batch without evicting a
    /// block that the same batch has already placed.
    min_enabled_slots: usize,
    /// Present only in bounded-RAM / SSD mode. GPU-resident blocks remain pinned shadows here
    /// when capacity permits; otherwise Decode sources the permanent full host store.
    host: Option<Arc<InclusiveHostCache>>,
    /// Disabled physical VRAM slot used as the next promotion destination. It rotates with the
    /// evicted slot after every full-cache miss.
    exchange_slot: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoeArenaMode {
    DecodeLru,
    PrefillLayer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefillBankSpan {
    allocation: usize,
    first_expert: usize,
    experts: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefillBankPayload {
    allocation: usize,
    first_expert: usize,
    experts: usize,
    source_offset: usize,
    bytes: usize,
}

/// Pack a layer's actual expert stride into the lane's capacity spans. A lane can alternate
/// quantization formats; its reserved unit is the largest expert, not the current layer's stride.
/// Each expert remains contiguous, and unused capacity is at the end of each span.
fn prefill_bank_payloads(
    spans: &[PrefillBankSpan],
    stride: usize,
    experts: usize,
) -> Result<Vec<PrefillBankPayload>> {
    if stride == 0 || experts == 0 {
        return Err(be("Prefill bank needs a nonzero expert stride and count"));
    }
    let mut next = 0usize;
    let mut payloads = Vec::with_capacity(spans.len());
    for span in spans {
        if next == experts {
            break;
        }
        if span.first_expert != next || span.experts == 0 {
            return Err(be(
                "Prefill bank spans do not cover consecutive whole experts",
            ));
        }
        let count = span.experts.min(experts - next);
        let source_offset = next
            .checked_mul(stride)
            .ok_or_else(|| be("Prefill bank source offset overflow"))?;
        let bytes = count
            .checked_mul(stride)
            .ok_or_else(|| be("Prefill bank payload size overflow"))?;
        payloads.push(PrefillBankPayload {
            allocation: span.allocation,
            first_expert: next,
            experts: count,
            source_offset,
            bytes,
        });
        next = next
            .checked_add(count)
            .ok_or_else(|| be("Prefill bank expert count overflow"))?;
    }
    if next != experts {
        return Err(be("Prefill bank spans cannot hold every expert"));
    }
    Ok(payloads)
}

#[derive(Clone, Debug)]
struct PrefillPlacement {
    /// Whole-expert runs in the session's lease table. The existing paged kernels read each
    /// expert's absolute address from the LUT, so a bank need not share one physical base.
    spans: Arc<[PrefillBankSpan]>,
    /// Dynamic whole-layer streaming lane. Every Prefill layer is streamed; there is no resident
    /// subset competing with the ring. A complete lane may use several shards; this index is
    /// global across all pools.
    lane: usize,
    layer_base: u32,
}

#[derive(Debug)]
struct PrefillLayerPlacement {
    layer_base: u32,
    banks: Vec<usize>,
}

/// Fully resolved transfer job for one Prefill layer. The frozen session plan reports whether it
/// can run on the dedicated host producer; other endpoints use the synchronous executor without
/// exposing their physical route to the pager or scheduler.
pub(crate) struct PrefillCopyJob {
    buf_id: usize,
    transfer_plan: Arc<SessionTransferPlan>,
    copies: Vec<PrefillCopy>,
    /// Keep ownership, not only the physical buffer, until every upload has completed. A phase
    /// transition must not recycle these ranges while a detached producer still writes them.
    _allocations: Vec<Arc<UnifiedAllocationHandle>>,
}

enum PrefillCopy {
    Memory {
        bank: usize,
        src: usize,
        len: usize,
        target: DeviceTransferTarget,
        _owner: Arc<AlignedHostBuffer>,
    },
    Tiered {
        bank: usize,
        host: Arc<InclusiveHostCache>,
        block_base: BlockId,
        n_blocks: usize,
        block_bytes: usize,
        target: DeviceTransferTarget,
    },
}

impl PrefillCopy {
    fn bank(&self) -> usize {
        match self {
            Self::Memory { bank, .. } | Self::Tiered { bank, .. } => *bank,
        }
    }
}

impl PrefillCopyJob {
    pub(crate) fn buf_id(&self) -> usize {
        self.buf_id
    }

    pub(crate) fn has_copies(&self) -> bool {
        !self.copies.is_empty()
    }

    pub(crate) fn transfer_bytes(&self) -> usize {
        self.copies
            .iter()
            .map(|copy| match copy {
                PrefillCopy::Memory { len, .. } => *len,
                PrefillCopy::Tiered {
                    n_blocks,
                    block_bytes,
                    ..
                } => n_blocks * block_bytes,
            })
            .sum()
    }

    /// No host payload writes: all source ranges are already imported for this device.
    pub(crate) fn gpu_sources_ready(&self) -> bool {
        self.copies.iter().all(|copy| match copy {
            PrefillCopy::Memory { src, len, .. } => {
                let bytes = unsafe { std::slice::from_raw_parts(*src as *const u8, *len) };
                self.transfer_plan.source_is_imported(bytes)
            }
            PrefillCopy::Tiered { .. } => false,
        })
    }

    pub(crate) fn record_ordered<E: TransferExecutor>(
        self,
        _executor: &E,
        rec: &crate::Recorder<'_>,
    ) -> Result<()> {
        if !self.gpu_sources_ready() {
            return Err(be("Prefill GPU copy requires imported source ranges"));
        }
        let mut transfer = PreparedTransfer::default();
        for copy in &self.copies {
            let PrefillCopy::Memory {
                src, len, target, ..
            } = copy
            else {
                return Err(be("Prefill GPU source is not imported"));
            };
            let bytes = unsafe { std::slice::from_raw_parts(*src as *const u8, *len) };
            if !self
                .transfer_plan
                .prepare_imported_only(bytes, target, &mut transfer)
            {
                return Err(be(
                    "Prefill import changed before recording; no payload was written",
                ));
            }
        }
        transfer.record_ordered(rec)
    }

    pub(crate) fn can_run_on_host_worker(&self) -> bool {
        self.copies.iter().all(|copy| match copy {
            PrefillCopy::Memory { target, .. } | PrefillCopy::Tiered { target, .. } => {
                self.transfer_plan.supports_host_worker(target)
            }
        })
    }

    pub(crate) fn execute_on_host_worker(self) -> Result<()> {
        if !self.can_run_on_host_worker() {
            return Err(be("Prefill transfer cannot run on the host worker"));
        }
        for copy in self.copies {
            match copy {
                PrefillCopy::Memory {
                    src,
                    len,
                    target,
                    _owner,
                    ..
                } => {
                    let src = unsafe { std::slice::from_raw_parts(src as *const u8, len) };
                    self.transfer_plan.copy_on_host_worker(src, &target)?;
                }
                PrefillCopy::Tiered {
                    host,
                    block_base,
                    n_blocks,
                    block_bytes,
                    target,
                    ..
                } => {
                    let len = n_blocks
                        .checked_mul(block_bytes)
                        .ok_or_else(|| be("moe pager: tiered Prefill bank byte size overflow"))?;
                    if len != target.len() {
                        return Err(be("moe pager: tiered Prefill target size mismatch"));
                    }
                    self.transfer_plan.fill_on_host_worker(&target, |bytes| {
                        host.materialize_stream(block_base, n_blocks, block_bytes, bytes)
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Use the existing session transfer plan on the transfer-only queue. Imported host ranges
    /// become DMA copies, while sources outside those ranges keep the mapped-ReBAR CPU fallback
    /// selected by `prepare_upload`. Tiered SSD/RAM materialization is likewise filled directly
    /// because it has no stable imported source buffer.
    pub(crate) fn execute_on_background(
        self,
        executor: &BackgroundTransferExecutor,
    ) -> Result<Option<u64>> {
        // Imported sources need no extra payload. Otherwise retain the synchronous path's
        // one-bank staging bound, instead of allocating a whole layer of temporary RAM.
        let needs_staging = self.copies.iter().any(|copy| match copy {
            PrefillCopy::Memory {
                src, len, target, ..
            } => {
                let src = unsafe { std::slice::from_raw_parts(*src as *const u8, *len) };
                self.transfer_plan.upload_needs_staging(src, target)
            }
            PrefillCopy::Tiered { target, .. } => target.mapped_ptr().is_none(),
        });
        if !needs_staging {
            return self.execute_background_batch(executor, &self.copies);
        }
        let mut last = None;
        for copies in self
            .copies
            .chunk_by(|left, right| left.bank() == right.bank())
        {
            last = self.execute_background_batch(executor, copies)?.or(last);
        }
        Ok(last)
    }

    fn execute_background_batch(
        &self,
        executor: &BackgroundTransferExecutor,
        copies: &[PrefillCopy],
    ) -> Result<Option<u64>> {
        let prepared = match self.prepare_background_batch(executor, copies) {
            Ok(prepared) => prepared,
            Err(error) if crate::transfer::background_staging_pressure(&error) => {
                // Preparation has not submitted anything. Its partial staging owners have
                // dropped, and this lane is still exclusively held by the upload job.
                tracing::warn!(%error, "Prefill staging bank exceeded driver headroom; retrying bounded chunks");
                return self.execute_background_bounded(executor, copies);
            }
            Err(error) => return Err(error),
        };
        Self::finish_background_batch(executor, prepared)
    }

    fn prepare_background_batch(
        &self,
        executor: &BackgroundTransferExecutor,
        copies: &[PrefillCopy],
    ) -> Result<PreparedTransfer> {
        let mut prepared = PreparedTransfer::default();
        self.prepare_memory_copies(executor, copies, &mut prepared)?;
        for copy in copies {
            match copy {
                PrefillCopy::Memory { .. } => {}
                PrefillCopy::Tiered {
                    host,
                    block_base,
                    n_blocks,
                    block_bytes,
                    target,
                    ..
                } => {
                    let len = n_blocks
                        .checked_mul(*block_bytes)
                        .ok_or_else(|| be("moe pager: tiered Prefill bank byte size overflow"))?;
                    if len != target.len() {
                        return Err(be("moe pager: tiered Prefill target size mismatch"));
                    }
                    self.transfer_plan.prepare_fill(
                        executor,
                        target,
                        |bytes| {
                            host.materialize_stream(*block_base, *n_blocks, *block_bytes, bytes)
                        },
                        &mut prepared,
                    )?;
                }
            }
        }
        Ok(prepared)
    }

    fn finish_background_batch(
        executor: &BackgroundTransferExecutor,
        prepared: PreparedTransfer,
    ) -> Result<Option<u64>> {
        let value = prepared.submit_background(executor)?;
        if let Some(value) = value {
            executor.wait(value)?;
        }
        Ok(value)
    }

    fn execute_background_bounded(
        &self,
        executor: &BackgroundTransferExecutor,
        copies: &[PrefillCopy],
    ) -> Result<Option<u64>> {
        let mut last = None;
        for copy in copies {
            let (units, stride, target) = match copy {
                PrefillCopy::Memory { len, target, .. } => (*len / 4, 4, target),
                PrefillCopy::Tiered {
                    n_blocks,
                    block_bytes,
                    target,
                    ..
                } => (*n_blocks, *block_bytes, target),
            };
            if units == 0 || stride == 0 || units.checked_mul(stride) != Some(target.len()) {
                return Err(be("bounded Prefill upload has invalid unit geometry"));
            }
            let mut chunk_units = ((32 * 1024 * 1024) / stride).max(1);
            let mut done = 0;
            while done < units {
                let count = chunk_units.min(units - done);
                let offset = done * stride;
                let bytes = count * stride;
                let target = target.subtarget(offset, bytes)?;
                let mut prepared = PreparedTransfer::default();
                let prepare = match copy {
                    PrefillCopy::Memory { src, .. } => {
                        let source = unsafe {
                            std::slice::from_raw_parts((*src as *const u8).add(offset), bytes)
                        };
                        self.transfer_plan
                            .prepare_upload(executor, source, &target, &mut prepared)
                    }
                    PrefillCopy::Tiered {
                        host,
                        block_base,
                        block_bytes,
                        ..
                    } => {
                        let first = u32::try_from(done)
                            .ok()
                            .and_then(|offset| block_base.checked_add(offset))
                            .ok_or_else(|| be("bounded Prefill block id overflow"))?;
                        self.transfer_plan.prepare_fill(
                            executor,
                            &target,
                            |bytes| host.materialize_stream(first, count, *block_bytes, bytes),
                            &mut prepared,
                        )
                    }
                };
                match prepare {
                    Ok(()) => {
                        // Waiting retires this chunk's staging before the next allocation.
                        // A submitted/failed copy is never retried. Publication remains once
                        // per complete bank in the caller, including partially mapped sources.
                        last = Self::finish_background_batch(executor, prepared)?.or(last);
                        done += count;
                    }
                    Err(error)
                        if crate::transfer::background_staging_pressure(&error) && count > 1 =>
                    {
                        chunk_units = (count / 2).max(1);
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(last)
    }

    pub(crate) fn execute<E: TransferExecutor>(self, executor: &E) -> Result<()> {
        // Nonmapped devices stage at most one logical bank, as before segmentation. All of
        // that bank's spans share one completion; fragmentation never adds a wait per span.
        for copies in self
            .copies
            .chunk_by(|left, right| left.bank() == right.bank())
        {
            let mut prepared = PreparedTransfer::default();
            self.prepare_memory_copies(executor, copies, &mut prepared)?;
            for copy in copies {
                if let PrefillCopy::Tiered {
                    host,
                    block_base,
                    n_blocks,
                    block_bytes,
                    target,
                    ..
                } = copy
                {
                    let len = n_blocks
                        .checked_mul(*block_bytes)
                        .ok_or_else(|| be("moe pager: tiered Prefill bank byte size overflow"))?;
                    if len != target.len() {
                        return Err(be("moe pager: tiered Prefill target size mismatch"));
                    }
                    self.transfer_plan.prepare_fill(
                        executor,
                        target,
                        |bytes| {
                            host.materialize_stream(*block_base, *n_blocks, *block_bytes, bytes)
                        },
                        &mut prepared,
                    )?;
                }
            }
            prepared.complete_now(executor)?;
        }
        Ok(())
    }

    fn prepare_memory_copies<E: TransferExecutor>(
        &self,
        executor: &E,
        copies: &[PrefillCopy],
        prepared: &mut PreparedTransfer,
    ) -> Result<()> {
        let uploads = copies.iter().filter_map(|copy| match copy {
            PrefillCopy::Memory {
                src, len, target, ..
            } => {
                let bytes = unsafe { std::slice::from_raw_parts(*src as *const u8, *len) };
                Some((bytes, target))
            }
            PrefillCopy::Tiered { .. } => None,
        });
        self.transfer_plan
            .prepare_upload_batch(executor, uploads, prepared)
    }
}

const PREFILL_BANK_ALIGN: usize = 256;

#[inline]
fn prefill_align(bytes: usize) -> usize {
    bytes.next_multiple_of(PREFILL_BANK_ALIGN)
}

fn prefill_lane_bytes(lanes: &[Vec<usize>]) -> Option<u64> {
    lanes
        .iter()
        .flatten()
        .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes as u64))
}

fn prefill_replacement_index(
    current: usize,
    layer_count: usize,
    lanes: usize,
    next_chunk: bool,
) -> Option<usize> {
    if lanes == 0 {
        return None;
    }
    let next = current.checked_add(lanes)?;
    if next < layer_count {
        return Some(next);
    }
    next_chunk.then_some(current % lanes)
}

fn loan_preserves_pool_floor(enabled: usize, loaned: usize, floor: usize) -> bool {
    enabled
        .checked_sub(loaned)
        .is_some_and(|remaining| remaining >= floor)
}

/// Choose the same resident fraction from every registered expert layer. The midpoint samples
/// span each layer's full block-id range, so a partial budget is neither a prefix of layers nor a
/// prefix of experts/roles within every layer.
fn proportional_layer_preload(layers: &BTreeMap<u32, Vec<BlockId>>, limit: usize) -> Vec<BlockId> {
    let ordered: Vec<_> = layers
        .iter()
        .filter(|(_, blocks)| !blocks.is_empty())
        .collect();
    let total: usize = ordered.iter().map(|(_, blocks)| blocks.len()).sum();
    let target = limit.min(total);
    if target == 0 {
        return Vec::new();
    }

    let mut quotas = Vec::with_capacity(ordered.len());
    let mut assigned = 0usize;
    for (layer, blocks) in &ordered {
        let scaled = target as u128 * blocks.len() as u128;
        let quota = (scaled / total as u128) as usize;
        let remainder = (scaled % total as u128) as usize;
        quotas.push((**layer, quota, remainder));
        assigned += quota;
    }
    let mut by_remainder: Vec<usize> = (0..quotas.len()).collect();
    by_remainder.sort_unstable_by_key(|&i| (std::cmp::Reverse(quotas[i].2), quotas[i].0));
    for &i in by_remainder.iter().take(target - assigned) {
        quotas[i].1 += 1;
    }

    let mut out = Vec::with_capacity(target);
    for ((_, blocks), (_, take, _)) in ordered.into_iter().zip(quotas) {
        for sample in 0..take {
            let idx =
                (((2 * sample + 1) as u128 * blocks.len() as u128) / (2 * take) as u128) as usize;
            out.push(blocks[idx]);
        }
    }
    debug_assert_eq!(out.len(), target);
    out
}

/// One model's whole paged-MoE session: uniform-size logical arena pools plus the permanent
/// CPU-only layer-major source. Lives on the `VulkanBackend` HANDLE
/// (NOT `VulkanShared` — the session's buffers hold `Arc<VulkanShared>` clones, and parking it on
/// the shared state made an Arc cycle that leaked the device's whole VRAM footprint until process
/// exit; see the `moe_pager` field doc in lib.rs) for as long as the backend that loaded the
/// paged model lives (`VulkanBackend::init_moe_pager`); `None` for every non-paged model — zero
/// cost, zero behavior change on the common (fits-in-VRAM) path.
pub struct MoePagerSession {
    /// Device-local buffers held only while weights, KV and recurrent state are allocated. The
    /// cache plan excludes these bytes, so physically reserving them prevents weight-arena packing
    /// tails from consuming the runtime workspace before the first forward.
    load_reservation: Vec<Box<dyn Buffer>>,
    pools: Vec<Pool>,
    unified_pool: Arc<UnifiedVramPool>,
    /// Last topology observed by the cheap Decode restoration check. A matching generation is
    /// one atomic load and no scan; module allocation/drop changes it.
    unified_generation: u64,
    role_stride: usize,
    /// The only owned host copy of all paged MoE weights. Plain CPU memory, deliberately not a
    /// Vulkan buffer: the full payload cannot be counted or accessed as shared/virtual VRAM.
    host_store: Vec<HostStoreChunk>,
    /// Bounded RAM/SSD owner. Size classes retain independent LRUs, while this object freezes their
    /// shared budget and lifetime for the model session. `None` selects the full host store above.
    _host_tier: Option<Arc<InclusiveHostTier>>,
    /// File reader used only to populate the permanent full-RAM store. Keeping this separate from
    /// the GGUF mapping prevents Windows from making both the mapped source pages and the final
    /// anonymous Host Store resident during load.
    host_store_io: Option<Arc<dyn BlockIo>>,
    /// Frozen host-to-device routes for this session. The pager submits opaque source/target
    /// requests through it and never branches on mapped memory, host import or staging details.
    transfer_plan: Arc<SessionTransferPlan>,
    /// Session-fixed scheduling property for the existing Prefill producer. It is derived from
    /// the transfer endpoints once during model setup, before any layer can enter the pipeline.
    prefill_uploader_ready: bool,
    /// Host allocations registered with the transport backend after the unified arena and fixed
    /// weights have claimed their device-visible address space. The pager does not know whether a
    /// source becomes imported, directly copied or staged.
    pending_transfer_sources: Vec<(Arc<AlignedHostBuffer>, usize)>,
    /// `buffer_identity(placeholder)` -> (role, pool index, this layer's expert source), for
    /// every PAGED `_exps` tensor. A non-paged layer's gate/up/down buffer is never registered
    /// here — the adapter's lookup simply misses and falls through to the ordinary
    /// resident-weight path.
    sources: HashMap<usize, (Role, usize, RegisteredExpertSource)>,
    /// LUT tape: an append-only run of frozen per-(layer, role) LUT windows (`n_expert` u64 device
    /// addresses each, written as uvec2 by [`Self::lut_window`]). Dispatches read the final expert
    /// base address directly, so one logical pool can span unrelated physical allocations.
    /// instead of the live pool LUT, so host-side staging for LATER layers can keep mutating the
    /// mirror while EARLIER layers' recorded-but-in-flight dispatches still read a consistent
    /// view — the in-flight-LUT rule that a single mutable device LUT cannot satisfy once
    /// several layers record into one submission. The cursor is the adapter's (reset only after
    /// a full drain).
    tape: Arc<dyn Buffer>,
    tape_words: usize,
    /// Physical Decode slots named by LUT windows in the current, not-yet-drained command stream.
    /// Unified runtime claims may retire other Expert filler, but moving one of these slots would
    /// leave the immutable tape address pointing at its former contents.
    frozen_lut_slots: HashSet<ExpertSlotId>,
    resident_lut_cache: Option<ResidentLutCache>,
    /// Authoritative Decode metadata survives command chunks and token boundaries. CPU cache
    /// mutation requires an explicit drained handoff from this owner.
    pub(crate) gpu_decode_owner: Option<Arc<GpuCopyBuffers>>,
    print_stats: bool,
    trace: Option<PagerTrace>,
    /// Physical interpretation of every pool arena. Prefill owns complete layer banks addressed
    /// by an expert LUT; Decode restores the ordinary expert-LRU interpretation.
    mode: MoeArenaMode,
    /// Complete layer currently occupying each dynamic Prefill lane. Layer-major Prefill invokes
    /// the same layer once per microbatch chunk; those later chunks reuse the first upload.
    prefill_lane_layer: Vec<Option<u32>>,
    /// Requested lane count from model topology (current + its longest recurrent run). The
    /// physical pool geometry and Expert-cache occupancy may cap it lower.
    prefill_target_lanes: usize,
    /// Expert-cache occupancy selected after reserving the active Prefill chunk's runtime memory.
    /// The physical pools also contain that runtime reserve so Decode can use it while idle, but a
    /// whole-layer ring must not protect those bytes from runtime loans.
    prefill_cache_bytes: u64,
    /// Per registered bank, its whole-layer placement inside the streaming ring. Decode ignores
    /// this map and restores every expert slot to the existing global LRU.
    prefill_placement: HashMap<usize, PrefillPlacement>,
    prefill_layers: Vec<PrefillLayerPlacement>,
    prefill_loaded: HashSet<usize>,
    /// Physical lane-bank span leases. All layers assigned to one lane/bank reuse its spans;
    /// producer jobs retain the same leases until their uploads complete.
    prefill_allocations: Vec<Arc<UnifiedAllocationHandle>>,
}

#[path = "pager_gpu_copy.rs"]
mod gpu_copy;
#[path = "pager_gpu_owner.rs"]
mod gpu_owner;
#[cfg(test)]
pub(crate) use gpu_copy::completed_copies;
pub(crate) use gpu_copy::GpuCopyBuffers;
pub(crate) use gpu_owner::seed as owned_seed;
pub(crate) use gpu_owner::OwnedHostLease;

struct ResidentLutCache {
    addresses: Vec<Vec<u64>>,
    frozen: Vec<Vec<u8>>,
}

/// One size pool's spec in [`MoePagerLayout`]: slot counts are INDEPENDENT per pool. Each pool's arena
/// is a `bufferDeviceAddress` buffer (`48ad9c1`) addressed by 64-bit pointer — no per-arena
/// `maxStorageBufferRange` ceiling — but per-pool sizing
/// still matters because of unequal per-expert sizes (Scout: gate/up 12.9 MiB, down 16.8 MiB): a
/// shared slot count is dragged down to fit the LARGEST pool's per-slot bytes within the VRAM
/// budget and strands budget the smaller pools could have used as real hit rate (Scout: uniform
/// 238 slots everywhere left ~5.6 GiB of a 17.7 GiB budget unused; per-pool sizing gives gate/up 312
/// each). Each pool has its own LRU/LUT and `push_role_cpu` resolves pools independently, so
/// unequal counts are correctness-neutral — a pool with fewer slots just misses more often. Computed by
/// the caller (budget-driven count, then per-pool split — see `seam::mod`'s placement policy).
pub struct MoePoolSpec {
    pub slot_bytes: usize,
    pub n_slots: usize,
    /// Runtime loans may consume surplus slots, but must preserve this planner-derived batch floor.
    pub min_enabled_slots: usize,
}

/// One chunk of the unique permanent CPU store. Chunks are split only at complete layer boundaries
/// to avoid one enormous host allocation without ever splitting a Prefill layer push.
pub struct MoeHostChunkSpec {
    pub base_offset: usize,
    pub bytes: usize,
}

/// Fixed layout for [`MoePagerSession::new`]. The seam creates it after resident/fixed allocations,
/// then registers every weight placeholder before graph construction. Thus arena sizing uses the
/// measured steady-state remainder while `Backend::moe_paged` and the source directory are still
/// complete before the adapter can execute anything.
pub struct MoePagerLayout {
    /// Runtime workspace to hold physically until cold session initialization has completed. The
    /// separate weight-packing margin must remain free for the real BDA block tails to consume.
    pub load_reserve_bytes: u64,
    /// Total distinct experts nameable per pool's LUT = `n_paged_layers * n_expert` — the GLOBAL
    /// id space every pool shares (a pool only ever resolves ids of the layers registered into
    /// it; other layers' entries stay `NOT_RESIDENT`).
    pub n_blocks: usize,
    pub pools: Vec<MoePoolSpec>,
    /// One bounded RAM/SSD tier shared by all size classes. `None` selects the permanent full-RAM
    /// host store described by `host_chunks`.
    pub host_tier: Option<Arc<InclusiveHostTier>>,
    /// Positioned file reader for populating a permanent full-RAM store without touching GGUF mmap
    /// pages. Required when a full-store expert bank is registered; unused by the bounded tier.
    pub host_store_io: Option<Arc<dyn BlockIo>>,
    /// Maximum lazily committed KV/QSA bytes. The unified arena reserves this low-address
    /// corridor logically while allowing Expert filler to occupy uncommitted cells.
    pub dynamic_state_reserve_bytes: u64,
    /// Largest independently allocated KV/QSA segment. The arena uses this only to leave bounded
    /// per-shard packing slack; those tail bytes are intentionally not reclaimed at runtime.
    pub dynamic_state_max_allocation_bytes: u64,
    /// Smallest complete whole-layer Prefill lane. The frozen high corridor must retain this much
    /// contiguous room beyond the runtime reserve before the first request starts.
    pub prefill_min_lane_bytes: u64,
    /// High-address corridor sized for the planner's peak graph/runtime workspace.
    pub runtime_reserve_bytes: u64,
    /// Non-overlapping layer-boundary chunks covering the exact layer-major host-store extent.
    pub host_chunks: Vec<MoeHostChunkSpec>,
    /// Model-topology target for the Prefill whole-layer streaming ring. Runtime construction
    /// caps it by the number of complete lanes that fit every physical pool.
    pub prefill_target_lanes: usize,
    /// Maximum bytes the Prefill ring may retain below the fixed runtime corridor. Live KV claims
    /// remain blockers, while uncommitted future segmented-KV coordinates are phase-loanable.
    pub prefill_cache_bytes: u64,
}

/// Upload-ring sizing policy — pure budget arithmetic, so it lives in the shared seam
/// ([`infr_core::pager::ring_bytes`], which owns the doc and the boundary tests). Re-exported
/// under this crate's old path because the ring it sizes is a Vulkan buffer pair and every call
/// site here reads better next to them. The `paging.ring` override comes off the backend's
/// `Config` (`INFR_PAGER_RING`), so the caller passes it in.
pub use infr_core::pager::ring_bytes;

// Vulkan permits 4-byte buffer-copy offsets, but 256 bytes also satisfies common
// `optimalBufferCopyOffsetAlignment` values. More importantly, it prevents a configured ring
// whose byte count is not evenly divisible by its slot count from giving every later region a
// pathologically misaligned base address.
const RING_REGION_ALIGN: usize = 256;
const MIN_LUT_TAPE_WORDS: usize = 64 * 1024;

fn moe_lut_tape_words(n_blocks: usize) -> usize {
    MIN_LUT_TAPE_WORDS.max(n_blocks.saturating_mul(3))
}

fn ring_region_bytes(total: usize, slots: usize, min_slot_bytes: usize) -> usize {
    debug_assert!(slots >= 2);
    let fair_share = total / slots;
    let aligned_share = fair_share / RING_REGION_ALIGN * RING_REGION_ALIGN;
    let aligned_min = min_slot_bytes.div_ceil(RING_REGION_ALIGN) * RING_REGION_ALIGN;
    aligned_share.max(aligned_min)
}

type PrefillSource = (u8, usize, usize, usize, Option<usize>, usize);
type PackedBank = (usize, usize, usize, usize);
type PrefillLayer = (u32, Vec<PackedBank>, usize);

fn prefill_bank_sizes(layers: &[PrefillLayer], lanes: usize) -> Vec<Vec<usize>> {
    let mut sizes = vec![Vec::new(); lanes];
    for (index, (_, banks, _)) in layers.iter().enumerate() {
        let lane = &mut sizes[index % lanes];
        lane.resize(lane.len().max(banks.len()), 0);
        for (bank, &(_, _, _, bytes)) in banks.iter().enumerate() {
            lane[bank] = lane[bank].max(bytes);
        }
    }
    sizes
}

fn select_prefill_candidate(candidates: &[(usize, usize, u64)]) -> Option<(usize, usize, u64)> {
    let best = |minimum| {
        candidates
            .iter()
            .copied()
            .filter(|&(_, lanes, _)| lanes >= minimum)
            .max_by_key(|&(rows, lanes, _)| (rows, lanes))
    };
    let three = best(3);
    let two = best(2);
    match (three, two) {
        (Some(three), Some(two)) if two.0 >= three.0.saturating_add(1024) => Some(two),
        (Some(three), _) => Some(three),
        (None, Some(two)) => Some(two),
        _ => best(1),
    }
}

impl MoePagerSession {
    #[cfg(test)]
    pub(crate) fn test_resident_lru_snapshot(&self) -> Result<Vec<(Vec<u32>, usize)>> {
        self.pools
            .iter()
            .map(|pool| {
                let snapshot = pool
                    .pager
                    .pager
                    .snapshot_for_handoff()
                    .map_err(|error| be(format!("test LRU snapshot: {error:?}")))?;
                Ok((
                    snapshot
                        .resident_lru()
                        .iter()
                        .map(|&(block, _)| block)
                        .collect(),
                    snapshot.free().len(),
                ))
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn test_unimport_host_uploads(&mut self) {
        assert!(self.gpu_decode_owner.is_none());
        self.transfer_plan = Arc::new(SessionTransferPlan::default());
    }

    pub fn new(vk: &VulkanBackend, layout: MoePagerLayout) -> Result<Self> {
        let load_reservation = vk.alloc_load_vram_reservation(layout.load_reserve_bytes)?;
        if layout.load_reserve_bytes > 0 {
            tracing::info!(
                "[infr] reserved {:.2} GiB of device VRAM through cold session initialization",
                layout.load_reserve_bytes as f64 / (1u64 << 30) as f64,
            );
        }
        let tiered = layout.host_tier.is_some();
        if !tiered && layout.host_chunks.is_empty() {
            return Err(be("moe pager: permanent host-store plan has no chunks"));
        }
        if let Some(host_tier) = &layout.host_tier {
            for pool in &layout.pools {
                if host_tier.cache(pool.slot_bytes).is_none() {
                    return Err(be(format!(
                        "moe pager: bounded RAM tier has no {}-byte size class",
                        pool.slot_bytes
                    )));
                }
            }
        }
        let mut host_store = Vec::with_capacity(layout.host_chunks.len());
        let mut previous_end = 0usize;
        for spec in &layout.host_chunks {
            if spec.bytes == 0 || spec.base_offset < previous_end {
                return Err(be("moe pager: invalid or overlapping host-store chunk"));
            }
            let end = spec
                .base_offset
                .checked_add(spec.bytes)
                .ok_or_else(|| be("moe pager: host-store chunk range overflow"))?;
            host_store.push(HostStoreChunk {
                base_offset: spec.base_offset,
                bytes: AlignedHostBuffer::new(spec.bytes).map_err(|error| {
                    let allocated: usize = host_store.iter().map(HostStoreChunk::len).sum();
                    be(format!(
                        "MoE host-store chunk {} failed after {allocated} committed bytes: {error}",
                        host_store.len(),
                    ))
                })?,
            });
            previous_end = end;
        }
        let host_payload_bytes: usize = host_store.iter().map(HostStoreChunk::len).sum();
        let mut transfer_sources = Vec::new();
        for chunk in &host_store {
            transfer_sources.push((Arc::clone(&chunk.bytes), 1));
        }
        if let Some(host_tier) = &layout.host_tier {
            transfer_sources.extend(host_tier.arena_allocations());
        }
        if let Some(host_tier) = &layout.host_tier {
            tracing::info!(
                "[infr] paged-MoE host tier: inclusive bounded cache={} bytes of a {}-byte budget across {} size class(es); permanent full Host Store=0 bytes",
                host_tier.arena_bytes(),
                host_tier.budget_bytes(),
                host_tier.classes().len(),
            );
        } else {
            tracing::info!(
                "[infr] paged-MoE host store: {} bytes in {} CPU-only layer chunks; GPU-visible host payload = 0 bytes",
                host_payload_bytes,
                host_store.len(),
            );
        }
        let unified_specs: Vec<_> = layout
            .pools
            .iter()
            .map(|spec| {
                let physical_floor = spec
                    .min_enabled_slots
                    .checked_add(1)
                    .ok_or_else(|| be("MoE pool physical floor overflow"))?;
                if physical_floor > spec.n_slots {
                    return Err(be(format!(
                        "MoE pool needs {physical_floor} physical floor slots (including its exchange spare), but has only {}",
                        spec.n_slots,
                    )));
                }
                Ok((spec.slot_bytes, spec.n_slots, physical_floor))
            })
            .collect::<Result<Vec<_>>>()?;
        let unified_pool = vk.init_unified_vram_for_expert_slots(
            &unified_specs,
            layout.dynamic_state_reserve_bytes,
            layout.dynamic_state_max_allocation_bytes,
            layout.prefill_min_lane_bytes,
            layout.runtime_reserve_bytes,
        )?;
        let mut pools = Vec::with_capacity(layout.pools.len());
        for (pool_index, spec) in layout.pools.iter().enumerate() {
            if spec.min_enabled_slots == 0 || spec.min_enabled_slots > spec.n_slots {
                return Err(be(format!(
                    "MoE pool dispatch floor {} is outside its {} physical slots",
                    spec.min_enabled_slots, spec.n_slots,
                )));
            }
            let mut pager = GpuPager::new_unified(
                vk,
                Arc::clone(&unified_pool),
                pool_index,
                layout.n_blocks.saturating_mul(3),
                spec.n_slots,
                spec.slot_bytes,
            )?;
            let host = layout
                .host_tier
                .as_ref()
                .and_then(|tier| tier.cache(spec.slot_bytes));
            let exchange_slot = if host.is_some() {
                Some(pager.reserve_exchange_slot()?)
            } else {
                None
            };
            if pager.enabled_slots() < spec.min_enabled_slots {
                return Err(be(format!(
                    "MoE pool has {} enabled slots after reserving its host exchange slot, below \
                     its {}-slot dispatch-batch safety floor",
                    pager.enabled_slots(),
                    spec.min_enabled_slots,
                )));
            }
            pools.push(Pool {
                slot_bytes: spec.slot_bytes,
                pager,
                min_enabled_slots: spec.min_enabled_slots,
                host,
                exchange_slot,
            });
        }
        // One graph's windows can name every paged layer once for each of Gate/Up/Down. Keep the
        // historical 64k floor for smaller models, while 512-expert models size to their actual
        // global role space instead of overflowing at the 129th window.
        let tape_words = moe_lut_tape_words(layout.n_blocks);
        let tape = if vk.cfg().kernels.vulkan.decode_gpu_resident
            && vk.cfg().kernels.vulkan.decode_gpu_resident_mapped_metadata
        {
            match vk.alloc_mapped_arena_bda(tape_words * 8) {
                Ok((buffer, _)) => buffer,
                Err(error) => {
                    tracing::warn!(%error, "resident LUT mapped VRAM unavailable; retaining host staging");
                    vk.alloc_uninit(tape_words * 8, BufferUsage::Staging)?
                }
            }
        } else {
            vk.alloc_uninit(tape_words * 8, BufferUsage::Staging)?
        };
        let transfer_plan = SessionTransferPlan::default();
        let background_dma = BackgroundTransferExecutor::from_backend(vk).is_some();
        let prefill_uploader_ready = pools.iter().try_fold(true, |ready, pool| {
            Ok::<_, infr_core::Error>(
                ready
                    && pool
                        .pager
                        .supports_prefill_uploader(&transfer_plan, background_dma)?,
            )
        })?;
        let resident_lut_cache = if vk.cfg().kernels.vulkan.decode_gpu_resident_fast_lut {
            Some(ResidentLutCache {
                addresses: pools
                    .iter()
                    .map(|pool| {
                        (0..pool.pager.n_slots())
                            .map(|slot| pool.pager.slot_addr(slot as u32))
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?,
                frozen: pools
                    .iter()
                    .map(|pool| vec![0; pool.pager.n_slots()])
                    .collect(),
            })
        } else {
            None
        };
        Ok(Self {
            load_reservation,
            pools,
            unified_generation: unified_pool.generation(),
            unified_pool,
            role_stride: layout.n_blocks,
            host_store,
            _host_tier: layout.host_tier,
            host_store_io: layout.host_store_io,
            transfer_plan: Arc::new(transfer_plan),
            prefill_uploader_ready,
            pending_transfer_sources: transfer_sources,
            sources: HashMap::new(),
            tape: Arc::from(tape),
            tape_words,
            frozen_lut_slots: HashSet::new(),
            resident_lut_cache,
            gpu_decode_owner: None,
            print_stats: vk.cfg().paging.stats,
            trace: vk.cfg().paging.trace.clone().map(PagerTrace::new),
            mode: MoeArenaMode::DecodeLru,
            prefill_lane_layer: Vec::new(),
            prefill_target_lanes: layout.prefill_target_lanes.max(1),
            prefill_cache_bytes: layout.prefill_cache_bytes,
            prefill_placement: HashMap::new(),
            prefill_layers: Vec::new(),
            prefill_loaded: HashSet::new(),
            prefill_allocations: Vec::new(),
        })
    }

    /// Hand the backend every immutable host allocation at the session-finalization boundary.
    /// The returned values are opaque source registrations; this session never probes how the
    /// backend binds them.
    pub(crate) fn take_transfer_sources(&mut self) -> Vec<(Arc<AlignedHostBuffer>, usize)> {
        std::mem::take(&mut self.pending_transfer_sources)
    }

    pub(crate) fn install_transfer_plan(&mut self, plan: Arc<SessionTransferPlan>) {
        self.transfer_plan = plan;
    }

    pub(crate) fn prefill_uploader_ready(&self) -> bool {
        self.prefill_uploader_ready
    }

    /// Release the load-time runtime escrow immediately before the first forward. The returned bytes
    /// become ordinary allocator room for activation and adapter scratch allocations.
    pub fn release_load_reservation(&mut self) -> usize {
        let bytes = self
            .load_reservation
            .iter()
            .map(|buffer| buffer.len_bytes())
            .sum();
        self.load_reservation.clear();
        bytes
    }

    /// Seed every bounded inclusive RAM pool after all expert banks have been registered. This
    /// gives the lower tier a balanced cold set before Decode pins its GPU shadows.
    ///
    /// `progress` is the weight-load bar the loader left open (`None` when there is no display). A
    /// paged model NEVER uploads its expert banks during the load — the binder registers them and
    /// binds a 4-byte placeholder — so after the dense weights the bar has nothing left to advance
    /// it, and it freezes at the dense share of the model (a few percent) for the rest of the load.
    /// What actually reads those bytes is THIS preload, so it takes the bar over: its length is cut
    /// to `position + the bytes about to be read` (dropping the paged bytes this load will never
    /// move) and every block advances it as it lands.
    pub fn preload_host_tier(&self, progress: Option<&ProgressBar>) -> Result<(usize, usize)> {
        let mut total_blocks = 0usize;
        let mut total_bytes = 0usize;
        // Pass 1 — choose every pool's block set and price it, so the bar is re-scoped ONCE: a
        // per-pool length change would snap it backwards on each pool boundary.
        let mut planned: Vec<(usize, usize, Vec<BlockId>)> = Vec::new();
        let mut planned_bytes = 0u64;
        for (pool_idx, pool) in self.pools.iter().enumerate() {
            let Some(host) = &pool.host else {
                continue;
            };
            let mut layers = BTreeMap::<u32, Vec<BlockId>>::new();
            for (_, source_pool, source) in self.sources.values() {
                if *source_pool != pool_idx {
                    continue;
                }
                let blocks = source.bank_bytes / source.stride_bytes;
                let ids = layers.entry(source.layer_base).or_default();
                ids.extend((0..blocks as u32).map(|expert| source.block_base + expert));
            }
            for ids in layers.values_mut() {
                ids.sort_unstable();
                ids.dedup();
            }
            let ids = proportional_layer_preload(&layers, host.n_slots());
            if ids.len() != host.n_slots() {
                return Err(be(format!(
                    "moe pager: host pool {pool_idx} has {} slots but only {} registered expert blocks",
                    host.n_slots(),
                    ids.len()
                )));
            }
            // A block's real length, not the pool's stride: a bank's tail block can be shorter, and
            // counting `slot_bytes` for it would leave the bar just short of full at the end.
            planned_bytes += ids
                .iter()
                .map(|&id| host.block_bytes(id).unwrap_or(pool.slot_bytes) as u64)
                .sum::<u64>();
            planned.push((pool_idx, layers.len(), ids));
        }
        if let Some(pb) = progress {
            pb.set_length(pb.position() + planned_bytes);
        }
        // Pass 2 — read them, advancing the bar one block at a time.
        for (pool_idx, n_layers, ids) in planned {
            let host = self.pools[pool_idx]
                .host
                .as_ref()
                .expect("pass 1 kept only pools with a host tier");
            let started = std::time::Instant::now();
            let (blocks, bytes) = host.preload_with(&ids, &|len| {
                if let Some(pb) = progress {
                    pb.inc(len as u64);
                }
            })?;
            let elapsed = started.elapsed();
            tracing::info!(
                "[infr] preloaded bounded MoE RAM pool {pool_idx}: {blocks} blocks / {:.2} GiB across {} layers in {:.2}s ({:.2} GiB/s)",
                bytes as f64 / GIB_F64,
                n_layers,
                elapsed.as_secs_f64(),
                bytes as f64 / GIB_F64 / elapsed.as_secs_f64().max(f64::EPSILON),
            );
            total_blocks += blocks;
            total_bytes += bytes;
        }
        Ok((total_blocks, total_bytes))
    }

    /// Register one paged layer's `role` tensor — called from the seam's post-fixed-allocation
    /// finalizer (once per skipped `_exps` tensor). `buf_id` is the placeholder
    /// buffer's identity (see [`buffer_identity`]); `source` is where its bytes actually live.
    /// The pool is picked by `source.stride_bytes` — errors if the layout has no matching pool (a
    /// seam sizing bug: layout enumeration and registration must derive the same expert size).
    ///
    /// `n_expert` is how many experts this layer's bank holds, checked against the tier below when
    /// there is one: every one of the layer's blocks must already be registered there, or a routed
    /// id would fail only later, mid-generation, on the first miss that names it.
    pub fn register(
        &mut self,
        role: Role,
        buf_id: usize,
        source: ExpertSource,
        n_expert: usize,
    ) -> Result<()> {
        let pool = self
            .pools
            .iter()
            .position(|p| p.slot_bytes == source.stride_bytes)
            .ok_or_else(|| {
                be(format!(
                    "moe pager: no {} B/expert pool in the layout for {:?}",
                    source.stride_bytes, role,
                ))
            })?;
        let expected = source
            .stride_bytes
            .checked_mul(n_expert)
            .ok_or_else(|| be("moe pager: expert bank byte size overflow"))?;
        let bank_bytes = expert_bytes(&source.bank).len();
        if bank_bytes != expected {
            return Err(be(format!(
                "moe pager: bank is {bank_bytes} bytes, expected {n_expert} x {} = {expected}",
                source.stride_bytes,
            )));
        }
        let file = source
            .file
            .as_ref()
            .ok_or_else(|| be("moe pager: expert bank has no file descriptor"))?;
        if file.nbytes() != expected {
            return Err(be(format!(
                "moe pager: bank file descriptor is {} bytes, expected {n_expert} x {} = {expected}",
                file.nbytes(),
                source.stride_bytes,
            )));
        }
        let block_base = (role.index() * self.role_stride) as u32 + source.layer_base;
        let (host_chunk, chunk_offset) = if let Some(host) = &self.pools[pool].host {
            for expert in 0..n_expert as u32 {
                let id = block_base + expert;
                if host.block_bytes(id) != Some(source.stride_bytes) {
                    return Err(be(format!(
                        "moe pager: bounded-RAM block {id} is not registered as {} bytes",
                        source.stride_bytes,
                    )));
                }
            }
            (None, 0)
        } else {
            let io =
                Arc::clone(self.host_store_io.as_ref().ok_or_else(|| {
                    be("moe pager: permanent host store has no direct file reader")
                })?);
            let end = source
                .host_offset
                .checked_add(expected)
                .ok_or_else(|| be("moe pager: host-store offset overflow"))?;
            let (host_chunk, chunk) = self
                .host_store
                .iter_mut()
                .enumerate()
                .find(|(_, chunk)| {
                    source.host_offset >= chunk.base_offset
                        && end <= chunk.base_offset + chunk.len()
                })
                .ok_or_else(|| {
                    be(format!(
                        "moe pager: host-store bank range {}..{end} crosses or exceeds a chunk",
                        source.host_offset,
                    ))
                })?;
            let chunk_offset = source.host_offset - chunk.base_offset;
            chunk.read_block(chunk_offset, file, io.as_ref())?;
            (Some(host_chunk), chunk_offset)
        };
        self.sources.insert(
            buf_id,
            (
                role,
                pool,
                RegisteredExpertSource {
                    stride_bytes: source.stride_bytes,
                    layer_base: source.layer_base,
                    block_base,
                    host_chunk,
                    host_offset: chunk_offset,
                    bank_bytes: expected,
                },
            ),
        );
        // Registration happens only during model load, before execution. Keep this defensive so
        // a future loader that registers incrementally can never retain a layout built from an
        // incomplete source set.
        self.prefill_placement.clear();
        self.prefill_layers.clear();
        self.prefill_loaded.clear();
        self.prefill_lane_layer.clear();
        self.prefill_allocations.clear();
        Ok(())
    }

    /// Whether `buf_id` (see [`buffer_identity`]) is a registered paged tensor of `role` — the
    /// adapter's per-`MoeFfn` dispatch check.
    pub fn is_paged(&self, role: Role, buf_id: usize) -> bool {
        self.sources.get(&buf_id).is_some_and(|(r, ..)| *r == role)
    }

    pub fn bank_bytes(&self, buf_id: usize) -> Result<usize> {
        let (_, _, src) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: bank size on an unregistered buffer"))?;
        Ok(src.bank_bytes)
    }

    /// Expert cells that a unified claim must not move: exchange cells parked inside the physical
    /// Decode floor, plus every slot named by a frozen LUT window in the current command stream.
    /// The phase-exclusive Prefill ring uses separate allocations and contributes no LUT slots.
    pub(crate) fn protected_expert_slots(&self) -> Vec<ExpertSlotId> {
        let Some(layout) = self.unified_pool.expert_layout() else {
            return Vec::new();
        };
        let mut protected = self.frozen_lut_slots.clone();
        if let Some(cache) = &self.resident_lut_cache {
            for (pool, frozen) in cache.frozen.iter().enumerate() {
                protected.extend(frozen.iter().enumerate().filter_map(|(slot, &used)| {
                    (used != 0).then_some(ExpertSlotId { pool, slot })
                }));
            }
        }
        protected.extend(
            self.pools
                .iter()
                .enumerate()
                .filter_map(|(pool, item)| {
                    item.exchange_slot.map(|slot| ExpertSlotId {
                        pool,
                        slot: slot as usize,
                    })
                })
                .filter(|&id| layout.slot_is_in_floor(id)),
        );
        let mut protected = protected.into_iter().collect::<Vec<_>>();
        protected.sort_unstable_by_key(|id| (id.pool, id.slot));
        protected
    }

    /// Release command-stream slot protection only after every dispatch that can read the current
    /// LUT tape has drained. The adapter resets the tape cursor at the same boundary.
    pub(crate) fn clear_frozen_lut_slots(&mut self) {
        self.frozen_lut_slots.clear();
        if let Some(cache) = self.resident_lut_cache.as_mut() {
            for frozen in &mut cache.frozen {
                frozen.fill(0);
            }
        }
    }

    /// Old chunks have retired; a queued masked miss FFN can still read only these triplets.
    /// Resolve and replace protection under one pager lock, without an unprotected claim window.
    pub(crate) fn clear_frozen_except_routed(
        &mut self,
        roles: &[usize],
        ids: &[u32],
    ) -> Result<()> {
        let mut retained = HashSet::new();
        for &buf_id in roles {
            let (_, pool, source) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("in-flight LUT protection on an unregistered bank"))?;
            let slots = self.pools[*pool].pager.lut_words(
                source.block_base as usize,
                source.bank_bytes / source.stride_bytes,
            );
            protect_routed_lut_slots(&mut retained, *pool, slots, ids)?;
        }
        self.clear_frozen_lut_slots();
        self.frozen_lut_slots = retained;
        Ok(())
    }

    /// Retire exactly the Expert filler cells selected by the arena manager, then commit every
    /// higher-priority range as one allocator transaction. The manager owns geometry; the pager
    /// remains the sole owner of LRU/LUT and bounded-RAM shadow semantics.
    pub(crate) fn commit_unified_claim<E: TransferExecutor>(
        &mut self,
        executor: &E,
        plan: UnifiedClaimPlan,
    ) -> Result<Vec<Arc<UnifiedAllocationHandle>>> {
        executor.handoff_gpu_decode(self)?;
        let floor_suspended =
            plan.class() == UnifiedVramClass::Prefill || self.mode == MoeArenaMode::PrefillLayer;
        let floor_slots: Vec<Vec<usize>> = (0..self.pools.len())
            .map(|pool| {
                self.unified_pool
                    .expert_layout()
                    .map(|layout| layout.floor_slots(pool))
                    .unwrap_or_default()
            })
            .collect();
        let mut by_pool: Vec<Vec<usize>> = vec![Vec::new(); self.pools.len()];
        for &id in plan.victims() {
            let pool = self.pools.get(id.pool).ok_or_else(|| {
                be(format!(
                    "unified VRAM claim named unknown expert pool {}",
                    id.pool
                ))
            })?;
            if id.slot >= pool.pager.n_slots() {
                return Err(be(format!(
                    "unified VRAM claim named unknown expert slot {}/{}",
                    id.pool, id.slot
                )));
            }
            by_pool[id.pool].push(id.slot);
        }
        for (pool, slots) in self.pools.iter().zip(&by_pool) {
            if !floor_suspended
                && !slots.is_empty()
                && !loan_preserves_pool_floor(
                    pool.pager.enabled_slots(),
                    slots.len(),
                    pool.min_enabled_slots,
                )
            {
                return Err(be(format!(
                    "unified VRAM claim of {} slot(s) would shrink an expert pool from {} below its {}-slot dispatch-batch safety floor",
                    slots.len(),
                    pool.pager.enabled_slots(),
                    pool.min_enabled_slots,
                )));
            }
        }

        let loaned: usize = by_pool.iter().map(Vec::len).sum();
        // Park rotating bounded-host exchange spares before planning physical moves. Parking is a
        // complete valid cache state by itself: a later planning/copy error may lose one cold
        // resident, but cannot lose capacity or leave a half-relocated address.
        for (pool_index, (pool, slots)) in self.pools.iter_mut().zip(&by_pool).enumerate() {
            let claimed: HashSet<_> = slots.iter().copied().collect();
            if !floor_suspended {
                if let Some(mut exchange) = pool.exchange_slot {
                    if let Some(id) = pool.pager.park_exchange_for_claim(
                        &mut exchange,
                        &floor_slots[pool_index],
                        &claimed,
                    )? {
                        if let Some(host) = &pool.host {
                            host.release_gpu_blocks(&[id]);
                        }
                    }
                    pool.exchange_slot = Some(exchange);
                }
            }
        }

        let loans = self
            .pools
            .iter()
            .zip(&by_pool)
            .map(|(pool, slots)| {
                let retained_floor = if floor_suspended {
                    0
                } else {
                    pool.min_enabled_slots
                };
                pool.pager.plan_slot_loan(slots, retained_floor)
            })
            .collect::<Result<Vec<_>>>()?;
        let copies = loans
            .iter()
            .flat_map(|loan| loan.copies.iter().cloned())
            .collect::<Vec<_>>();

        // All physical movement succeeds before any size class changes its LRU, LUT or owner
        // metadata. A transfer error therefore leaves every prepared pool untouched.
        executor.relocate_device_ranges_now(&copies)?;
        for (pool, loan) in self.pools.iter_mut().zip(loans) {
            let evicted = pool.pager.commit_slot_loan(loan);
            if let Some(host) = &pool.host {
                host.release_gpu_blocks(&evicted);
            }
        }
        match self.unified_pool.commit_claim(plan) {
            Ok(handles) => {
                self.unified_generation = self.unified_pool.generation();
                if loaned != 0 && tracing::enabled!(tracing::Level::DEBUG) {
                    tracing::debug!(
                        loaned_slots = loaned,
                        allocations = handles.len(),
                        "claimed unified VRAM by retiring exact expert filler slots"
                    );
                }
                Ok(handles)
            }
            Err(error) => {
                // The execution gate makes a stale plan unexpected, but restore every now-free
                // physical cell so a failed allocation cannot permanently shrink the cache.
                for pool in &mut self.pools {
                    pool.pager.try_restore_loaned_slots();
                }
                self.unified_generation = self.unified_pool.generation();
                Err(error)
            }
        }
    }

    fn restore_unified_slots_if_changed(&mut self) -> usize {
        // Decode owns a stable enabled-slot set. Freeing unrelated scratch must not silently
        // restore a slot into the stale CPU pager while the GPU is its residency authority.
        if self
            .gpu_decode_owner
            .as_ref()
            .is_some_and(|owner| owner.owned_active())
        {
            return 0;
        }
        if self.unified_pool.generation() == self.unified_generation {
            return 0;
        }
        let restored = self
            .pools
            .iter_mut()
            .map(|pool| pool.pager.try_restore_loaned_slots())
            .sum();
        self.unified_generation = self.unified_pool.generation();
        // Phase changes and auxiliary clients may release elastic runtime ranges and make their
        // loaned expert slots reclaimable. This is allocator topology detail, not a per-request
        // status event, so keep it out of streamed terminal output unless debug tracing is enabled.
        if restored != 0 && tracing::enabled!(tracing::Level::DEBUG) {
            let stats = self.unified_pool.stats();
            tracing::debug!(
                restored_slots = restored,
                expert_bytes = stats.class_bytes(UnifiedVramClass::Expert),
                kv_cache_bytes = stats.class_bytes(UnifiedVramClass::KvCache),
                llm_runtime_bytes = stats.class_bytes(UnifiedVramClass::LlmRuntime),
                embedding_weight_bytes = stats.class_bytes(UnifiedVramClass::EmbeddingWeights),
                embedding_runtime_bytes = stats.class_bytes(UnifiedVramClass::EmbeddingRuntime),
                free_bytes = stats.free_bytes,
                largest_free_bytes = stats.largest_free_bytes,
                "restored released unified VRAM to the Expert cache"
            );
        }
        restored
    }

    /// Reclaim ranges released by an auxiliary client at the service-level execution boundary,
    /// without changing Decode/Prefill interpretation. This is intentionally absent from the
    /// per-token pager path.
    pub(crate) fn restore_released_unified_slots(&mut self) -> usize {
        self.restore_unified_slots_if_changed()
    }

    fn restore_exchange_spares(&mut self) {
        for pool in &mut self.pools {
            let Some(exchange) = pool.exchange_slot else {
                continue;
            };
            let evicted = pool.pager.restore_exchange_slot(exchange);
            if let (Some(host), Some(id)) = (&pool.host, evicted) {
                host.release_gpu_blocks(&[id]);
            }
        }
    }

    fn park_exchange_spares_in_floor(&mut self) -> Result<()> {
        let floor_slots: Vec<Vec<usize>> = (0..self.pools.len())
            .map(|pool| {
                self.unified_pool
                    .expert_layout()
                    .map(|layout| layout.floor_slots(pool))
                    .unwrap_or_default()
            })
            .collect();
        for (pool_index, pool) in self.pools.iter_mut().enumerate() {
            let Some(mut exchange) = pool.exchange_slot else {
                continue;
            };
            if floor_slots[pool_index].contains(&(exchange as usize)) {
                continue;
            }
            let claimed = HashSet::from([exchange as usize]);
            let evicted = pool.pager.park_exchange_for_claim(
                &mut exchange,
                &floor_slots[pool_index],
                &claimed,
            )?;
            pool.exchange_slot = Some(exchange);
            if let (Some(host), Some(id)) = (&pool.host, evicted) {
                host.release_gpu_blocks(&[id]);
            }
        }
        Ok(())
    }

    /// Switch the shared arenas back to expert-LRU interpretation. Entering Prefill already
    /// invalidated exactly the Decode slots its temporary ring borrowed, so every mapping outside
    /// those ranges remains valid and hot. The borrowed slots are already on each pager's free
    /// list; Decode naturally repopulates only those misses.
    pub fn enter_decode(&mut self) -> bool {
        self.unified_pool.reset_prefill_runtime_reserve();
        if self.mode == MoeArenaMode::DecodeLru {
            let restored = self.restore_unified_slots_if_changed();
            return restored != 0;
        }
        self.prefill_lane_layer.fill(None);
        self.prefill_loaded.clear();
        self.prefill_placement.clear();
        self.prefill_layers.clear();
        // Release the middle-corridor leases before asking each pager to reclaim its exact cells.
        self.prefill_allocations.clear();
        self.mode = MoeArenaMode::DecodeLru;
        self.restore_unified_slots_if_changed();
        self.restore_exchange_spares();
        true
    }

    fn packed_prefill_layers(&self) -> Result<Vec<PrefillLayer>> {
        let mut grouped: BTreeMap<u32, Vec<PrefillSource>> = BTreeMap::new();
        for (&buf_id, (role, pool, src)) in &self.sources {
            let role_order = match role {
                Role::Gate => 0,
                Role::Up => 1,
                Role::Down => 2,
            };
            grouped.entry(src.layer_base).or_default().push((
                role_order,
                buf_id,
                *pool,
                src.bank_bytes,
                src.host_chunk,
                src.host_offset,
            ));
        }
        if grouped.is_empty() {
            return Err(be(
                "moe pager: cannot build a prefill layout without expert banks",
            ));
        }

        let mut layers: Vec<PrefillLayer> = Vec::new();
        for (layer_base, mut banks) in grouped {
            banks.sort_unstable_by_key(|&(role, buf_id, _, _, _, _)| (role, buf_id));
            let mut offset = 0usize;
            let mut packed = Vec::with_capacity(banks.len());
            let (layer_host_chunk, layer_host_offset) = banks
                .first()
                .map(|&(_, _, _, _, host_chunk, host_offset)| (host_chunk, host_offset))
                .ok_or_else(|| be("moe pager: empty expert layer in host-store plan"))?;
            for (_, buf_id, pool, bytes, host_chunk, host_offset) in banks {
                offset = prefill_align(offset);
                if let Some(layer_host_chunk) = layer_host_chunk {
                    if host_chunk != Some(layer_host_chunk) {
                        return Err(be(format!(
                            "moe pager: layer {layer_base} crosses permanent host-store chunks"
                        )));
                    }
                    let expected = layer_host_offset
                        .checked_add(offset)
                        .ok_or_else(|| be("moe pager: prefill layer host-store offset overflow"))?;
                    if host_offset != expected {
                        return Err(be(format!(
                            "moe pager: layer {layer_base} bank host offset {host_offset} is not \
                             contiguous (expected {expected})"
                        )));
                    }
                }
                packed.push((buf_id, pool, offset, bytes));
                offset = offset
                    .checked_add(bytes)
                    .ok_or_else(|| be("moe pager: prefill layer byte size overflow"))?;
            }
            layers.push((layer_base, packed, prefill_align(offset)));
        }
        Ok(layers)
    }

    /// Price reusable lane banks in whole-expert capacity units. A smaller-stride layer packs
    /// its payload at the start of each span; it never inherits another layer's element stride.
    fn prefill_unit_requests(
        &self,
        layers: &[PrefillLayer],
        lanes: usize,
    ) -> Result<(Vec<UnitAllocationRequest>, Vec<Vec<usize>>)> {
        let mut capacities: Vec<Vec<(usize, usize)>> = vec![Vec::new(); lanes];
        for (layer, (_, banks, _)) in layers.iter().enumerate() {
            let lane = &mut capacities[layer % lanes];
            lane.resize(lane.len().max(banks.len()), (0, 0));
            for (bank, &(buf_id, _, _, _)) in banks.iter().enumerate() {
                let source = &self
                    .sources
                    .get(&buf_id)
                    .ok_or_else(|| be("Prefill capacity references an unregistered bank"))?
                    .2;
                if source.stride_bytes == 0
                    || !source.bank_bytes.is_multiple_of(source.stride_bytes)
                {
                    return Err(be("Prefill bank is not a whole number of experts"));
                }
                lane[bank].0 = lane[bank].0.max(source.stride_bytes);
                lane[bank].1 = lane[bank].1.max(source.bank_bytes / source.stride_bytes);
            }
        }
        let mut requests = Vec::new();
        let mut indices = Vec::with_capacity(lanes);
        for lane in capacities {
            let mut banks = Vec::with_capacity(lane.len());
            for (unit_bytes, units) in lane {
                if unit_bytes == 0 || units == 0 {
                    return Err(be("Prefill lane contains an empty role bank"));
                }
                unit_bytes
                    .checked_mul(units)
                    .ok_or_else(|| be("Prefill lane capacity overflow"))?;
                banks.push(requests.len());
                requests.push(UnitAllocationRequest { unit_bytes, units });
            }
            indices.push(banks);
        }
        Ok((requests, indices))
    }

    pub(crate) fn plan_prefill(&mut self, candidates: &[(usize, u64)]) -> Result<usize> {
        debug_assert!(candidates.windows(2).all(|pair| pair[0].0 >= pair[1].0));
        self.enter_decode();
        self.park_exchange_spares_in_floor()?;
        let layers = self.packed_prefill_layers()?;
        let mut feasible = Vec::new();
        for &(rows, reserve) in candidates {
            let Ok(reserve_bytes) = usize::try_from(reserve) else {
                continue;
            };
            if self
                .unified_pool
                .set_prefill_runtime_reserve(reserve_bytes)
                .is_err()
            {
                continue;
            }
            for lanes in (1..=self.prefill_target_lanes.min(layers.len()).max(1)).rev() {
                let (requested, _) = self.prefill_unit_requests(&layers, lanes)?;
                if self
                    .unified_pool
                    .plan_unit_owner_claim(&requested, UnifiedVramClass::Prefill, &[])
                    .is_ok()
                {
                    feasible.push((rows, lanes, reserve));
                    break;
                }
            }
            // The first >=3-lane candidate is the tallest such chunk. All remaining candidates
            // are smaller, so none can beat it or the already-observed taller two-lane option.
            if feasible.last().is_some_and(|&(_, lanes, _)| lanes >= 3) {
                break;
            }
        }
        let Some((rows, lanes, reserve)) = select_prefill_candidate(&feasible) else {
            let original = self
                .unified_pool
                .expert_layout()
                .unwrap()
                .runtime_corridor()
                .len();
            self.unified_pool.set_prefill_runtime_reserve(original)?;
            return Err(be("no Prefill ubatch/lane combination fits the live arena"));
        };
        self.unified_pool
            .set_prefill_runtime_reserve(reserve as usize)?;
        tracing::info!(
            ubatch = rows,
            planned_lanes = lanes,
            runtime_reserve_bytes = reserve,
            "[moe-prefill] selected live-arena combination"
        );
        Ok(rows)
    }

    pub(crate) fn configure_prefill_runtime(&self, reserve: Option<u64>) -> Result<()> {
        if let Some(reserve) = reserve {
            self.unified_pool.set_prefill_runtime_reserve(
                usize::try_from(reserve)
                    .map_err(|_| be("Prefill runtime reserve exceeds usize"))?,
            )
        } else {
            self.unified_pool.reset_prefill_runtime_reserve();
            Ok(())
        }
    }

    fn build_prefill_layout<E: TransferExecutor>(&mut self, executor: &E) -> Result<()> {
        if !self.prefill_placement.is_empty() {
            return Ok(());
        }
        self.park_exchange_spares_in_floor()?;
        let layers = self.packed_prefill_layers()?;

        // Prefill addresses every bank directly, so its ring uses every phase-loanable range below
        // the runtime corridor rather than pretending each Decode size class is a separate
        // contiguous virtual arena. Live KV remains a blocker, but uncommitted future segmented-KV
        // coordinates are available until their next growth boundary. Prefer the established
        // contiguous layout, then let each role bank span physical gaps at expert boundaries.
        let requested_lanes = self.prefill_target_lanes.min(layers.len()).max(1);
        let mut chosen_layout = None;
        let mut last_error = None;
        // Prefill is phase-exclusive with Decode: its whole-layer ring may borrow the Decode floor
        // and the empty exchange cells. `enter_decode` restores both before paging resumes.
        let protected_experts = Vec::new();
        for candidate_lanes in (1..=requested_lanes).rev() {
            let (requested, lane_bank_indices) =
                self.prefill_unit_requests(&layers, candidate_lanes)?;
            let candidate_bytes = requested.iter().try_fold(0u64, |sum, request| {
                sum.checked_add(request.unit_bytes.checked_mul(request.units)? as u64)
            });
            if candidate_bytes
                .is_none_or(|bytes| bytes > self.unified_pool.prefill_loan_bytes() as u64)
            {
                tracing::debug!(
                    candidate_lanes,
                    candidate_bytes = ?candidate_bytes,
                    prefill_cache_bytes = self.unified_pool.prefill_loan_bytes(),
                    startup_prefill_cache_bytes = self.prefill_cache_bytes,
                    "[moe-prefill] candidate exceeds configured ring budget"
                );
                continue;
            }

            let plan = match self.unified_pool.plan_unit_owner_claim(
                &requested,
                UnifiedVramClass::Prefill,
                &protected_experts,
            ) {
                Ok(plan) => plan,
                Err(error) => {
                    tracing::debug!(
                        candidate_lanes,
                        requested_bytes = ?candidate_bytes,
                        requested_ranges = requested.len(),
                        error = %error,
                        "[moe-prefill] candidate unified claim failed"
                    );
                    last_error = Some(error.to_string());
                    continue;
                }
            };
            let retired = plan.claim.victims().len();
            let mut bank_spans = vec![Vec::new(); requested.len()];
            for UnitAllocationSpan {
                request,
                first_unit,
                units,
                allocation,
            } in plan.spans
            {
                bank_spans[request].push(PrefillBankSpan {
                    allocation,
                    first_expert: first_unit,
                    experts: units,
                });
            }
            let allocations = match self.commit_unified_claim(executor, plan.claim) {
                Ok(allocations) => allocations,
                Err(error) => {
                    tracing::debug!(
                        candidate_lanes,
                        requested_bytes = ?candidate_bytes,
                        requested_ranges = requested.len(),
                        error = %error,
                        "[moe-prefill] candidate physical allocation failed"
                    );
                    last_error = Some(error.to_string());
                    continue;
                }
            };
            let bank_spans: Vec<Arc<[PrefillBankSpan]>> = bank_spans
                .into_iter()
                .map(|mut spans| {
                    spans.sort_unstable_by_key(|span| span.first_expert);
                    Arc::from(spans)
                })
                .collect();
            chosen_layout = Some((
                candidate_lanes,
                lane_bank_indices,
                bank_spans,
                allocations,
                retired,
            ));
            break;
        }
        let (actual_lanes, lane_bank_indices, bank_spans, allocations, retired_slots) =
            chosen_layout.ok_or_else(|| {
                be(format!(
                    "moe pager: no complete Prefill streaming lane fits the fixed corridor{}",
                    last_error
                        .as_deref()
                        .map(|error| format!(": {error}"))
                        .unwrap_or_default(),
                ))
            })?;

        let max_layer_bytes = layers.iter().map(|layer| layer.2).max().unwrap_or(0);
        for (layer_idx, (layer_base, banks, _)) in layers.into_iter().enumerate() {
            let lane = layer_idx % actual_lanes;
            let mut bank_ids = Vec::with_capacity(banks.len());
            for (bank, (buf_id, _source_pool, _host_bank_offset, _bank_bytes)) in
                banks.into_iter().enumerate()
            {
                self.prefill_placement.insert(
                    buf_id,
                    PrefillPlacement {
                        spans: Arc::clone(&bank_spans[lane_bank_indices[lane][bank]]),
                        lane,
                        layer_base,
                    },
                );
                bank_ids.push(buf_id);
            }
            self.prefill_layers.push(PrefillLayerPlacement {
                layer_base,
                banks: bank_ids,
            });
        }
        self.prefill_lane_layer = vec![None; actual_lanes];
        let mut per_shard_ring_bytes = vec![0usize; self.unified_pool.shard_sizes().len()];
        for allocation in &allocations {
            let range = allocation.range();
            per_shard_ring_bytes[range.shard] =
                per_shard_ring_bytes[range.shard].saturating_add(range.len);
        }
        let ring_bytes: usize = per_shard_ring_bytes.iter().sum();
        let fragmented_banks = bank_spans.iter().filter(|spans| spans.len() > 1).count();
        let ring_spans = allocations.len();
        self.prefill_allocations = allocations;
        tracing::info!(
            "[moe-prefill] target_lanes={} actual_lanes={} resident_layers=0/{} streamed_layer_max={} ring_bytes={} retired_expert_slots={} per_shard_ring_bytes={:?} fragmented_banks={} ring_spans={}",
            requested_lanes,
            actual_lanes,
            self.prefill_layers.len(),
            max_layer_bytes,
            ring_bytes,
            retired_slots,
            per_shard_ring_bytes,
            fragmented_banks,
            ring_spans,
        );
        Ok(())
    }

    /// Select whole-layer interpretation for Prefill. The ring claims its frozen middle corridor;
    /// every Expert cell outside those exact physical ranges retains both residency and heat.
    pub(crate) fn enter_prefill_layer<E: TransferExecutor>(&mut self, executor: &E) -> Result<()> {
        executor.handoff_gpu_decode(self)?;
        if self.mode != MoeArenaMode::PrefillLayer {
            // Decode/runtime allocations may have released ranges since the previous phase.
            self.restore_unified_slots_if_changed();
            self.build_prefill_layout(executor)?;
            self.prefill_lane_layer.fill(None);
            self.prefill_loaded.clear();
        }
        self.mode = MoeArenaMode::PrefillLayer;
        Ok(())
    }

    pub fn layer_bank_current(&self, buf_id: usize) -> Result<bool> {
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: no prefill placement for registered buffer"))?;
        Ok(self.mode == MoeArenaMode::PrefillLayer
            && self.prefill_loaded.contains(&buf_id)
            && self.prefill_lane_layer[placement.lane] == Some(placement.layer_base))
    }

    pub fn layer_bank_pending(&self, buf_id: usize) -> Result<bool> {
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: no prefill placement for registered buffer"))?;
        Ok(self.mode == MoeArenaMode::PrefillLayer
            && !self.prefill_loaded.contains(&buf_id)
            && self.prefill_lane_layer[placement.lane] == Some(placement.layer_base))
    }

    /// Hit-first uses ordinary expert LRU destinations, never a lane or whole-layer corridor.
    /// Full-RAM sources can be recorded as GPU copies; bounded host tiers use the existing
    /// inclusive promotion contract instead (the caller selects that expert-mode fallback).
    pub(crate) fn prepare_prefill_experts<E: TransferExecutor>(
        &mut self,
        executor: &E,
        banks: &[usize],
        experts: usize,
    ) -> Result<Option<([u32; 16], usize, PrefillCopyJob)>> {
        if experts == 0 || experts > 512 || banks.is_empty() {
            return Ok(None);
        }
        executor.handoff_gpu_decode(self)?;
        self.enter_decode();
        for &id in banks {
            let (_, pool, source) = self
                .sources
                .get(&id)
                .ok_or_else(|| be("Prefill expert bank missing"))?;
            if self.pools[*pool].host.is_some()
                || source.host_chunk.is_none()
                || source.bank_bytes / source.stride_bytes != experts
            {
                return Ok(None);
            }
        }
        for (pool, item) in self.pools.iter().enumerate() {
            let roles = banks.iter().filter(|id| self.sources[id].1 == pool).count();
            if roles * experts > item.pager.enabled_slots() {
                return Ok(None);
            }
        }
        self.begin_role_batches(banks)?;
        let mut mask = [0u32; 16];
        let mut count = 0;
        // Protect each present role without promoting scan hits, including incomplete triplets.
        // Misses must not evict
        // a later hit of this same layer in a shared size-class LRU.
        for e in 0..experts {
            let complete = banks.iter().all(|id| {
                let (_, pool, src) = &self.sources[id];
                self.pools[*pool]
                    .pager
                    .lut_words(src.block_base as usize, experts)[e]
                    != NOT_RESIDENT
            });
            if complete {
                mask[e / 32] |= 1 << (e % 32);
                count += 1;
            }
        }
        for &id in banks {
            let (_, pool, source) = &self.sources[&id];
            let (pool, base) = (*pool, source.block_base);
            let present: Vec<_> = self.pools[pool]
                .pager
                .lut_words(base as usize, experts)
                .iter()
                .enumerate()
                .filter_map(|(e, &slot)| (slot != NOT_RESIDENT).then_some(base + e as u32))
                .collect();
            for block in present {
                self.pools[pool].pager.plan_cpu_push(block, true)?;
            }
        }
        let mut copies = Vec::new();
        for &id in banks {
            let (_, pool, src) = &self.sources[&id];
            let (pool, base, stride, host_chunk, host_offset) = (
                *pool,
                src.block_base,
                src.stride_bytes,
                src.host_chunk.unwrap(),
                src.host_offset,
            );
            for e in 0..experts {
                if let Some(plan) = self.pools[pool]
                    .pager
                    .plan_cpu_push(base + e as u32, true)?
                {
                    let source = self.host_store[host_chunk]
                        .range(host_offset + e * stride, stride)
                        .ok_or_else(|| be("Prefill expert source range missing"))?;
                    copies.push(PrefillCopy::Memory {
                        bank: id,
                        src: source.as_ptr() as usize,
                        len: stride,
                        target: plan.target,
                        _owner: Arc::clone(&self.host_store[host_chunk].bytes),
                    });
                }
            }
        }
        Ok(Some((
            mask,
            count,
            PrefillCopyJob {
                buf_id: banks[0],
                transfer_plan: Arc::clone(&self.transfer_plan),
                copies,
                _allocations: Vec::new(),
            },
        )))
    }

    /// Reserve a layer's ring lane and resolve stable host/device ranges. `None` means the layer
    /// is already loaded or already queued.
    pub(crate) fn prepare_prefill_layer_cpu<E: TransferExecutor>(
        &mut self,
        executor: &E,
        buf_id: usize,
    ) -> Result<Option<PrefillCopyJob>> {
        self.enter_prefill_layer(executor)?;
        if self.layer_bank_current(buf_id)? || self.layer_bank_pending(buf_id)? {
            return Ok(None);
        }
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: no prefill placement for registered buffer"))?
            .clone();
        let banks = self
            .prefill_layers
            .iter()
            .find(|layer| layer.layer_base == placement.layer_base)
            .map(|layer| layer.banks.clone())
            .ok_or_else(|| be("moe pager: async layer missing from prefill layout"))?;
        let mut copies = Vec::with_capacity(banks.len());
        let mut retained = Vec::new();
        for bank_id in banks {
            let bank_placement = self
                .prefill_placement
                .get(&bank_id)
                .ok_or_else(|| be("moe pager: async layer bank has no Prefill placement"))?;
            let (_, source_pool, source) = self
                .sources
                .get(&bank_id)
                .ok_or_else(|| be("moe pager: async layer bank source disappeared"))?;
            let payloads = prefill_bank_payloads(
                &bank_placement.spans,
                source.stride_bytes,
                source.bank_bytes / source.stride_bytes,
            )?;
            for payload in payloads {
                let allocation = self
                    .prefill_allocations
                    .get(payload.allocation)
                    .ok_or_else(|| be("moe pager: Prefill bank allocation disappeared"))?;
                let range = allocation.range();
                if payload.bytes > range.requested_len {
                    return Err(be("moe pager: Prefill span exceeds its corridor lease"));
                }
                let target = DeviceTransferTarget::new(
                    allocation.buffer_arc(),
                    range.offset,
                    payload.bytes,
                )?;
                retained.push(Arc::clone(allocation));
                if let Some(host_chunk) = source.host_chunk {
                    let offset = source
                        .host_offset
                        .checked_add(payload.source_offset)
                        .ok_or_else(|| be("moe pager: Prefill host source offset overflow"))?;
                    let src = self.host_store[host_chunk]
                        .range(offset, payload.bytes)
                        .ok_or_else(|| be("moe pager: async Prefill source range out of bounds"))?;
                    copies.push(PrefillCopy::Memory {
                        bank: bank_id,
                        src: src.as_ptr() as usize,
                        len: src.len(),
                        target,
                        _owner: Arc::clone(&self.host_store[host_chunk].bytes),
                    });
                } else {
                    // Block ids stay in the source size-class store even when destination
                    // spans live on unrelated shards or use a larger lane capacity stride.
                    let host = self.pools[*source_pool]
                        .host
                        .as_ref()
                        .ok_or_else(|| be("moe pager: tiered Prefill bank has no host reader"))?;
                    let first = u32::try_from(payload.first_expert)
                        .map_err(|_| be("moe pager: Prefill source expert id exceeds u32"))?;
                    let block_base = source
                        .block_base
                        .checked_add(first)
                        .ok_or_else(|| be("moe pager: Prefill source block id overflow"))?;
                    copies.push(PrefillCopy::Tiered {
                        bank: bank_id,
                        host: Arc::clone(host),
                        block_base,
                        n_blocks: payload.experts,
                        block_bytes: source.stride_bytes,
                        target,
                    });
                }
            }
        }

        let lane = placement.lane;
        self.prefill_loaded.retain(|loaded| {
            self.prefill_placement
                .get(loaded)
                .is_none_or(|p| p.lane != lane)
        });
        self.prefill_lane_layer[lane] = Some(placement.layer_base);
        Ok(Some(PrefillCopyJob {
            buf_id,
            transfer_plan: Arc::clone(&self.transfer_plan),
            copies,
            _allocations: retained,
        }))
    }

    pub(crate) fn complete_prefill_layer_cpu(&mut self, buf_id: usize) -> Result<()> {
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: completed layer has no Prefill placement"))?;
        if self.prefill_lane_layer[placement.lane] != Some(placement.layer_base) {
            return Err(be(format!(
                "moe pager: stale async Prefill completion (buf={buf_id}, lane={}, expected_layer={}, current_layer={:?})",
                placement.lane,
                placement.layer_base,
                self.prefill_lane_layer[placement.lane],
            )));
        }
        self.mark_layer_bank_current(buf_id)
    }

    /// A drained producer failed before publishing the complete layer. Keep its leases, but
    /// remove the pending marker so a later attempt can upload the entire lane again.
    pub(crate) fn abort_prefill_layer_cpu(&mut self, buf_id: usize) {
        let Some(placement) = self.prefill_placement.get(&buf_id) else {
            return;
        };
        let lane = placement.lane;
        if self.prefill_lane_layer[lane] != Some(placement.layer_base) {
            return;
        }
        self.prefill_lane_layer[lane] = None;
        self.prefill_loaded.retain(|id| {
            self.prefill_placement
                .get(id)
                .is_none_or(|other| other.lane != lane)
        });
    }

    /// Call only after the uploader is joined. Resolve cancelled/unreported pending jobs without
    /// discarding any completely uploaded lane or returning leases still held by compute.
    pub(crate) fn abort_pending_prefill_layers_cpu(&mut self) {
        let pending: Vec<_> = self
            .prefill_placement
            .iter()
            .filter_map(|(&id, placement)| {
                (self.prefill_lane_layer[placement.lane] == Some(placement.layer_base)
                    && !self.prefill_loaded.contains(&id))
                .then_some(id)
            })
            .collect();
        for id in pending {
            self.abort_prefill_layer_cpu(id);
        }
    }

    pub fn mark_layer_bank_current(&mut self, buf_id: usize) -> Result<()> {
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: no prefill placement for registered buffer"))?;
        let lane = placement.lane;
        if self.prefill_lane_layer[lane] != Some(placement.layer_base) {
            self.prefill_loaded.retain(|loaded| {
                self.prefill_placement
                    .get(loaded)
                    .is_none_or(|p| p.lane != lane)
            });
            self.prefill_lane_layer[lane] = Some(placement.layer_base);
        }
        let banks = self
            .prefill_layers
            .iter()
            .find(|layer| layer.layer_base == placement.layer_base)
            .map(|layer| layer.banks.clone())
            .ok_or_else(|| be("moe pager: current layer missing from prefill layout"))?;
        self.prefill_loaded.extend(banks);
        Ok(())
    }

    pub fn layer_byte_offset(&self, buf_id: usize) -> Result<usize> {
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: no prefill placement for registered buffer"))?;
        if placement.spans.len() != 1 {
            return Err(be(
                "fragmented Prefill bank has no single byte offset; use its LUT",
            ));
        }
        self.prefill_allocations
            .get(placement.spans[0].allocation)
            .map(|allocation| allocation.range().offset)
            .ok_or_else(|| be("moe pager: Prefill allocation index is stale"))
    }

    /// Initial free-lane fill plus the future layer that replaces the current layer's lane once
    /// its GPU segment signals completion. This is a producer/consumer ring: topology chooses the
    /// depth, but actual Attention/DeltaNet completion timing drives every refill.
    pub fn prefill_successors(
        &self,
        buf_id: usize,
        next_chunk: bool,
    ) -> Result<(Vec<usize>, Option<usize>)> {
        let layer_base = self
            .prefill_placement
            .get(&buf_id)
            .map(|p| p.layer_base)
            .ok_or_else(|| be("moe pager: next-layer query on an unplaced buffer"))?;
        let idx = self
            .prefill_layers
            .iter()
            .position(|layer| layer.layer_base == layer_base)
            .ok_or_else(|| be("moe pager: current layer missing from prefill order"))?;
        let lanes = self.prefill_lane_layer.len();
        let initial = if idx == 0 {
            self.prefill_layers
                .iter()
                .skip(1)
                .take(lanes.saturating_sub(1))
                .filter_map(|layer| layer.banks.first().copied())
                .collect()
        } else {
            Vec::new()
        };
        let replacement =
            prefill_replacement_index(idx, self.prefill_layers.len(), lanes, next_chunk)
                .and_then(|next| self.prefill_layers.get(next))
                .and_then(|layer| layer.banks.first().copied());
        Ok((initial, replacement))
    }

    /// The LUT tape buffer every windowed dispatch binds (see the `tape` field's doc).
    pub fn tape(&self) -> &dyn Buffer {
        self.tape.as_ref()
    }

    pub(crate) fn retained_tape(&self) -> Arc<dyn Buffer> {
        Arc::clone(&self.tape)
    }

    /// Model-layer index encoded by a registered expert bank's global block range.
    pub(crate) fn registered_layer(&self, buf_id: usize, n_expert: usize) -> Result<u32> {
        if n_expert == 0 {
            return Err(be("moe pager: cannot derive a layer with zero experts"));
        }
        let (_, _, source) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: layer queried an unregistered buffer"))?;
        Ok(source.layer_base / n_expert as u32)
    }

    /// Whether ALL `n_expert` experts of `buf_id`'s layer are resident in its pool — the
    /// no-readback inline gate for a small-m (decode) layer: when true, any routing the GPU
    /// picks is covered, so the host needs no routing knowledge at all.
    pub fn all_resident(&self, buf_id: usize, n_expert: usize) -> bool {
        let (_, pool, src) = match self.sources.get(&buf_id) {
            Some(s) => s,
            None => return false,
        };
        let pager = &self.pools[*pool].pager;
        (0..n_expert as u32).all(|e| pager.is_resident(src.block_base + e))
    }

    /// Return one bit per routed slot whose expert is resident in every supplied role. This is a
    /// read-only Decode scheduling query used to launch complete hit triplets while the remaining
    /// experts are promoted. Each role's size pool opens its own pager epoch before those hits are
    /// touched, protecting every in-flight role from later miss insertions.
    pub fn routed_roles_resident_mask(&self, buf_ids: &[usize], ids: &[u32]) -> Result<u32> {
        if ids.len() > u32::BITS as usize {
            return Err(be("moe pager: routed residency mask exceeds 32 slots"));
        }
        let mut mask = if ids.len() == 32 {
            u32::MAX
        } else {
            (1u32 << ids.len()) - 1
        };
        for &buf_id in buf_ids {
            let (_, pool, src) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: residency mask queried an unregistered buffer"))?;
            for (slot, &expert) in ids.iter().enumerate() {
                if !self.pools[*pool].pager.is_resident(src.block_base + expert) {
                    mask &= !(1u32 << slot);
                }
            }
        }
        Ok(mask)
    }

    /// Classify one predicted logical expert without changing either cache's replacement order.
    /// Role blocks already present in VRAM are filtered out. A bounded host tier reports `Ram`
    /// only when every remaining role is immediately readable; SSD work is returned as an owned
    /// plan so the caller can perform it after releasing the GPU pager lock.
    pub(crate) fn expert_prefetch_source(
        &self,
        role_buf_ids: &[usize],
        local_id: u32,
    ) -> Result<ExpertPrefetchSource> {
        if self
            .gpu_decode_owner
            .as_ref()
            .is_some_and(|o| o.linked_owner() && o.owned_active())
        {
            // CPU snapshots are frozen during device ownership. Speculation may
            // resume after the explicit phase handoff, never as a second owner.
            return Ok(ExpertPrefetchSource::Loading);
        }
        let mut seen = HashSet::with_capacity(role_buf_ids.len());
        let mut bytes = 0usize;
        let mut loading = false;
        let mut ssd = Vec::new();
        for &buf_id in role_buf_ids {
            if !seen.insert(buf_id) {
                continue;
            }
            let (_, pool_idx, src) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: prefetch named an unregistered expert bank"))?;
            if src.stride_bytes == 0 || !src.bank_bytes.is_multiple_of(src.stride_bytes) {
                return Err(be("moe pager: invalid prefetched expert bank geometry"));
            }
            let n_expert = src.bank_bytes / src.stride_bytes;
            if local_id as usize >= n_expert {
                return Err(be(format!(
                    "moe pager: prefetched expert {local_id} exceeds a {n_expert}-expert bank"
                )));
            }
            let pool = &self.pools[*pool_idx];
            let id = src.block_base + local_id;
            if pool.pager.is_resident(id) {
                continue;
            }
            bytes = bytes.saturating_add(src.stride_bytes);
            let Some(host) = pool.host.as_ref() else {
                continue;
            };
            match host.block_state(id)? {
                InclusiveBlockState::Ready => {}
                InclusiveBlockState::Loading => loading = true,
                InclusiveBlockState::Absent => ssd.push((Arc::clone(host), id)),
            }
        }
        if bytes == 0 {
            Ok(ExpertPrefetchSource::Resident)
        } else if !ssd.is_empty() {
            Ok(ExpertPrefetchSource::Ssd(PreparedHostPrefetch {
                blocks: ssd,
            }))
        } else if loading {
            Ok(ExpertPrefetchSource::Loading)
        } else {
            Ok(ExpertPrefetchSource::Ram { bytes })
        }
    }

    /// LRU maintenance for an inline-recorded (no-readback) layer: mark all `n_expert` blocks
    /// MRU. Callers gate on [`Self::all_resident`], so every touch is a hit — no uploads, no LUT
    /// mutation (the property that makes inline recording safe while earlier segments are still
    /// in flight).
    pub fn touch_all_hits(&mut self, buf_id: usize, n_expert: usize) -> Result<()> {
        let (_, pool, src) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: touch on an unregistered buffer"))?;
        let block_base = src.block_base;
        let pager = &mut self.pools[*pool].pager;
        pager.begin_batch();
        let prof = pager_profile::active();
        for e in 0..n_expert as u32 {
            let t0 = prof.then(std::time::Instant::now);
            let r = pager.pager.touch(block_base + e);
            if let Some(t0) = t0 {
                let evicted = match r {
                    Resolution::Hit { .. } => false,
                    Resolution::Miss { evicted, .. } => evicted.is_some(),
                };
                pager_profile::record_gpu_cache_lookup(
                    matches!(r, Resolution::Hit { .. }),
                    evicted,
                    t0.elapsed(),
                );
            }
            debug_assert!(
                matches!(r, Resolution::Hit { .. }),
                "touch_all_hits on a non-resident block (all_resident gate violated)"
            );
        }
        Ok(())
    }

    /// Open a touch batch on `buf_id`'s pool — call once per (layer, role) residency resolution,
    /// BEFORE [`Self::push_role_cpu`] resolves that batch. The epoch protects earlier ids from
    /// later misses while multiple direct copies are recorded.
    pub fn begin_batch(&mut self, buf_id: usize) -> Result<()> {
        let (_, pool, _) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: begin_batch on an unregistered buffer"))?;
        self.pools[*pool].pager.begin_batch();
        Ok(())
    }

    /// Open one epoch in every logical size pool used by the supplied roles. Gate, Up and Down then
    /// remain eviction-protected until the complete routed set has been resolved, including models
    /// whose Down blocks use a different size class from Gate/Up.
    pub fn begin_role_batches(&mut self, buf_ids: &[usize]) -> Result<bool> {
        for &buf_id in buf_ids {
            self.sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: role begin_batch on an unregistered buffer"))?;
        }
        if buf_ids.is_empty() {
            return Ok(false);
        }
        for (role_idx, &buf_id) in buf_ids.iter().enumerate() {
            let pool_idx = self.sources[&buf_id].1;
            let already_open = buf_ids[..role_idx]
                .iter()
                .any(|previous| self.sources[previous].1 == pool_idx);
            if already_open {
                continue;
            }
            self.pools[pool_idx].pager.begin_batch();
        }
        Ok(true)
    }

    /// Demand-touch a known-resident routed set without building host-transfer plans.
    /// The caller holds the pager lock across validation and all touches.
    pub(crate) fn touch_routed_hits(&mut self, buf_ids: &[usize], ids: &[u32]) -> Result<()> {
        for &buf_id in buf_ids {
            let (_, pool, src) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: routed hit on an unregistered buffer"))?;
            if src.stride_bytes == 0 || !src.bank_bytes.is_multiple_of(src.stride_bytes) {
                return Err(be("moe pager: invalid routed hit bank geometry"));
            }
            let n_expert = src.bank_bytes / src.stride_bytes;
            let slots = self.pools[*pool]
                .pager
                .lut_words(src.block_base as usize, n_expert);
            if ids.iter().any(|&id| {
                slots
                    .get(id as usize)
                    .is_none_or(|&slot| slot == NOT_RESIDENT)
            }) {
                return Err(be("moe pager: routed hit set contains a missing expert"));
            }
        }
        let call = self.trace.as_mut().map(PagerTrace::begin_call);
        for &buf_id in buf_ids {
            let (role, pool, src) = &self.sources[&buf_id];
            let n_expert = src.bank_bytes / src.stride_bytes;
            for &expert in ids {
                let id = src.block_base + expert;
                let plan = self.pools[*pool].pager.plan_cpu_push(id, false)?;
                debug_assert!(plan.is_none(), "validated resident set cannot be promoted");
                if let (Some(trace), Some(call)) = (self.trace.as_mut(), call) {
                    trace.records.push(PagerTraceRecord {
                        call,
                        pool: *pool as u32,
                        layer: src.layer_base / n_expert as u32,
                        expert,
                        block_id: id,
                        bytes: src.stride_bytes.min(u32::MAX as usize) as u32,
                        evicted: TRACE_NO_EVICTION,
                        role: *role,
                        gpu_hit: true,
                    });
                }
            }
        }
        Ok(())
    }

    pub(crate) fn down_overlap_supported(&self, gate: usize, up: usize, down: usize) -> bool {
        let (Some(gate), Some(up), Some(down)) = (
            self.sources.get(&gate),
            self.sources.get(&up),
            self.sources.get(&down),
        ) else {
            return false;
        };
        // Bounded host promotion may recycle an upload source; a shared GPU pool may evict
        // an in-flight Gate/Up block. Keep the upload sources and physical pools independent.
        self._host_tier.is_none()
            && gate.2.host_chunk.is_some()
            && up.2.host_chunk.is_some()
            && down.2.host_chunk.is_some()
            && down.1 != gate.1
            && down.1 != up.1
    }

    /// Open one epoch for several roles only when they share a logical size pool. This is the
    /// original combined-role path used by ordinary paging; cross-pool batching is reserved for
    /// the Decode hit-first schedule that explicitly protects every involved pool.
    pub fn begin_shared_batch(&mut self, buf_ids: &[usize]) -> Result<bool> {
        let mut pool_idx = None;
        for &buf_id in buf_ids {
            let (_, pool, _) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: shared begin_batch on an unregistered buffer"))?;
            match pool_idx {
                Some(existing) if existing != *pool => return Ok(false),
                None => pool_idx = Some(*pool),
                _ => {}
            }
        }
        let Some(pool_idx) = pool_idx else {
            return Ok(false);
        };
        self.pools[pool_idx].pager.begin_batch();
        Ok(true)
    }

    pub(crate) fn cpu_miss_source_supported(&self, roles: [usize; 3], push: bool) -> bool {
        roles.into_iter().all(|role| {
            let Some((_, pool, src)) = self.sources.get(&role) else {
                return false;
            };
            let pager = &self.pools[*pool].pager;
            let owner = src.host_chunk.and_then(|chunk| self.host_store.get(chunk));
            self.pools[*pool].host.is_none()
                && src.stride_bytes != 0
                && owner.is_some_and(|owner| {
                    src.host_offset
                        .checked_add(src.bank_bytes)
                        .is_some_and(|end| end <= owner.bytes.len())
                })
                && (!push
                    || pager.unified.as_ref().map_or_else(
                        || {
                            pager.arenas.iter().all(|arena| {
                                crate::as_vk_buf(arena.buffer.as_ref())
                                    .ok()
                                    .and_then(|buf| buf.mapped_ptr())
                                    .is_some()
                            })
                        },
                        |backing| backing.pool.cpu_miss_push_mapped(),
                    ))
        })
    }

    /// Borrow only permanent full-RAM sources; their owners outlive asynchronous CPU jobs.
    pub(crate) fn cpu_miss_experts(
        &self,
        role_ids: [usize; 3],
        ids: &[u32],
        slots: &[usize],
        push: bool,
    ) -> Option<Vec<crate::cpu_miss::Expert>> {
        if ids.len() != slots.len()
            || !(1..=3).contains(&ids.len())
            || !self.cpu_miss_source_supported(role_ids, push)
        {
            return None;
        }
        let mut experts = Vec::with_capacity(ids.len());
        for (&id, &slot) in ids.iter().zip(slots) {
            let [gate, up, down] = role_ids.map(|role| {
                let (_, _, src) = self.sources.get(&role)?;
                if id as usize >= src.bank_bytes / src.stride_bytes {
                    return None;
                }
                let owner = Arc::clone(&self.host_store.get(src.host_chunk?)?.bytes);
                let offset = src
                    .host_offset
                    .checked_add(id as usize * src.stride_bytes)?;
                crate::cpu_miss::Weight::new(owner, offset, src.stride_bytes)
            });
            experts.push(crate::cpu_miss::Expert {
                slot,
                weights: [gate?, up?, down?],
            });
        }
        Some(experts)
    }

    /// Same admission/LRU as ordinary promotion. The CPU worker copies the full packed payload
    /// only after its computed result was submitted; all live GPU hits are epoch-protected.
    pub(crate) fn prepare_cpu_miss_push(
        &mut self,
        role_ids: [usize; 3],
        ids: &[u32],
        experts: &mut [crate::cpu_miss::Expert],
    ) -> Result<()> {
        for (r, role_id) in role_ids.into_iter().enumerate() {
            let (_, pool, src) = self.sources.get(&role_id).expect("CPU sources validated");
            for (&id, expert) in ids.iter().zip(experts.iter_mut()) {
                if let Some(plan) = self.pools[*pool]
                    .pager
                    .plan_cpu_push(src.block_base + id, false)?
                {
                    expert.weights[r].set_target(plan.target)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn discard_cpu_miss(&mut self, roles: [usize; 3], ids: &[u32]) {
        for role in roles {
            let (_, pool, src) = &self.sources[&role];
            let pager = &mut self.pools[*pool].pager;
            for &id in ids {
                let block = src.block_base + id;
                pager.pager.evict(block);
                pager.lut_host[block as usize] = NOT_RESIDENT;
                pager.lut_dirty = true;
            }
        }
    }

    /// Runtime Decode upload path backed by the unique CPU expert store. Every miss targets its
    /// final LRU slot and is submitted through the frozen session transfer plan. Earlier readers
    /// must be drained or protected by the current role epoch and immutable LUT windows.
    pub(crate) fn push_role_cpu<E: TransferExecutor>(
        &mut self,
        executor: &E,
        buf_id: usize,
        local_ids: &[u32],
        scan: bool,
    ) -> Result<PreparedHostPush> {
        self.push_roles_cpu(executor, &[(buf_id, local_ids)], scan)
    }

    /// Resolve several roles in caller order within each independent size pool, then move all
    /// resulting misses as one transfer batch. This preserves each pool's exact LRU/LUT decisions
    /// while allowing differently-sized Gate/Up/Down banks to share one full-RAM, bounded-RAM or
    /// SSD-to-device batch. The caller must have opened one epoch for every involved pool first.
    pub(crate) fn push_roles_cpu<E: TransferExecutor>(
        &mut self,
        executor: &E,
        roles: &[(usize, &[u32])],
        scan: bool,
    ) -> Result<PreparedHostPush> {
        if roles.is_empty() {
            return Ok(PreparedHostPush {
                requested: 0,
                bytes: 0,
                transfer: PreparedTransfer::default(),
            });
        }
        let mut resolved = Vec::with_capacity(roles.len());
        for &(buf_id, local_ids) in roles {
            let (role, pool, src) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: DMA stage on an unregistered buffer"))?;
            if src.stride_bytes == 0 || !src.bank_bytes.is_multiple_of(src.stride_bytes) {
                return Err(be("moe pager: invalid registered expert bank geometry"));
            }
            let n_expert = u32::try_from(src.bank_bytes / src.stride_bytes)
                .map_err(|_| be("moe pager: expert count exceeds u32"))?;
            if n_expert == 0 {
                return Err(be("moe pager: registered expert bank is empty"));
            }
            resolved.push((
                *role,
                *pool,
                src.stride_bytes,
                src.block_base,
                src.layer_base / n_expert,
                src.host_chunk,
                src.host_offset,
                local_ids,
            ));
        }
        let requested = resolved.iter().map(|entry| entry.7.len()).sum();
        let trace_call = self.trace.as_mut().map(PagerTrace::begin_call);
        let Self {
            pools,
            host_store,
            transfer_plan,
            trace,
            ..
        } = self;
        let transfer_plan = Arc::clone(transfer_plan);
        let mut transfer = PreparedTransfer::default();
        let mut transfer_bytes = 0usize;
        let mut resident_uploads: Vec<(&[u8], DeviceTransferTarget)> = Vec::new();
        for first_role_idx in 0..resolved.len() {
            let pool_idx = resolved[first_role_idx].1;
            if resolved[..first_role_idx]
                .iter()
                .any(|entry| entry.1 == pool_idx)
            {
                continue;
            }
            let pool = &mut pools[pool_idx];
            let pool_requested = resolved
                .iter()
                .filter(|entry| entry.1 == pool_idx)
                .map(|entry| entry.7.len())
                .sum();
            if let Some(host) = pool.host.as_ref().cloned() {
                // Resolve in caller order within this pool first: pools have independent LRUs, so
                // grouping them cannot change victim selection or LUT contents.
                let mut promotions = Vec::with_capacity(pool_requested);
                let mut targets = Vec::with_capacity(pool_requested);
                for &(role, role_pool, stride, block_base, layer, _, _, local_ids) in &resolved {
                    if role_pool != pool_idx {
                        continue;
                    }
                    for &lid in local_ids {
                        let id = block_base + lid;
                        let plan = pool.pager.plan_inclusive_cpu_push(
                            id,
                            pool.exchange_slot
                                .as_mut()
                                .expect("tiered pool has an exchange slot"),
                            scan,
                        )?;
                        if let (Some(trace), Some(call)) = (trace.as_mut(), trace_call) {
                            trace.records.push(PagerTraceRecord {
                                call,
                                pool: pool_idx as u32,
                                layer,
                                expert: lid,
                                block_id: id,
                                bytes: stride.min(u32::MAX as usize) as u32,
                                evicted: plan
                                    .as_ref()
                                    .and_then(|plan| plan.evicted)
                                    .unwrap_or(TRACE_NO_EVICTION),
                                role,
                                gpu_hit: plan.is_none(),
                            });
                        }
                        let Some(plan) = plan else {
                            continue;
                        };
                        transfer_bytes = transfer_bytes.saturating_add(stride);
                        let target = targets.len();
                        targets.push(plan.target);
                        promotions.push((id, plan.evicted, target));
                    }
                }
                let collected = std::sync::Mutex::new(PreparedTransfer::default());
                host.promote_batch(&promotions, |bytes, target| {
                    let mut local = PreparedTransfer::default();
                    transfer_plan.prepare_upload(executor, bytes, &targets[target], &mut local)?;
                    collected.lock().unwrap().append(local);
                    Ok(())
                })?;
                transfer.append(collected.into_inner().unwrap());
            } else {
                for &(
                    role,
                    role_pool,
                    stride,
                    block_base,
                    layer,
                    host_chunk,
                    host_base,
                    local_ids,
                ) in &resolved
                {
                    if role_pool != pool_idx {
                        continue;
                    }
                    for &lid in local_ids {
                        let local = lid as usize;
                        let id = block_base + lid;
                        let host_chunk = host_chunk.ok_or_else(|| {
                            be("moe pager: resident Host Store source has no chunk")
                        })?;
                        let src = host_base
                            .checked_add(local.saturating_mul(stride))
                            .ok_or_else(|| be("moe pager: expert host offset overflow"))?;
                        let plan = pool.pager.plan_cpu_push(id, scan)?;
                        if let (Some(trace), Some(call)) = (trace.as_mut(), trace_call) {
                            trace.records.push(PagerTraceRecord {
                                call,
                                pool: pool_idx as u32,
                                layer,
                                expert: lid,
                                block_id: id,
                                bytes: stride.min(u32::MAX as usize) as u32,
                                evicted: plan
                                    .as_ref()
                                    .and_then(|plan| plan.evicted)
                                    .unwrap_or(TRACE_NO_EVICTION),
                                role,
                                gpu_hit: plan.is_none(),
                            });
                        }
                        if let Some(plan) = plan {
                            transfer_bytes = transfer_bytes.saturating_add(stride);
                            let bytes =
                                host_store[host_chunk].range(src, stride).ok_or_else(|| {
                                    be("moe pager: expert CPU-store range out of bounds")
                                })?;
                            resident_uploads.push((bytes, plan.target));
                        }
                    }
                }
            }
        }
        transfer_plan.prepare_upload_batch(
            executor,
            resident_uploads
                .iter()
                .map(|(bytes, target)| (*bytes, target)),
            &mut transfer,
        )?;
        Ok(PreparedHostPush {
            requested,
            bytes: transfer_bytes,
            transfer,
        })
    }

    /// Admit one predicted expert across its registered role banks without opening a new epoch.
    /// The current layer's real demand batch therefore stays protected while prediction fills
    /// only cold capacity. Roles are grouped by size class because each class has an independent
    /// VRAM/RAM LRU; the returned transfer still submits all resulting regions together.
    pub(crate) fn prefetch_roles_cpu<E: TransferExecutor>(
        &mut self,
        executor: &E,
        role_buf_ids: &[usize],
        local_id: u32,
    ) -> Result<PreparedHostPush> {
        if self
            .gpu_decode_owner
            .as_ref()
            .is_some_and(|o| o.linked_owner() && o.owned_active())
        {
            return Ok(PreparedHostPush {
                requested: 0,
                bytes: 0,
                transfer: PreparedTransfer::default(),
            });
        }
        type PrefetchEntry = (usize, u32, Option<usize>, usize);
        let mut by_pool: BTreeMap<usize, Vec<PrefetchEntry>> = BTreeMap::new();
        let mut seen = HashSet::with_capacity(role_buf_ids.len());
        for &buf_id in role_buf_ids {
            if !seen.insert(buf_id) {
                continue;
            }
            let (_, pool, src) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: prefetch named an unregistered expert bank"))?;
            if src.stride_bytes == 0 || !src.bank_bytes.is_multiple_of(src.stride_bytes) {
                return Err(be("moe pager: invalid prefetched expert bank geometry"));
            }
            let n_expert = src.bank_bytes / src.stride_bytes;
            if local_id as usize >= n_expert {
                return Err(be(format!(
                    "moe pager: prefetched expert {local_id} exceeds a {n_expert}-expert bank"
                )));
            }
            let host_offset = src
                .host_offset
                .checked_add(local_id as usize * src.stride_bytes)
                .ok_or_else(|| be("moe pager: prefetched host offset overflow"))?;
            by_pool.entry(*pool).or_default().push((
                src.stride_bytes,
                src.block_base + local_id,
                src.host_chunk,
                host_offset,
            ));
        }

        let requested = by_pool.values().map(Vec::len).sum();
        let Self {
            pools,
            host_store,
            transfer_plan,
            ..
        } = self;
        let transfer_plan = Arc::clone(transfer_plan);
        let mut transfer = PreparedTransfer::default();
        let mut transfer_bytes = 0usize;
        for (pool_idx, entries) in by_pool {
            let pool = &mut pools[pool_idx];
            if let Some(host) = pool.host.as_ref().cloned() {
                let mut promotions = Vec::with_capacity(entries.len());
                let mut targets = Vec::with_capacity(entries.len());
                for &(_, id, _, _) in &entries {
                    let Some(plan) = pool.pager.plan_inclusive_prefetch_cpu_push(
                        id,
                        pool.exchange_slot
                            .as_mut()
                            .expect("tiered pool has an exchange slot"),
                    )?
                    else {
                        continue;
                    };
                    transfer_bytes = transfer_bytes.saturating_add(plan.target.len());
                    let target = targets.len();
                    targets.push(plan.target);
                    promotions.push((id, plan.evicted, target));
                }
                let collected = std::sync::Mutex::new(PreparedTransfer::default());
                host.promote_batch(&promotions, |bytes, target| {
                    let mut local = PreparedTransfer::default();
                    transfer_plan.prepare_upload(executor, bytes, &targets[target], &mut local)?;
                    collected.lock().unwrap().append(local);
                    Ok(())
                })?;
                transfer.append(collected.into_inner().unwrap());
            } else {
                for &(stride, id, host_chunk, host_offset) in &entries {
                    let Some(plan) = pool.pager.plan_prefetch_cpu_push(id)? else {
                        continue;
                    };
                    transfer_bytes = transfer_bytes.saturating_add(stride);
                    let chunk = host_chunk.ok_or_else(|| {
                        be("moe pager: prefetched Host Store source has no chunk")
                    })?;
                    let bytes = host_store[chunk]
                        .range(host_offset, stride)
                        .ok_or_else(|| {
                            be("moe pager: prefetched Host Store range out of bounds")
                        })?;
                    transfer_plan.prepare_upload(executor, bytes, &plan.target, &mut transfer)?;
                }
            }
        }
        Ok(PreparedHostPush {
            requested,
            bytes: transfer_bytes,
            transfer,
        })
    }

    /// Upload one whole layer from the unique host store into its dynamic-ring placement.
    /// Load-time layout validation guarantees that every role bank and alignment gap has the same
    /// relative offset on both sides, so there is no pack/reorder pass.
    pub(crate) fn push_prefill_layer_cpu<E: TransferExecutor>(
        &mut self,
        executor: &E,
        buf_id: usize,
    ) -> Result<bool> {
        self.enter_prefill_layer(executor)?;
        if self.layer_bank_current(buf_id)? {
            return Ok(false);
        }
        if self.layer_bank_pending(buf_id)? {
            return Err(be(
                "moe pager: synchronous Prefill push raced an async upload",
            ));
        }
        let job = self
            .prepare_prefill_layer_cpu(executor, buf_id)?
            .ok_or_else(|| be("moe pager: failed to prepare synchronous Prefill layer"))?;
        if let Err(error) = job.execute(executor) {
            self.abort_prefill_layer_cpu(buf_id);
            return Err(error);
        }
        self.complete_prefill_layer_cpu(buf_id)?;
        Ok(true)
    }

    /// Freeze absolute expert addresses for whole-layer Prefill. Every expert is contiguous, but
    /// successive experts may belong to different physical shards. The kernel LUT format stays
    /// identical to Decode and to the original single-range Prefill path.
    pub fn layer_lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        if *tape_cursor + n_expert > self.tape_words {
            return Err(be(format!(
                "moe pager: LUT tape overflow ({} + {n_expert} > {} words)",
                *tape_cursor, self.tape_words,
            )));
        }
        let (_, _source_pool, source) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: layer LUT on an unregistered buffer"))?;
        let placement = self
            .prefill_placement
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: layer LUT has no Prefill placement"))?;
        if n_expert != source.bank_bytes / source.stride_bytes {
            return Err(be(
                "moe pager: Prefill LUT expert count differs from its source",
            ));
        }
        let payloads = prefill_bank_payloads(&placement.spans, source.stride_bytes, n_expert)?;
        let mut addresses = Vec::with_capacity(n_expert);
        for payload in payloads {
            let allocation = self
                .prefill_allocations
                .get(payload.allocation)
                .ok_or_else(|| be("moe pager: layer LUT allocation disappeared"))?;
            let range = allocation.range();
            if payload.bytes > range.requested_len {
                return Err(be("moe pager: Prefill LUT span exceeds its corridor lease"));
            }
            let bank_addr = allocation.base_addr() + range.offset as u64;
            for expert in 0..payload.experts {
                let offset = expert
                    .checked_mul(source.stride_bytes)
                    .ok_or_else(|| be("moe pager: Prefill expert address overflow"))?;
                addresses.push(
                    bank_addr
                        .checked_add(offset as u64)
                        .ok_or_else(|| be("moe pager: Prefill device address overflow"))?,
                );
            }
        }
        let base = as_vk_buf(self.tape.as_ref())?
            .mapped_ptr()
            .ok_or_else(|| be("pager LUT tape is not persistently mapped"))?;
        let dst = unsafe { base.add(*tape_cursor * 8).cast::<u64>() };
        for (expert, address) in addresses.into_iter().enumerate() {
            unsafe { dst.add(expert).write(address) };
        }
        let window = *tape_cursor as u32;
        *tape_cursor += n_expert;
        Ok(window)
    }

    /// Freeze `buf_id`'s layer LUT window — `n_expert` slot indices starting at its `layer_base`,
    /// copied from the pool's host mirror into the tape at `*tape_cursor` — and return the tape
    /// word offset the layer's dispatches pass as `lut_base` (`lut[base + local_id]`). Must be
    /// called AFTER `push_role_cpu` for that (layer, role) batch completed (the
    /// within-batch LUT rule: the window must reflect every id the batch touched). Errors on
    /// tape overflow instead of wrapping — a wrapped window could alias one an in-flight segment
    /// still reads (the cursor only resets after a full drain; see the `tape` field's doc).
    pub fn lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        let (_, pool, src) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: lut_window on an unregistered buffer"))?;
        if *tape_cursor + n_expert > self.tape_words {
            return Err(be(format!(
                "moe pager: LUT tape overflow ({} + {n_expert} > {} words) — one drain cycle \
                 recorded more layer windows than the tape holds",
                *tape_cursor, self.tape_words,
            )));
        }
        let slots = self.pools[*pool]
            .pager
            .lut_words(src.block_base as usize, n_expert);
        let mut addresses = Vec::with_capacity(n_expert);
        for &slot in slots {
            addresses.push(if slot == NOT_RESIDENT {
                0
            } else {
                self.pools[*pool].pager.slot_addr(slot)?
            });
        }
        // The tape is session-owned Staging (persistently mapped) and the region written is
        // fresh this drain cycle — no in-flight reader can see a partial window.
        let base = as_vk_buf(self.tape.as_ref())?
            .mapped_ptr()
            .ok_or_else(|| be("pager LUT tape is not persistently mapped"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                addresses.as_ptr(),
                base.add(*tape_cursor * 8).cast::<u64>(),
                n_expert,
            );
        }
        let w = *tape_cursor as u32;
        *tape_cursor += n_expert;
        Ok(w)
    }

    /// Plan a resident LUT offset for recording without publishing addresses or protecting slots.
    /// After ACK, publish the same window with `resident_lut_window` before submitting its reader.
    pub(crate) fn resident_lut_coordinates(
        &self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        let (_, _, source) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("resident LUT on an unregistered bank"))?;
        if n_expert == 0
            || source.stride_bytes == 0
            || source.stride_bytes.checked_mul(n_expert) != Some(source.bank_bytes)
        {
            return Err(be(
                "resident LUT expert count does not match registered bank",
            ));
        }
        let end = tape_cursor
            .checked_add(n_expert)
            .filter(|&end| end <= self.tape_words)
            .ok_or_else(|| be("resident LUT tape overflow"))?;
        let window =
            u32::try_from(*tape_cursor).map_err(|_| be("resident LUT tape offset exceeds u32"))?;
        *tape_cursor = end;
        Ok(window)
    }

    /// GPU routing is not host-known yet. Freeze every present address until the chunk drains.
    pub(crate) fn resident_lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        let _span = infr_core::timeline::span("gpu_resident_lut_freeze");
        if let Some(cache) = self.resident_lut_cache.as_mut() {
            let (_, pool, source) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("resident LUT on an unregistered bank"))?;
            let end = tape_cursor
                .checked_add(n_expert)
                .filter(|&end| end <= self.tape_words)
                .ok_or_else(|| be("resident LUT tape overflow"))?;
            let slots = self.pools[*pool]
                .pager
                .lut_words(source.block_base as usize, n_expert);
            let base = as_vk_buf(self.tape.as_ref())?
                .mapped_ptr()
                .ok_or_else(|| be("resident LUT tape is not mapped"))?;
            // Physical coordinates are immutable across exact unified leases. Only payload/LRU
            // ownership changes; freeze those coordinates until all readers have drained.
            for (expert, &slot) in slots.iter().enumerate() {
                let address = if slot == NOT_RESIDENT {
                    0
                } else {
                    let address = *cache.addresses[*pool]
                        .get(slot as usize)
                        .ok_or_else(|| be("resident LUT contains an invalid physical slot"))?;
                    cache.frozen[*pool][slot as usize] = 1;
                    address
                };
                unsafe {
                    base.add((*tape_cursor + expert) * 8)
                        .cast::<u64>()
                        .write(address);
                }
            }
            let window = *tape_cursor as u32;
            *tape_cursor = end;
            return Ok(window);
        }
        let window = self.lut_window(tape_cursor, buf_id, n_expert)?;
        let (_, pool, source) = self
            .sources
            .get(&buf_id)
            .expect("lut_window validated source");
        for &slot in self.pools[*pool]
            .pager
            .lut_words(source.block_base as usize, n_expert)
        {
            if slot != NOT_RESIDENT {
                self.frozen_lut_slots.insert(ExpertSlotId {
                    pool: *pool,
                    slot: slot as usize,
                });
            }
        }
        Ok(window)
    }

    /// A masked Decode dispatch can only dereference these routed ids. Retain the ordinary
    /// expert-indexed layout, but do not resolve/copy hundreds of unused addresses per role.
    pub(crate) fn routed_lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
        ids: &[u32],
    ) -> Result<u32> {
        let (_, pool, source) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: routed LUT on an unregistered buffer"))?;
        if tape_cursor
            .checked_add(n_expert)
            .is_none_or(|end| end > self.tape_words)
        {
            return Err(be("moe pager: routed LUT tape overflow"));
        }
        let pager = &self.pools[*pool].pager;
        let slots = pager.lut_words(source.block_base as usize, n_expert);
        // Validate before publishing or protecting anything; holes are never read by the mask.
        for &id in ids {
            if slots
                .get(id as usize)
                .is_none_or(|slot| *slot == NOT_RESIDENT)
            {
                return Err(be(
                    "moe pager: routed LUT id is outside the bank or not resident",
                ));
            }
        }
        let base = as_vk_buf(self.tape.as_ref())?
            .mapped_ptr()
            .ok_or_else(|| be("pager LUT tape is not persistently mapped"))?;
        for &id in ids {
            let slot = slots[id as usize];
            let address = pager.slot_addr(slot)?;
            unsafe {
                base.add((*tape_cursor + id as usize) * 8)
                    .cast::<u64>()
                    .write_unaligned(address);
            }
            self.frozen_lut_slots.insert(ExpertSlotId {
                pool: *pool,
                slot: slot as usize,
            });
        }
        let window = *tape_cursor as u32;
        *tape_cursor += n_expert;
        Ok(window)
    }

    /// Protect only the resident slots that the dispatch's routed local ids can dereference from
    /// its frozen LUT window. Protecting the full window would pin the pool's entire cache even
    /// though zero-count experts are never read, leaving no filler available for later runtime
    /// workspace claims in the same command stream.
    pub fn protect_lut_ids(&mut self, buf_id: usize, ids: &[u32]) -> Result<()> {
        let (_, pool, source) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: protect_lut_ids on an unregistered buffer"))?;
        let pool = *pool;
        let block_base = source.block_base as usize;
        let n_expert = source.bank_bytes / source.stride_bytes;
        let slots = self.pools[pool].pager.lut_words(block_base, n_expert);
        protect_routed_lut_slots(&mut self.frozen_lut_slots, pool, slots, ids)
    }

    fn pool_of(&self, buf_id: usize) -> Result<&Pool> {
        let (_, pool, _) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: arena/lut lookup on an unregistered buffer"))?;
        Ok(&self.pools[*pool])
    }

    /// Representative physical arena for compatibility with dispatch metadata. In Prefill it is
    /// the first span's shard, not a contiguous view of the whole bank; actual reads use the LUT.
    pub fn arena(&self, buf_id: usize) -> Result<&dyn Buffer> {
        if self.mode == MoeArenaMode::PrefillLayer {
            let placement = self
                .prefill_placement
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: no Prefill placement for arena buffer"))?;
            return self
                .prefill_allocations
                .get(placement.spans[0].allocation)
                .map(|allocation| allocation.buffer())
                .ok_or_else(|| be("moe pager: Prefill arena allocation disappeared"));
        }
        Ok(self.pool_of(buf_id)?.pager.arena_buffer())
    }

    /// Representative arena address retained in the paged push-constant ABI. Expert weights are
    /// addressed by absolute pointers in the LUT, including when a Prefill bank spans shards.
    pub fn arena_addr(&self, buf_id: usize) -> Result<u64> {
        if self.mode == MoeArenaMode::PrefillLayer {
            let placement = self
                .prefill_placement
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: no Prefill placement for arena address"))?;
            let allocation = self
                .prefill_allocations
                .get(placement.spans[0].allocation)
                .ok_or_else(|| be("moe pager: Prefill arena allocation disappeared"))?;
            let range = allocation.range();
            return Ok(allocation.base_addr() + range.offset as u64);
        }
        Ok(self.pool_of(buf_id)?.pager.arena_addr())
    }

    /// `buf_id`'s pool per-slot byte stride — the multiplier the paged kernels apply to the LUT
    /// slot index (see [`Self::arena_addr`]).
    pub fn slot_bytes(&self, buf_id: usize) -> Result<usize> {
        Ok(self.pool_of(buf_id)?.slot_bytes)
    }

    /// [`Self::arena`]'s LUT twin.
    pub fn lut(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.lut_buffer())
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): print each pool's hit/miss/eviction counters. Called
    /// after generation finishes (see the CLI's bench/run/serve exit paths) — cheap enough to
    /// always compute, only printed when asked.
    pub fn print_stats_if_enabled(&self) {
        self.print_stats_with_snapshot(None);
    }

    pub(crate) fn print_stats_with_owner(&self, backend: &VulkanBackend) {
        let snapshot = if self.print_stats {
            self.gpu_decode_owner
                .as_ref()
                .map(|owner| owner.owned_statistics(backend, self))
                .transpose()
        } else {
            Ok(None)
        };
        match snapshot {
            Ok(stats) => self.print_stats_with_snapshot(stats.flatten().as_deref()),
            Err(error) => {
                tracing::warn!(%error, "GPU-owned pager statistics unavailable; preserving residency authority");
                self.print_stats_with_snapshot(None);
            }
        }
    }

    fn print_stats_with_snapshot(&self, gpu_stats: Option<&[PagerStats]>) {
        if let Some(trace) = &self.trace {
            match trace.flush() {
                Ok(()) => tracing::info!(
                    "[moe pager] trace: path={} records={} calls={}",
                    trace.path.display(),
                    trace.records.len(),
                    trace.calls,
                ),
                Err(error) => tracing::error!(
                    "[moe pager] cannot write trace {}: {error}",
                    trace.path.display(),
                ),
            }
        }
        if !self.print_stats {
            return;
        }
        let gpu_owned = self
            .gpu_decode_owner
            .as_ref()
            .is_some_and(|owner| owner.owned_active());
        if gpu_owned && gpu_stats.is_none() {
            tracing::info!(
                "[moe pager] residency counters are GPU-owned; host LRU counters deferred until a layout handoff"
            );
        }
        for (index, p) in self.pools.iter().enumerate() {
            if !gpu_owned || gpu_stats.is_some() {
                let s = gpu_stats.map_or_else(|| p.pager.stats(), |stats| stats[index]);
                tracing::info!(
                    "[moe pager] shared/{:.1} MiB: {} slots={}",
                    p.slot_bytes as f64 / MIB_F64,
                    stats_suffix(&s),
                    p.pager.enabled_slots(),
                );
            }
            if let Some(host) = &p.host {
                let hs = host.stats();
                tracing::info!(
                    "[moe pager]   inclusive RAM: slots={} shadows={} preload={} ({:.3} GiB) \
                     hits={} ssd_reads={} ram_evictions={} gpu_evictions={} \
                     shadow_promotions={} shadow_releases={} promoted={:.3} GiB disk={:.3} GiB",
                    host.n_slots(),
                    hs.shadow_resident,
                    hs.preload_reads,
                    hs.bytes_preloaded as f64 / GIB_F64,
                    hs.ram_hits,
                    hs.ssd_reads,
                    hs.ram_evictions,
                    hs.gpu_evictions,
                    hs.shadow_promotions,
                    hs.shadow_releases,
                    hs.bytes_promoted as f64 / GIB_F64,
                    hs.bytes_read as f64 / GIB_F64,
                );
            }
        }
    }
}

/// `VulkanBackend::moe_pager`'s field type — a `Mutex` since decode touches the LRU and prefill
/// changes the shared arena interpretation from `execute_static` (`&VulkanBackend`).
pub type MoePagerCell = Mutex<Option<MoePagerSession>>;

// ─── Dense layer-streaming session ─────────────────────────────────────────────────────────────
//
// The MoE session above is demand-driven (routing is GPU-decided, residency resolves per touch);
// dense streaming is the SCHEDULE-driven policy `infr_core::pager`'s module doc names: a dense
// forward visits layers in one fixed order every pass, so the host knows every "miss" in advance
// and needs NO readbacks, NO LUT hop and NO paged kernel twins at all. One block = one per-layer
// weight tensor GROUP exactly as the seam uploads it (a fused qkv or gate_up concat is one
// block; split tensors are one block each) — every dense kernel already reads its weight from a
// `w_off` ELEMENT offset (the stacked-MoE-tensor convention), so a streamed dispatch computes the
// resident slot's base BYTE address (`arena_addr + slot * slot_bytes`, 64-bit — see
// `GpuPager::arena_addr`/`DensePagerSession::stage`) and rides the op's own `w_off` on top as a
// within-slot element offset, exactly like the resident path's binding + offset.
// Pools are keyed per (dtype, padded byte stride) tensor class — the same uniform-slot constraint
// as the MoE size pools, with dtype retained here because dense dispatch metadata is pool-level.
//
// Rejected alternatives (design notes for the seam this replaces):
//   - Descriptor-level (buffer, offset) rebinding: `Recorder::bind_descriptors` binds
//     `(buffer, 0, WHOLE_SIZE)` through ~seventy dispatch helpers — threading a per-binding
//     offset through every signature is a much bigger, riskier diff than reusing the `w_off`
//     element offset the kernels already take, and buys nothing (same descriptor write count).
//   - `-DPAGED` LUT twins of the dense kernels (the MoE route): pointless indirection — the host
//     knows the slot at record time, so the offset can be baked directly; a LUT hop would add a
//     device dependency for information the host already has.
//   - Embeddings / lm_head / norms / biases stay RESIDENT: norms and biases are consumed by ops
//     with no weight-offset support and are tiny (a few KiB/layer); token_embd/lm_head are read at
//     every token edge — streaming lm_head would add its full bytes to every token's PCIe bill
//     with zero locality to exploit, a strict loss.

/// The tier a streamed dense block's bytes come from when VRAM misses.
pub enum DenseBytes {
    /// One or more consecutive zero-copy views into the GGUF mmap, in upload order — a fused
    /// qkv/gate_up block lists its component tensors so the concat never materializes in host RAM.
    /// The fits-in-host-RAM fast path, and what every model took before the host tier existed.
    Mmap(Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>),
    /// The pool's host DRAM tier ([`DensePoolSpec::host`]), under this block's own `block_id` —
    /// the model does not fit host RAM either, so its bytes are read from the model file into a
    /// bounded arena instead of being left to the OS page cache.
    Host,
}

/// Where one streamed dense block's bytes live ([`DenseBytes`]), plus the block's schedule id
/// within its pool (ascending layer order — the cyclic-sweep key
/// `infr_core::pager::Pager::schedule` expects). The id keys BOTH tiers: a pool's host pager holds
/// exactly the same block set under the same ids, so one number locates a block in either.
pub struct DenseSource {
    pub bytes: DenseBytes,
    pub block_id: u32,
}

/// One dense pool's fixed layout: every block in it shares `slot_bytes` (the PADDED stride —
/// a multiple of 4 (u32 arena) AND of the pool dtype's block byte size, so a slot base is always
/// a whole number of quant blocks). The arena is a `bufferDeviceAddress` buffer read by 64-bit
/// pointer (see [`DensePagerSession`]), so `n_slots` is bounded only by the VRAM budget share (and
/// the seam's floor) — there is NO per-arena `maxStorageBufferRange` cap and NO u32 element-reach
/// cap (a slot's base byte address is computed in 64-bit; the op's `w_off` element offset rides on
/// top within the kernel). Contrast the resident/SSBO path, which those two caps DID bind.
pub struct DensePoolSpec {
    pub slot_bytes: usize,
    pub n_slots: usize,
    pub n_blocks: usize,
    /// This pool's tier BELOW VRAM, or `None` to read every miss from the mmap (the fast path).
    ///
    /// One host pager per pool rather than one per model: a pool is already exactly a block-size
    /// class, which is the uniform-slot shape [`HostPager`] needs, so the two tiers agree on both
    /// the block set and its ids with no mapping table between them.
    pub host: Option<Arc<HostPager>>,
}

struct DensePool {
    spec: DensePoolSpec,
    pager: GpuPager,
}

/// Layout for [`DensePagerSession::new`] — like [`MoePagerLayout`], sized up front so the session
/// exists (and `Backend::dense_paged` answers truthy) BEFORE the seam's weight-load closure binds
/// the first placeholder.
pub struct DensePagerLayout {
    pub pools: Vec<DensePoolSpec>,
    /// Pinned upload ring total bytes (independently fenced regions); `0` = [`ring_bytes`]'s
    /// floor. Each half is floored at the largest pool slot so one miss always fits.
    pub ring_bytes: usize,
}

/// One model's whole dense layer-streaming session: per-(dtype, stride) arena pools + the shared
/// pinned upload ring. Same ownership story as [`MoePagerSession`] (lives on the `VulkanBackend`
/// handle, `None` for every non-streamed model — zero cost on the resident path). A model is
/// either MoE-paged or dense-streamed, never both (the seam errors on the mixed case).
pub struct DensePagerSession {
    pools: Vec<DensePool>,
    /// `buffer_identity(placeholder)` -> (pool index, source) for every streamed block. A
    /// resident tensor's buffer is never registered here — the adapter's lookup misses and the
    /// op lowers through the ordinary resident path.
    sources: HashMap<usize, (usize, DenseSource)>,
    ring: Box<dyn Buffer>,
    ring_half_bytes: usize,
    ring_slots: usize,
    print_stats: bool,
}

impl DensePagerSession {
    pub fn new(vk: &VulkanBackend, layout: DensePagerLayout) -> Result<Self> {
        // The streamed kernels read the arena by 64-bit device address (native_weight_addr.glsl), so
        // BDA is required. It is probed and hard-errored globally at init (lib.rs, `caps()
        // .buffer_device_address`); assert here so a future refactor that lands a dense session on a
        // BDA-less device fails loudly rather than allocating an un-addressable arena.
        debug_assert!(
            vk.caps().buffer_device_address,
            "dense streaming needs bufferDeviceAddress (BDA arena)"
        );
        let mut pools = Vec::with_capacity(layout.pools.len());
        let mut max_slot = 4usize;
        for spec in layout.pools {
            max_slot = max_slot.max(spec.slot_bytes);
            pools.push(DensePool {
                // Dense-streaming pool: the arena is a `bufferDeviceAddress` buffer the streamed
                // kernels read through a 64-bit pointer, so it may span as much VRAM as the
                // budget allows — no `maxStorageBufferRange` cap (the pre-BDA ~4 GiB-per-pool
                // ceiling this lifts), no u32 element-reach cap.
                pager: GpuPager::new(vk, spec.n_blocks, spec.n_slots, spec.slot_bytes)?,
                spec,
            });
        }
        let ring_total = if layout.ring_bytes > 0 {
            layout.ring_bytes
        } else {
            ring_bytes(0, vk.cfg().paging.ring)
        };
        // Each half must hold the largest slot or `stage` could never make progress on that pool.
        let ring_slots = vk.cfg().paging.ring_slots.clamp(2, 8);
        let ring_half_bytes = ring_region_bytes(ring_total, ring_slots, max_slot);
        let ring = vk.alloc_uninit(ring_slots * ring_half_bytes, BufferUsage::Staging)?;
        Ok(Self {
            pools,
            sources: HashMap::new(),
            ring,
            ring_half_bytes,
            ring_slots,
            print_stats: vk.cfg().paging.stats,
        })
    }

    /// Register one streamed block — called from the seam's weight-load closure (once per
    /// streamed weight group) instead of uploading it. `pool` indexes [`DensePagerLayout::pools`]
    /// (the seam enumerates the layout and the registrations from the same plan, so a mismatch is
    /// a seam bug — validated loudly here).
    pub fn register(&mut self, pool: usize, buf_id: usize, source: DenseSource) -> Result<()> {
        let p = self
            .pools
            .get(pool)
            .ok_or_else(|| be(format!("dense pager: pool index {pool} out of range")))?;
        let total: usize = match &source.bytes {
            DenseBytes::Mmap(segments) => segments.iter().map(|s| expert_bytes(s).len()).sum(),
            // Asking the host tier for the size doubles as the check that the seam registered the
            // block there first — a `Host` source whose block is unknown below would otherwise
            // fail only later, mid-generation, on the first miss.
            DenseBytes::Host => {
                let host = p.spec.host.as_ref().ok_or_else(|| {
                    be(format!(
                        "dense pager: pool {pool} has no host tier for host-backed block {}",
                        source.block_id
                    ))
                })?;
                host.block_bytes(source.block_id).ok_or_else(|| {
                    be(format!(
                        "dense pager: block {} is not registered with pool {pool}'s host tier",
                        source.block_id
                    ))
                })?
            }
        };
        if total > p.spec.slot_bytes {
            return Err(be(format!(
                "dense pager: block bytes ({total}) exceed pool {pool}'s slot stride ({})",
                p.spec.slot_bytes
            )));
        }
        if source.block_id as usize >= p.spec.n_blocks {
            return Err(be(format!(
                "dense pager: block id {} out of range for pool {pool} ({} blocks)",
                source.block_id, p.spec.n_blocks
            )));
        }
        self.sources.insert(buf_id, (pool, source));
        Ok(())
    }

    /// Whether `buf_id` (see [`buffer_identity`]) is a registered streamed block — the adapter's
    /// per-`Op::Linear` dispatch check.
    pub fn is_streamed(&self, buf_id: usize) -> bool {
        self.sources.contains_key(&buf_id)
    }

    /// Ensure `buf_id`'s block is resident, staging a miss through `rec`-recorded ring→arena
    /// copies at `half_base + *cursor`. Returns the resident slot's arena base BYTE address (the
    /// streamed dispatch sets `w_addr` to it and adds the op's own `w_off` element offset on top —
    /// see native_weight_addr.glsl and [`crate::recorder::Recorder::linear_native_at`]), or
    /// `None` when the current ring half can't hold the miss — the caller rotates the ring
    /// (pipelined submit) and re-calls. The address is computed in 64-bit, so no arena size
    /// overflows it (the u32 element-reach the SSBO path needed is gone). Residency rides the exact
    /// cyclic-sweep policy (`infr_core::pager::Pager::schedule`); one block = one touch batch (the
    /// epoch guard protects it across the caller's rotations).
    pub fn stage(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        half_base: usize,
        cursor: &mut usize,
        buf_id: usize,
    ) -> Result<Option<u64>> {
        let Self {
            pools,
            sources,
            ring,
            ring_half_bytes,
            ..
        } = self;
        let (pool_idx, src) = sources
            .get(&buf_id)
            .ok_or_else(|| be("dense pager: stage on an unregistered buffer"))?;
        let pool = &mut pools[*pool_idx];
        let id = src.block_id;
        let needs_slot = !pool.pager.is_resident(id);
        if needs_slot && *cursor + pool.spec.slot_bytes > *ring_half_bytes {
            return Ok(None); // half full — caller rotates and re-calls
        }
        pool.pager.begin_batch();
        let acquire_t0 = (needs_slot && pager_profile::active()).then(std::time::Instant::now);
        let ring_off = half_base + *cursor;
        if let Some(t0) = acquire_t0 {
            pager_profile::record_staging_acquire(t0.elapsed());
        }
        // Pass the source through by reference — `schedule_staged` derefs mmap segments via
        // `expert_bytes` and pins a host block in place, so neither tier materializes a copy here.
        let (slot, consumed) = pool.pager.schedule_staged(
            rec,
            ring.as_ref(),
            ring_off,
            id,
            &src.bytes,
            pool.spec.host.as_deref(),
        )?;
        *cursor += consumed;
        // Slot base BYTE address = arena base + slot * slot_bytes, in 64-bit (the BDA arena's
        // `arena_addr()`; the streamed kernel dereferences this pointer). No cap: the multiply and
        // the address are 64-bit, so an arena of any size the VRAM budget allows is addressable.
        let addr = pool.pager.arena_addr() + slot as u64 * pool.spec.slot_bytes as u64;
        Ok(Some(addr))
    }

    pub fn ring_half_bytes(&self) -> usize {
        self.ring_half_bytes
    }

    pub fn ring_slots(&self) -> usize {
        self.ring_slots
    }

    /// Per-pool `(VRAM residency, host tier)` counters, in pool order.
    ///
    /// The host half is what separates a VRAM miss the DRAM tier absorbed from one that reached the
    /// disk — the two are indistinguishable in every other number this session reports, and a
    /// three-tier path where one of those cases never runs looks exactly like one where it works.
    pub fn pool_stats(&self) -> Vec<(PagerStats, Option<infr_core::hostpager::HostPagerStats>)> {
        self.pools
            .iter()
            .map(|p| (p.pager.stats(), p.spec.host.as_ref().map(|h| h.stats())))
            .collect()
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): per-pool hit/miss/eviction counters (cyclic-sweep
    /// hit rate = `(n_slots-1) / n_blocks` per pass at steady state — the honest expectation to
    /// check against).
    pub fn print_stats_if_enabled(&self) {
        if !self.print_stats {
            return;
        }
        for (i, p) in self.pools.iter().enumerate() {
            let s = p.pager.stats();
            tracing::info!(
                "[dense pager] pool{i}/{:.1} MiB: {} slots={}/{}",
                p.spec.slot_bytes as f64 / MIB_F64,
                stats_suffix(&s),
                p.spec.n_slots,
                p.spec.n_blocks,
            );
            // The tier below, when there is one. Its READS are the line that matters: a VRAM miss
            // that the host tier also missed is what actually touched the disk, and nothing else
            // reported here distinguishes those two from each other.
            if let Some(h) = &p.spec.host {
                let hs = h.stats();
                tracing::info!(
                    "[dense pager]   host{i}: {} slots={} reads={} ({} streamed past the arena) \
                     {:.2} GiB from disk",
                    stats_suffix(&hs.pager),
                    h.n_slots(),
                    hs.reads,
                    hs.streamed,
                    hs.bytes_read as f64 / GIB_F64,
                );
            }
        }
    }
}

/// `VulkanBackend::dense_pager`'s field type — same locking story as [`MoePagerCell`].
pub type DensePagerCell = Mutex<Option<DensePagerSession>>;

#[cfg(test)]
#[path = "pager_prefill_fragmented_tests.rs"]
mod prefill_fragmented_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_policy_prefers_three_until_two_gains_1024_rows() {
        assert_eq!(
            select_prefill_candidate(&[(4096, 3, 10), (4608, 2, 20)]),
            Some((4096, 3, 10))
        );
        assert_eq!(
            select_prefill_candidate(&[(4096, 3, 10), (5120, 2, 20)]),
            Some((5120, 2, 20))
        );
        assert_eq!(
            select_prefill_candidate(&[(3584, 4, 10), (4096, 3, 20)]),
            Some((4096, 3, 20))
        );
        assert_eq!(
            select_prefill_candidate(&[(4096, 3, 10), (4096, 4, 10)]),
            Some((4096, 4, 10))
        );
    }

    #[test]
    fn prefill_policy_keeps_one_lane_only_as_capacity_fallback() {
        assert_eq!(
            select_prefill_candidate(&[(1024, 2, 10), (4096, 1, 20)]),
            Some((1024, 2, 10))
        );
        assert_eq!(
            select_prefill_candidate(&[(256, 1, 10), (512, 1, 20)]),
            Some((512, 1, 20))
        );
        assert_eq!(select_prefill_candidate(&[]), None);
        assert_eq!(select_prefill_candidate(&[(256, 0, 0)]), None);
    }

    #[test]
    fn prefill_bank_sizes_price_each_modulo_lane_and_bank_independently() {
        let layers = vec![
            (0, vec![(1, 0, 0, 512), (2, 0, 512, 256)], 768),
            (1, vec![(3, 0, 0, 256), (4, 0, 256, 1024)], 1280),
            (2, vec![(5, 0, 0, 768), (6, 0, 768, 512)], 1280),
        ];
        assert_eq!(
            prefill_bank_sizes(&layers, 2),
            vec![vec![768, 512], vec![256, 1024]]
        );
        assert_eq!(prefill_bank_sizes(&layers, 1), vec![vec![768, 1024]]);
    }

    struct PatternBlockIo;

    #[test]
    #[ignore = "requires a discrete Vulkan device with a dedicated transfer queue"]
    fn bounded_background_prefill_matches_memory_and_ssd_sources() -> Result<()> {
        struct IdPatternIo;
        impl BlockIo for IdPatternIo {
            fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
                for (index, byte) in dst[..desc.nbytes()].iter_mut().enumerate() {
                    *byte = (index as u8).wrapping_mul(17).wrapping_add(desc.id as u8);
                }
                Ok(())
            }
        }
        const BLOCK: usize = 1024 * 1024;
        const BLOCKS: usize = 35;
        const BASE: u32 = 7;
        let bytes = BLOCK * BLOCKS;
        let backend = VulkanBackend::new()?;
        let executor = BackgroundTransferExecutor::from_backend(&backend)
            .ok_or_else(|| be("test requires background transfer support"))?;
        let buffer: Arc<dyn Buffer> =
            Arc::from(backend.alloc_uninit(bytes, BufferUsage::Activations)?);
        let target = DeviceTransferTarget::new(Arc::clone(&buffer), 0, bytes)?;
        assert!(
            target.mapped_ptr().is_none(),
            "test requires ordinary device-local target"
        );
        let owner = AlignedHostBuffer::new(bytes)?;
        let source = unsafe { std::slice::from_raw_parts_mut(owner.as_ptr(), bytes) };
        for (index, byte) in source.iter_mut().enumerate() {
            *byte = (index as u8)
                .wrapping_mul(17)
                .wrapping_add(BASE as u8 + (index / BLOCK) as u8);
        }
        let plan = Arc::new(SessionTransferPlan::new(Vec::new()));
        let host = Arc::new(InclusiveHostCache::new(0, BLOCK, Arc::new(IdPatternIo))?);
        for block in 0..BLOCKS {
            host.register(BlockDesc {
                id: BASE + block as u32,
                extents: vec![infr_core::blockio::BlockExtent {
                    offset: block as u64 * BLOCK as u64,
                    len: BLOCK,
                }],
            })?;
        }
        let copies = [
            PrefillCopy::Memory {
                bank: 0,
                src: source.as_ptr() as usize,
                len: bytes,
                target: target.clone(),
                _owner: Arc::clone(&owner),
            },
            PrefillCopy::Tiered {
                bank: 0,
                host,
                block_base: BASE,
                n_blocks: BLOCKS,
                block_bytes: BLOCK,
                target,
            },
        ];
        for copy in copies {
            let job = PrefillCopyJob {
                buf_id: 0,
                transfer_plan: Arc::clone(&plan),
                copies: vec![copy],
                _allocations: Vec::new(),
            };
            job.execute_background_bounded(&executor, &job.copies)?;
            let mut actual = vec![0u8; bytes];
            backend.download(buffer.as_ref(), &mut actual)?;
            assert_eq!(actual.as_slice(), source);
            assert!(
                !backend
                    .shared
                    .dedicated_transfer_keepalive_pending
                    .load(std::sync::atomic::Ordering::Acquire),
                "each bounded chunk must retire its staging owner before reuse"
            );
        }
        Ok(())
    }

    impl BlockIo for PatternBlockIo {
        fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
            let len = desc.nbytes();
            if dst.len() < len {
                return Err(be("test destination is too short"));
            }
            for (index, byte) in dst[..len].iter_mut().enumerate() {
                *byte = (index as u8).wrapping_mul(17).wrapping_add(3);
            }
            Ok(())
        }
    }

    #[test]
    fn full_host_store_reads_directly_into_the_final_range() {
        let chunk = HostStoreChunk {
            base_offset: 1024,
            bytes: AlignedHostBuffer::new(32).expect("host store"),
        };
        let desc = BlockDesc {
            id: 7,
            extents: vec![
                infr_core::blockio::BlockExtent { offset: 40, len: 3 },
                infr_core::blockio::BlockExtent { offset: 90, len: 5 },
            ],
        };

        chunk
            .read_block(7, &desc, &PatternBlockIo)
            .expect("direct host-store read");

        assert_eq!(chunk.range(0, 7).unwrap(), &[0; 7]);
        assert_eq!(
            chunk.range(7, 8).unwrap(),
            &[3, 20, 37, 54, 71, 88, 105, 122]
        );
        assert_eq!(chunk.range(15, 17).unwrap(), &[0; 17]);
        assert!(chunk.read_block(25, &desc, &PatternBlockIo).is_err());
    }

    // ── #4: GpuPager::new dimension validation returns Err (not panic) on bad input ──────────────
    #[test]
    fn validate_pager_dims_rejects_zero_slots() {
        assert!(validate_pager_dims(0, 64).is_err());
    }

    #[test]
    fn validate_pager_dims_rejects_misaligned_slot_bytes() {
        assert!(validate_pager_dims(4, 3).is_err());
        assert!(validate_pager_dims(4, 6).is_err());
    }

    #[test]
    fn validate_pager_dims_accepts_valid() {
        assert!(validate_pager_dims(1, 4).is_ok());
        assert!(validate_pager_dims(238, 13 << 20).is_ok());
    }

    #[test]
    fn moe_lut_tape_covers_three_windows_per_global_expert_block() {
        assert_eq!(moe_lut_tape_words(24 * 256), MIN_LUT_TAPE_WORDS);
        assert_eq!(moe_lut_tape_words(48 * 512), 48 * 512 * 3);
    }

    #[test]
    fn pager_trace_csv_preserves_order_hits_and_evictions() {
        let mut trace = PagerTrace::new(PathBuf::from("unused.csv"));
        trace.calls = 2;
        trace.records = vec![
            PagerTraceRecord {
                call: 0,
                pool: 1,
                role: Role::Gate,
                layer: 3,
                expert: 7,
                block_id: 103,
                bytes: 4096,
                gpu_hit: true,
                evicted: TRACE_NO_EVICTION,
            },
            PagerTraceRecord {
                call: 1,
                pool: 1,
                role: Role::Down,
                layer: 3,
                expert: 2,
                block_id: 302,
                bytes: 4096,
                gpu_hit: false,
                evicted: 81,
            },
        ];
        let mut csv = Vec::new();
        trace.write_csv(&mut csv).unwrap();
        assert_eq!(
            String::from_utf8(csv).unwrap(),
            "seq,call,pool,role,layer,expert,block_id,bytes,gpu_hit,evicted\n\
             0,0,1,gate,3,7,103,4096,1,\n\
             1,1,1,down,3,2,302,4096,0,81\n"
        );
    }

    #[test]
    fn unified_claims_preserve_the_planned_dispatch_floor() {
        assert!(loan_preserves_pool_floor(624, 112, 512));
        assert!(!loan_preserves_pool_floor(624, 113, 512));
        assert!(!loan_preserves_pool_floor(8, 1, 8));
        assert!(!loan_preserves_pool_floor(8, 9, 1));
    }

    #[test]
    fn slot_retirement_evicts_global_lru_instead_of_physical_blockers() {
        // Slots 4 and 5 are claimed. Both physical blockers are hotter than the globally-cold
        // blocks in slots 0 and 1, so both move and the actual LRU victims disappear.
        let lru = vec![(10, 0), (11, 1), (14, 4), (12, 2), (13, 3), (15, 5)];
        let targets = HashSet::from([4usize, 5]);
        let plan = plan_slot_retirement(&lru, &[], &targets);

        assert_eq!(plan.evicted, vec![10, 11]);
        assert_eq!(
            plan.relocations,
            vec![
                SlotRelocation {
                    block: 14,
                    from: 4,
                    to: 0,
                    evicted: Some(10),
                },
                SlotRelocation {
                    block: 15,
                    from: 5,
                    to: 1,
                    evicted: Some(11),
                },
            ]
        );
    }

    #[test]
    fn slot_retirement_needs_no_copy_when_cold_blocks_are_already_in_target() {
        let lru = vec![(10, 4), (11, 5), (12, 0), (13, 1)];
        let plan = plan_slot_retirement(&lru, &[], &HashSet::from([4usize, 5]));

        assert_eq!(plan.evicted, vec![10, 11]);
        assert!(plan.relocations.is_empty());
    }

    #[test]
    fn slot_retirement_counts_only_occupied_target_slots() {
        // Target slot 5 is free/disabled and therefore does not force an unrelated eviction.
        let lru = vec![(10, 0), (11, 4), (12, 1)];
        let plan = plan_slot_retirement(&lru, &[], &HashSet::from([4usize, 5]));

        assert_eq!(plan.evicted, vec![10]);
        assert_eq!(
            plan.relocations,
            vec![SlotRelocation {
                block: 11,
                from: 4,
                to: 0,
                evicted: Some(10),
            }]
        );
    }

    #[test]
    fn slot_retirement_moves_into_free_capacity_without_an_eviction() {
        let lru = vec![(10, 0), (11, 4), (12, 1)];
        let plan = plan_slot_retirement(&lru, &[2, 3], &HashSet::from([4usize, 5]));

        assert!(plan.evicted.is_empty());
        assert_eq!(
            plan.relocations,
            vec![SlotRelocation {
                block: 11,
                from: 4,
                to: 2,
                evicted: None,
            }]
        );
    }

    #[test]
    fn prefill_lane_bytes_price_only_the_selected_expert_ring() {
        let four_lanes = vec![vec![100, 200, 300]; 4];
        assert_eq!(prefill_lane_bytes(&four_lanes), Some(2400));
        assert!(prefill_lane_bytes(&four_lanes).unwrap() > 2000);

        let three_lanes = &four_lanes[..3];
        assert_eq!(prefill_lane_bytes(three_lanes), Some(1800));
        assert!(prefill_lane_bytes(three_lanes).unwrap() <= 2000);
    }

    #[test]
    fn prefill_replacement_wraps_to_the_same_lane_only_between_chunks() {
        assert_eq!(prefill_replacement_index(43, 48, 4, true), Some(47));
        assert_eq!(prefill_replacement_index(44, 48, 4, false), None);
        assert_eq!(prefill_replacement_index(44, 48, 4, true), Some(0));
        assert_eq!(prefill_replacement_index(47, 48, 4, true), Some(3));

        assert_eq!(prefill_replacement_index(45, 48, 3, true), Some(0));
        assert_eq!(prefill_replacement_index(47, 48, 3, true), Some(2));
        assert_eq!(prefill_replacement_index(0, 48, 0, true), None);
    }

    #[test]
    fn host_preload_samples_the_same_fraction_across_every_layer() {
        let layers = BTreeMap::from([
            (0, (0..8).collect::<Vec<_>>()),
            (8, (100..108).collect::<Vec<_>>()),
            (16, (200..208).collect::<Vec<_>>()),
        ]);
        let selected = proportional_layer_preload(&layers, 12);

        assert_eq!(&selected[0..4], &[1, 3, 5, 7]);
        assert_eq!(&selected[4..8], &[101, 103, 105, 107]);
        assert_eq!(&selected[8..12], &[201, 203, 205, 207]);
    }

    #[test]
    fn host_preload_uses_proportional_quotas_for_unequal_layers() {
        let layers = BTreeMap::from([
            (0, (0..4).collect::<Vec<_>>()),
            (4, (100..108).collect::<Vec<_>>()),
        ]);
        let selected = proportional_layer_preload(&layers, 6);

        assert_eq!(selected.len(), 6);
        assert_eq!(selected.iter().filter(|&&id| id < 100).count(), 2);
        assert_eq!(selected.iter().filter(|&&id| id >= 100).count(), 4);
    }

    #[test]
    fn ring_regions_are_aligned_without_exceeding_the_shared_budget() {
        let total = 3584 * 1024 * 1024usize;
        for slots in 2..=8 {
            let region = ring_region_bytes(total, slots, 900_003);
            assert_eq!(region % RING_REGION_ALIGN, 0);
            assert!(region >= 900_003);
            assert!(region * slots <= total);
        }
    }

    #[test]
    fn ring_region_floor_is_aligned_when_one_upload_exceeds_its_share() {
        let region = ring_region_bytes(1024, 8, 513);
        assert_eq!(region, 768);
    }

    #[test]
    fn staging_copy_batch_copies_disjoint_experts_exactly() {
        let sources = [vec![0x11u8; 257], vec![0x7au8; 513], vec![0xe3u8; 129]];
        let offsets = [0usize, 320, 896];
        let mut dst = vec![0u8; 1100];
        let jobs = sources
            .iter()
            .zip(offsets)
            .map(|(src, off)| StagingCopy {
                src: src.as_ptr() as usize,
                dst: unsafe { dst.as_mut_ptr().add(off) } as usize,
                len: src.len(),
            })
            .collect::<Vec<_>>();

        run_staging_copies(&jobs);

        for (src, off) in sources.iter().zip(offsets) {
            assert_eq!(&dst[off..off + src.len()], src);
        }
        assert!(dst[257..320].iter().all(|&b| b == 0));
    }

    // ── #5: record_placement / apply_placement LUT bookkeeping is byte-identical to the old
    //        inline evict-then-insert blocks (unit-tested on a plain mirror, no GPU) ──────────────
    #[test]
    fn apply_placement_insert_no_eviction() {
        let mut lut = vec![NOT_RESIDENT; 8];
        apply_placement(&mut lut, 3, 5, None);
        assert_eq!(lut[3], 5);
        // every other entry untouched
        for (i, &v) in lut.iter().enumerate() {
            if i != 3 {
                assert_eq!(v, NOT_RESIDENT);
            }
        }
    }

    #[test]
    fn apply_placement_evict_then_insert() {
        let mut lut = vec![NOT_RESIDENT; 8];
        // block 2 already resident in slot 5
        apply_placement(&mut lut, 2, 5, None);
        // block 6 moves into slot 5, evicting block 2 (the old occupant of that slot)
        apply_placement(&mut lut, 6, 5, Some(2));
        assert_eq!(
            lut[2], NOT_RESIDENT,
            "evicted block must clear to NOT_RESIDENT"
        );
        assert_eq!(lut[6], 5, "new block records the reused slot index");
    }

    #[test]
    fn frozen_lut_protection_covers_only_routed_resident_slots() {
        let slots = [7, NOT_RESIDENT, 3, 11, 5];
        let mut protected = HashSet::new();

        protect_routed_lut_slots(&mut protected, 2, &slots, &[4, 0, 2, 4]).unwrap();

        assert_eq!(
            protected,
            HashSet::from([
                ExpertSlotId { pool: 2, slot: 3 },
                ExpertSlotId { pool: 2, slot: 5 },
                ExpertSlotId { pool: 2, slot: 7 },
            ])
        );
        assert!(protect_routed_lut_slots(&mut protected, 2, &slots, &[1]).is_err());
        assert!(protect_routed_lut_slots(&mut protected, 2, &slots, &[5]).is_err());
    }

    #[test]
    fn apply_placement_insert_evict_order_matters_for_self_reuse() {
        // If a block were (pathologically) evicting itself, the insert must win — evict clears
        // first, then insert writes. Guards the ordering the old inline blocks had.
        let mut lut = vec![NOT_RESIDENT; 4];
        apply_placement(&mut lut, 1, 7, Some(1));
        assert_eq!(lut[1], 7);
    }

    #[test]
    fn apply_placement_ignores_out_of_range_ids() {
        // Mirrors the old `get_mut(..)` guards: an id/evicted past the mirror end is a no-op, not
        // a panic (an out-of-pool layer's block is never asked for, but stay total).
        let mut lut = vec![NOT_RESIDENT; 2];
        apply_placement(&mut lut, 99, 3, Some(88));
        assert_eq!(lut, vec![NOT_RESIDENT; 2]);
    }
}
