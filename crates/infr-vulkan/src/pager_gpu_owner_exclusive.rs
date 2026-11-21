//! Optional exclusive expert tier. Physical slots never change address. A bounded
//! GPU spare list protects evicted bytes until the ordered native return completes.
//! All offsets below address uvec4 records in the existing coherent job allocation.
use super::*;

pub(super) const MAGIC: u32 = 0x4558_4331;
pub(super) const RETURNING: u32 = 4;
pub(super) const SPARE: u32 = 5;
pub(super) const JOB_CAP: usize = super::super::gpu_copy::JOBS_PER_LAYER;
pub(super) const LAYERS: usize = crate::recorder::RESIDENT_MAX_LAYERS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub base: usize,
    pub pools: usize,
    pub slots: usize,
    pub assignments: usize,
    pub returns: usize,
    pub end: usize,
}
impl Layout {
    fn new(pools: usize, slots: usize) -> Self {
        let base = LAYERS * JOB_CAP * 2;
        let pool_base = base + 4;
        let slot_base = pool_base + pools * 2;
        let assignments = slot_base + slots * 2;
        let returns = assignments + LAYERS * JOB_CAP * 2;
        Self {
            base,
            pools: pool_base,
            slots: slot_base,
            assignments,
            returns,
            end: returns + LAYERS * JOB_CAP * 2,
        }
    }
    pub fn bytes(self) -> usize {
        self.end * 16
    }
}

/// Encode only at an ownership boundary. No allocation, policy or CPU callback is
/// added to a token's layer traversal. The ordinary linked owner remains in use.
pub(super) fn encode(
    nodes: &mut [u32],
    overlay: &mut [u32],
    session: &MoePagerSession,
) -> Result<Option<(Layout, Vec<u32>)>> {
    if !session.ram_vram_exclusive {
        return Ok(None);
    }
    if !session.ram_gpu_copy || session.native_sdma_pool.is_none() || !linked::requested() {
        return Err(be("exclusive expert tiers require linked ownership, ram_gpu_copy and qualified native SDMA"));
    }
    let root = ram::base(nodes)?.ok_or_else(|| be("exclusive tiers require bounded RAM"))?;
    let mapped = ram::mapped_sources(nodes)?.to_vec();
    let layout = Layout::new(session.pools.len(), nodes[2] as usize);
    // Only control/slot records need a cold seed. Each actual job and return
    // operand is sealed by admission before use; invalid journals enqueue NOPs.
    let mut words = vec![0; (layout.assignments - layout.base) * 4];
    let mut write = |record: usize, value: [u32; 4]| {
        words[(record - layout.base) * 4..(record - layout.base + 1) * 4].copy_from_slice(&value);
    };
    write(
        layout.base,
        [MAGIC, session.pools.len() as u32, nodes[2], LAYERS as u32],
    );
    write(
        layout.base + 1,
        [
            layout.pools as u32,
            layout.slots as u32,
            layout.assignments as u32,
            layout.returns as u32,
        ],
    );
    let slot_base = nodes[6] as usize;
    let pool_base = nodes[5] as usize;
    let ram_pools = nodes[root * 4 + 3] as usize;
    for (pool, p) in session.pools.iter().enumerate() {
        if p.slot_bytes > crate::native_sdma::COPY_LIMIT {
            return Err(be(
                "exclusive expert block exceeds qualified native packet size",
            ));
        }
        let rp = (ram_pools + pool * 3) * 4;
        let rfirst = nodes[rp + 4] as usize;
        let rn = nodes[rp + 5] as usize;
        if rn == 0
            || !mapped
                .chunks_exact(4)
                .skip(rfirst)
                .take(rn)
                .any(|a| a[0] != 0 || a[1] != 0)
        {
            return Err(be("exclusive pool has no mapped RAM return slot"));
        }
        // The existing pool floor admits a whole Prefill expert bank (e.g. 1152
        // slots); it is NOT the live Decode union. Reserve one ordinary row's
        // maximum TopK16 times distinct banks of any layer in this size class.
        let mut banks = BTreeMap::<u32, HashSet<u32>>::new();
        for (_, source_pool, source) in session.sources.values() {
            if *source_pool == pool {
                banks
                    .entry(source.layer_base)
                    .or_default()
                    .insert(source.block_base);
            }
        }
        let roles = banks.values().map(HashSet::len).max().unwrap_or(1);
        let reserve = p.min_enabled_slots.min(16 * roles);
        let mapped_count = mapped
            .chunks_exact(4)
            .skip(rfirst)
            .take(rn)
            .filter(|a| a[0] != 0 || a[1] != 0)
            .count();
        let pn = (pool_base + pool * 2) * 4;
        let original = nodes[pn + 3] as usize;
        if original < reserve * 2 {
            return Err(be(
                "exclusive pool cannot retain its dispatch floor and exchange spares",
            ));
        }
        let mut spare = NONE;
        for _ in 0..reserve {
            let s = if nodes[pn + 2] != NONE {
                let s = nodes[pn + 2];
                nodes[pn + 2] = nodes[(slot_base + s as usize) * 4 + 1];
                s
            } else {
                let s = nodes[pn];
                if s == NONE {
                    return Err(be("exclusive reserve lost its resident chain"));
                }
                let at = (slot_base + s as usize) * 4;
                let next = nodes[at + 1];
                nodes[pn] = next;
                if next == NONE {
                    nodes[pn + 1] = NONE;
                } else {
                    nodes[(slot_base + next as usize) * 4] = NONE;
                }
                let block = nodes[at + 2] as usize;
                overlay[block * 4..block * 4 + 4].copy_from_slice(&[0, 0, 0, NONE]);
                s
            };
            let at = (slot_base + s as usize) * 4;
            nodes[at..at + 4].copy_from_slice(&[NONE, spare, NONE, SPARE]);
            spare = s;
        }
        nodes[pn + 3] = (original - reserve) as u32;
        nodes[rp + 6] = layout.base as u32;
        write(
            layout.pools + pool * 2,
            [spare, NONE, NONE, original as u32],
        );
        write(
            layout.pools + pool * 2 + 1,
            [reserve as u32, 0, mapped_count as u32, 0],
        );
    }
    Ok(Some((layout, words)))
}

pub(super) fn bootstrap(session: &MoePagerSession, seed: &OwnedSeed) -> Result<()> {
    if seed.state.exclusive.is_none() {
        return Ok(());
    }
    let gpu = seed
        .blocks
        .chunks_exact(4)
        .enumerate()
        .filter(|(_, e)| e[2] == READY)
        .map(|(b, _)| b as BlockId)
        .collect::<HashSet<_>>();
    for (i, p) in session.pools.iter().enumerate() {
        let host = p
            .host
            .as_ref()
            .ok_or_else(|| be("exclusive host tier disappeared"))?;
        let (loaded, bytes) = host.prepare_exclusive_gpu_owner(&gpu)?;
        tracing::info!(
            pool = i,
            loaded,
            bytes,
            "[infr] Exclusive expert RAM bootstrap"
        );
    }
    Ok(())
}

/// Diagnostic/handoff copy only, after native DMA and Vulkan producers drain.
/// The hot GPU directory is never rewritten by a CPU policy.
pub(super) fn normalize(nodes: &mut [u32], exchange: &[u32], layout: Layout) -> Result<()> {
    let get = |r: usize| -> Result<&[u32]> {
        exchange
            .get((r - layout.base) * 4..(r - layout.base + 1) * 4)
            .ok_or_else(|| be("exclusive handoff truncated"))
    };
    if get(layout.base)?[0] != MAGIC {
        return Err(be("exclusive handoff magic differs"));
    }
    let sb = nodes[6] as usize;
    let pb = nodes[5] as usize;
    let root = ram::base(nodes)?.ok_or_else(|| be("exclusive handoff has no RAM"))?;
    let rb = nodes[root * 4 + 4] as usize;
    let rm = nodes[root * 4 + 5] as usize;
    let rp = nodes[root * 4 + 3] as usize;
    for pool in 0..nodes[1] as usize {
        let ep = get(layout.pools + pool * 2)?;
        let pn = (pb + pool * 2) * 4;
        let rpn = (rp + pool * 3) * 4;
        let mut pending = ep[1];
        let mut seen = HashSet::new();
        while pending != NONE {
            if pending >= nodes[2] || !seen.insert(pending) {
                return Err(be("exclusive pending chain invalid"));
            }
            let ret = get(layout.slots + pending as usize * 2)?;
            if nodes[(sb + pending as usize) * 4 + 3] != RETURNING
                || nodes[(sb + pending as usize) * 4 + 2] != ret[0]
            {
                return Err(be("exclusive pending slot ownership differs"));
            }
            if ret[2] > 1 {
                return Err(be("exclusive return completion is invalid"));
            }
            let r = ret[1] as usize;
            if r >= nodes[root * 4 + 6] as usize {
                return Err(be("exclusive return RAM slot invalid"));
            }
            let at = (rb + r) * 4;
            nodes[at + 2] = if ret[2] == 1 { ret[0] } else { NONE };
            nodes[at + 3] = if ret[2] == 1 { READY } else { FREE };
            let at = (sb + pending as usize) * 4;
            let free = nodes[pn + 2];
            nodes[at..at + 4].copy_from_slice(&[NONE, free, NONE, FREE]);
            nodes[pn + 2] = pending;
            pending = ret[3];
        }
        let mut spare = ep[0];
        while spare != NONE {
            if spare >= nodes[2] || !seen.insert(spare) {
                return Err(be("exclusive spare chain invalid"));
            }
            let at = (sb + spare as usize) * 4;
            let next = nodes[at + 1];
            let free = nodes[pn + 2];
            nodes[at..at + 4].copy_from_slice(&[NONE, free, NONE, FREE]);
            nodes[pn + 2] = spare;
            spare = next;
        }
        nodes[pn + 3] = ep[3];
        // Rebuild only at the drained ownership boundary. Unpublished CPU fills,
        // cancelled uploads and unfinished returns are discarded conservatively.
        let first = nodes[rpn + 4] as usize;
        let count = nodes[rpn + 5] as usize;
        nodes[rpn] = NONE;
        nodes[rpn + 1] = NONE;
        nodes[rpn + 2] = NONE;
        for r in first..first + count {
            let at = (rb + r) * 4;
            if nodes[at + 3] == READY {
                let previous = nodes[rpn + 1];
                nodes[at] = previous;
                nodes[at + 1] = NONE;
                if previous == NONE {
                    nodes[rpn] = r as u32;
                } else {
                    nodes[(rb + previous as usize) * 4 + 1] = r as u32;
                }
                nodes[rpn + 1] = r as u32;
            } else {
                let free = nodes[rpn + 2];
                nodes[at..at + 4].copy_from_slice(&[NONE, free, NONE, FREE]);
                nodes[rpn + 2] = r as u32;
            }
        }
    }
    let blocks = nodes[root * 4 + 2] as usize;
    for b in 0..blocks {
        nodes[(rm + b) * 4..(rm + b + 1) * 4].copy_from_slice(&[NONE, 0, 0, 0]);
    }
    let mut seen = HashSet::new();
    for r in 0..nodes[root * 4 + 6] as usize {
        let at = (rb + r) * 4;
        if nodes[at + 3] == READY {
            let b = nodes[at + 2] as usize;
            if b >= blocks || !seen.insert(b) {
                return Err(be("exclusive RAM normalization found duplicate block"));
            }
            nodes[(rm + b) * 4..(rm + b + 1) * 4].copy_from_slice(&[r as u32, READY, 0, 0]);
        }
    }
    Ok(())
}
