//! Bounded RAM directory appended to the intrusive VRAM directory. Each device
//! owns its own fixed layer domain; CPU receives exact RAM and VRAM destinations.
use super::*;
use infr_core::pager::PagerSnapshot;

type RamSnapshot = (Arc<InclusiveHostCache>, PagerSnapshot);

pub(super) const MAGIC: u32 = 0x5241_4d31;
pub(super) const SLOT_MASK: u32 = 0x3fff_ffff;
pub(super) const JOB: u32 = 0x8000_0000;
pub(super) const FILL: u32 = 0x4000_0000;

fn host_counts(session: &MoePagerSession) -> Vec<usize> {
    session
        .pools
        .iter()
        .map(|p| p.host.as_ref().map_or(0, |h| h.n_slots()))
        .collect()
}

pub(super) fn append(
    nodes: &mut Vec<u32>,
    session: &MoePagerSession,
    generation: u64,
) -> Result<Vec<Arc<dyn Buffer>>> {
    let counts = host_counts(session);
    if counts.iter().all(|&n| n == 0) {
        return Ok(Vec::new());
    }
    let slots = counts
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b))
        .filter(|&n| n < SLOT_MASK as usize)
        .ok_or_else(|| be("RAM owner slot count overflow"))?;
    let base = nodes.len() / 4;
    let pools = base + 2;
    let slot_base = pools + 3 * counts.len();
    let map_base = slot_base + slots;
    let blocks = session
        .role_stride
        .checked_mul(3)
        .ok_or_else(|| be("RAM block count overflow"))?;
    let end = map_base
        .checked_add(blocks)
        .ok_or_else(|| be("RAM directory overflow"))?;
    nodes.resize(record_words(end)?, 0);
    nodes[base * 4..base * 4 + 8].copy_from_slice(&[
        MAGIC,
        counts.len() as u32,
        blocks as u32,
        pools as u32,
        slot_base as u32,
        map_base as u32,
        slots as u32,
        0,
    ]);
    for b in 0..blocks {
        nodes[(map_base + b) * 4] = NONE;
    }
    let mut start = 0;
    for (pool, &count) in counts.iter().enumerate() {
        let p = (pools + pool * 3) * 4;
        let snapshot = if generation == 0 || count == 0 {
            None
        } else {
            Some(
                session.pools[pool]
                    .host
                    .as_ref()
                    .unwrap()
                    .gpu_owner_snapshot()?,
            )
        };
        let order = snapshot.as_ref().map_or(&[][..], |s| s.resident_lru());
        nodes[p..p + 8].copy_from_slice(&[
            order.first().map_or(NONE, |x| x.1 + start as u32),
            order.last().map_or(NONE, |x| x.1 + start as u32),
            NONE,
            count as u32,
            start as u32,
            count as u32,
            0,
            0,
        ]);
        for (rank, &(block, s)) in order.iter().enumerate() {
            if block as usize >= blocks {
                return Err(be("RAM seed block exceeds registered directory"));
            }
            let global = start + s as usize;
            nodes[(slot_base + global) * 4..(slot_base + global) * 4 + 4].copy_from_slice(&[
                rank.checked_sub(1)
                    .map_or(NONE, |j| order[j].1 + start as u32),
                order.get(rank + 1).map_or(NONE, |x| x.1 + start as u32),
                block,
                READY,
            ]);
            nodes[(map_base + block as usize) * 4..(map_base + block as usize) * 4 + 2]
                .copy_from_slice(&[global as u32, READY]);
        }
        let free = snapshot
            .as_ref()
            .map_or_else(|| (0..count as u32).collect(), |s| s.free().to_vec());
        let mut head = NONE;
        for &s in &free {
            let at = (slot_base + start + s as usize) * 4;
            nodes[at..at + 4].copy_from_slice(&[NONE, head, NONE, FREE]);
            head = start as u32 + s;
        }
        nodes[p + 2] = head;
        start += count;
    }
    let mut retained = HashMap::new();
    if session.ram_gpu_copy {
        let mut addresses = Vec::with_capacity(slots * 4);
        for (pool, &count) in counts.iter().enumerate() {
            let Some(host) = session.pools[pool].host.as_ref() else {
                continue;
            };
            let allocation = host.arena_allocation();
            let stride = session.pools[pool].slot_bytes;
            for slot in 0..count {
                let offset = slot
                    .checked_mul(stride)
                    .ok_or_else(|| be("RAM DMA slot offset overflow"))?;
                if offset
                    .checked_add(stride)
                    .is_none_or(|end| end > allocation.len())
                {
                    return Err(be("RAM DMA slot exceeds its allocation"));
                }
                let imported = session
                    .transfer_plan
                    .imported_device_pointer(allocation.as_ptr().wrapping_add(offset), stride);
                let address = if let Some((owner, address)) = imported {
                    retained
                        .entry(Arc::as_ptr(&owner) as *const () as usize)
                        .or_insert(owner);
                    address
                } else {
                    0
                };
                addresses.extend_from_slice(&[
                    address as u32,
                    (address >> 32) as u32,
                    stride as u32,
                    pool as u32,
                ]);
            }
        }
        if !retained.is_empty() {
            nodes[base * 4 + 7] =
                u32::try_from(end).map_err(|_| be("RAM DMA address directory overflow"))?;
            nodes.extend_from_slice(&addresses);
        }
    }
    Ok(retained.into_values().collect())
}

pub(super) fn mapped_sources(nodes: &[u32]) -> Result<&[u32]> {
    let Some(base) = base(nodes)? else {
        return Ok(&[]);
    };
    let root = nodes
        .get(base * 4..base * 4 + 8)
        .ok_or_else(|| be("RAM DMA root truncated"))?;
    if root[7] == 0 {
        return Ok(&[]);
    }
    let begin = root[7] as usize;
    let expected = (root[5] as usize)
        .checked_add(root[2] as usize)
        .ok_or_else(|| be("RAM DMA map overflow"))?;
    let end = begin
        .checked_add(root[6] as usize)
        .and_then(|end| end.checked_mul(4))
        .ok_or_else(|| be("RAM DMA table overflow"))?;
    if begin != expected || end != nodes.len() {
        return Err(be("RAM DMA directory geometry differs"));
    }
    Ok(&nodes[begin * 4..end])
}

pub(super) fn dma_job_source_matches(words: &[u32], job: &[u32], pool: usize) -> bool {
    if job.len() != 8 || job[7] & JOB == 0 || job[7] & FILL != 0 {
        return false;
    }
    let slot = (job[7] & SLOT_MASK) as usize;
    let Some(at) = slot.checked_mul(4) else {
        return false;
    };
    let Some(source) = words.get(at..at.saturating_add(4)) else {
        return false;
    };
    (source[0] != 0 || source[1] != 0) && source == [job[0], job[1], job[4], pool as u32]
}

pub(super) fn base(nodes: &[u32]) -> Result<Option<usize>> {
    if nodes.len() < 12 {
        return Err(be("RAM owner directory has no root"));
    }
    let end = (nodes[7] as usize)
        .checked_add(nodes[2] as usize)
        .ok_or_else(|| be("RAM root overflow"))?;
    let at = end.checked_mul(4).ok_or_else(|| be("RAM root overflow"))?;
    if nodes.len() == at {
        return Ok(None);
    }
    let root_end = at.checked_add(8).ok_or_else(|| be("RAM root overflow"))?;
    if nodes.len() < root_end || nodes[at] != MAGIC {
        return Err(be("RAM owner extension is invalid"));
    }
    Ok(Some(end))
}

pub(super) fn claim(
    nodes: &[u32],
    session: &MoePagerSession,
    generation: u64,
) -> Result<Vec<Arc<InclusiveHostCache>>> {
    let expected = snapshots_impl(nodes, session, generation, false)?;
    let mut claimed: Vec<Arc<InclusiveHostCache>> = Vec::new();
    let result = (|| {
        for (host, snapshot) in expected {
            host.claim_gpu_owner(generation, &snapshot)?;
            claimed.push(host.clone());
        }
        Ok(())
    })();
    if let Err(e) = result {
        for host in &claimed {
            // No GPU submission can start until every pool's claim succeeds.
            unsafe {
                host.cancel_gpu_claim(generation);
            }
        }
        return Err(e);
    }
    Ok(claimed)
}

pub(super) fn snapshots(
    nodes: &[u32],
    session: &MoePagerSession,
    generation: u64,
) -> Result<Vec<RamSnapshot>> {
    snapshots_impl(nodes, session, generation, true)
}

fn snapshots_impl(
    nodes: &[u32],
    session: &MoePagerSession,
    generation: u64,
    owned: bool,
) -> Result<Vec<RamSnapshot>> {
    let Some(base) = base(nodes)? else {
        return Ok(Vec::new());
    };
    let root = &nodes[base * 4..base * 4 + 8];
    let counts = host_counts(session);
    let total: usize = counts.iter().sum();
    let pools = base + 2;
    let slots = pools + counts.len() * 3;
    let map = slots + total;
    let blocks = session.role_stride * 3;
    let dma = mapped_sources(nodes)?;
    if root
        != [
            MAGIC,
            counts.len() as u32,
            blocks as u32,
            pools as u32,
            slots as u32,
            map as u32,
            total as u32,
            if dma.is_empty() {
                0
            } else {
                (map + blocks) as u32
            },
        ]
        || nodes.len() != (map + blocks) * 4 + dma.len()
    {
        return Err(be("RAM handoff geometry differs"));
    }
    let mut out = Vec::new();
    let mut start = 0;
    let mut covered = HashSet::new();
    for (pool, &count) in counts.iter().enumerate() {
        let p = (pools + 3 * pool) * 4;
        let exchange_base = if session.ram_vram_exclusive {
            (exclusive::LAYERS * exclusive::JOB_CAP * 2) as u32
        } else {
            0
        };
        if nodes[p + 3..p + 8] != [count as u32, start as u32, count as u32, exchange_base, 0] {
            return Err(be("RAM handoff pool geometry differs"));
        }
        let mut order = Vec::new();
        let mut free = Vec::new();
        let mut pending = Vec::new();
        let mut seen = HashSet::new();
        let mut s = nodes[p];
        let mut prev = NONE;
        while s != NONE {
            let local = (s as usize)
                .checked_sub(start)
                .filter(|&n| n < count)
                .ok_or_else(|| be("RAM chain crosses pool boundary"))?;
            if !seen.insert(s) {
                return Err(be("RAM chain cycles"));
            }
            let entry = &nodes[(slots + s as usize) * 4..][..4];
            if entry[0] != prev
                || !matches!(entry[3], READY | COPYING)
                || entry[2] as usize >= blocks
                || !covered.insert(entry[2])
            {
                return Err(be("RAM handoff is not a completed unique chain"));
            }
            let block = entry[2] as usize;
            if nodes[(map + block) * 4..(map + block) * 4 + 4] != [s, entry[3], 0, 0] {
                return Err(be("RAM handoff reverse directory differs"));
            }
            if session.pools[pool]
                .host
                .as_ref()
                .and_then(|h| h.block_bytes(entry[2]))
                != Some(session.pools[pool].slot_bytes)
            {
                return Err(be("RAM handoff block is outside its registered class"));
            }
            if entry[3] == READY {
                order.push((entry[2], local as u32));
            } else {
                // A cancelled/failed CPU fill never published Ready. Its prior
                // owner was evicted before I/O and must not be resurrected, even
                // if some old bytes happen to survive in this physical slot.
                pending.push(local as u32);
            }
            prev = s;
            s = entry[1];
        }
        if nodes[p + 1] != prev {
            return Err(be("RAM tail differs"));
        }
        s = nodes[p + 2];
        while s != NONE {
            let local = (s as usize)
                .checked_sub(start)
                .filter(|&n| n < count)
                .ok_or_else(|| be("RAM free chain crosses pool boundary"))?;
            if !seen.insert(s) {
                return Err(be("RAM free chain cycles or overlaps"));
            }
            let entry = &nodes[(slots + s as usize) * 4..][..4];
            if entry[2] != NONE || entry[3] != FREE {
                return Err(be("RAM free slot is occupied"));
            }
            free.push(local as u32);
            s = entry[1];
        }
        if seen.len() != count {
            return Err(be("RAM handoff lost a slot"));
        }
        free.reverse();
        free.extend(pending);
        if count != 0 {
            let host = session.pools[pool].host.as_ref().unwrap().clone();
            let baseline = if owned {
                host.gpu_owner_base(generation)?
            } else {
                host.gpu_owner_snapshot()?
            };
            let mut stats = baseline.stats();
            stats.hits = stats
                .hits
                .checked_add(nodes[p + 8] as u64)
                .ok_or_else(|| be("RAM hits overflow"))?;
            stats.misses = stats
                .misses
                .checked_add(nodes[p + 9] as u64)
                .ok_or_else(|| be("RAM misses overflow"))?;
            stats.evictions = stats
                .evictions
                .checked_add(nodes[p + 10] as u64)
                .ok_or_else(|| be("RAM evictions overflow"))?;
            let snapshot = PagerSnapshot::from_parts(vec![false; count], free, order, stats);
            if owned {
                host.validate_gpu_handoff(generation, &snapshot)?;
            } else if snapshot != baseline {
                return Err(be("RAM layout changed before ownership claim"));
            }
            out.push((host, snapshot));
        }
        start += count;
    }
    for b in 0..blocks {
        let e = &nodes[(map + b) * 4..][..4];
        if !covered.contains(&(b as u32)) && e != [NONE, 0, 0, 0] {
            return Err(be("RAM map contains unowned block"));
        }
    }
    Ok(out)
}

pub(super) fn decode_job(
    session: &MoePagerSession,
    pool: usize,
    word: u32,
) -> Result<Option<(u32, bool)>> {
    if word & JOB == 0 {
        return Err(be("bounded RAM upload omitted the GPU assignment"));
    }
    let slot = word & SLOT_MASK;
    if slot == SLOT_MASK {
        return Ok(None);
    }
    let start: usize = session
        .pools
        .iter()
        .take(pool)
        .map(|p| p.host.as_ref().map_or(0, |h| h.n_slots()))
        .sum();
    let count = session
        .pools
        .get(pool)
        .and_then(|p| p.host.as_ref())
        .map_or(0, |h| h.n_slots());
    let local = (slot as usize)
        .checked_sub(start)
        .filter(|&s| s < count)
        .ok_or_else(|| be("GPU RAM destination is outside its owning pool"))?;
    Ok(Some((local as u32, word & FILL != 0)))
}

#[cfg(test)]
mod dma_contract {
    use super::*;

    fn fixture() -> Vec<u32> {
        let mut nodes = vec![0; 22 * 4];
        nodes[2] = 2;
        nodes[7] = 7;
        nodes[36..44].copy_from_slice(&[MAGIC, 1, 4, 11, 14, 16, 2, 20]);
        nodes[80..].copy_from_slice(&[0x1000, 0, 256, 0, 0, 0, 256, 0]);
        nodes
    }

    #[test]
    fn ram_dma_metadata_preserves_legacy_and_checks_all_truncations() {
        let nodes = fixture();
        assert_eq!(mapped_sources(&nodes).unwrap(), &nodes[80..]);
        for len in 0..nodes.len() {
            if len == 36 {
                assert!(mapped_sources(&nodes[..len]).unwrap().is_empty());
            } else {
                assert!(mapped_sources(&nodes[..len]).is_err(), "truncation {len}");
            }
        }
        let mut bad = nodes.clone();
        bad[43] = 21;
        assert!(mapped_sources(&bad).is_err());
        let mut legacy = nodes[..80].to_vec();
        legacy[43] = 0;
        assert!(mapped_sources(&legacy).unwrap().is_empty());
    }

    #[test]
    fn ram_dma_mixed_jobs_require_exact_physical_source_and_ready_assignment() {
        let nodes = fixture();
        let words = mapped_sources(&nodes).unwrap();
        let job = [0x1000, 0, 0x8000, 0, 256, 42, 0, JOB];
        assert!(dma_job_source_matches(words, &job, 0));
        for (word, value) in [
            (0, 0x2000),
            (1, 1),
            (4, 512),
            (7, JOB | FILL),
            (7, JOB | 1),
            (7, 0),
            (7, JOB | SLOT_MASK),
        ] {
            let mut bad = job;
            bad[word] = value;
            assert!(!dma_job_source_matches(words, &bad, 0));
        }
        assert!(!dma_job_source_matches(words, &job, 1));
        assert!(!dma_job_source_matches(words, &job[..7], 0));
        assert!(crate::native_sdma::source_certificate(words));
        let mut too_large = words.to_vec();
        too_large[2] = crate::native_sdma::COPY_LIMIT as u32 + 4;
        assert!(!crate::native_sdma::source_certificate(&too_large));
    }
}
