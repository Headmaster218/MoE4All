//! Intrusive owner-directory codec. Full topology is checked only at ownership
//! boundaries; Decode never rebuilds a CPU LRU or appends timestamp records.
use super::*;

pub(super) fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // The intrusive directory is the ordinary Decode owner. Explicit zero keeps
    // the previous FIFO implementation available for same-binary A/B diagnostics.
    *ON.get_or_init(|| !std::env::var("INFR_GPU_LRU_LINKED").is_ok_and(|v| v == "0"))
}

pub(super) fn encode(fifo: &[u32], counts: &[usize]) -> Result<Vec<u32>> {
    let total = slot_count(counts)?;
    let g = directory_geometry(counts.len(), total)?;
    if fifo.len() != g.words || fifo[0] != 4 || fifo[2] as usize != total {
        return Err(be("linked owner seed has inconsistent FIFO geometry"));
    }
    let mut out = fifo[..(g.address_base + total) * 4].to_vec();
    let clock = u64::from(fifo[10]) | (u64::from(fifo[11]) << 32);
    let mut first = 0;
    for (p, &capacity) in counts.iter().enumerate() {
        let header = g.pool_base * 4 + p * 8;
        let queue = g.queue_base + p + first * 2;
        let order = live_queue_slots(
            fifo,
            queue,
            g.slot_base,
            first,
            capacity,
            fifo[header + 1] as usize,
            clock,
        )?;
        out[header] = order.first().copied().unwrap_or(NONE as usize) as u32;
        out[header + 1] = order.last().copied().unwrap_or(NONE as usize) as u32;
        for (i, &s) in order.iter().enumerate() {
            let at = (g.slot_base + s) * 4;
            out[at] = i.checked_sub(1).map_or(NONE, |j| order[j] as u32);
            out[at + 1] = order.get(i + 1).map_or(NONE, |&v| v as u32);
        }
        first += capacity;
    }
    out[0] = 5;
    Ok(out)
}

pub(super) fn decode(nodes: &[u32], counts: &[usize], generation: u64) -> Result<Vec<u32>> {
    let total = slot_count(counts)?;
    let g = directory_geometry(counts.len(), total)?;
    if nodes.len() < (g.address_base + total) * 4
        || nodes[0] != 5
        || nodes[1] as usize != counts.len()
        || nodes[2] as usize != total
        || nodes[5] as usize != g.pool_base
        || nodes[6] as usize != g.slot_base
        || nodes[7] as usize != g.address_base
        || (u64::from(nodes[3]) | (u64::from(nodes[4]) << 32)) != generation
    {
        return Err(be("linked owner handoff geometry or generation differs"));
    }
    let mut out = nodes[..(g.address_base + total) * 4].to_vec();
    out.resize(g.words, 0);
    out[0] = 4;
    let clock = (total as u64).max(u64::from(nodes[10]) | (u64::from(nodes[11]) << 32));
    out[10] = clock as u32;
    out[11] = (clock >> 32) as u32;
    let mut first = 0;
    for (p, &capacity) in counts.iter().enumerate() {
        let h = (g.pool_base + p * 2) * 4;
        if nodes[h + 3] as usize > capacity {
            return Err(be("linked owner capacity exceeds pool"));
        }
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        let mut previous = NONE;
        let mut cursor = nodes[h];
        while cursor != NONE {
            let s = cursor as usize;
            if s < first || s - first >= capacity || !seen.insert(s) {
                return Err(be("linked owner chain cycles or crosses pools"));
            }
            let at = (g.slot_base + s) * 4;
            if nodes[at] != previous || !matches!(nodes[at + 3], READY | COPYING) {
                return Err(be("linked owner reverse link or state differs"));
            }
            order.push(s);
            previous = cursor;
            cursor = nodes[at + 1];
        }
        if nodes[h + 1] != previous || order.len() > nodes[h + 3] as usize {
            return Err(be("linked owner tail or resident count differs"));
        }
        let queue = g.queue_base + p + first * 2;
        out[h] = queue as u32;
        out[h + 1] = order.len() as u32;
        out[queue * 4..queue * 4 + 4].copy_from_slice(&[
            0,
            order.len() as u32,
            (capacity * 2) as u32,
            0,
        ]);
        for (rank, &s) in order.iter().enumerate() {
            let stamp = rank as u64 + 1;
            let at = (g.slot_base + s) * 4;
            out[at] = stamp as u32;
            out[at + 1] = (stamp >> 32) as u32;
            let at = (queue + 1 + rank) * 4;
            out[at..at + 4].copy_from_slice(&[stamp as u32, (stamp >> 32) as u32, s as u32, 0]);
        }
        first += capacity;
    }
    // Existing handoff validation checks the free chain, disabled slots, canonical
    // addresses, source IDs and overlay before changing any host-owned state.
    Ok(out)
}

fn slot_count(counts: &[usize]) -> Result<usize> {
    counts.iter().try_fold(0usize, |sum, &n| {
        sum.checked_add(n)
            .ok_or_else(|| be("linked owner slot count overflow"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn linked_codec_keeps_order_and_rejects_cycles_and_generations() {
        let (mut fifo, header, slots) = super::super::geometry_tests::fifo_fixture();
        let capacity = 4;
        fifo[..12].copy_from_slice(&[
            4,
            1,
            4,
            42,
            0,
            3,
            slots as u32,
            (slots + capacity) as u32,
            0,
            0,
            5,
            0,
        ]);
        fifo[12..16].copy_from_slice(&[header as u32, 2, 2, 3]);
        let linked = encode(&fifo, &[capacity]).unwrap();
        assert_eq!(linked.len(), (fifo[7] as usize + capacity) * 4);
        let generation = u64::from(fifo[3]) | (u64::from(fifo[4]) << 32);
        let restored = decode(&linked, &[capacity], generation).unwrap();
        let clock = u64::from(restored[10]) | (u64::from(restored[11]) << 32);
        let original = live_queue_slots(
            &fifo,
            header,
            slots,
            0,
            capacity,
            fifo[3 * 4 + 1] as usize,
            u64::from(fifo[10]) | (u64::from(fifo[11]) << 32),
        )
        .unwrap();
        let got = live_queue_slots(
            &restored,
            header,
            slots,
            0,
            capacity,
            restored[3 * 4 + 1] as usize,
            clock,
        )
        .unwrap();
        assert_eq!(got, original);
        assert!(decode(&linked, &[capacity], generation + 1).is_err());
        let mut bad = linked.clone();
        let head = bad[3 * 4] as usize;
        bad[(slots + head) * 4 + 1] = head as u32;
        assert!(decode(&bad, &[capacity], generation).is_err());
    }
}
