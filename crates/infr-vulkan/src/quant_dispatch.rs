//! Grid sizing for flat activation quantization, including four independent subgroups.

pub(crate) fn quant_dispatch_grid(
    rows: usize,
    width: usize,
    blocks_per_group: u32,
    limits: [u32; 3],
) -> Option<(u32, u32)> {
    if !width.is_multiple_of(32) || !matches!(blocks_per_group, 1 | 4) || limits.contains(&0) {
        return None;
    }
    // The shader indexes A/QA with u32, not just the block/scale arrays.
    let elements = u32::try_from(rows.checked_mul(width)?).ok()?;
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    let groups = (elements / 32).div_ceil(blocks_per_group);
    if groups <= limits[0] {
        return Some((groups, 1));
    }
    let gy = groups.div_ceil(limits[0]);
    if gy > limits[1] {
        return None;
    }
    Some((groups.div_ceil(gy), gy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_grid_keeps_small_dispatch_and_covers_padded_tail() {
        assert_eq!(quant_dispatch_grid(5, 64, 1, [7, 8, 1]), Some((5, 2)));
        assert_eq!(quant_dispatch_grid(5, 64, 4, [7, 8, 1]), Some((3, 1)));
        assert_eq!(quant_dispatch_grid(0, 64, 4, [7, 8, 1]), Some((0, 1)));
        for four in [1, 4] {
            for blocks in 1..1000usize {
                let (x, y) = quant_dispatch_grid(1, blocks * 32, four, [17, 64, 1]).unwrap();
                let groups = (blocks as u32).div_ceil(four);
                assert!(x <= 17 && y <= 64 && x * y >= groups);
                assert!(x * y - groups < y);
            }
        }
    }

    #[test]
    fn quant_grid_uses_device_limits_and_rejects_invalid_indexing() {
        assert_eq!(
            quant_dispatch_grid(4096, 4096, 4, [65535, 65535, 1]),
            Some((43691, 3))
        );
        assert_eq!(
            quant_dispatch_grid(4096, 4096, 4, [u32::MAX, 1, 1]),
            Some((131072, 1))
        );
        assert_eq!(quant_dispatch_grid(1, 320, 1, [3, 3, 1]), None);
        assert_eq!(quant_dispatch_grid(1, 31, 1, [7, 8, 1]), None);
        assert_eq!(quant_dispatch_grid(1, 32, 2, [7, 8, 1]), None);
        assert_eq!(quant_dispatch_grid(1, 32, 1, [0, 8, 1]), None);
        assert_eq!(quant_dispatch_grid(usize::MAX, 64, 4, [u32::MAX; 3]), None);
        assert_eq!(quant_dispatch_grid(65536, 65536, 4, [u32::MAX; 3]), None);
    }
}
