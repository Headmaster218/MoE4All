//! Logical delivery blocks and layer-local compute tiles are independent of device count.
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub layers: Range<usize>,
    pub rows: Range<usize>,
}

/// Adjacent layers with the same compute extent share a graph. Only row and layer dependencies
/// determine the order; each device applies this same plan to its owned layer interval.
pub(crate) fn steps(
    layers: Range<usize>,
    rows: usize,
    mut compute_rows: impl FnMut(usize) -> usize,
) -> Vec<Step> {
    assert!(rows > 0 && !layers.is_empty());
    let mut result = Vec::new();
    let mut first = layers.start;
    let mut tile = compute_rows(first).clamp(1, rows);
    for end in layers.start + 1..=layers.end {
        let next = (end < layers.end).then(|| compute_rows(end).clamp(1, rows));
        if next == Some(tile) {
            continue;
        }
        let mut start = 0;
        while start < rows {
            let mut finish = start.saturating_add(tile).min(rows);
            // Avoid changing a multirow Prefill to the singleton kernel family at its tail.
            if rows - finish == 1 && finish - start > 1 {
                finish -= 1;
            }
            result.push(Step {
                layers: first..end,
                rows: start..finish,
            });
            start = finish;
        }
        first = end;
        tile = next.unwrap_or(tile);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_layers_keep_large_paged_blocks_and_rebalance_short_tails() {
        let plan = steps(3..8, 513, |l| if (5..7).contains(&l) { 4096 } else { 256 });
        assert_eq!(
            plan.iter()
                .map(|s| (s.layers.clone(), s.rows.clone()))
                .collect::<Vec<_>>(),
            [
                (3..5, 0..256),
                (3..5, 256..511),
                (3..5, 511..513),
                (5..7, 0..513),
                (7..8, 0..256),
                (7..8, 256..511),
                (7..8, 511..513)
            ]
        );
    }
    #[test]
    fn every_layer_advances_each_row_once_in_order_for_all_device_partitions() {
        for rows in [1, 2, 255, 256, 257, 513, 4096] {
            for split in 1..8 {
                let mut progress = [0; 8];
                for span in [0..split, split..8] {
                    for step in steps(span, rows, |l| if l % 3 == 0 { 256 } else { rows }) {
                        for layer in step.layers {
                            assert_eq!(progress[layer], step.rows.start);
                            if layer > 0 {
                                assert!(progress[layer - 1] >= step.rows.end);
                            }
                            progress[layer] = step.rows.end;
                        }
                    }
                }
                assert_eq!(progress, [rows; 8]);
            }
        }
    }
    #[test]
    fn single_row_and_unsplit_work_have_one_execution_step() {
        assert_eq!(
            steps(0..40, 1, |_| 256),
            [Step {
                layers: 0..40,
                rows: 0..1
            }]
        );
        assert_eq!(steps(0..40, 4096, |_| 4096).len(), 1);
        assert_eq!(steps(0..40, 4096, |_| 256).len(), 16);
    }
}
