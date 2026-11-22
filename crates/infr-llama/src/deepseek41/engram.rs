//! Bounded hash preparation shared by continuous Prefill and scalar Decode. This layer computes
//! row IDs only; the common lookup tier remains responsible for I/O, deduplication and residency.
use super::EngramLayout;
use anyhow::{ensure, Context, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct History {
    pub position: usize,
    /// Compressed IDs, oldest first; -1 is a barrier (including image positions).
    recent: Vec<i32>,
}

pub struct HashBatch {
    /// [tokens, Engram layers, hash heads], absolute rows in the fused lookup tensor.
    pub rows: Vec<i32>,
    /// Image positions contribute nothing, even though their placeholder hashes are well formed.
    pub contributes: Vec<bool>,
    /// The caller commits this only when it accepts the corresponding input rows.
    pub next_history: History,
}

impl History {
    pub fn from_tail(position: usize, recent: Vec<i32>, layout: &EngramLayout) -> Result<Self> {
        ensure!(layout.max_ngram >= 2, "invalid Engram ngram length");
        ensure!(
            recent.len() == position.min(layout.max_ngram - 1),
            "incomplete Engram history tail"
        );
        ensure!(
            recent.iter().all(|id| *id >= -1),
            "invalid compressed history ID"
        );
        Ok(Self { position, recent })
    }

    pub fn tail(&self) -> &[i32] {
        &self.recent
    }

    /// Inputs are one continuous sequence. Independent sessions each own their own History;
    /// concatenating their IDs into one sequence would incorrectly form cross-session ngrams.
    pub fn prepare(
        &self,
        layout: &EngramLayout,
        tokens: &[u32],
        text_mask: Option<&[bool]>,
    ) -> Result<HashBatch> {
        ensure!(
            layout.max_ngram >= 2 && layout.heads_per_ngram > 0,
            "invalid Engram geometry"
        );
        ensure!(
            text_mask.is_none_or(|mask| mask.len() == tokens.len()),
            "Engram mask length mismatch"
        );
        ensure!(
            self.recent.len() == self.position.min(layout.max_ngram - 1),
            "incomplete Engram history"
        );
        let columns = (layout.max_ngram - 1)
            .checked_mul(layout.heads_per_ngram)
            .context("Engram head count overflow")?;
        let layer_columns = columns
            .checked_mul(layout.layers.len())
            .context("Engram layer count overflow")?;
        ensure!(
            layout.multipliers.len() == layout.layers.len() * layout.max_ngram
                && layout.offsets.len() == layer_columns
                && layout.buckets.len() == layer_columns,
            "inconsistent Engram hash arrays"
        );
        let pad = *layout
            .token_map
            .get(layout.pad_token)
            .context("Engram pad token is unmapped")?;
        ensure!(pad >= 0, "Engram pad token is dead");
        let mut rows = Vec::with_capacity(
            tokens
                .len()
                .checked_mul(layer_columns)
                .context("Engram batch overflow")?,
        );
        let mut contributes = Vec::with_capacity(tokens.len());
        let mut next = self.clone();
        let mut context = vec![pad as u64; layout.max_ngram];
        for (row, token) in tokens.iter().enumerate() {
            let mapped = *layout
                .token_map
                .get(*token as usize)
                .context("token outside Engram token map")?;
            ensure!(mapped >= -1, "invalid Engram token map");
            let live = text_mask.is_none_or(|mask| mask[row]);
            contributes.push(live);
            let current = if live { mapped } else { -1 };
            let mut blocked = false;
            for (lookback, dst) in context.iter_mut().enumerate() {
                let id = if lookback == 0 {
                    Some(current)
                } else {
                    next.recent
                        .len()
                        .checked_sub(lookback)
                        .map(|i| next.recent[i])
                };
                blocked |= id.is_none_or(|v| v < 0);
                *dst = if blocked {
                    pad as u64
                } else {
                    id.unwrap() as u64
                };
            }
            for layer in 0..layout.layers.len() {
                let multipliers =
                    &layout.multipliers[layer * layout.max_ngram..(layer + 1) * layout.max_ngram];
                let product = |i: usize| -> Result<u64> {
                    context[i]
                        .checked_mul(multipliers[i])
                        .filter(|v| *v <= i64::MAX as u64)
                        .context("Engram hash product overflow")
                };
                let mut rolling = product(0)?;
                for ngram in 1..layout.max_ngram {
                    rolling ^= product(ngram)?;
                    for head in 0..layout.heads_per_ngram {
                        let index = layer * columns + (ngram - 1) * layout.heads_per_ngram + head;
                        ensure!(layout.buckets[index] > 0, "empty Engram bucket");
                        let id = layout.offsets[index]
                            .checked_add(rolling % layout.buckets[index])
                            .context("Engram row overflow")?;
                        rows.push(i32::try_from(id)?);
                    }
                }
            }
            next.position = next
                .position
                .checked_add(1)
                .context("Engram position overflow")?;
            next.recent.push(current);
            if next.recent.len() >= layout.max_ngram {
                next.recent.remove(0);
            }
        }
        Ok(HashBatch {
            rows,
            contributes,
            next_history: next,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn layout() -> EngramLayout {
        EngramLayout {
            layers: vec![1, 14],
            max_ngram: 4,
            heads_per_ngram: 1,
            head_dim: 2,
            pad_token: 0,
            token_map: vec![2, 3, 5, 7, 11],
            multipliers: vec![3, 5, 7, 11, 13, 17, 19, 23],
            offsets: vec![0, 101, 204, 311, 420, 533],
            buckets: vec![101, 103, 107, 109, 113, 127],
        }
    }
    #[test]
    fn chunks_and_decode_match_whole_sequence_across_image_barriers() {
        let layout = layout();
        let tokens = [1, 2, 3, 4, 2, 1, 3, 4];
        let mask = [true, true, false, false, true, true, true, true];
        let whole = History::default()
            .prepare(&layout, &tokens, Some(&mask))
            .unwrap();
        for cut in 0..=tokens.len() {
            let first = History::default()
                .prepare(&layout, &tokens[..cut], Some(&mask[..cut]))
                .unwrap();
            let mut state = first.next_history;
            let mut rows = first.rows;
            for i in cut..tokens.len() {
                let next = state
                    .prepare(&layout, &tokens[i..i + 1], Some(&mask[i..i + 1]))
                    .unwrap();
                rows.extend(next.rows);
                state = next.next_history;
            }
            assert_eq!(rows, whole.rows);
            assert_eq!(state, whole.next_history);
            assert!(state.tail().len() <= 3);
        }
        // After the image, a new token sees PAD at every older position, never tokens before it.
        let fresh = History::default()
            .prepare(&layout, &tokens[4..5], None)
            .unwrap();
        assert_eq!(&whole.rows[4 * 6..5 * 6], fresh.rows.as_slice());
        assert_eq!(whole.contributes, mask);
    }
    #[test]
    fn known_hashes_use_fused_global_offsets_and_do_not_mutate_uncommitted_history() {
        let layout = layout();
        let state = History::default();
        let plan = state.prepare(&layout, &[1], None).unwrap();
        // Current compressed=3, older positions PAD=2. XOR products before each modulus.
        let expected = [
            9 ^ 10,
            101 + ((9 ^ 10) ^ 14),
            204 + (((9 ^ 10) ^ 14) ^ 22),
            311 + (39 ^ 34),
            420 + ((39 ^ 34) ^ 38),
            533 + (((39 ^ 34) ^ 38) ^ 46),
        ];
        assert_eq!(plan.rows, expected);
        assert_eq!(state, History::default());
        let restored = History::from_tail(
            plan.next_history.position,
            plan.next_history.tail().to_vec(),
            &layout,
        )
        .unwrap();
        assert_eq!(restored, plan.next_history);
        assert!(state.prepare(&layout, &[99], None).is_err());
        assert_eq!(state.position, 0);
    }
}
