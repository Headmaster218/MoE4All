//! Local compute tiles do not advance the scheduler's logical block sequence.
use std::ops::Range;

use anyhow::{anyhow, ensure, Result};

use super::{ActivationFrame, HostActivationRing, StagePayload};

fn input_rows(input: &ActivationFrame, rows: Range<usize>) -> Result<ActivationFrame> {
    ensure!(
        input.device_ticket().is_none(),
        "Prefill tiles require a host activation frame"
    );
    ensure!(
        rows.start < rows.end && rows.end <= input.rows(),
        "invalid Prefill tile input range"
    );
    let hidden = input.hidden();
    let wide = input.wide_residual().map(|values| {
        let width = values.len() / input.rows();
        values[rows.start * width..rows.end * width].to_vec()
    });
    ActivationFrame::new(
        rows.end - rows.start,
        hidden,
        input.residual()[rows.start * hidden..rows.end * hidden].to_vec(),
        wide,
    )
}

/// Execute all tiles exactly once, publishing only the completed logical block.
/// A failed tile is propagated; already executed KV/state updates are never replayed.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_tiles(
    rows: usize,
    tile_rows: usize,
    hidden: usize,
    wide_per_row: Option<usize>,
    input: Option<&ActivationFrame>,
    outbound: Option<&HostActivationRing>,
    final_stage: bool,
    sample: bool,
    mut execute: impl FnMut(Range<usize>, Option<ActivationFrame>, bool) -> Result<StagePayload>,
) -> Result<StagePayload> {
    ensure!(
        rows > 0 && tile_rows > 0 && hidden > 0,
        "empty Prefill tile geometry"
    );
    if let Some(input) = input {
        ensure!(
            input.rows() == rows && input.hidden() == hidden,
            "Prefill tile input shape mismatch"
        );
        ensure!(
            input.device_ticket().is_none(),
            "Prefill tiling cannot slice a Decode device ticket"
        );
    }
    let residual_values = rows
        .checked_mul(hidden)
        .ok_or_else(|| anyhow!("Prefill tile output overflow"))?;
    let wide_values = wide_per_row
        .map(|width| {
            rows.checked_mul(width)
                .ok_or_else(|| anyhow!("Prefill tile HC output overflow"))
        })
        .transpose()?;
    if let Some(input) = input {
        ensure!(
            input.wide_len() == wide_values,
            "Prefill tile input HC shape mismatch"
        );
    }
    let mut output = if final_stage {
        None
    } else if let Some(ring) = outbound {
        Some(ActivationFrame::from_host(ring.acquire_frame(
            rows,
            hidden,
            wide_values.unwrap_or(0),
        )?)?)
    } else {
        Some(ActivationFrame::new(
            rows,
            hidden,
            vec![0.; residual_values],
            wide_values.map(|n| vec![0.; n]),
        )?)
    };
    let mut last = None;
    let mut start = 0;
    while start < rows {
        let mut end = start.saturating_add(tile_rows).min(rows);
        // Keep a multirow Prefill in its batched kernel family through the tail. Borrow one
        // row from the preceding tile instead of introducing a singleton serial forward.
        if rows - end == 1 && end - start > 1 {
            end -= 1;
        }
        let input = input
            .map(|frame| input_rows(frame, start..end))
            .transpose()?;
        let tile_sample = sample && end == rows;
        let payload = execute(start..end, input, tile_sample)?;
        if final_stage {
            ensure!(
                matches!(&payload, StagePayload::Prefilled) && !tile_sample
                    || matches!(&payload, StagePayload::Token(_) | StagePayload::Stopped)
                        && tile_sample,
                "final Prefill tile returned an incompatible payload"
            );
            last = Some(payload);
        } else {
            let StagePayload::Activations(frame) = payload else {
                return Err(anyhow!("non-final Prefill tile did not return activations"));
            };
            ensure!(
                frame.device_ticket().is_none()
                    && frame.rows() == end - start
                    && frame.hidden() == hidden,
                "Prefill tile output shape mismatch"
            );
            ensure!(
                frame.wide_len() == wide_per_row.map(|width| (end - start) * width),
                "Prefill tile HC shape mismatch"
            );
            let output = output.as_mut().expect("non-final stage has an accumulator");
            output.residual_mut()[start * hidden..end * hidden].copy_from_slice(frame.residual());
            if let (Some(width), Some(values)) = (wide_per_row, frame.wide_residual()) {
                output.wide_residual_mut().unwrap()[start * width..end * width]
                    .copy_from_slice(values);
            }
        }
        start = end;
    }
    output
        .map(StagePayload::Activations)
        .or(last)
        .ok_or_else(|| anyhow!("Prefill tiles produced no result"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_hidden_and_hc_with_an_uneven_tail_into_one_ring_lease() -> Result<()> {
        let input = ActivationFrame::new(
            7,
            2,
            (0..14).map(|v| v as f32).collect(),
            Some((20..48).map(|v| v as f32).collect()),
        )?;
        let ring = HostActivationRing::new(2, 42)?;
        let mut calls = Vec::new();
        let result = execute_tiles(
            7,
            3,
            2,
            Some(4),
            Some(&input),
            Some(&ring),
            false,
            false,
            |range, frame, sample| {
                assert!(!sample);
                calls.push(range);
                Ok(StagePayload::Activations(frame.unwrap()))
            },
        )?;
        assert_eq!(calls, vec![0..3, 3..5, 5..7]);
        let StagePayload::Activations(result) = result else {
            panic!("expected accumulated frame")
        };
        assert_eq!(result.residual(), input.residual());
        assert_eq!(result.wide_residual(), input.wide_residual());
        assert_eq!(ring.available_slots(), 1);
        drop(result);
        assert_eq!(ring.available_slots(), 2);
        Ok(())
    }

    #[test]
    fn final_stage_samples_only_the_final_tile_without_an_accumulator() -> Result<()> {
        let ring = HostActivationRing::new(1, 1)?;
        let mut samples = Vec::new();
        let result = execute_tiles(
            9,
            4,
            2,
            None,
            None,
            Some(&ring),
            true,
            true,
            |range, _, sample| {
                samples.push((range, sample));
                Ok(if sample {
                    StagePayload::Token(42)
                } else {
                    StagePayload::Prefilled
                })
            },
        )?;
        assert_eq!(samples, vec![(0..4, false), (4..7, false), (7..9, true)]);
        assert_eq!(result, StagePayload::Token(42));
        assert_eq!(ring.available_slots(), 1);
        Ok(())
    }

    #[test]
    fn failed_tile_releases_unpublished_frame_and_never_retries() -> Result<()> {
        let ring = HostActivationRing::new(1, 12)?;
        let mut calls = 0;
        let result = execute_tiles(6, 2, 2, None, None, Some(&ring), false, false, |_, _, _| {
            calls += 1;
            if calls == 2 {
                return Err(anyhow!("injected tile failure"));
            }
            Ok(StagePayload::Activations(ActivationFrame::new(
                2,
                2,
                vec![1.; 4],
                None,
            )?))
        });
        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert_eq!(ring.available_slots(), 1);
        Ok(())
    }
}
