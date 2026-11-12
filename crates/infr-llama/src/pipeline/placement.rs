use std::collections::HashSet;

use anyhow::{ensure, Result};

use super::{validate_stage_specs, StageSpec};

/// Explicit contiguous placement. Device order is execution order, never enumeration order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelinePlacement {
    pub devices: Vec<usize>,
    pub stages: Vec<StageSpec>,
}

/// Serial latency adds stage time; saturated pipeline throughput is limited by the slowest stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementGoal {
    Latency,
    Throughput,
}

impl PipelinePlacement {
    /// Enumerate integer contiguous cuts. The caller supplies measured/modelled stage costs and
    /// returns None for a memory-infeasible span. This deliberately embeds no model-specific Miss
    /// curve or assumed PCIe bandwidth. Boundary/edge costs belong in the supplied stage estimate.
    pub fn minimize(
        devices: Vec<usize>,
        total_layers: usize,
        goal: PlacementGoal,
        mut estimate_ms: impl FnMut(usize, std::ops::Range<usize>) -> Option<f64>,
    ) -> Result<Self> {
        ensure!(
            !devices.is_empty() && devices.len() <= total_layers,
            "pipeline needs one or more layers per device"
        );
        ensure!(
            devices.iter().copied().collect::<HashSet<_>>().len() == devices.len(),
            "pipeline devices must be distinct"
        );
        let mut costs = vec![vec![f64::INFINITY; total_layers + 1]; devices.len() + 1];
        let mut previous = vec![vec![None; total_layers + 1]; devices.len() + 1];
        costs[0][0] = 0.;
        for rank in 0..devices.len() {
            for start in rank..=total_layers - (devices.len() - rank) {
                if !costs[rank][start].is_finite() {
                    continue;
                }
                for end in start + 1..=total_layers - (devices.len() - rank - 1) {
                    let Some(stage) = estimate_ms(devices[rank], start..end) else {
                        continue;
                    };
                    ensure!(
                        stage.is_finite() && stage >= 0.,
                        "stage estimate must be finite and nonnegative"
                    );
                    let cost = match goal {
                        PlacementGoal::Latency => costs[rank][start] + stage,
                        PlacementGoal::Throughput => costs[rank][start].max(stage),
                    };
                    if cost < costs[rank + 1][end] {
                        costs[rank + 1][end] = cost;
                        previous[rank + 1][end] = Some(start);
                    }
                }
            }
        }
        ensure!(
            costs[devices.len()][total_layers].is_finite(),
            "no feasible contiguous placement"
        );
        let mut counts = vec![0; devices.len()];
        let mut end = total_layers;
        for rank in (1..=devices.len()).rev() {
            let start =
                previous[rank][end].ok_or_else(|| anyhow::anyhow!("incomplete placement"))?;
            counts[rank - 1] = end - start;
            end = start;
        }
        Self::new(devices, &counts, total_layers)
    }

    pub fn from_counts_text(
        devices: Vec<usize>,
        counts: &str,
        total_layers: usize,
    ) -> Result<Self> {
        if counts.trim().is_empty() {
            return Self::balanced(devices, total_layers);
        }
        let counts = counts
            .split(',')
            .map(|s| s.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(devices, &counts, total_layers)
    }
    pub fn new(devices: Vec<usize>, layer_counts: &[usize], total_layers: usize) -> Result<Self> {
        ensure!(!devices.is_empty(), "pipeline requires at least one device");
        ensure!(
            devices.len() == layer_counts.len(),
            "one layer count is required per device"
        );
        ensure!(
            devices.iter().copied().collect::<HashSet<_>>().len() == devices.len(),
            "pipeline devices must be distinct"
        );
        let mut next = 0usize;
        let mut stages = Vec::with_capacity(devices.len());
        for (id, &count) in layer_counts.iter().enumerate() {
            let end = next
                .checked_add(count)
                .ok_or_else(|| anyhow::anyhow!("layer counts overflow"))?;
            stages.push(StageSpec::new(id, next..end, total_layers)?);
            next = end;
        }
        validate_stage_specs(&stages, total_layers)?;
        Ok(Self { devices, stages })
    }

    pub fn balanced(devices: Vec<usize>, total_layers: usize) -> Result<Self> {
        ensure!(
            !devices.is_empty() && devices.len() <= total_layers,
            "pipeline needs one or more layers per device"
        );
        let counts = (0..devices.len())
            .map(|i| total_layers / devices.len() + usize::from(i < total_layers % devices.len()))
            .collect::<Vec<_>>();
        Self::new(devices, &counts, total_layers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heterogeneous_split_preserves_explicit_device_order() {
        let plan = PipelinePlacement::new(vec![3, 1], &[32, 16], 48).unwrap();
        assert_eq!(plan.devices, [3, 1]);
        assert_eq!(plan.stages[0].layers, 0..32);
        assert_eq!(plan.stages[1].layers, 32..48);
    }

    #[test]
    fn invalid_capacity_and_repeated_devices_are_rejected() {
        for (devices, counts) in [
            (vec![1, 1], vec![24, 24]),
            (vec![0, 1], vec![0, 48]),
            (vec![0, 1], vec![24, 23]),
            (vec![0, 1], vec![48, usize::MAX]),
        ] {
            assert!(PipelinePlacement::new(devices, &counts, 48).is_err());
        }
        assert!(PipelinePlacement::balanced(vec![], 48).is_err());
        assert!(PipelinePlacement::balanced(vec![0, 1], 1).is_err());
        assert_eq!(
            PipelinePlacement::balanced(vec![0, 1, 2], 8)
                .unwrap()
                .stages[2]
                .layers,
            6..8
        );
    }

    #[test]
    fn latency_and_throughput_choose_different_cuts() {
        let estimate = |device, span: std::ops::Range<usize>| {
            Some(span.len() as f64 * if device == 0 { 1. } else { 3. })
        };
        let latency =
            PipelinePlacement::minimize(vec![0, 1], 8, PlacementGoal::Latency, estimate).unwrap();
        let throughput =
            PipelinePlacement::minimize(vec![0, 1], 8, PlacementGoal::Throughput, estimate)
                .unwrap();
        assert_eq!(latency.stages[0].layers, 0..7);
        assert_eq!(throughput.stages[0].layers, 0..6);
    }

    #[test]
    fn placement_respects_capacity_and_rejects_invalid_estimates() {
        assert!(
            PipelinePlacement::minimize(vec![0, 1], 8, PlacementGoal::Latency, |_, span| (span
                .len()
                <= 3)
                .then_some(1.))
            .is_err()
        );
        assert!(
            PipelinePlacement::minimize(vec![0, 1], 8, PlacementGoal::Latency, |_, _| Some(
                f64::NAN
            ))
            .is_err()
        );
        let plan =
            PipelinePlacement::minimize(vec![7, 3], 8, PlacementGoal::Latency, |device, span| {
                (device != 7 || span.len() <= 2).then_some(span.len() as f64)
            })
            .unwrap();
        assert!(plan.stages[0].layers.len() <= 2);
    }
}
