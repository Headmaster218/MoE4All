use std::collections::HashSet;

use anyhow::{ensure, Result};

use super::{validate_stage_specs, StageSpec};

/// Explicit contiguous placement. Device order is execution order, never enumeration order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelinePlacement {
    pub devices: Vec<usize>,
    pub stages: Vec<StageSpec>,
    /// Automatic placement may prove complete stages resident. These are load-time hints,
    /// never permission to evict fixed banks or select a second execution path.
    pub(crate) resident_layers: Vec<usize>,
    pub(crate) resident_prefill_rows: Vec<Option<usize>>,
}

/// Serial latency adds stage time; saturated pipeline throughput is limited by the slowest stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementGoal {
    Latency,
    Throughput,
}

/// Per-candidate accounting, supplied by the model's ordinary weight/KV/runtime planners.
/// The estimator does not allocate memory or change a configured budget.
#[derive(Clone, Copy)]
pub(crate) struct StageEstimate {
    pub fixed_bytes: u64,
    pub expert_bytes: u64,
    pub minimum_expert_bytes: u64,
    pub reserved_bytes: u64,
    pub active_expert_bytes: f64,
    pub paged_layers: usize,
    pub expert_requests_per_layer: f64,
    pub flops: f64,
    pub activation_upload_bytes: u64,
    pub activation_download_bytes: u64,
    pub cache_cap_bytes: Option<u64>,
}

impl StageEstimate {
    pub(crate) fn resident_seconds(
        &self,
        profile: &infr_vulkan::placement_probe::PlacementProbe,
        flat_reserved_bytes: u64,
    ) -> Option<f64> {
        Self {
            fixed_bytes: self.fixed_bytes.checked_add(self.expert_bytes)?,
            expert_bytes: 0,
            minimum_expert_bytes: 0,
            reserved_bytes: flat_reserved_bytes,
            active_expert_bytes: 0.,
            paged_layers: 0,
            ..*self
        }
        .seconds(profile)
    }

    pub fn seconds(&self, profile: &infr_vulkan::placement_probe::PlacementProbe) -> Option<f64> {
        self.phase_seconds(profile, None)
    }

    /// Price one logical Prefill window. Compute FLOPs and boundary bytes are
    /// supplied for that window, independently of its layer-local compute tiles.
    pub fn prefill_seconds(
        &self,
        profile: &infr_vulkan::placement_probe::PlacementProbe,
        rows: usize,
        used: usize,
        experts: usize,
        hit_first: bool,
    ) -> Option<f64> {
        self.phase_seconds(profile, Some((rows, used, experts, hit_first)))
    }

    fn phase_seconds(
        &self,
        profile: &infr_vulkan::placement_probe::PlacementProbe,
        prefill: Option<(usize, usize, usize, bool)>,
    ) -> Option<f64> {
        if [
            profile.f16_flops_per_second,
            profile.host_to_device_bytes_per_second,
            profile.device_to_host_bytes_per_second,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || !self.flops.is_finite()
            || self.flops < 0.
            || !self.active_expert_bytes.is_finite()
            || self.active_expert_bytes < 0.
            || !self.expert_requests_per_layer.is_finite()
            || self.expert_requests_per_layer < 0.
            || !profile.cpu_assist_fixed_seconds.is_finite()
            || profile.cpu_assist_fixed_seconds < 0.
            || profile
                .gpu_copy_bytes_per_second
                .is_some_and(|b| !b.is_finite() || b <= 0.)
        {
            return None;
        }
        let mandatory = self.fixed_bytes.checked_add(self.reserved_bytes)?;
        let mut cache = profile.available_bytes.checked_sub(mandatory)?;
        if let Some(cap) = self.cache_cap_bytes {
            cache = cache.min(cap);
        }
        if cache < self.minimum_expert_bytes {
            return None;
        }
        let hit = if self.expert_bytes == 0 {
            1.
        } else {
            (cache as f64 / self.expert_bytes as f64).min(1.)
        };
        let (miss, active_bytes, requests) = if let Some((rows, used, experts, hit_first)) = prefill
        {
            if hit == 1. {
                (0., 0., 0.)
            } else if hit_first {
                let coverage = infr_core::expert_cache::prefill_coverage(hit, rows, used, experts);
                (
                    1. - coverage.byte_hit,
                    self.expert_bytes as f64 * coverage.requested_fraction,
                    experts as f64 * coverage.requested_fraction,
                )
            } else {
                // Whole-layer lanes overwrite a reusable bank. A cache-hit model
                // cannot remove traffic from that schedule; only actual residency can.
                (1., self.expert_bytes as f64, experts as f64)
            }
        } else {
            (
                infr_core::expert_cache::decode_miss(hit),
                self.active_expert_bytes,
                self.expert_requests_per_layer,
            )
        };
        let mapped = if self.expert_bytes == 0 || profile.gpu_copy_bytes_per_second.is_none() {
            0.
        } else {
            (profile.gpu_source_capacity_bytes as f64 / self.expert_bytes as f64).min(1.)
        };
        let traffic = active_bytes * miss;
        let self_copy = profile
            .gpu_copy_bytes_per_second
            .map_or(0., |bw| traffic * mapped / bw);
        let cpu_copy = traffic * (1. - mapped) / profile.host_to_device_bytes_per_second;
        // One notification/upload episode per layer, not per role or per expert. This is the
        // nonlinear prior of sum r_i * M_i(V_i/(r_i E)) / B_i. Model names do not
        // select cost paths; exact physical admission is checked before this estimate.
        let cpu_miss_probability = 1. - (1. - miss * (1. - mapped)).powf(requests);
        let assistance =
            self.paged_layers as f64 * cpu_miss_probability * profile.cpu_assist_fixed_seconds;
        Some(
            self.flops / profile.f16_flops_per_second
                + self_copy
                + cpu_copy
                + assistance
                + self.activation_upload_bytes as f64 / profile.host_to_device_bytes_per_second
                + self.activation_download_bytes as f64 / profile.device_to_host_bytes_per_second,
        )
    }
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
        Ok(Self {
            devices,
            stages,
            resident_layers: Vec::new(),
            resident_prefill_rows: Vec::new(),
        })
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
    fn measured_capacity_compute_and_bus_have_independent_effects() {
        let mut p = infr_vulkan::placement_probe::PlacementProbe {
            available_bytes: 1000,
            f16_flops_per_second: 100.,
            host_to_device_bytes_per_second: 100.,
            device_to_host_bytes_per_second: 100.,
            gpu_copy_bytes_per_second: None,
            gpu_source_capacity_bytes: 0,
            cpu_assist_fixed_seconds: 0.,
        };
        let work = StageEstimate {
            fixed_bytes: 100,
            expert_bytes: 1000,
            minimum_expert_bytes: 100,
            reserved_bytes: 100,
            active_expert_bytes: 100.,
            paged_layers: 4,
            expert_requests_per_layer: 8.,
            flops: 100.,
            activation_upload_bytes: 0,
            activation_download_bytes: 0,
            cache_cap_bytes: None,
        };
        let base = work.seconds(&p).unwrap();
        p.host_to_device_bytes_per_second = 200.;
        assert!(work.seconds(&p).unwrap() < base);
        p.available_bytes = 1200;
        let resident = work.seconds(&p).unwrap();
        p.host_to_device_bytes_per_second = 1.;
        assert_eq!(work.seconds(&p), Some(resident)); // All experts fit: no invented PCIe cost.
        p.f16_flops_per_second = 200.;
        assert!(work.seconds(&p).unwrap() < resident);
        p.available_bytes = 299;
        assert!(work.seconds(&p).is_none());
        p.available_bytes = u64::MAX;
        p.f16_flops_per_second = f64::NAN;
        assert!(work.seconds(&p).is_none());
    }

    #[test]
    fn placement_prices_cpu_only_partial_mapping_and_resident_sources() {
        let mut p = infr_vulkan::placement_probe::PlacementProbe {
            available_bytes: 700,
            f16_flops_per_second: 100.,
            host_to_device_bytes_per_second: 100.,
            device_to_host_bytes_per_second: 100.,
            gpu_copy_bytes_per_second: None,
            gpu_source_capacity_bytes: 0,
            cpu_assist_fixed_seconds: 0.1,
        };
        let work = StageEstimate {
            fixed_bytes: 100,
            expert_bytes: 1000,
            minimum_expert_bytes: 100,
            reserved_bytes: 100,
            active_expert_bytes: 100.,
            paged_layers: 4,
            expert_requests_per_layer: 8.,
            flops: 100.,
            activation_upload_bytes: 0,
            activation_download_bytes: 0,
            cache_cap_bytes: None,
        };
        let cpu = work.seconds(&p).unwrap();
        p.gpu_copy_bytes_per_second = Some(200.);
        p.gpu_source_capacity_bytes = 500;
        let partial = work.seconds(&p).unwrap();
        p.gpu_source_capacity_bytes = 1000;
        let mapped = work.seconds(&p).unwrap();
        assert!(cpu > partial && partial > mapped);
        let miss = infr_core::expert_cache::decode_miss(0.5);
        assert!((mapped - (1. + 0.5 * miss)).abs() < 1e-12);
        p.available_bytes = 1200;
        assert_eq!(work.seconds(&p), Some(1.));
        p.cpu_assist_fixed_seconds = f64::NAN;
        assert!(work.seconds(&p).is_none());
    }

    #[test]
    fn fully_resident_candidate_prices_flat_state_and_no_expert_transport() {
        let profile = infr_vulkan::placement_probe::PlacementProbe {
            available_bytes: 1200,
            f16_flops_per_second: 100.,
            host_to_device_bytes_per_second: 1.,
            device_to_host_bytes_per_second: 1.,
            gpu_copy_bytes_per_second: None,
            gpu_source_capacity_bytes: 0,
            cpu_assist_fixed_seconds: 10.,
        };
        let work = StageEstimate {
            fixed_bytes: 100,
            expert_bytes: 1000,
            minimum_expert_bytes: 100,
            reserved_bytes: 300,
            active_expert_bytes: 100.,
            paged_layers: 4,
            expert_requests_per_layer: 8.,
            flops: 100.,
            activation_upload_bytes: 0,
            activation_download_bytes: 0,
            cache_cap_bytes: None,
        };
        assert!(work.seconds(&profile).unwrap() > 1.);
        assert!(work.resident_seconds(&profile, 300).is_none());
        assert_eq!(work.resident_seconds(&profile, 100), Some(1.));
    }

    #[test]
    fn nonlinear_locality_can_outweigh_a_slow_bus_without_full_residency() {
        let plan = PipelinePlacement::minimize(
            vec![0, 1],
            12,
            PlacementGoal::Throughput,
            |device, layers| {
                let profile = infr_vulkan::placement_probe::PlacementProbe {
                    available_bytes: 100,
                    f16_flops_per_second: 1000.,
                    host_to_device_bytes_per_second: if device == 0 { 10. } else { 100. },
                    device_to_host_bytes_per_second: 100.,
                    gpu_copy_bytes_per_second: None,
                    gpu_source_capacity_bytes: 0,
                    cpu_assist_fixed_seconds: 0.,
                };
                StageEstimate {
                    fixed_bytes: 10,
                    reserved_bytes: 10,
                    expert_bytes: layers.len() as u64 * 20,
                    minimum_expert_bytes: 1,
                    active_expert_bytes: layers.len() as f64 * 2.,
                    paged_layers: layers.len(),
                    expert_requests_per_layer: 1.,
                    flops: layers.len() as f64 * 10.,
                    activation_upload_bytes: 0,
                    activation_download_bytes: 0,
                    cache_cap_bytes: None,
                }
                .seconds(&profile)
            },
        )
        .unwrap();
        // Four layers would fit completely, but requiring full residency throws
        // away useful compute capacity: at 2/3 cache, locality makes misses rare.
        assert_eq!(plan.stages[0].layers, 0..6);
        assert_eq!(plan.stages[1].layers, 6..12);
        assert!(infr_core::expert_cache::decode_miss(2. / 3.) < 0.01);
    }

    #[test]
    fn prefill_prices_window_reuse_without_inventing_lane_cache_hits() {
        let mut profile = infr_vulkan::placement_probe::PlacementProbe {
            available_bytes: 500,
            f16_flops_per_second: 100.,
            host_to_device_bytes_per_second: 100.,
            device_to_host_bytes_per_second: 100.,
            gpu_copy_bytes_per_second: Some(100.),
            gpu_source_capacity_bytes: 1000,
            cpu_assist_fixed_seconds: 0.,
        };
        let work = StageEstimate {
            fixed_bytes: 0,
            expert_bytes: 1000,
            minimum_expert_bytes: 1,
            reserved_bytes: 0,
            active_expert_bytes: 0.,
            paged_layers: 1,
            expert_requests_per_layer: 0.,
            flops: 0.,
            activation_upload_bytes: 0,
            activation_download_bytes: 0,
            cache_cap_bytes: None,
        };
        let hf = work.prefill_seconds(&profile, 256, 10, 512, true).unwrap();
        let lane = work.prefill_seconds(&profile, 256, 10, 512, false).unwrap();
        assert!(hf > 0. && hf < lane);
        assert_eq!(lane, 10.);
        let bigger = work.prefill_seconds(&profile, 2048, 10, 512, true).unwrap();
        assert!(bigger / 2048. < hf / 256.);
        // A true full cache needs neither notification nor expert transport.
        profile.available_bytes = 1000;
        for hit_first in [false, true] {
            assert_eq!(
                work.prefill_seconds(&profile, 256, 10, 512, hit_first),
                Some(0.)
            );
        }
    }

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
