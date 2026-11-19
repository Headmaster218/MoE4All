//! Startup placement: capacity follows the same physical weight/state planners as loading;
//! timing uses bounded measurements on the selected devices, never vendor/model-name tables.
use super::SeamModel;
use crate::pipeline::{PipelinePlacement, PlacementGoal, StageEstimate};
use crate::seam::{self, layer_scope::LayerScope};
use anyhow::{ensure, Context, Result};
use infr_core::{Backend, WeightSource};
use infr_vulkan::{placement_probe::PlacementProbe, VulkanBackend};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct StageCandidate {
    seconds: f64,
    decode_rows: usize,
    resident_rows: Option<usize>,
    prefill_seconds_per_token: f64,
}

impl StageCandidate {
    fn placement_seconds(self, goal: PlacementGoal) -> f64 {
        match goal {
            PlacementGoal::Latency => self.seconds,
            // Heterogeneous devices may coalesce different row counts. The
            // bottleneck is their service rate, not incomparable batch durations.
            PlacementGoal::Throughput => self.seconds / self.decode_rows as f64,
        }
    }
}

fn resident_constraint(raw: &str, devices: &[usize]) -> Result<Option<HashSet<usize>>> {
    let Some(list) = raw.strip_prefix("auto-resident:") else {
        return Ok(None);
    };
    let mut required = HashSet::new();
    for token in list.split(',') {
        let token = token.trim().strip_prefix("Vulkan").unwrap_or(token.trim());
        ensure!(
            !token.is_empty() && token.bytes().all(|c| c.is_ascii_digit()),
            "auto-resident expects Vulkan device indices"
        );
        let device: usize = token.parse()?;
        ensure!(
            devices.contains(&device),
            "resident device Vulkan{device} is not in the pipeline"
        );
        ensure!(
            required.insert(device),
            "duplicate resident device Vulkan{device}"
        );
    }
    Ok(Some(required))
}

fn unmeasured_placement(
    devices: &[usize],
    counts: &str,
    layers: usize,
    enhanced: bool,
) -> Result<Option<PipelinePlacement>> {
    if !counts.is_empty() && !counts.eq_ignore_ascii_case("auto") && !enhanced {
        return PipelinePlacement::from_counts_text(devices.to_vec(), counts, layers).map(Some);
    }
    if devices.len() == 1 && !enhanced {
        return PipelinePlacement::balanced(devices.to_vec(), layers).map(Some);
    }
    Ok(None)
}

fn validate_memory_topology(devices: usize, unified: bool) -> Result<()> {
    ensure!(
        devices == 1 || !unified,
        "automatic multi-GPU placement requires discrete devices; UMA needs a shared allocator"
    );
    Ok(())
}

fn validate_automatic_request(
    enhanced: bool,
    automatic_moe_cache: bool,
    max_ctx: usize,
    slots: usize,
) -> Result<()> {
    ensure!(
        !enhanced || automatic_moe_cache,
        "auto-resident requires MoE with automatic expert-cache capacity"
    );
    ensure!(
        slots > 0 && max_ctx > 0,
        "automatic placement needs positive context and slots"
    );
    Ok(())
}

fn cached_probe(
    probes: &mut HashMap<usize, PlacementProbe>,
    device: usize,
    probe: impl FnOnce() -> Result<PlacementProbe>,
    available: impl FnOnce() -> u64,
) -> Result<PlacementProbe> {
    if let std::collections::hash_map::Entry::Vacant(entry) = probes.entry(device) {
        entry.insert(probe()?);
    }
    let mut measured = probes[&device].clone();
    // Timing/source capability is stable across a context refit; capacity is still live.
    measured.available_bytes = available();
    Ok(measured)
}

fn single_uma_resident_placement(
    mut placement: PipelinePlacement,
    routed_layers: &HashSet<usize>,
    room: u64,
    weights: u64,
    candidates: impl IntoIterator<Item = (usize, u64)>,
) -> Result<PipelinePlacement> {
    let rows = candidates
        .into_iter()
        .find_map(|(rows, reserved)| {
            weights.checked_add(reserved).filter(|&need| need <= room).map(|_| rows)
        })
        .context("single-device auto-resident weights, KV and runtime do not fit; adjust context or slots")?;
    placement.resident_layers = placement.stages[0]
        .layers
        .clone()
        .filter(|layer| routed_layers.contains(layer))
        .collect();
    placement.resident_prefill_rows.push(Some(rows));
    Ok(placement)
}

impl SeamModel {
    /// Explicit counts bypass probing. Empty counts select a measured contiguous partition.
    pub fn plan_vulkan_pipeline(
        &self,
        devices: Vec<usize>,
        max_ctx: usize,
        slots: usize,
    ) -> Result<PipelinePlacement> {
        let counts = self.ecfg.multi.pipeline_layers.trim();
        let enhanced = resident_constraint(counts, &devices)?.is_some();
        if let Some(placement) = unmeasured_placement(&devices, counts, self.cfg.n_layer, enhanced)?
        {
            return Ok(placement);
        }
        validate_automatic_request(
            enhanced,
            self.cfg.moe.is_some() && self.ecfg.paging.cache.is_none(),
            max_ctx,
            slots,
        )?;
        // Standalone callers own these devices here. The runtime instead supplies its already
        // opened instances to the same planner and retains them for subsequent model loading.
        PipelinePlacement::balanced(devices.clone(), self.cfg.n_layer)?;
        let mut opened = Vec::with_capacity(devices.len());
        for &device in &devices {
            let backend = super::open_backend(Some(device), self.ecfg.clone())?;
            let caps = backend.capabilities();
            let pins = Arc::new(seam::PlacementPins::for_device_slots(
                slots,
                infr_vulkan::DeviceClass {
                    integrated: caps.integrated,
                    compute_units: caps.compute_units,
                },
            ));
            opened.push((backend, pins));
        }
        self.plan_vulkan_pipeline_with_backends(
            devices,
            max_ctx,
            slots,
            &opened,
            &mut HashMap::new(),
        )
    }

    pub(crate) fn plan_vulkan_pipeline_with_backends(
        &self,
        devices: Vec<usize>,
        max_ctx: usize,
        slots: usize,
        opened: &[(VulkanBackend, Arc<seam::PlacementPins>)],
        probes: &mut HashMap<usize, PlacementProbe>,
    ) -> Result<PipelinePlacement> {
        let counts = self.ecfg.multi.pipeline_layers.trim();
        let resident_devices = resident_constraint(counts, &devices)?;
        let enhanced = resident_devices.is_some();
        let resident_devices = resident_devices.unwrap_or_default();
        if let Some(placement) = unmeasured_placement(&devices, counts, self.cfg.n_layer, enhanced)?
        {
            return Ok(placement);
        }
        validate_automatic_request(
            enhanced,
            self.cfg.moe.is_some() && self.ecfg.paging.cache.is_none(),
            max_ctx,
            slots,
        )?;
        let balanced = PipelinePlacement::balanced(devices.clone(), self.cfg.n_layer)?;
        ensure!(
            opened.len() == devices.len()
                && opened
                    .iter()
                    .zip(&devices)
                    .all(|((backend, _), &device)| backend.device_index() == device),
            "placement backends must match the runtime device order"
        );
        let mut costs = HashMap::new();
        let activation_bytes = (self.cfg.n_embd as u64).saturating_mul(4).saturating_mul(
            1 + if self.cfg.qwen4exp || self.cfg.deepseek4 {
                self.cfg.hc_mult as u64
            } else {
                0
            },
        );
        let ring = seam::kv_ring_wanted(&self.cfg, &self.ecfg);
        let k = seam::vulkan_kv_fmt_for_budget(&self.cfg, &self.ecfg, self.ecfg.kv.type_k);
        let v = seam::vulkan_kv_fmt_for_budget(&self.cfg, &self.ecfg, self.ecfg.kv.type_v);
        let resident_layers = seam::expert_placement::ResidentLayers::parse(
            &self.ecfg.paging.resident_layers,
            self.cfg.n_layer,
        )?;
        let explicit_output = self
            .gguf
            .tensors()
            .iter()
            .any(|t| t.name == "output.weight");
        let routed_layers = self
            .gguf
            .tensors()
            .iter()
            .filter(|t| seam::moe_role_of(&t.name).is_some())
            .filter_map(|t| seam::exps_layer(&t.name))
            .collect::<HashSet<_>>();
        for ((backend, pins), &device) in opened.iter().zip(&devices) {
            let _placement = seam::PlacementScope::enter(pins.clone());
            let caps = backend.capabilities();
            validate_memory_topology(devices.len(), caps.unified_memory)?;
            let supported =
                if seam::runner::stage_batch_supported(backend, &self.gguf, &self.cfg, &self.ecfg)?
                {
                    8
                } else {
                    1
                };
            let rows = crate::pipeline::decode_batch_rows(
                slots,
                devices.len(),
                self.ecfg.multi.pipeline_batch_rows,
                supported,
            )
            .min(slots);
            let ratio = self.cfg.moe.as_ref().map_or(1., |moe| {
                1. - (1. - moe.n_used as f64 / moe.n_expert.max(1) as f64).powi(rows as i32)
            });
            let reserve_at = |state: u64, ubatch| {
                state
                    .saturating_add(seam::runtime_reserve_at(
                        &self.cfg, &caps, max_ctx, ring, ubatch, k, v,
                    ))
                    .saturating_add(seam::session_load_driver_reserve(&self.cfg, &self.ecfg))
                    .saturating_add(seam::POST_KV_DEVICE_RESERVE)
            };
            if caps.unified_memory {
                // N=1 has no cut or transport to rank. Retain the ordinary device's guarded
                // room, physical weights and KV/runtime candidate rules; do not invent a
                // discrete-GPU transfer profile for shared memory or relax full residency.
                let scope = LayerScope {
                    layers: 0..self.cfg.n_layer,
                    total_layers: self.cfg.n_layer,
                };
                let weights = seam::vulkan_weight_plan_scoped(
                    backend,
                    &self.gguf,
                    &self.cfg,
                    &self.ecfg,
                    Some(&scope),
                )?;
                let candidates = seam::moe_ubatch_fallback_candidates(&self.ecfg)
                    .into_iter()
                    .map(|ubatch| {
                        let ubatch = seam::resident_prefill_compute_rows(&self.ecfg, ubatch);
                        let state = seam::kv_state_reserve_bytes_scoped(
                            &self.cfg,
                            &self.ecfg,
                            max_ctx,
                            ring,
                            ubatch,
                            k,
                            v,
                            Some(&scope),
                        )
                        .saturating_mul(slots as u64);
                        (ubatch, reserve_at(state, ubatch))
                    });
                return single_uma_resident_placement(
                    balanced,
                    &routed_layers,
                    backend.alloc_room(),
                    weights.resident_bytes,
                    candidates,
                );
            }
            let measured = cached_probe(
                probes,
                device,
                || {
                    if self.cfg.moe.is_some() {
                        Ok(backend.probe_pipeline_placement_experts()?)
                    } else {
                        Ok(backend.probe_pipeline_placement()?)
                    }
                },
                || backend.alloc_room(),
            )
            .with_context(|| format!("Vulkan{device} automatic placement probe"))?;
            tracing::info!(
                device,
                available_bytes = measured.available_bytes,
                effective_f16_gflops = measured.f16_flops_per_second / 1e9,
                upload_gbps = measured.host_to_device_bytes_per_second / 1e9,
                download_gbps = measured.device_to_host_bytes_per_second / 1e9,
                gpu_copy_gbps = measured.gpu_copy_bytes_per_second.map(|b| b / 1e9),
                gpu_source_capacity_bytes = measured.gpu_source_capacity_bytes,
                cpu_assist_fixed_us = measured.cpu_assist_fixed_seconds * 1e6,
                "automatic layer-placement startup measurements"
            );
            // The raw GGUF may also contain CPU lookup tables, unused prediction heads and
            // auxiliary tensors. Price only the groups this model's GPU loader actually uses.
            let loaded_names =
                seam::runner::cold_weight_plan(&self.gguf, &self.cfg, &caps, &self.ecfg)?
                    .groups
                    .into_iter()
                    .flatten()
                    .collect::<HashSet<_>>();
            for first in 0..self.cfg.n_layer {
                for end in first + 1..=self.cfg.n_layer {
                    if !super::pipeline::stage_inputs_are_local(&self.cfg, &(first..end)) {
                        costs.insert((device, first, end), None);
                        continue;
                    }
                    let scope = LayerScope {
                        layers: first..end,
                        total_layers: self.cfg.n_layer,
                    };
                    let weights = seam::vulkan_weight_plan_scoped(
                        backend,
                        &self.gguf,
                        &self.cfg,
                        &self.ecfg,
                        Some(&scope),
                    )?;
                    let mut flops = 0.;
                    let mut active_bytes = 0.;
                    for tensor in
                        self.gguf.tensors().iter().filter(|t| {
                            loaded_names.contains(&t.name) && scope.owns_weight(&t.name)
                        })
                    {
                        let routed = seam::moe_role_of(&tensor.name).is_some();
                        let factor = if routed { ratio } else { rows as f64 };
                        // Explicitly pinned banks already belong to fixed_bytes. They still
                        // contribute compute, but cannot generate host expert traffic.
                        if routed
                            && seam::exps_layer(&tensor.name)
                                .is_none_or(|layer| !resident_layers.contains(layer))
                        {
                            active_bytes += tensor.nbytes as f64 * factor;
                        }
                        // Embedding is a gather, except the last stage's tied output projection.
                        if !(tensor.name.starts_with("token_embd")
                            || tensor.name.starts_with("per_layer_token_embd"))
                            || (end == self.cfg.n_layer && !explicit_output)
                        {
                            let compute_factor = if routed {
                                self.cfg.moe.as_ref().map_or(rows as f64, |moe| {
                                    rows as f64 * moe.n_used as f64 / moe.n_expert.max(1) as f64
                                })
                            } else {
                                rows as f64
                            };
                            // Shared experts reuse weight bytes across rows, not arithmetic.
                            flops +=
                                2. * tensor.shape.iter().product::<usize>() as f64 * compute_factor;
                        }
                    }
                    for layer in first..end {
                        if !self.cfg.is_recurrent_layer(layer) {
                            let tokens = if self.cfg.qwen4exp && self.cfg.indexer_top_k > 0 {
                                max_ctx.min(self.cfg.indexer_top_k)
                            } else {
                                max_ctx
                            };
                            flops += rows as f64
                                * 4.
                                * tokens as f64
                                * self.cfg.n_head as f64
                                * self.cfg.layer_head_dim(layer) as f64;
                        } else {
                            // Decay, state update and two contractions per GDN state element.
                            flops += rows as f64
                                * 7.
                                * self.cfg.ssm_d_state as f64
                                * self.cfg.ssm_d_inner as f64;
                        }
                    }
                    let mut estimate: Option<StageCandidate> = None;
                    let mut priced_paged = false;
                    let candidates = if self.cfg.moe.is_some() {
                        seam::moe_ubatch_fallback_candidates(&self.ecfg)
                    } else {
                        seam::ubatch_candidates(&self.ecfg)
                    };
                    for ubatch in candidates {
                        let per_slot = seam::kv_state_reserve_bytes_scoped(
                            &self.cfg,
                            &self.ecfg,
                            max_ctx,
                            ring,
                            ubatch,
                            k,
                            v,
                            Some(&scope),
                        );
                        let state = per_slot.saturating_mul(slots as u64);
                        let reserved = reserve_at(state, ubatch);
                        let work = StageEstimate {
                            fixed_bytes: weights.fixed_bytes,
                            expert_bytes: weights
                                .resident_bytes
                                .saturating_sub(weights.fixed_bytes),
                            minimum_expert_bytes: weights.minimum_pageable_expert_bytes,
                            reserved_bytes: reserved,
                            active_expert_bytes: active_bytes,
                            paged_layers: (first..end)
                                .filter(|&l| {
                                    routed_layers.contains(&l) && !resident_layers.contains(l)
                                })
                                .count(),
                            expert_requests_per_layer: self
                                .cfg
                                .moe
                                .as_ref()
                                .map_or(0., |m| ratio * m.n_expert as f64),
                            flops,
                            activation_upload_bytes: if first > 0 {
                                activation_bytes * rows as u64
                            } else {
                                0
                            },
                            activation_download_bytes: if end < self.cfg.n_layer {
                                activation_bytes * rows as u64
                            } else {
                                0
                            },
                            cache_cap_bytes: self
                                .ecfg
                                .paging
                                .cache
                                .map(|spec| spec.resolve(measured.available_bytes)),
                        };
                        let paged = work.seconds(&measured);
                        let prefill_scale = ubatch as f64 / rows as f64;
                        let prefill_work = StageEstimate {
                            flops: work.flops * prefill_scale,
                            activation_upload_bytes: if first > 0 {
                                activation_bytes * ubatch as u64
                            } else {
                                0
                            },
                            activation_download_bytes: if end < self.cfg.n_layer {
                                activation_bytes * ubatch as u64
                            } else {
                                0
                            },
                            ..work
                        };
                        let prefill_seconds_per_token = self
                            .cfg
                            .moe
                            .as_ref()
                            .and_then(|moe| {
                                prefill_work.prefill_seconds(
                                    &measured,
                                    ubatch,
                                    moe.n_used,
                                    moe.n_expert,
                                    self.ecfg.paging.prefill_hit_first,
                                )
                            })
                            .unwrap_or_else(|| {
                                prefill_work.seconds(&measured).unwrap_or(f64::INFINITY)
                            })
                            / ubatch as f64;
                        if !enhanced {
                            // Prefill capacity still admits the candidate at its real workspace
                            // size. Decode reclaims that workspace and must not keep paying it.
                            let decode_reserved = reserve_at(state, rows);
                            let decode_seconds = paged.and_then(|_| {
                                StageEstimate {
                                    reserved_bytes: decode_reserved,
                                    ..work
                                }
                                .seconds(&measured)
                            });
                            tracing::debug!(device, first, end, ubatch, decode_rows=rows,
                                fixed_bytes=work.fixed_bytes, expert_bytes=work.expert_bytes,
                                minimum_expert_bytes=work.minimum_expert_bytes,
                                decode_reserved_bytes=decode_reserved, prefill_reserved_bytes=reserved,
                                available_bytes=measured.available_bytes, cache_cap_bytes=?work.cache_cap_bytes,
                                active_expert_bytes=work.active_expert_bytes,
                                expert_requests_per_layer=work.expert_requests_per_layer,
                                paged_layers=work.paged_layers, flops=work.flops,
                                activation_upload_bytes=work.activation_upload_bytes,
                                activation_download_bytes=work.activation_download_bytes,
                                decode_seconds, prefill_seconds_per_token,
                                feasible=paged.is_some(), "automatic nonlinear placement candidate");
                            if let Some(seconds) = decode_seconds {
                                estimate = Some(StageCandidate {
                                    seconds,
                                    decode_rows: rows,
                                    resident_rows: None,
                                    prefill_seconds_per_token,
                                });
                                break;
                            }
                            continue;
                        }
                        if !resident_devices.contains(&device) && !priced_paged && paged.is_some() {
                            // Prefill scratch is a temporary claim, returned to the expert cache
                            // during Decode. Price Decode with Decode scratch, while retaining
                            // the first viable (largest) Prefill candidate's capacity check.
                            let decode_reserved = reserve_at(state, rows);
                            let seconds = StageEstimate {
                                reserved_bytes: decode_reserved,
                                ..work
                            }
                            .seconds(&measured);
                            if let Some(seconds) = seconds {
                                if estimate.is_none_or(|best| seconds < best.seconds) {
                                    estimate = Some(StageCandidate {
                                        seconds,
                                        decode_rows: rows,
                                        resident_rows: None,
                                        prefill_seconds_per_token,
                                    });
                                }
                                priced_paged = true;
                            }
                        }
                        if self.cfg.moe.is_some() && self.ecfg.paging.cache.is_none() {
                            // Logical blocks remain large, but resident compute uses its own
                            // smaller scratch and SWA capacity. No expert-upload lane is needed.
                            let resident_rows =
                                seam::resident_prefill_compute_rows(&self.ecfg, ubatch);
                            let resident_state = seam::kv_state_reserve_bytes_scoped(
                                &self.cfg,
                                &self.ecfg,
                                max_ctx,
                                ring,
                                resident_rows,
                                k,
                                v,
                                Some(&scope),
                            )
                            .saturating_mul(slots as u64);
                            let resident_reserved = reserve_at(resident_state, resident_rows);
                            if let Some(seconds) =
                                work.resident_seconds(&measured, resident_reserved)
                            {
                                if estimate.is_none_or(|best| {
                                    seconds < best.seconds
                                        || (seconds == best.seconds && best.resident_rows.is_none())
                                }) {
                                    estimate = Some(StageCandidate {
                                        seconds,
                                        decode_rows: rows,
                                        resident_rows: Some(resident_rows),
                                        // Source-free resident layers generate no upload traffic.
                                        prefill_seconds_per_token: (work.flops * prefill_scale
                                            / measured.f16_flops_per_second
                                            + prefill_work.activation_upload_bytes as f64
                                                / measured.host_to_device_bytes_per_second
                                            + prefill_work.activation_download_bytes as f64
                                                / measured.device_to_host_bytes_per_second)
                                            / ubatch as f64,
                                    });
                                }
                            }
                        }
                        tracing::debug!(
                            device,
                            first,
                            end,
                            ubatch,
                            fixed_bytes = work.fixed_bytes,
                            state_bytes = state,
                            reserved_bytes = reserved,
                            floor_bytes = work.minimum_expert_bytes,
                            available_bytes = measured.available_bytes,
                            expert_bytes = work.expert_bytes,
                            active_expert_bytes = work.active_expert_bytes,
                            flops = work.flops,
                            seconds = estimate.map(|c| c.seconds),
                            resident_rows = estimate.and_then(|c| c.resident_rows),
                            feasible = estimate.is_some(),
                            "automatic placement candidate capacity"
                        );
                    }
                    costs.insert((device, first, end), estimate);
                }
            }
        }
        let goal = if slots > 1 {
            PlacementGoal::Throughput
        } else {
            PlacementGoal::Latency
        };
        let mut selected=PipelinePlacement::minimize(devices,self.cfg.n_layer,goal,
            |device,span|costs.get(&(device,span.start,span.end)).copied().flatten().map(|c|c.placement_seconds(goal)))
            .context("automatic layer placement found no capacity-safe partition; adjust context, slots or devices, or specify explicit counts")?;
        for (&device, stage) in selected.devices.iter().zip(&selected.stages) {
            let candidate = costs[&(device, stage.layers.start, stage.layers.end)]
                .expect("selected stage has a finite cost");
            selected.resident_prefill_rows.push(candidate.resident_rows);
            if candidate.resident_rows.is_some() {
                selected
                    .resident_layers
                    .extend(stage.layers.clone().filter(|l| routed_layers.contains(l)));
            }
            tracing::info!(device, first=stage.layers.start, end=stage.layers.end,
                estimated_decode_ms=candidate.seconds*1000., resident_prefill_rows=?candidate.resident_rows,
                estimated_prefill_us_per_token=candidate.prefill_seconds_per_token*1e6,
                cache_cost_model="nonlinear-normalized-v1", decode_microbatch_rows=candidate.decode_rows,
                "automatic layer-placement execution hint");
        }
        tracing::info!(?goal,devices=?selected.devices,
            layers=?selected.stages.iter().map(|s|s.layers.len()).collect::<Vec<_>>(),
            "automatic contiguous layer placement selected before weight loading");
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heterogeneous_microbatches_compare_service_rates_not_batch_durations() {
        let one = StageCandidate {
            seconds: 0.003,
            decode_rows: 1,
            resident_rows: None,
            prefill_seconds_per_token: 0.,
        };
        let two = StageCandidate {
            seconds: 0.004,
            decode_rows: 2,
            ..one
        };
        assert!(
            one.placement_seconds(PlacementGoal::Latency)
                < two.placement_seconds(PlacementGoal::Latency)
        );
        assert!(
            one.placement_seconds(PlacementGoal::Throughput)
                > two.placement_seconds(PlacementGoal::Throughput)
        );
    }

    fn profile(bandwidth: f64) -> PlacementProbe {
        PlacementProbe {
            available_bytes: 1,
            f16_flops_per_second: bandwidth,
            host_to_device_bytes_per_second: bandwidth,
            device_to_host_bytes_per_second: bandwidth,
            gpu_copy_bytes_per_second: Some(bandwidth),
            gpu_source_capacity_bytes: 4096,
            cpu_assist_fixed_seconds: 0.001,
        }
    }

    #[test]
    fn planner_probe_cache_reuses_devices_across_refits_and_refreshes_capacity() -> Result<()> {
        let mut probes = HashMap::new();
        let calls = std::cell::Cell::new(0);
        let first = cached_probe(
            &mut probes,
            7,
            || {
                calls.set(calls.get() + 1);
                Ok(profile(100.))
            },
            || 1000,
        )?;
        let refitted = cached_probe(
            &mut probes,
            7,
            || panic!("a context refit must reuse this device's measurements"),
            || 700,
        )?;
        assert_eq!(first.available_bytes, 1000);
        assert_eq!(refitted.available_bytes, 700);
        assert_eq!(refitted.f16_flops_per_second, 100.);
        assert_eq!(refitted.gpu_source_capacity_bytes, 4096);
        let other = cached_probe(
            &mut probes,
            3,
            || {
                calls.set(calls.get() + 1);
                Ok(profile(200.))
            },
            || 900,
        )?;
        assert_eq!(other.f16_flops_per_second, 200.);
        assert_eq!(other.available_bytes, 900);
        assert_eq!(calls.get(), 2);
        assert_eq!(probes.len(), 2);
        Ok(())
    }

    #[test]
    fn planner_probe_failure_is_not_cached() -> Result<()> {
        let mut probes = HashMap::new();
        assert!(cached_probe(
            &mut probes,
            7,
            || anyhow::bail!("probe verification failed"),
            || panic!("failed probes have no capacity result"),
        )
        .is_err());
        assert!(probes.is_empty());
        let retried = cached_probe(&mut probes, 7, || Ok(profile(300.)), || 500)?;
        assert_eq!(retried.f16_flops_per_second, 300.);
        assert_eq!(retried.available_bytes, 500);
        Ok(())
    }

    #[test]
    fn planner_single_uma_residency_respects_capacity_and_pins_only_routed_layers() -> Result<()> {
        let placement = || PipelinePlacement::balanced(vec![3], 5).unwrap();
        let routed = HashSet::from([0, 2, 4]);
        let candidates = [(512, 700), (256, 500), (128, 200)];
        let fitted = single_uma_resident_placement(placement(), &routed, 1500, 1000, candidates)?;
        assert_eq!(fitted.devices, vec![3]);
        assert_eq!(fitted.stages[0].layers, 0..5);
        assert_eq!(fitted.resident_layers, vec![0, 2, 4]);
        assert_eq!(fitted.resident_prefill_rows, vec![Some(256)]);
        let smaller = single_uma_resident_placement(placement(), &routed, 1499, 1000, candidates)?;
        assert_eq!(smaller.resident_prefill_rows, vec![Some(128)]);
        assert!(
            single_uma_resident_placement(placement(), &routed, 1199, 1000, candidates).is_err()
        );
        assert!(single_uma_resident_placement(
            placement(),
            &routed,
            u64::MAX,
            u64::MAX,
            [(128, 1)]
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn planner_single_uma_auto_resident_keeps_real_multi_uma_restriction() -> Result<()> {
        assert_eq!(
            resident_constraint("auto-resident:Vulkan3", &[3])?,
            Some(HashSet::from([3]))
        );
        assert!(unmeasured_placement(&[3], "auto-resident:Vulkan3", 5, true)?.is_none());
        validate_automatic_request(true, true, 32768, 2)?;
        validate_memory_topology(1, true)?;
        for devices in [2, 3] {
            assert!(validate_memory_topology(devices, true).is_err());
            validate_memory_topology(devices, false)?;
        }
        assert!(validate_automatic_request(true, false, 32768, 2).is_err());
        assert!(validate_automatic_request(true, true, 0, 2).is_err());
        assert!(validate_automatic_request(true, true, 32768, 0).is_err());
        Ok(())
    }

    #[test]
    fn planner_manual_counts_and_unconstrained_single_device_skip_probes() -> Result<()> {
        let manual = unmeasured_placement(&[3, 7], "2,4", 6, false)?.unwrap();
        assert_eq!(manual.devices, vec![3, 7]);
        assert_eq!(manual.stages[0].layers, 0..2);
        assert_eq!(manual.stages[1].layers, 2..6);
        for counts in ["", "auto", "AUTO", "6"] {
            let single = unmeasured_placement(&[3], counts, 6, false)?.unwrap();
            assert_eq!(single.stages[0].layers, 0..6);
            assert!(single.resident_layers.is_empty());
        }
        assert!(unmeasured_placement(&[3, 7], "auto", 6, false)?.is_none());
        assert!(unmeasured_placement(&[3, 7], "2,3", 6, false).is_err());
        assert!(unmeasured_placement(&[3, 3], "2,4", 6, false).is_err());
        Ok(())
    }

    #[test]
    fn resident_constraint_is_explicit_and_validates_physical_devices() {
        assert!(resident_constraint("auto", &[0, 2]).unwrap().is_none());
        assert!(resident_constraint("20,20", &[0, 2]).unwrap().is_none());
        assert_eq!(
            resident_constraint("auto-resident:Vulkan2", &[0, 2]).unwrap(),
            Some(HashSet::from([2]))
        );
        for bad in [
            "auto-resident:",
            "auto-resident:1",
            "auto-resident:0,0",
            "auto-resident:+0",
        ] {
            assert!(resident_constraint(bad, &[0, 2]).is_err());
        }
    }
}
