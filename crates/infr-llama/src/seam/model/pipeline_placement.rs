//! Startup placement: capacity follows the same physical weight/state planners as loading;
//! timing uses bounded measurements on the selected devices, never vendor/model-name tables.
use super::SeamModel;
use crate::pipeline::{PipelinePlacement, PlacementGoal, StageEstimate};
use crate::seam::{self, layer_scope::LayerScope};
use anyhow::{ensure, Context, Result};
use infr_core::{Backend, WeightSource};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
struct StageCandidate {
    seconds: f64,
    resident_rows: Option<usize>,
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

impl SeamModel {
    /// Explicit counts bypass probing. Empty counts select a measured contiguous partition.
    pub fn plan_vulkan_pipeline(
        &self,
        devices: Vec<usize>,
        max_ctx: usize,
        slots: usize,
    ) -> Result<PipelinePlacement> {
        let counts = self.ecfg.multi.pipeline_layers.trim();
        let resident_devices = resident_constraint(counts, &devices)?;
        let enhanced = resident_devices.is_some();
        let resident_devices = resident_devices.unwrap_or_default();
        ensure!(
            !enhanced || (self.cfg.moe.is_some() && self.ecfg.paging.cache.is_none()),
            "auto-resident requires MoE with automatic expert-cache capacity"
        );
        if !counts.is_empty() && !counts.eq_ignore_ascii_case("auto") && !enhanced {
            return PipelinePlacement::from_counts_text(
                devices,
                &self.ecfg.multi.pipeline_layers,
                self.cfg.n_layer,
            );
        }
        // N=1 is a partition with no cut to optimize. Do not run multi-device probes or
        // reject UMA merely because the caller supplied an explicit one-element list.
        if devices.len() == 1 && !enhanced {
            return PipelinePlacement::balanced(devices, self.cfg.n_layer);
        }
        ensure!(
            slots > 0 && max_ctx > 0,
            "automatic placement needs positive context and slots"
        );
        // Validate device uniqueness/count before opening any device.
        PipelinePlacement::balanced(devices.clone(), self.cfg.n_layer)?;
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
        let rows = if enhanced {
            slots.div_ceil(devices.len()).clamp(1, 8)
        } else {
            1
        };
        let ratio = self.cfg.moe.as_ref().map_or(1., |moe| {
            1. - (1. - moe.n_used as f64 / moe.n_expert.max(1) as f64).powi(rows as i32)
        });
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
        for &device in &devices {
            let backend = super::open_backend(Some(device), self.ecfg.clone())?;
            ensure!(!backend.capabilities().unified_memory,
                "automatic multi-GPU placement requires discrete devices; UMA needs a shared allocator");
            let measured = if enhanced {
                backend.probe_pipeline_placement_experts()
            } else {
                backend.probe_pipeline_placement()
            }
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
            let caps = backend.capabilities();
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
                        &backend,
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
                        let logical = scope.kv_bytes(&self.cfg, max_ctx, ring, ubatch, k, v);
                        let per_slot =
                            if seam::segmented_kv_wanted(&self.cfg, &self.ecfg, ring, k, v) {
                                let mut layout = seam::segmented_kv::SegmentedKvLayout::for_qwen(
                                    &self.cfg, max_ctx, k, v,
                                )
                                .expect("segmented placement has Qwen geometry");
                                layout
                                    .planes
                                    .retain(|plane| scope.layers.contains(&plane.layer));
                                logical
                                    .saturating_sub(layout.logical_bytes())
                                    .saturating_add(layout.committed_bytes(max_ctx))
                            } else {
                                logical
                            };
                        let state = per_slot.saturating_mul(slots as u64);
                        let reserved = state
                            .saturating_add(seam::runtime_reserve_at(
                                &self.cfg, &caps, max_ctx, ring, ubatch, k, v,
                            ))
                            .saturating_add(seam::session_load_driver_reserve(
                                &self.cfg, &self.ecfg,
                            ))
                            .saturating_add(seam::POST_KV_DEVICE_RESERVE);
                        let work = StageEstimate {
                            fixed_bytes: weights.fixed_bytes,
                            expert_bytes: weights
                                .resident_bytes
                                .saturating_sub(weights.fixed_bytes),
                            minimum_expert_bytes: weights.minimum_pageable_expert_bytes,
                            reserved_bytes: reserved,
                            active_expert_bytes: active_bytes,
                            paged_layers: (first..end)
                                .filter(|&l| !resident_layers.contains(l))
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
                        if !enhanced {
                            if let Some(seconds) = paged {
                                estimate = Some(StageCandidate {
                                    seconds,
                                    resident_rows: None,
                                });
                                break;
                            }
                            continue;
                        }
                        if !resident_devices.contains(&device) && !priced_paged && paged.is_some() {
                            // Prefill scratch is a temporary claim, returned to the expert cache
                            // during Decode. Price Decode with Decode scratch, while retaining
                            // the first viable (largest) Prefill candidate's capacity check.
                            let decode_reserved = state
                                .saturating_add(seam::runtime_reserve_at(
                                    &self.cfg, &caps, max_ctx, ring, rows, k, v,
                                ))
                                .saturating_add(seam::session_load_driver_reserve(
                                    &self.cfg, &self.ecfg,
                                ))
                                .saturating_add(seam::POST_KV_DEVICE_RESERVE);
                            let seconds = StageEstimate {
                                reserved_bytes: decode_reserved,
                                ..work
                            }
                            .seconds(&measured);
                            if let Some(seconds) = seconds {
                                if estimate.is_none_or(|best| seconds < best.seconds) {
                                    estimate = Some(StageCandidate {
                                        seconds,
                                        resident_rows: None,
                                    });
                                }
                                priced_paged = true;
                            }
                        }
                        if self.cfg.moe.is_some() && self.ecfg.paging.cache.is_none() {
                            // A completely resident stage has flat KV, not the pager's rounded
                            // 32K segment commitment. Explore every legal ubatch to discover that
                            // physical topology, and carry the winning load hints to the runner.
                            let flat_reserved = logical
                                .saturating_mul(slots as u64)
                                .saturating_add(seam::runtime_reserve_at(
                                    &self.cfg, &caps, max_ctx, ring, ubatch, k, v,
                                ))
                                .saturating_add(seam::session_load_driver_reserve(
                                    &self.cfg, &self.ecfg,
                                ))
                                .saturating_add(seam::POST_KV_DEVICE_RESERVE);
                            if let Some(seconds) = work.resident_seconds(&measured, flat_reserved) {
                                if estimate.is_none_or(|best| {
                                    seconds < best.seconds
                                        || (seconds == best.seconds && best.resident_rows.is_none())
                                }) {
                                    estimate = Some(StageCandidate {
                                        seconds,
                                        resident_rows: Some(ubatch),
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
            // Temporary buffers and the probe's fixed-weight arena die before model loading.
            drop(backend);
        }
        let goal = if slots > 1 {
            PlacementGoal::Throughput
        } else {
            PlacementGoal::Latency
        };
        let mut selected=PipelinePlacement::minimize(devices,self.cfg.n_layer,goal,
            |device,span|costs.get(&(device,span.start,span.end)).copied().flatten().map(|c|c.seconds))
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
