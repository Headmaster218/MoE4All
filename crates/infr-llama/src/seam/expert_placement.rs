//! Startup-only selection of complete routed-expert layers. Residency is fixed for the life of
//! the device stage; ordinary LRU occupants remain evictable and never count as this selection.
use anyhow::{anyhow, ensure, Result};
use infr_core::WeightSource;

#[derive(Clone, Debug)]
pub(super) struct ResidentLayers(Vec<bool>);

impl ResidentLayers {
    pub fn parse(raw: &str, layers: usize) -> Result<Self> {
        let raw = raw.trim();
        let mut selected = vec![false; layers];
        if raw.is_empty() {
            return Ok(Self(selected));
        }
        ensure!(layers > 0, "paging.resident_layers requires model layers");
        if raw == "all" {
            selected.fill(true);
            return Ok(Self(selected));
        }
        let number = |s: &str| -> Result<usize> {
            let s = s.trim();
            ensure!(
                !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()),
                "paging.resident_layers expects zero-based indices/ranges, got {s:?}"
            );
            let n = s
                .parse::<usize>()
                .map_err(|_| anyhow!("expert layer index overflows"))?;
            ensure!(
                n < layers,
                "expert layer {n} is outside model layer range 0..{layers}"
            );
            Ok(n)
        };
        for entry in raw.split(',') {
            let (first, last) = match entry.split_once('-') {
                Some((a, b)) => (number(a)?, number(b)?),
                None => {
                    let n = number(entry)?;
                    (n, n)
                }
            };
            ensure!(first <= last, "reversed expert layer range {entry:?}");
            for (offset, item) in selected[first..=last].iter_mut().enumerate() {
                ensure!(!*item, "duplicate expert layer {}", first + offset);
                *item = true;
            }
        }
        Ok(Self(selected))
    }

    pub fn contains(&self, layer: usize) -> bool {
        self.0.get(layer).copied().unwrap_or(false)
    }

    pub fn validate_model(&self, g: &infr_gguf::Gguf, cfg: &crate::Config) -> Result<()> {
        if !self.0.iter().any(|&v| v) {
            return Ok(());
        }
        ensure!(
            cfg.moe.is_some(),
            "paging.resident_layers requires a MoE model"
        );
        let mut roles = vec![0u8; cfg.n_layer];
        for t in g.tensors() {
            if let (Some(layer), Some(role)) =
                (super::exps_layer(&t.name), super::moe_role_of(&t.name))
            {
                if let Some(bits) = roles.get_mut(layer) {
                    *bits |= match role {
                        infr_vulkan::pager::Role::Gate => 1,
                        infr_vulkan::pager::Role::Up => 2,
                        infr_vulkan::pager::Role::Down => 4,
                    };
                }
            }
        }
        for (layer, &selected) in self.0.iter().enumerate() {
            // Fused gate_up banks register Gate + Down; ordinary banks register all three.
            ensure!(!selected || matches!(roles[layer], 5 | 7),
                "resident expert layer {layer} has no complete Gate/Up/Down or fused GateUp/Down banks");
        }
        Ok(())
    }
}

pub(super) fn pageable_layers(
    layers: usize,
    scope: Option<&super::layer_scope::LayerScope>,
    resident: &ResidentLayers,
) -> Vec<bool> {
    (0..layers)
        .map(|l| scope.is_none_or(|s| s.layers.contains(&l)) && !resident.contains(l))
        .collect()
}

/// Only consecutive streamed layers need separate upload lanes. Resident layers break a run:
/// their weights cannot be borrowed, but their computation gives the uploader time to catch up.
/// The mask is already intersected with this device's scope, including both boundary runs.
pub(super) fn prefill_target_lanes(pageable: &[bool]) -> usize {
    let mut run = 0;
    let mut longest = 0;
    for &paged in pageable {
        run = if paged { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    longest.min(3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_follow_paged_runs_including_stage_boundaries() {
        assert_eq!(prefill_target_lanes(&[]), 0);
        assert_eq!(prefill_target_lanes(&[false; 40]), 0);
        assert_eq!(prefill_target_lanes(&[true; 48]), 3);
        assert_eq!(prefill_target_lanes(&[true, false, true, false, true]), 1);
        assert_eq!(prefill_target_lanes(&[true, true, false, true]), 2);
        assert_eq!(prefill_target_lanes(&[true, false, true, true]), 2);
        let selected = ResidentLayers::parse("4,6", 12).unwrap();
        let scope = super::super::layer_scope::LayerScope {
            layers: 3..8,
            total_layers: 12,
        };
        let mask = pageable_layers(12, Some(&scope), &selected);
        assert_eq!(prefill_target_lanes(&mask), 1);
        assert_eq!(prefill_target_lanes(&[true; 8]), 3);
    }

    #[test]
    fn explicit_ranges_and_stage_intersections() {
        let resident = ResidentLayers::parse("0-2, 4, 7-8", 10).unwrap();
        assert_eq!(
            (0..10)
                .filter(|&l| resident.contains(l))
                .collect::<Vec<_>>(),
            [0, 1, 2, 4, 7, 8]
        );
        let scope = super::super::layer_scope::LayerScope {
            layers: 3..8,
            total_layers: 10,
        };
        let pages = pageable_layers(10, Some(&scope), &resident);
        assert_eq!((0..10).filter(|&l| pages[l]).collect::<Vec<_>>(), [3, 5, 6]);
        assert_eq!(
            pageable_layers(3, None, &ResidentLayers::parse("", 3).unwrap()),
            [true; 3]
        );
        assert_eq!(
            pageable_layers(3, None, &ResidentLayers::parse("all", 3).unwrap()),
            [false; 3]
        );
    }

    #[test]
    fn invalid_ranges_never_silently_change_the_selection() {
        for raw in [
            ",",
            "0,",
            "1-0",
            "0--1",
            "-1",
            "2",
            "0,0",
            "0-1,1",
            "1.0",
            "+1",
            "auto",
            "9999999999999999999999999999",
        ] {
            assert!(ResidentLayers::parse(raw, 2).is_err(), "{raw}");
        }
        assert!(ResidentLayers::parse("all", 0).is_err());
    }

    #[test]
    fn physical_weight_plan_keeps_selected_banks_and_rewritten_banks() {
        use super::super::{vulkan_fixed_allocation_sizes_for_layers, WeightUploadSpec};
        let weights = [
            WeightUploadSpec {
                name: "blk.0.ffn_gate_exps.weight".into(),
                bytes: 1025,
                direct_mmap: true,
            },
            WeightUploadSpec {
                name: "blk.1.ffn_gate_exps.weight".into(),
                bytes: 2049,
                direct_mmap: true,
            },
            WeightUploadSpec {
                name: "blk.1.ffn_down_exps.weight".into(),
                bytes: 333,
                direct_mmap: false,
            },
            WeightUploadSpec {
                name: "blk.1.attn_norm.weight".into(),
                bytes: 65,
                direct_mmap: true,
            },
        ];
        let sizes =
            vulkan_fixed_allocation_sizes_for_layers(&weights, &Default::default(), |layer| {
                layer == 1
            })
            .unwrap();
        assert_eq!(sizes, [1028, 4, 336, 68]);
        assert_eq!(
            vulkan_fixed_allocation_sizes_for_layers(&weights, &Default::default(), |_| false)
                .unwrap(),
            [1028, 2052, 336, 68]
        );
    }

    #[test]
    fn a_single_paged_layer_still_has_runtime_room_without_more_host_sources() {
        use super::super::{
            moe_arena_slot_counts, moe_pool_capacity_bytes, moe_pool_physical_floor_bytes,
            moe_pool_slot_counts,
        };
        let pools = [(256, 12, [4, 4, 4])];
        let original = pools;
        let floor = moe_pool_physical_floor_bytes(&pools, 4).unwrap();
        let reserve = 4096;
        let minimum = floor + reserve;
        assert!(moe_arena_slot_counts(&pools, minimum - 1, 4, 0., reserve).is_none());
        let slots = moe_arena_slot_counts(&pools, minimum, 4, 0., reserve).unwrap();
        assert_eq!(moe_pool_capacity_bytes(&pools, &slots), minimum);
        assert_eq!(pools, original);
        let ordinary = [(256, 1024, [256, 256, 512])];
        assert_eq!(
            moe_arena_slot_counts(&ordinary, 65536, 4, 0., reserve),
            moe_pool_slot_counts(&ordinary, 65536, 4, 0.)
        );
    }
}
