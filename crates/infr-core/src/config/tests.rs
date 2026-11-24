//! Acceptance criteria for the config scaffold — `docs/config-plan.md` §8.
//!
//! Every test here is PURE: the env layer is driven through an injected `HashMap` reader and the
//! file layer through a string literal, so nothing touches the process environment or the
//! filesystem. That is the property the whole campaign exists to buy (§8.8) — these tests run in
//! parallel with each other and with everything else in the binary, with no lock and no restore
//! guard.

use std::collections::HashMap;
use std::path::Path;

use super::manifest::{BadValue, Grammar, KEYS, NOT_KNOBS, NOT_MIGRATED};
use super::{
    cli, env, file, Config, ConfigError, ConfigOverrides, MetalDeviceTime, PartialConfig,
    SetPathError,
};

#[test]
fn vision_image_budget_is_explicit_and_zero_preserves_resolution() {
    assert_eq!(Config::default().serve.vision_max_tokens, 0);
    assert_eq!(
        env_layer(&[("INFR_VISION_MAX_TOKENS", "0")])
            .serve
            .vision_max_tokens,
        Some(0)
    );
    assert_eq!(
        env_layer(&[("INFR_VISION_MAX_TOKENS", "4096")])
            .serve
            .vision_max_tokens,
        Some(4096)
    );
    let layer = file::parse_str(
        "[serve]\nvision_max_tokens = 4096\n",
        Path::new("infr.toml"),
    )
    .unwrap()
    .0;
    assert_eq!(layer.serve.vision_max_tokens, Some(4096));
    assert_eq!(
        cli_layer(&["serve.vision_max_tokens=2048"])
            .serve
            .vision_max_tokens,
        Some(2048)
    );
}

#[test]
fn vision_idle_timeout_defaults_and_explicit_zero_survive_all_config_layers() {
    assert_eq!(Config::default().serve.vision_idle_timeout_secs, 300);
    let vars = HashMap::from([("INFR_VISION_IDLE_TIMEOUT".to_owned(), "0".to_owned())]);
    let layer = env::parse(&|key| vars.get(key).cloned()).unwrap();
    assert_eq!(layer.serve.vision_idle_timeout_secs, Some(0));
    let layer = file::parse_str(
        "[serve]\nvision_idle_timeout_secs = 0\n",
        Path::new("infr.toml"),
    )
    .unwrap()
    .0;
    assert_eq!(layer.serve.vision_idle_timeout_secs, Some(0));
    assert_eq!(
        cli_layer(&["serve.vision_idle_timeout_secs=0"])
            .serve
            .vision_idle_timeout_secs,
        Some(0)
    );
}

#[test]
fn prefill_copy_schedule_has_typed_file_and_cli_overrides() {
    for (raw, mode) in [
        ("auto", super::PrefillCopyMode::Auto),
        ("cu", super::PrefillCopyMode::Cu),
        ("khr", super::PrefillCopyMode::Khr),
        ("cu-aux", super::PrefillCopyMode::CuAux),
    ] {
        for layer in [
            cli_layer(&[
                &format!("paging.prefill_gpu_copy_mode={raw}"),
                "paging.prefill_hit_first_full=false",
            ]),
            file_layer(&format!(
                "[paging]\nprefill_gpu_copy_mode=\"{raw}\"\nprefill_hit_first_full=false\n"
            )),
        ] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(cfg.paging.prefill_gpu_copy_mode, mode);
            assert!(!cfg.paging.prefill_hit_first_full);
        }
    }
    assert!("dma-magic".parse::<super::PrefillCopyMode>().is_err());
}

#[test]
fn decode_prewake_defaults_on_and_can_be_overridden_or_disabled() {
    let default = Config::default();
    assert_eq!(default.device.decode_prewake_dispatches, 384);
    assert_eq!(default.device.decode_prewake_lead_us, 2000);
    for layer in [
        cli_layer(&[
            "device.decode_prewake_dispatches=16",
            "device.decode_prewake_lead_us=2000",
        ]),
        file_layer("[device]\ndecode_prewake_dispatches=16\ndecode_prewake_lead_us=2000\n"),
    ] {
        let cfg = Config::load_from_layers(&[layer]);
        assert_eq!(cfg.device.decode_prewake_dispatches, 16);
        assert_eq!(cfg.device.decode_prewake_lead_us, 2000);
    }
    for layer in [
        cli_layer(&["device.decode_prewake_dispatches=0"]),
        file_layer("[device]\ndecode_prewake_dispatches=0\n"),
    ] {
        assert_eq!(
            Config::load_from_layers(&[layer])
                .device
                .decode_prewake_dispatches,
            0
        );
    }
}

/// Drive the env layer with a synthetic environment. `recorder.rs`'s
/// `gemv_knobs_resolve_matches_env_reads` is the working precedent for this shape.
fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
    try_env_layer(pairs).expect("env layer rejected a valid synthetic environment")
}

#[test]
fn module_placement_is_typed_and_layered_without_changing_the_chat_device() {
    use super::ExecutionTarget;
    assert_eq!(
        Config::default().placement.embedding,
        ExecutionTarget::Inherit
    );
    for (raw, expected) in [
        ("inherit", ExecutionTarget::Inherit),
        ("cpu", ExecutionTarget::Cpu),
        ("vulkan:0", ExecutionTarget::Vulkan(0)),
        ("Vulkan3", ExecutionTarget::Vulkan(3)),
    ] {
        let setting = format!("placement.embedding={raw}");
        let toml = format!("[placement]\nembedding='{raw}'\n");
        for layer in [
            file_layer(&toml),
            env_layer(&[("INFR_EMBEDDING_DEVICE", raw)]),
            cli_layer(&[&setting]),
        ] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(cfg.placement.embedding, expected);
            assert_eq!(cfg.device.dev, None);
        }
    }
    for raw in ["", "auto", "vulkan", "vulkan:-1", "vulkan:abc", "metal"] {
        assert!(try_env_layer(&[("INFR_EMBEDDING_DEVICE", raw)]).is_err());
        assert!(PartialConfig::default()
            .set_path("placement.embedding", raw)
            .is_err());
    }
    let cfg = Config::load_from_layers(&[
        file_layer("[placement]\nembedding='vulkan:0'\nembedding_threads=3\n"),
        env_layer(&[("INFR_EMBEDDING_DEVICE", "cpu")]),
        cli_layer(&["placement.embedding=inherit"]),
    ]);
    assert_eq!(cfg.placement.embedding, ExecutionTarget::Inherit);
    assert_eq!(cfg.placement.embedding_threads, 3);
}

#[test]
fn portable_subgroup_mask_has_explicit_false_and_preserves_the_default() {
    assert!(!Config::default().kernels.vulkan.subgroup_portable);
    for (raw, expected) in [("", false), ("0", false), ("1", true)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_SUBGROUP_PORTABLE", raw)])]);
        assert_eq!(cfg.kernels.vulkan.subgroup_portable, expected);
    }
    let cfg = Config::load_from_layers(&[
        file_layer("[kernels.vulkan]\nsubgroup_portable=true\n"),
        cli_layer(&["kernels.vulkan.subgroup_portable=false"]),
    ]);
    assert!(!cfg.kernels.vulkan.subgroup_portable);
}

#[test]
fn amdvlk_hd256_flash_has_value_aware_env_and_config_fallbacks() {
    assert!(Config::default().kernels.vulkan.amdvlk_hd256_flash);
    for (value, expected) in [("", false), ("0", false), ("1", true)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_AMDVLK_HD256_FLASH", value)])]);
        assert_eq!(cfg.kernels.vulkan.amdvlk_hd256_flash, expected);
    }
    let cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_AMDVLK_HD256_FLASH", "1")]),
        cli_layer(&["kernels.vulkan.amdvlk_hd256_flash=false"]),
    ]);
    assert!(!cfg.kernels.vulkan.amdvlk_hd256_flash);
}

#[test]
fn narrow_f32_gemv_default_and_presence_inverted_fallback() {
    assert!(Config::default().kernels.vulkan.narrow_f32_gemv);
    for value in ["", "0", "1"] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_NO_NARROW_F32_GEMV", value)])]);
        assert!(!cfg.kernels.vulkan.narrow_f32_gemv);
    }
    let mut layer = PartialConfig::default();
    layer
        .set_path("kernels.vulkan.narrow_f32_gemv", "false")
        .unwrap();
    assert!(
        !Config::load_from_layers(&[layer])
            .kernels
            .vulkan
            .narrow_f32_gemv
    );
}

#[test]
fn next_step_preparation_defaults_on_and_has_explicit_sync_fallback() {
    assert!(Config::default().device.decode_prepare_ahead);
    let mut layer = PartialConfig::default();
    layer
        .set_path("device.decode_prepare_ahead", "false")
        .unwrap();
    let mut cfg = Config::default();
    layer.apply(&mut cfg);
    assert!(!cfg.device.decode_prepare_ahead);
    let (layer, warnings) = file::parse_str(
        "[device]\ndecode_prepare_ahead = true\n",
        Path::new("infr.toml"),
    )
    .unwrap();
    assert!(warnings.is_empty());
    layer.apply(&mut cfg);
    assert!(cfg.device.decode_prepare_ahead);
}

#[test]
fn ordinary_decode_pipeline_defaults_preserve_explicit_fallbacks() {
    type ConfigFlag = (&'static str, fn(&Config) -> bool);
    let flags: [ConfigFlag; 5] = [
        ("device.decode_command_ahead", |cfg| {
            cfg.device.decode_command_ahead
        }),
        ("device.decode_command_early_submit", |cfg| {
            cfg.device.decode_command_early_submit
        }),
        ("device.decode_command_resident", |cfg| {
            cfg.device.decode_command_resident
        }),
        ("kernels.vulkan.decode_gpu_resident_copy_overlap", |cfg| {
            cfg.kernels.vulkan.decode_gpu_resident_copy_overlap
        }),
        ("kernels.vulkan.decode_gpu_resident_host_ready", |cfg| {
            cfg.kernels.vulkan.decode_gpu_resident_host_ready
        }),
    ];
    for (path, enabled) in flags {
        assert!(enabled(&Config::default()), "default {path}");
        let setting = format!("{path}=false");
        let (section, key) = path.rsplit_once('.').unwrap();
        let toml = format!("[{section}]\n{key}=false\n");
        for layer in [cli_layer(&[setting.as_str()]), file_layer(&toml)] {
            let cfg = Config::load_from_layers(&[layer]);
            assert!(!enabled(&cfg), "explicit fallback {path}");
        }
    }
}

#[test]
fn owned_role_pipeline_defaults_off_with_explicit_opt_in() {
    assert!(
        !Config::default()
            .kernels
            .vulkan
            .decode_gpu_resident_role_pipeline
    );
    let path = "kernels.vulkan.decode_gpu_resident_role_pipeline";
    for enabled in [false, true] {
        let setting = format!("{path}={enabled}");
        let toml = format!("[kernels.vulkan]\ndecode_gpu_resident_role_pipeline={enabled}\n");
        for layer in [cli_layer(&[setting.as_str()]), file_layer(&toml)] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(
                cfg.kernels.vulkan.decode_gpu_resident_role_pipeline,
                enabled
            );
        }
    }
}

#[test]
fn paged_iq_grid_override_preserves_auto_and_explicit_modes() {
    for (value, expected) in [("none", None), ("true", Some(true)), ("false", Some(false))] {
        let mut layer = PartialConfig::default();
        layer
            .set_path("kernels.vulkan.gemv.id_grid_buffer", value)
            .unwrap();
        layer
            .set_path("kernels.vulkan.gemv.id_grid_buffer_nr", "4")
            .unwrap();
        let mut cfg = Config::default();
        layer.apply(&mut cfg);
        assert_eq!(cfg.kernels.vulkan.gemv.id_grid_buffer, expected);
        assert_eq!(cfg.kernels.vulkan.gemv.id_grid_buffer_nr, Some(4));
    }
}

#[test]
fn cpu_miss_fixture_is_optional_and_uses_the_typed_profiler_layer() {
    assert!(Config::default().prof.cpu_miss_fixture_dir.is_none());
    let mut layer = PartialConfig::default();
    layer
        .set_path("prof.cpu_miss_fixture_dir", "local-fixture")
        .unwrap();
    let mut cfg = Config::default();
    layer.apply(&mut cfg);
    assert_eq!(
        cfg.prof.cpu_miss_fixture_dir.as_deref(),
        Some(Path::new("local-fixture"))
    );
}

#[test]
fn cpu_miss_launcher_settings_use_typed_config_and_remain_opt_in() {
    let defaults = Config::default();
    assert_eq!(defaults.kernels.vulkan.cpu_miss_threads, 0);
    assert_eq!(defaults.kernels.vulkan.cpu_miss_max, 1);
    for maximum in 1..=3 {
        let mut patch = PartialConfig::default();
        patch
            .set_path("kernels.vulkan.cpu_miss_threads", "8")
            .unwrap();
        patch
            .set_path("kernels.vulkan.cpu_miss_max", &maximum.to_string())
            .unwrap();
        let mut cfg = Config::default();
        patch.apply(&mut cfg);
        assert_eq!(cfg.kernels.vulkan.cpu_miss_threads, 8);
        assert_eq!(cfg.kernels.vulkan.cpu_miss_max, maximum);
    }
}

fn try_env_layer(pairs: &[(&str, &str)]) -> Result<PartialConfig, ConfigError> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    env::parse(&|k| map.get(k).cloned())
}

fn file_layer(text: &str) -> PartialConfig {
    file::parse_str(text, Path::new("infr.toml"))
        .expect("file layer rejected a valid document")
        .0
}

fn cli_layer(sets: &[&str]) -> PartialConfig {
    cli::parse_reporting(&ConfigOverrides {
        sets: sets.iter().map(|s| (*s).to_string()).collect(),
        ..Default::default()
    })
    .expect("cli layer rejected a valid --set")
    .0
}

#[test]
fn host_dma_and_dedicated_transfer_are_independent() {
    let defaults = Config::default();
    assert!(defaults.paging.host_dma);
    assert!(defaults.paging.dedicated_transfer);

    for host_dma in [false, true] {
        for dedicated in [false, true] {
            let import_setting = format!("paging.host_dma={host_dma}");
            let queue_setting = format!("paging.dedicated_transfer={dedicated}");
            let toml = format!("[paging]\nhost_dma={host_dma}\ndedicated_transfer={dedicated}\n");
            let mut vars = Vec::new();
            if !host_dma {
                vars.push(("INFR_NO_HOST_DMA", "1"));
            }
            if !dedicated {
                vars.push(("INFR_NO_DEDICATED_TRANSFER", "1"));
            }
            for layer in [
                env_layer(&vars),
                file_layer(&toml),
                cli_layer(&[&import_setting, &queue_setting]),
            ] {
                let cfg = Config::load_from_layers(&[layer]);
                assert_eq!(cfg.paging.host_dma, host_dma);
                assert_eq!(cfg.paging.dedicated_transfer, dedicated);
            }
        }
    }
}

#[test]
fn transfer_switch_overrides_preserve_other_settings() {
    let cfg = Config::load_from_layers(&[
        file_layer("[paging]\nhost_dma=false\ndedicated_transfer=false\n"),
        env_layer(&[("INFR_NO_HOST_DMA", "1")]),
        cli_layer(&["paging.dedicated_transfer=true"]),
    ]);
    assert!(!cfg.paging.host_dma);
    assert!(cfg.paging.dedicated_transfer);

    let cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_NO_DEDICATED_TRANSFER", "1")]),
        cli_layer(&["paging.host_dma=true"]),
    ]);
    assert!(cfg.paging.host_dma);
    assert!(!cfg.paging.dedicated_transfer);

    let cfg = Config::load_from_layers(&[
        env_layer(&[
            ("INFR_NO_HOST_DMA", "1"),
            ("INFR_NO_DEDICATED_TRANSFER", "1"),
        ]),
        cli_layer(&["paging.host_dma=true", "paging.dedicated_transfer=true"]),
    ]);
    assert!(cfg.paging.host_dma);
    assert!(cfg.paging.dedicated_transfer);
}

#[test]
fn attention_splits_preserve_automatic_and_supported_overrides() {
    let defaults = Config::default();
    assert_eq!(defaults.kernels.vulkan.flash_splits, None);
    assert_eq!(defaults.kernels.vulkan.pv_splits, None);
    defaults.kernels.vulkan.validate_attention_splits().unwrap();

    for (key, env_key) in [
        ("flash_splits", "INFR_FLASH_SPLITS"),
        ("pv_splits", "INFR_PV_SPLITS"),
    ] {
        for splits in 1..=super::VulkanCfg::MAX_ATTENTION_SPLITS {
            let value = splits.to_string();
            let setting = format!("kernels.vulkan.{key}={value}");
            let toml = format!("[kernels.vulkan]\n{key}={value}\n");
            for layer in [
                env_layer(&[(env_key, &value)]),
                file_layer(&toml),
                cli_layer(&[&setting]),
            ] {
                let cfg = Config::load_from_layers(&[layer]);
                let vk = &cfg.kernels.vulkan;
                vk.validate_attention_splits().unwrap();
                let (actual, other) = if key == "flash_splits" {
                    (vk.flash_splits, vk.pv_splits)
                } else {
                    (vk.pv_splits, vk.flash_splits)
                };
                assert_eq!(actual, Some(splits));
                assert_eq!(other, None);
            }
        }
    }
}

#[test]
fn attention_splits_reject_zero_overflow_and_out_of_capacity_values() {
    for (key, env_key) in [
        ("flash_splits", "INFR_FLASH_SPLITS"),
        ("pv_splits", "INFR_PV_SPLITS"),
    ] {
        for splits in [
            0,
            super::VulkanCfg::MAX_ATTENTION_SPLITS + 1,
            u32::MAX as usize,
            usize::MAX,
        ] {
            let value = splits.to_string();
            let path = format!("kernels.vulkan.{key}");
            let setting = format!("{path}={value}");
            let mut layers = vec![env_layer(&[(env_key, &value)]), cli_layer(&[&setting])];
            if splits as u128 <= i64::MAX as u128 {
                layers.push(file_layer(&format!("[kernels.vulkan]\n{key}={value}\n")));
            }
            for layer in layers {
                let cfg = Config::load_from_layers(&[layer]);
                let err = cfg.kernels.vulkan.validate_attention_splits().unwrap_err();
                match err {
                    ConfigError::Value {
                        path: actual,
                        message,
                    } => {
                        assert_eq!(actual, path);
                        assert!(message.contains("1..=8"), "{message}");
                        assert!(message.contains(&format!("received {splits}")), "{message}");
                    }
                    other => panic!("unexpected error: {other}"),
                }
            }
        }
    }
}

#[test]
fn attention_splits_validate_final_values_without_changing_layer_precedence() {
    for (key, env_key) in [
        ("flash_splits", "INFR_FLASH_SPLITS"),
        ("pv_splits", "INFR_PV_SPLITS"),
    ] {
        let cfg = Config::load_from_layers(&[
            file_layer(&format!("[kernels.vulkan]\n{key}=9\n")),
            env_layer(&[(env_key, "0")]),
            cli_layer(&[&format!("kernels.vulkan.{key}=4")]),
        ]);
        cfg.kernels.vulkan.validate_attention_splits().unwrap();
        let cfg = Config::load_from_layers(&[
            env_layer(&[(env_key, "4")]),
            cli_layer(&[&format!("kernels.vulkan.{key}=9")]),
        ]);
        assert!(cfg.kernels.vulkan.validate_attention_splits().is_err());
    }
}

#[test]
fn pipeline_layer_counts_match_between_toml_and_cli() {
    let file = file_layer("[multi]\npipeline = [3, 1]\npipeline_layers = '32,16'\n");
    let cli = cli_layer(&[
        "multi.pipeline=Vulkan3,Vulkan1",
        "multi.pipeline_layers=32,16",
    ]);
    assert_eq!(file, cli);
    let cfg = Config::load_from_layers(&[file]);
    assert_eq!(cfg.multi.pipeline, Some(vec![3, 1]));
    assert_eq!(cfg.multi.pipeline_layers, "32,16");
    assert!(Config::default().multi.pipeline_layers.is_empty());
}

#[test]
fn thinking_config_file_and_set_have_the_same_typed_values() {
    let from_file =
        file_layer("[sampling]\nreasoning_effort = 'medium'\npreserve_thinking = false\n");
    let from_set = cli_layer(&[
        "sampling.reasoning_effort=medium",
        "sampling.preserve_thinking=false",
    ]);
    assert_eq!(from_file, from_set);
    assert_eq!(
        from_file.sampling.reasoning_effort,
        Some(Some(super::ReasoningEffort::Medium))
    );
    assert_eq!(from_file.sampling.preserve_thinking, Some(Some(false)));
    assert_eq!(Config::default().sampling.reasoning_effort, None);
    assert_eq!(Config::default().sampling.preserve_thinking, None);
}

#[test]
fn thinking_levels_reject_typos_and_can_be_reset_to_template_default() {
    for value in ["midium", "height", "auto"] {
        assert!(PartialConfig::default()
            .set_path("sampling.reasoning_effort", value)
            .is_err());
    }
    let mut partial = PartialConfig::default();
    partial
        .set_path("sampling.reasoning_effort", "low")
        .unwrap();
    partial
        .set_path("sampling.reasoning_effort", "none")
        .unwrap();
    assert_eq!(partial.sampling.reasoning_effort, Some(None));
}

// ── §8.1 ─────────────────────────────────────────────────────────────────────

/// Every default is the shipped behaviour, and an empty stack of layers changes nothing.
///
/// The plan words this as "every field's `Default` equals the value in `manifest.rs`"; the
/// manifest records grammar and destination, not defaults (a default lives in exactly one place —
/// `impl Default` — precisely so it cannot disagree with a second copy). What is checkable, and
/// what this pins, is that (a) folding nothing is `Config::default()`, (b) folding three EMPTY
/// layers is `Config::default()`, and (c) the defaults §6/§10 call out by name are what they say.
#[test]
fn default_config_matches_documented_defaults() {
    assert_eq!(Config::default(), Config::load_from_layers(&[]));
    assert_eq!(
        Config::default(),
        Config::load_from_layers(&[file_layer(""), env_layer(&[]), cli_layer(&[])]),
        "an empty file + empty environment + no flags must resolve to the shipped defaults"
    );

    let d = Config::default();
    // §10.7: `Sampler::from_cfg`'s doc contract — unset ⇒ greedy, so goldens stay deterministic.
    assert_eq!(d.sampling.temp, 0.0);
    assert_eq!(d.sampling.top_k, 20);
    assert_eq!(d.sampling.top_p, 0.95);
    assert_eq!(d.sampling.seed, None);
    assert_eq!(d.sampling.max_new, 2048);
    // §6.1: `Option` means "the user pinned it"; the 1024 / iGPU-adaptive chain stays at its site.
    assert_eq!(d.device.ubatch, None);
    assert_eq!(d.device.auto_profile, super::AutoProfile::Conservative);
    assert_eq!(d.device.vram_budget, None);
    assert_eq!(d.device.ram_budget, None);
    assert_eq!(d.device.vram_reserve, None);
    assert_eq!(d.device.ubatch_parallel, 1024);
    assert!(!d.device.ubatch_parallel_specified);
    assert_eq!(d.device.submit_dispatches, None);
    assert_eq!(d.device.subgroup_pref, None);
    // §6.3 / §6.4.
    assert_eq!(d.kv.slots, 4);
    assert_eq!(d.kv.session_cache_dir, None);
    assert_eq!(d.kv.session_idle_secs, 120);
    assert_eq!(d.kv.session_cache_max, crate::SizeSpec::Bytes(5u64 << 30));
    assert_eq!(d.kv.session_cache_ttl_hours, 24);
    assert!(d.kv.ring);
    assert!(d.kv.dynamic);
    assert!(!d.kv.force_q8);
    assert_eq!(d.paging.trace, None);
    assert!(!d.paging.expert_prefetch);

    // §6.5 / §10.2: the mmv tier is ON by default — `INFR_NO_MMV` is presence-INV.
    assert!(d.kernels.vulkan.mmv);
    assert!(d.kernels.vulkan.qwen_hc_down_prefetch);
    assert!(!d.kernels.vulkan.mmv_decode);
    assert_eq!(d.kernels.vulkan.mmv_mw, None);
    assert_eq!(d.kernels.vulkan.flash_min_rows, 24);
    assert_eq!(d.kernels.vulkan.moe_small_m, 8);
    assert!(!d.kernels.vulkan.qsa_prepare_fused);
    assert!(d.kernels.vulkan.decode_gpu_resident);
    assert_eq!(d.kernels.vulkan.decode_gpu_resident_layers, 16);
    assert_eq!(d.kernels.vulkan.decode_gpu_resident_submit_layers, 0);
    assert_eq!(d.kernels.vulkan.decode_gpu_resident_pure_mapped_layers, 0);
    assert_eq!(d.kernels.vulkan.decode_gpu_resident_inflight, 1);
    assert!(d.kernels.vulkan.decode_gpu_resident_mapped_metadata);
    assert!(d.kernels.vulkan.decode_gpu_resident_mapped_journal);
    assert!(d.kernels.vulkan.decode_gpu_resident_fast_lut);
    assert!(d.kernels.vulkan.decode_gpu_resident_hit_first);
    assert!(d.kernels.vulkan.decode_gpu_resident_immutable_predicates);
    assert!(d.kernels.vulkan.decode_gpu_resident_notice_thread);
    assert!(d.kernels.vulkan.decode_gpu_resident_early_recovery);
    assert_eq!(d.kernels.vulkan.canvas_chunk_n, 3);
    assert!(
        d.kernels.vulkan.delta_strided,
        "single-token Vulkan decode should use the copy-free DeltaNet path by default"
    );
    assert!(
        d.kernels.vulkan.dn_chunk_scan,
        "positively spelled, read is_err()"
    );
    // §6.5b: `variant` is COMPUTED and defaults to Some("reg"), not None.
    assert_eq!(d.kernels.vulkan.gemv.variant.as_deref(), Some("reg"));
    assert_eq!(d.kernels.vulkan.gemv.rm, 2);
    assert_eq!(d.kernels.vulkan.gemv.rm_maxout, usize::MAX);
    assert_eq!(d.kernels.vulkan.gemv.rm_minout, 2048);
    assert_eq!(d.kernels.vulkan.gemv.sg_minout, 2048);
    assert_eq!(d.kernels.vulkan.gemv.sg_maxout, 8192);
    assert_eq!(d.kernels.vulkan.gemv.sg_nr, 2);
    assert_eq!(d.kernels.vulkan.gemv.id_grid_nr, 8);
    assert!(d.kernels.ple_single_parallel);
    // §6.7 / §6.9.
    assert_eq!(d.kernels.cpu.spin, 1 << 15);
    assert!(d.kernels.cpu.spinpool);
    assert_eq!(d.kernels.cpu.repack_mb, 4096);
    assert!(!d.kernels.cpu.reference);
    // RM: the Metal `MTLBinaryArchive` pipeline cache is ON by default, for the same reason — a
    // launch should not re-run the driver's AIR → ISA back end for every kernel. Env-key-less too.
    assert!(d.kernels.metal.pipeline_cache);
    assert_eq!(d.serve.max_tokens_cap, 131_072);
    assert_eq!(d.serve.api_key, None);
    // A per-request wall-clock deadline is OFF unless the operator asks for one: it truncates a
    // legitimate slow reply, so it cannot be a shipped default (§6.9).
    assert_eq!(d.serve.request_timeout_secs, 0);
    // The periodic throughput line is ON by default (it is a log line, not a policy) and reports
    // every 5 s — but only for intervals in which something happened.
    assert_eq!(d.serve.stats_interval_secs, 5);
    // §6.8: `INFR_MTP` is the exact string "1"; unset ⇒ off, and the three MTP hatches default on.
    assert!(!d.spec.mtp);
    assert!(!d.spec.lookup);
    assert_eq!(d.spec.lookup_max_draft, 3);
    assert_eq!(d.spec.lookup_min_match, 8);
    assert!(d.spec.mtp_ckpt && d.spec.mtp_reprime && d.spec.mtp_draft_chain);
    assert!(d.spec.mtp_ple_overlap);
    assert_eq!(d.spec.k, 6);
    assert_eq!(d.spec.mtp_context, 32 * 1024);
    assert_eq!(d.spec.mtp_max_context, 48 * 1024);
    assert!(!d.spec.mtp_concurrent);
    assert_eq!(d.spec.decode_chain, 8);
}

#[test]
fn gpu_resident_decode_is_shipped_by_default_and_can_be_disabled_explicitly() {
    let defaults = Config::default();
    assert!(defaults.kernels.vulkan.decode_gpu_resident);

    let mut cfg = defaults;
    cli_layer(&["kernels.vulkan.decode_gpu_resident=false"]).apply(&mut cfg);
    assert!(!cfg.kernels.vulkan.decode_gpu_resident);
}

#[test]
fn speculative_paths_preserve_explicit_runtime_ab_controls() {
    let defaults = Config::default();
    assert_eq!(defaults.kernels.vulkan.decode_gpu_resident_copy, None);
    assert!(defaults.kernels.vulkan.decode_gpu_resident_copy_overlap);
    assert_eq!(defaults.kernels.vulkan.decode_gpu_resident_copy_groups, 0);
    assert!(defaults.kernels.vulkan.qsa_verify_split);
    assert!(!defaults.kernels.vulkan.verify_shared_iq2_nr8);
    assert!(defaults.kernels.vulkan.verify_pair);
    assert!(defaults.spec.mtp_tail_kv_only);
    assert!(defaults.spec.mtp_vocab.is_none());
    assert!(!defaults.spec.lookup);
    for layer in [
        cli_layer(&[
            "kernels.vulkan.decode_gpu_resident_copy=true",
            "kernels.vulkan.decode_gpu_resident_copy_overlap=true",
            "kernels.vulkan.qsa_verify_split=false",
            "kernels.vulkan.verify_pair=true",
            "spec.mtp_tail_kv_only=false", "spec.mtp_vocab=draft-vocab.bin", "spec.lookup=true",
            "spec.lookup_max_draft=2", "spec.lookup_min_match=12",
        ]),
        file_layer("[kernels.vulkan]\ndecode_gpu_resident_copy=true\ndecode_gpu_resident_copy_overlap=true\nqsa_verify_split=false\nverify_pair=true\n[spec]\nmtp_tail_kv_only=false\nmtp_vocab='draft-vocab.bin'\nlookup=true\nlookup_max_draft=2\nlookup_min_match=12\n"),
    ] {
        let cfg = Config::load_from_layers(&[layer]);
        assert_eq!(cfg.kernels.vulkan.decode_gpu_resident_copy, Some(true));
        assert!(cfg.kernels.vulkan.decode_gpu_resident_copy_overlap);
        assert!(!cfg.kernels.vulkan.qsa_verify_split);
        assert!(cfg.kernels.vulkan.verify_pair);
        assert!(!cfg.spec.mtp_tail_kv_only);
        assert_eq!(cfg.spec.mtp_vocab.as_deref(), Some(std::path::Path::new("draft-vocab.bin")));
        assert!(cfg.spec.lookup);
        assert_eq!(cfg.spec.lookup_max_draft, 2);
        assert_eq!(cfg.spec.lookup_min_match, 12);
    }
}

#[test]
fn shared_iq2_verify_nr8_preserves_explicit_reference_path() {
    for enabled in [false, true] {
        let setting = format!("kernels.vulkan.verify_shared_iq2_nr8={enabled}");
        let toml = format!("[kernels.vulkan]\nverify_shared_iq2_nr8={enabled}\n");
        for layer in [cli_layer(&[setting.as_str()]), file_layer(&toml)] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(cfg.kernels.vulkan.verify_shared_iq2_nr8, enabled);
        }
    }
}

#[test]
fn lookup_width_policy_can_be_compared_without_changing_target_verification() {
    assert!(Config::default().spec.lookup_adaptive_width);
    for enabled in [false, true] {
        let setting = format!("spec.lookup_adaptive_width={enabled}");
        let toml = format!("[spec]\nlookup_adaptive_width={enabled}\n");
        for layer in [cli_layer(&[setting.as_str()]), file_layer(&toml)] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(cfg.spec.lookup_adaptive_width, enabled);
            assert!(!cfg.spec.lookup);
        }
    }
}

#[test]
fn gpu_copy_auto_policy_preserves_explicit_on_off_layers() {
    for enabled in [false, true] {
        let setting = format!("kernels.vulkan.decode_gpu_resident_copy={enabled}");
        let toml = format!("[kernels.vulkan]\ndecode_gpu_resident_copy={enabled}\n");
        for layer in [cli_layer(&[setting.as_str()]), file_layer(&toml)] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(cfg.kernels.vulkan.decode_gpu_resident_copy, Some(enabled));
        }
    }
    let cfg = Config::load_from_layers(&[
        file_layer("[kernels.vulkan]\ndecode_gpu_resident_copy=true\nverify_pair=true\n"),
        cli_layer(&[
            "kernels.vulkan.decode_gpu_resident_copy=false",
            "kernels.vulkan.verify_pair=false",
        ]),
    ]);
    assert_eq!(cfg.kernels.vulkan.decode_gpu_resident_copy, Some(false));
    assert!(!cfg.kernels.vulkan.verify_pair);
}

#[test]
fn gpu_copy_groups_config_accepts_auto_and_explicit_ab_values() {
    for value in [0, 1, 2, 4, 8, 9, 1024] {
        let setting = format!("kernels.vulkan.decode_gpu_resident_copy_groups={value}");
        let toml = format!("[kernels.vulkan]\ndecode_gpu_resident_copy_groups={value}\n");
        for layer in [cli_layer(&[setting.as_str()]), file_layer(&toml)] {
            let cfg = Config::load_from_layers(&[layer]);
            assert_eq!(cfg.kernels.vulkan.decode_gpu_resident_copy_groups, value);
            assert_eq!(cfg.kernels.vulkan.decode_gpu_resident_copy, None);
            assert!(cfg.kernels.vulkan.decode_gpu_resident_copy_overlap);
        }
    }
    for value in ["-1", "1.5", "invalid"] {
        assert!(PartialConfig::default()
            .set_path("kernels.vulkan.decode_gpu_resident_copy_groups", value)
            .is_err());
    }
}

#[test]
fn parallel_ubatch_explicitness_tracks_each_input_layer() {
    let layers = [
        file_layer("[device]\nubatch_parallel = 512\n"),
        env_layer(&[("INFR_UBATCH_PARALLEL", "512")]),
        cli_layer(&["device.ubatch_parallel=512"]),
    ];
    for layer in layers {
        let cfg = Config::load_from_layers(&[layer]);
        assert_eq!(cfg.device.ubatch_parallel, 512);
        assert!(cfg.device.ubatch_parallel_specified);
    }
}

#[test]
fn auto_profile_parses_from_every_configuration_layer() {
    let from_file =
        Config::load_from_layers(&[file_layer("[device]\nauto_profile = 'aggressive'\n")]);
    assert_eq!(
        from_file.device.auto_profile,
        super::AutoProfile::Aggressive
    );

    let from_env = Config::load_from_layers(&[env_layer(&[("INFR_AUTO_PROFILE", "performance")])]);
    assert_eq!(from_env.device.auto_profile, super::AutoProfile::Aggressive);

    let from_cli = Config::load_from_layers(&[cli_layer(&["device.auto_profile=aggressive"])]);
    assert_eq!(from_cli.device.auto_profile, super::AutoProfile::Aggressive);

    assert!(try_env_layer(&[("INFR_AUTO_PROFILE", "reckless")]).is_err());
}

// ── §8.2 / §8.3 / §8.4 — precedence ──────────────────────────────────────────

/// The environment beats the config file.
#[test]
fn env_overrides_file() {
    let cfg = Config::load_from_layers(&[
        file_layer("[kernels.vulkan]\nflash_splits = 2\n"),
        env_layer(&[("INFR_FLASH_SPLITS", "4")]),
    ]);
    assert_eq!(cfg.kernels.vulkan.flash_splits, Some(4));
}

#[test]
fn pager_trace_path_is_config_backed() {
    let cfg = Config::load_from_layers(&[
        file_layer("[paging]\ntrace = 'file.csv'\n"),
        env_layer(&[("INFR_PAGER_TRACE", "env.csv")]),
    ]);
    assert_eq!(cfg.paging.trace.as_deref(), Some(Path::new("env.csv")));

    let cfg = Config::load_from_layers(&[cli_layer(&["paging.trace=cli.csv"])]);
    assert_eq!(cfg.paging.trace.as_deref(), Some(Path::new("cli.csv")));
}

#[test]
fn expert_prefetch_is_default_off_and_explicitly_enableable() {
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_EXPERT_PREFETCH", "1")])]);
    assert!(cfg.paging.expert_prefetch);

    let cfg = Config::load_from_layers(&[cli_layer(&["paging.expert_prefetch=true"])]);
    assert!(cfg.paging.expert_prefetch);
}

#[test]
fn cold_session_cache_parses_from_every_configuration_layer() {
    let from_file = Config::load_from_layers(&[file_layer(
        "[kv]\nsession_cache_dir = 'cold-kv'\nsession_idle_secs = 30\nsession_cache_max = '12GiB'\nsession_cache_ttl_hours = 6\n",
    )]);
    assert_eq!(
        from_file.kv.session_cache_dir.as_deref(),
        Some(Path::new("cold-kv"))
    );
    assert_eq!(from_file.kv.session_idle_secs, 30);
    assert_eq!(
        from_file.kv.session_cache_max,
        crate::SizeSpec::Bytes(12u64 << 30)
    );
    assert_eq!(from_file.kv.session_cache_ttl_hours, 6);

    let from_env = Config::load_from_layers(&[env_layer(&[
        ("INFR_KV_SESSION_CACHE_DIR", "env-kv"),
        ("INFR_KV_SESSION_IDLE_SECS", "45"),
        ("INFR_KV_SESSION_CACHE_MAX", "8GiB"),
        ("INFR_KV_SESSION_CACHE_TTL_HOURS", "9"),
    ])]);
    assert_eq!(
        from_env.kv.session_cache_dir.as_deref(),
        Some(Path::new("env-kv"))
    );
    assert_eq!(from_env.kv.session_idle_secs, 45);
    assert_eq!(
        from_env.kv.session_cache_max,
        crate::SizeSpec::Bytes(8u64 << 30)
    );
    assert_eq!(from_env.kv.session_cache_ttl_hours, 9);

    let from_cli = Config::load_from_layers(&[cli_layer(&[
        "kv.session_cache_dir=cli-kv",
        "kv.session_idle_secs=60",
        "kv.session_cache_max=4GiB",
        "kv.session_cache_ttl_hours=12",
    ])]);
    assert_eq!(
        from_cli.kv.session_cache_dir.as_deref(),
        Some(Path::new("cli-kv"))
    );
    assert_eq!(from_cli.kv.session_idle_secs, 60);
    assert_eq!(
        from_cli.kv.session_cache_max,
        crate::SizeSpec::Bytes(4u64 << 30)
    );
    assert_eq!(from_cli.kv.session_cache_ttl_hours, 12);
}

/// A CLI flag beats the environment.
#[test]
fn cli_overrides_env() {
    let cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_FLASH_SPLITS", "4")]),
        cli_layer(&["kernels.vulkan.flash_splits=8"]),
    ]);
    assert_eq!(cfg.kernels.vulkan.flash_splits, Some(8));
}

/// A layer only overrides what it actually specifies — a `None` never clobbers a `Some`.
#[test]
fn absent_layer_does_not_clobber() {
    let cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_FLASH_SPLITS", "4"), ("INFR_NO_GEMM_WARP", "1")]),
        // The file mentions ONLY [kv]; it must not reset the Vulkan section.
        file_layer("[kv]\nslots = 9\n"),
    ]);
    assert_eq!(cfg.kv.slots, 9);
    assert_eq!(cfg.kernels.vulkan.flash_splits, Some(4));
    assert!(!cfg.kernels.vulkan.gemm_warp);
    // …and everything neither layer mentioned is still the default.
    assert_eq!(cfg.kernels.vulkan.flash_min_rows, 24);
    assert!(cfg.kernels.vulkan.mmv);
}

/// Within the CLI layer, a bespoke flag WINS over a `--set` for the same field, and says so.
#[test]
fn bespoke_flag_wins_over_set_and_warns() {
    let mut flags = PartialConfig::default();
    flags.device.ctx = Some(Some(crate::SizeSpec::Bytes(32768)));
    let (layer, warnings) = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["device.ctx=8192".to_string()],
        flags,
        ..Default::default()
    })
    .unwrap();
    let cfg = Config::load_from_layers(&[layer]);
    assert_eq!(cfg.device.ctx, Some(crate::SizeSpec::Bytes(32768)));
    assert_eq!(warnings.len(), 1, "the shadowed --set must be named");
    assert!(warnings[0].contains("device.ctx"), "{}", warnings[0]);
}

/// Two `--set`s for the same path are an error, not a silent last-wins (§11 [DECIDE-3]).
#[test]
fn duplicate_set_is_an_error() {
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kv.slots=2".to_string(), "kv.slots=3".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(err, ConfigError::DuplicateSet { .. }), "{err:?}");
}

// ── §8.5 — unknown keys ──────────────────────────────────────────────────────

/// An unknown TOML key WARNS and is ignored (§11 [DECIDE-5]): an older binary must be able to
/// read a file written for a newer one, and deleting a knob must not break anyone's config.
#[test]
fn unknown_toml_key_warns_and_is_ignored() {
    let (partial, warnings) = file::parse_str(
        "[kernels.vulkan]\nflash_splt = 2\nflash_splits = 3\n",
        Path::new("infr.toml"),
    )
    .expect("an unknown key must NOT fail the load");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("unknown key"), "{}", warnings[0]);
    assert!(
        warnings[0].contains("kernels.vulkan.flash_splt"),
        "{}",
        warnings[0]
    );
    assert!(
        warnings[0].contains("flash_splits"),
        "the warning is the typo protection, so it must suggest: {}",
        warnings[0]
    );
    // The rest of the document still applies.
    let cfg = Config::load_from_layers(&[partial]);
    assert_eq!(cfg.kernels.vulkan.flash_splits, Some(3));
}

/// A whole unknown SECTION warns once, not once per key inside it.
#[test]
fn unknown_toml_section_warns_once() {
    let (_, warnings) =
        file::parse_str("[kernels.opencl]\na = 1\nb = 2\n", Path::new("infr.toml")).unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("kernels.opencl"), "{}", warnings[0]);
}

/// Invalid TOML syntax is still a hard error (§11 [DECIDE-5]).
#[test]
fn malformed_toml_is_an_error() {
    let err = file::parse_str("[kv\nslots = 1\n", Path::new("infr.toml")).unwrap_err();
    assert!(matches!(err, ConfigError::Toml { .. }), "{err:?}");
}

// ── §8.6 — bad values ────────────────────────────────────────────────────────

/// A bad value fails where it fails TODAY, and is swallowed where it is swallowed today (R1).
///
/// Two classes, both taken from `manifest::KnobKey::bad_value`:
/// - [`BadValue::Error`] — `INFR_SG`, `INFR_SUBMIT_DISPATCHES` and the three multi-GPU device
///   lists reject garbage LOUDLY today. The env layer must keep erroring, not `unwrap_or`.
/// - [`BadValue::Ignored`] — everything else does `.and_then(parse).ok().unwrap_or(default)`, so
///   garbage falls back to the default and the layer reports "not specified".
///
/// The FILE layer is stricter for everyone (§11 [DECIDE-5]: a value of the wrong type for a known
/// key is a hard error), which the `ctx = "banana"` case at the end pins.
#[test]
fn bad_value_is_an_error_not_a_silent_default() {
    for key in KEYS {
        // Only the value-carrying grammars can HAVE a bad value; a presence knob accepts anything.
        if !matches!(
            key.grammar,
            Grammar::Int | Grammar::Float | Grammar::Size | Grammar::Mib | Grammar::DeviceList
        ) {
            continue;
        }
        let got = try_env_layer(&[(key.env, "banana")]);
        match key.bad_value {
            BadValue::Error => assert!(
                got.is_err(),
                "{} rejects a bad value today and must keep doing so",
                key.env
            ),
            BadValue::Ignored => {
                let layer = got.unwrap_or_else(|e| panic!("{}: {e}", key.env));
                let cfg = Config::load_from_layers(&[layer]);
                assert_eq!(
                    cfg.get_path(key.path),
                    Config::default().get_path(key.path),
                    "{} swallows a bad value today (R1) — it must still land on the default",
                    key.env
                );
            }
        }
    }

    // `INFR_SG` is the string-literal member of the Error class.
    assert!(try_env_layer(&[("INFR_SG", "8")]).is_err());
    assert!(try_env_layer(&[("INFR_SG", "16")]).is_ok());
    // …and the device lists enforce their (DIFFERENT) minimum device counts.
    assert!(try_env_layer(&[("INFR_PIPELINE", "0")]).is_err(), "min 2");
    assert!(
        try_env_layer(&[("INFR_TENSOR_PARALLEL", "0")]).is_err(),
        "min 2"
    );
    assert!(
        try_env_layer(&[("INFR_EXPERT_PARALLEL", "0")]).is_ok(),
        "min 1"
    );

    // The file layer: a value that does not parse into a KNOWN key's type is a hard error.
    let err = file::parse_str("[device]\nctx = \"banana\"\n", Path::new("infr.toml")).unwrap_err();
    match err {
        ConfigError::Value { path, .. } => assert_eq!(path, "device.ctx"),
        other => panic!("expected a value error, got {other:?}"),
    }
}

/// The `Mib` and `Size` STRING spellings, at the layer that owns them.
///
/// These cases arrived here from `budget.rs`'s `mib_grammar` and `pager.rs`'s
/// `ring_bytes_clamp_boundaries_and_override_grammar`, which used to reach them through `&str`
/// façades (`budget::mib_from`, `pager::ring_bytes_from`) that existed only so those sweeps could
/// stay off the process environment. The façades are gone — the value-taking functions were always
/// environment-free — and the string half of the grammar is the env layer's job, so the spellings
/// are pinned where the parsing actually happens.
///
/// `banana` is not repeated here: [`bad_value_is_an_error_not_a_silent_default`] already sweeps it
/// across every value-carrying knob. What is here is the spellings that fail for a DIFFERENT reason
/// than "not a number at all" — a float and a negative for a `u64` MiB count, plus the empty
/// value. Each must leave the field unspecified rather than half-parse. The shared size grammar's
/// canonical IEC suffix is pinned here as accepted alongside its historical short alias.
#[test]
fn mib_and_size_string_spellings() {
    let d = Config::default();
    // Mib: trimmed, then `u64` — so a float, a negative and an empty value are all "not specified".
    for raw in ["", "1.5", "-1"] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_OVERFLOW_VRAM_MB", raw)])]);
        assert_eq!(
            cfg.kv.overflow_vram_mb, d.kv.overflow_vram_mb,
            "INFR_KV_OVERFLOW_VRAM_MB={raw:?} must not specify a cap"
        );
    }
    // …and the accepted spelling, whitespace and all, reaches the field in MiB.
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_OVERFLOW_VRAM_MB", "  512  ")])]);
    assert_eq!(cfg.kv.overflow_vram_mb, Some(512));

    // Size: canonical IEC and historical short spellings mean the same binary quantity.
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PAGER_RING", "")])]);
    assert_eq!(
        cfg.paging.ring, d.paging.ring,
        "an empty INFR_PAGER_RING must not specify a ring size"
    );
    for raw in ["1GiB", "1g"] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PAGER_RING", raw)])]);
        assert_eq!(
            cfg.paging.ring,
            Some(super::SizeSpec::Bytes(1 << 30)),
            "INFR_PAGER_RING={raw:?}"
        );
    }

    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_RAM_BUDGET", "50GiB")])]);
    assert_eq!(
        cfg.device.ram_budget,
        Some(super::SizeSpec::Bytes(50 << 30))
    );

    assert_eq!(d.paging.ring_slots, 2);
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PAGER_RING_SLOTS", "8")])]);
    assert_eq!(cfg.paging.ring_slots, 8);

    assert_eq!(d.paging.moe_size_cache_bias, None);
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_MOE_SIZE_CACHE_BIAS", "-1.5")])]);
    assert_eq!(cfg.paging.moe_size_cache_bias, Some(-1.5));
}

/// The device-list grammar, inherited from `infr_llama::seam::parse_device_spec` when S4 deleted
/// that duplicate — these are its `seam_helper_tests` cases, moved to the surviving copy.
#[test]
fn device_spec_accepts_vulkan_and_bare_indices() {
    assert_eq!(
        super::parse_device_spec("Vulkan0,Vulkan1", 2).unwrap(),
        vec![0, 1]
    );
    // Bare indices and whitespace/empty segments are tolerated.
    assert_eq!(
        super::parse_device_spec(" 0 , 1 ,2, ", 1).unwrap(),
        vec![0, 1, 2]
    );
    // `min: 0` (the `--set`/TOML path) accepts an empty list — the count bound is the consumer's.
    assert_eq!(
        super::parse_device_spec("", 0).unwrap(),
        Vec::<usize>::new()
    );
}

#[test]
fn device_spec_rejects_garbage_and_too_few() {
    // Non-numeric / non-VulkanN part.
    assert!(super::parse_device_spec("Vulkan0,foo", 2).is_err());
    // Fewer than `min` devices.
    assert!(super::parse_device_spec("Vulkan0", 2).is_err());
    assert!(super::parse_device_spec("", 1).is_err());
    // Exactly `min` passes.
    assert!(super::parse_device_spec("Vulkan3", 1).is_ok());
}

/// The three device lists land on their fields, with the minimums the manifest records.
#[test]
fn device_lists_reach_their_fields() {
    let cfg = Config::load_from_layers(&[env_layer(&[
        ("INFR_PIPELINE", "Vulkan0,Vulkan1"),
        ("INFR_TENSOR_PARALLEL", "0,1"),
        ("INFR_EXPERT_PARALLEL", "2"),
    ])]);
    assert_eq!(cfg.multi.pipeline.as_deref(), Some(&[0usize, 1][..]));
    assert_eq!(cfg.multi.tensor_parallel.as_deref(), Some(&[0usize, 1][..]));
    assert_eq!(cfg.multi.expert_parallel.as_deref(), Some(&[2usize][..]));
    // Absent ⇒ single-device, exactly what the deleted `parse_device_list` returned as `None`.
    let none = Config::default();
    assert_eq!(none.multi.pipeline, None);
    assert!(none.multi.pipeline_p2p && none.multi.tp_p2p && none.multi.ep_p2p);
}

// ── §8.7 — polarity ──────────────────────────────────────────────────────────

/// The `presence-inv` truth table, for EVERY inverted knob in the manifest.
///
/// `INFR_NO_FOO` unset ⇒ the field is `true` (feature ON); set to `""`, `"0"` or `"1"` ⇒ the field
/// is `false` (feature OFF). The `"0"` row is the one that catches a wrong-grammar migration:
/// only PRESENCE matters, so `INFR_NO_GEMM_WARP=0` still turns warp GEMM off (§7.0).
#[test]
fn presence_inverted_knobs_have_the_right_polarity() {
    let defaults = Config::default();
    for key in KEYS {
        let (unset_repr, set_repr) = match key.grammar {
            Grammar::PresenceInv => ("true", "false"),
            Grammar::PresenceOptFalse => ("none", "false"),
            _ => continue,
        };
        assert_eq!(
            defaults.get_path(key.path).as_deref(),
            Some(unset_repr),
            "{} unset must leave `{}` at {unset_repr}",
            key.env,
            key.path
        );
        for value in ["", "0", "1"] {
            let cfg = Config::load_from_layers(&[env_layer(&[(key.env, value)])]);
            assert_eq!(
                cfg.get_path(key.path).as_deref(),
                Some(set_repr),
                "{}={value:?} must set `{}` to {set_repr} — presence, not value",
                key.env,
                key.path
            );
        }
    }
}

/// The three grammars that are NOT plain presence, spelled out because getting any of them wrong
/// is invisible to the goldens (§10.1, §10.5).
#[test]
fn non_presence_grammars_are_preserved() {
    // `budget::flag_from`: empty and "0" are OFF here, unlike every `is_ok()` knob.
    for (value, want) in [("", false), ("0", false), ("1", true), ("yes", true)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_OVERFLOW", value)])]);
        assert_eq!(cfg.kv.overflow, want, "INFR_KV_OVERFLOW={value:?}");
    }
    // Set AND != "0".
    for (value, want) in [("", true), ("0", false), ("1", true)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_NO_THINK", value)])]);
        assert_eq!(cfg.sampling.no_think, want, "INFR_NO_THINK={value:?}");
    }
    // …and its inverted twin.
    for (value, want) in [("", false), ("0", true), ("1", false)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_CPU_NO_SPINPOOL", value)])]);
        assert_eq!(
            cfg.kernels.cpu.spinpool, want,
            "INFR_CPU_NO_SPINPOOL={value:?}"
        );
    }
    // Tri-state (§10.3): unset = vendor default, "0" = force off, anything else = force on.
    assert_eq!(Config::default().kernels.vulkan.mmv_mw, None);
    for (value, want) in [("0", Some(false)), ("1", Some(true)), ("", Some(true))] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_MMV_MW", value)])]);
        assert_eq!(cfg.kernels.vulkan.mmv_mw, want, "INFR_MMV_MW={value:?}");
    }
    // Exact string literals (§10.4): `INFR_FLASH_BM` is compared to "32", not parsed.
    assert!(
        Config::load_from_layers(&[env_layer(&[("INFR_FLASH_BM", "32")])])
            .kernels
            .vulkan
            .flash_bm32
    );
    assert!(
        !Config::load_from_layers(&[env_layer(&[("INFR_FLASH_BM", "64")])])
            .kernels
            .vulkan
            .flash_bm32
    );
    // `INFR_MTP=true` does nothing today — only "1" enables it.
    assert!(
        Config::load_from_layers(&[env_layer(&[("INFR_MTP", "1")])])
            .spec
            .mtp
    );
    assert!(
        !Config::load_from_layers(&[env_layer(&[("INFR_MTP", "true")])])
            .spec
            .mtp
    );
    // `INFR_API_KEY=` (empty) means NO auth — the opposite of the presence grammar.
    assert_eq!(
        Config::load_from_layers(&[env_layer(&[("INFR_API_KEY", "")])])
            .serve
            .api_key,
        None
    );
    assert_eq!(
        Config::load_from_layers(&[env_layer(&[("INFR_API_KEY", "k")])])
            .serve
            .api_key
            .as_deref(),
        Some("k")
    );
    // `INFR_REQUEST_TIMEOUT_SECS=0` is a VALUE ("no deadline"), not a bad one: it must survive the
    // layer so it can turn a file-configured deadline back off. Its sibling `INFR_MAX_TOKENS_CAP=0`
    // is the opposite — non-positive there is nonsense and is dropped back to the default.
    for (value, want) in [("0", 0u64), ("300", 300)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_REQUEST_TIMEOUT_SECS", value)])]);
        assert_eq!(
            cfg.serve.request_timeout_secs, want,
            "INFR_REQUEST_TIMEOUT_SECS={value:?}"
        );
    }
    assert_eq!(
        Config::load_from_layers(&[
            file_layer("[serve]\nrequest_timeout_secs = 120\n"),
            env_layer(&[("INFR_REQUEST_TIMEOUT_SECS", "0")]),
        ])
        .serve
        .request_timeout_secs,
        0,
        "an explicit 0 in the environment must disarm a deadline set by the file"
    );
    assert_eq!(
        Config::load_from_layers(&[env_layer(&[("INFR_MAX_TOKENS_CAP", "0")])])
            .serve
            .max_tokens_cap,
        131_072
    );
    // `INFR_SERVE_STATS_SECS=0` is the same shape: `0` DISABLES the periodic throughput line, so it
    // has to survive the layer and beat a file that turned it on.
    for (value, want) in [("0", 0u64), ("30", 30)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_SERVE_STATS_SECS", value)])]);
        assert_eq!(
            cfg.serve.stats_interval_secs, want,
            "INFR_SERVE_STATS_SECS={value:?}"
        );
    }
    assert_eq!(
        Config::load_from_layers(&[
            file_layer("[serve]\nstats_interval_secs = 20\n"),
            env_layer(&[("INFR_SERVE_STATS_SECS", "0")]),
        ])
        .serve
        .stats_interval_secs,
        0,
        "an explicit 0 in the environment must switch off a stats line the file turned on"
    );
}

/// The asymmetric mrows-attn pair: `INFR_NO_MROWS_ATTN` WINS when both are set (§6.5).
#[test]
fn mrows_attn_pair_is_asymmetric() {
    let both = Config::load_from_layers(&[env_layer(&[
        ("INFR_NO_MROWS_ATTN", "1"),
        ("INFR_MROWS_ATTN", "1"),
    ])]);
    assert_eq!(both.kernels.vulkan.mrows_attn, Some(false));
    let opt_in = Config::load_from_layers(&[env_layer(&[("INFR_MROWS_ATTN", "1")])]);
    assert_eq!(opt_in.kernels.vulkan.mrows_attn, Some(true));
    assert_eq!(Config::default().kernels.vulkan.mrows_attn, None);
}

/// M6 ships the copy-free Vulkan decode path by default.  The negative escape hatch must win over
/// the historical positive opt-in so operators can disable it without first editing old launchers.
#[test]
fn delta_strided_defaults_on_and_no_key_wins() {
    assert!(Config::default().kernels.vulkan.delta_strided);

    let disabled = Config::load_from_layers(&[env_layer(&[("INFR_NO_DELTA_STRIDED", "1")])]);
    assert!(!disabled.kernels.vulkan.delta_strided);

    let both = Config::load_from_layers(&[env_layer(&[
        ("INFR_DELTA_STRIDED", "1"),
        ("INFR_NO_DELTA_STRIDED", "1"),
    ])]);
    assert!(
        !both.kernels.vulkan.delta_strided,
        "INFR_NO_DELTA_STRIDED must override the legacy opt-in"
    );
}

/// `INFR_NO_GEMV_REG` silently wins over `INFR_GEMV_VARIANT` — R1-frozen (§10.11).
#[test]
fn gemv_variant_is_computed_from_two_keys() {
    let cfg = Config::load_from_layers(&[env_layer(&[
        ("INFR_NO_GEMV_REG", "1"),
        ("INFR_GEMV_VARIANT", "rm"),
    ])]);
    assert_eq!(cfg.kernels.vulkan.gemv.variant, None);
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_GEMV_VARIANT", "rm")])]);
    assert_eq!(cfg.kernels.vulkan.gemv.variant.as_deref(), Some("rm"));
}

/// §11 [DECIDE-8]: an unparseable KV dtype still counts as SPECIFIED (so it keeps suppressing
/// auto-q8) while yielding no dtype (so the runner still falls through to f16).
#[test]
fn kv_dtype_presence_survives_an_unparseable_name() {
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_TYPE_K", "nonsense")])]);
    assert_eq!(
        cfg.kv.type_k, None,
        "no dtype — the runner falls through to f16"
    );
    assert!(cfg.kv.type_k_specified, "but the knob WAS supplied");
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_TYPE_K", "q8_0")])]);
    assert_eq!(cfg.kv.type_k, Some(crate::DType::Q8_0));
    assert!(cfg.kv.type_k_specified);
    assert!(!Config::default().kv.type_k_specified);
}

#[test]
fn timeline_raw_label_controls_use_config_and_preserve_presence_env() {
    let default = Config::default();
    assert!(!default.prof.timeline_raw_kernels);
    assert!(!default.prof.timeline_raw_unknown);
    let cfg = Config::load_from_layers(&[env_layer(&[
        ("INFR_TIMELINE_RAW_KERNELS", "0"),
        ("INFR_TIMELINE_RAW_UNKNOWN", ""),
    ])]);
    assert!(cfg.prof.timeline_raw_kernels);
    assert!(cfg.prof.timeline_raw_unknown);
    let layer = cli_layer(&[
        "prof.timeline_raw_kernels=false",
        "prof.timeline_raw_unknown=false",
    ]);
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_TIMELINE_RAW_KERNELS", "1")]), layer]);
    assert!(!cfg.prof.timeline_raw_kernels);
    assert!(!cfg.prof.timeline_raw_unknown);
}

#[test]
fn timeline_selective_sampling_is_opt_in_and_cli_configured() {
    let default = Config::default();
    assert!(default.prof.timeline_device_select.is_none());
    assert!(default.prof.timeline_device_layer.is_none());
    assert!(default.prof.timeline_host_select.is_none());
    let cfg = Config::load_from_layers(&[cli_layer(&[
        "prof.timeline_device_select=resident_,argmax",
        "prof.timeline_device_layer=3",
        "prof.timeline_host_select=queue_submit,PLE_",
    ])]);
    assert_eq!(
        cfg.prof.timeline_device_select.as_deref(),
        Some("resident_,argmax")
    );
    assert_eq!(cfg.prof.timeline_device_layer, Some(3));
    assert_eq!(
        cfg.prof.timeline_host_select.as_deref(),
        Some("queue_submit,PLE_")
    );
}

// ── §8.8 — every key is read ─────────────────────────────────────────────────

/// Setting ANY manifest key through the injected reader must change what the layer specifies.
///
/// This is the test that stops a knob being silently dropped during a migration: add a key to the
/// manifest and forget the `env.rs` line, and this fails. Never touches the real environment.
#[test]
fn env_layer_reads_every_key() {
    let empty = env_layer(&[]);
    assert!(empty.is_empty(), "an empty environment specifies nothing");
    for key in KEYS {
        let layer = env_layer(&[(key.env, key.sample)]);
        assert!(
            !layer.is_empty(),
            "{}={:?} was not read by the env layer at all",
            key.env,
            key.sample
        );
        assert_ne!(
            layer, empty,
            "{}={:?} left the layer unchanged — is it missing from env.rs?",
            key.env, key.sample
        );
        assert!(
            layer.is_path_set(key.path),
            "{}={:?} did not land on `{}`",
            key.env,
            key.sample,
            key.path
        );
    }
}

/// Every manifest path is a REAL config path, so `--set`, the TOML schema and the manifest cannot
/// drift apart. (The reverse does not hold: `device.threads` and `kernels.cpu.reference` are
/// fields with no env key, by design.)
#[test]
fn manifest_paths_are_real_config_paths() {
    let known = Config::all_paths();
    for key in KEYS {
        assert!(
            known.iter().any(|p| p == key.path),
            "manifest path `{}` ({}) is not a field on Config",
            key.path,
            key.env
        );
    }
    let mut envs: Vec<&str> = KEYS.iter().map(|k| k.env).collect();
    envs.sort_unstable();
    let before = envs.len();
    envs.dedup();
    assert_eq!(
        before,
        envs.len(),
        "an env var is listed twice in the manifest"
    );
}

// ── §8.9 — the manifest matches the tree ─────────────────────────────────────

/// Every `INFR_*` literal in `crates/*/src` and `crates/*/build.rs` is accounted for.
///
/// Re-runs the §6.0 derivation in Rust (no shell, so it works under `cargo test` anywhere the
/// repo is checked out) and cross-checks it against `KEYS` ∪ `NOT_MIGRATED` ∪ `NOT_KNOBS`.
/// Without this, the next feature branch silently re-introduces an ungoverned knob.
#[test]
fn manifest_matches_the_tree() {
    let Some(crates) = repo_crates_dir() else {
        // Packaged/vendored build: `crates/` is not next to us. Nothing to check.
        return;
    };
    let mut found: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        scan_for_keys(&dir.join("src"), &mut found);
        scan_file_for_keys(&dir.join("build.rs"), &mut found);
    }
    found.sort_unstable();
    found.dedup();

    let known: Vec<&str> = KEYS
        .iter()
        .map(|k| k.env)
        .chain(NOT_MIGRATED.iter().map(|(k, _)| *k))
        .chain(NOT_KNOBS.iter().copied())
        .collect();

    let missing: Vec<&String> = found
        .iter()
        .filter(|k| !known.contains(&k.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "these INFR_* keys exist in the tree but not in config::manifest — add them to KEYS (or \
         to NOT_MIGRATED with a reason): {missing:?}"
    );

    let stale: Vec<&str> = KEYS
        .iter()
        .map(|k| k.env)
        .filter(|k| !found.iter().any(|f| f == k))
        .collect();
    assert!(
        stale.is_empty(),
        "these manifest keys no longer appear anywhere in the tree — drop them: {stale:?}"
    );
}

/// `<repo>/crates`, or `None` when we are not building from the repo.
fn repo_crates_dir() -> Option<std::path::PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")) // …/crates/infr-core
        .parent()?
        .to_path_buf();
    dir.is_dir().then_some(dir)
}

fn scan_for_keys(dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_for_keys(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            scan_file_for_keys(&path, out);
        }
    }
}

/// The §6.0 grep, in Rust: `"INFR_[A-Z_0-9]*"` string LITERALS (so a doc comment mentioning a knob
/// does not count), minus the `_TEST_` fixtures.
fn scan_file_for_keys(path: &Path, out: &mut Vec<String>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(rel) = text[i..].find("\"INFR_") {
        let start = i + rel + 1;
        let mut end = start;
        while end < bytes.len()
            && (bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit()
                || bytes[end] == b'_')
        {
            end += 1;
        }
        // `end > start + "INFR_".len()` drops the bare `"INFR_"` prefix literal (this file's own
        // scanner needle, and any `starts_with` guard), which is not a key.
        if bytes.get(end) == Some(&b'"') && end > start + 5 {
            let key = &text[start..end];
            if !key.contains("_TEST_") {
                out.push(key.to_string());
            }
        }
        i = end;
    }
}

/// **The R3 exit criterion, as a test so it cannot rot** (`docs/config-plan.md` §7 S8).
///
/// After S8 the process environment is read for an `INFR_*` knob in exactly ONE place — the config
/// crate's env layer, through the injected reader `Config::load` passes it. Anything else is a
/// regression: a knob that has crept back onto ambient state, invisible to the config file, to
/// `--set`, and to any test that wants to drive it as a value.
///
/// This is the shell grep `env::var(_os)?("INFR_` over `crates/*/src` + `crates/*/build.rs`, in
/// Rust, minus comments. The allowed hits are exactly §6.10's permanent exclusions:
///
/// * `INFR_PROFILE` and `INFR_GIT_COMMIT` in `build.rs` — BUILD-time inputs; a runtime `Config` cannot exist
///   when it is read (§5.3).
/// * `INFR_TEST_GGUF` / `INFR_TEST_MODEL` / `INFR_EMBEDDING_TEST_*` /
///   `INFR_LLAMA_DIFFUSION_CLI` — test/dev fixtures that point at files on disk, deliberately left
///   on the environment.
/// * `INFR_NO_MOE_SHARED_SLOT` — a backend-private same-binary validation escape hatch, explicitly
///   accounted for in `manifest::NOT_MIGRATED`.
///
/// `RAYON_NUM_THREADS` is not an `INFR_*` knob and is not in scope: `infr-cli` still PUBLISHES it,
/// because rayon's global pool has no other input.
#[test]
fn no_infr_env_reads_outside_the_config_layer() {
    /// Keys any file may still read directly (§6.10).
    const DIRECT_ENV_KEYS: &[&str] = &[
        "INFR_TEST_GGUF",
        "INFR_TEST_MODEL",
        "INFR_EMBEDDING_TEST_MODEL",
        "INFR_EMBEDDING_TEST_ORACLE",
        "INFR_EMBEDDING_TEST_RUNNER",
        "INFR_QWEN_EMBEDDING_TEST_MODEL",
        "INFR_QWEN_EMBEDDING_TEST_DEVICE",
        "INFR_EMBEDDING_TEST_VULKAN",
        "INFR_LLAMA_DIFFUSION_CLI",
        "INFR_NO_MOE_SHARED_SLOT",
        // Process-wide owner ABI validation, not a per-model runtime setting.
        "INFR_GPU_LRU_LINKED",
        "INFR_IMAGE_CODEC_DIR",
        "INFR_IMAGE_CODEC_FIXTURES",
        // Ignored native Melo reference parity fixtures, not inference settings.
        "INFR_MELO_MODEL",
        "INFR_MELO_REFERENCE",
        "INFR_MELO_NATIVE_OUTPUT",
    ];

    let Some(crates) = repo_crates_dir() else {
        return; // packaged/vendored build — no `crates/` to scan
    };
    let mut offenders: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        scan_for_env_reads(&dir.join("src"), &mut offenders);
        scan_file_for_env_reads(&dir.join("build.rs"), &mut offenders);
    }
    offenders.retain(|hit| {
        let (path, key) = hit.rsplit_once(' ').expect("hit is `path KEY`");
        if DIRECT_ENV_KEYS.contains(&key) {
            return false;
        }
        if qualification_fixture_env_read(Path::new(path), key) {
            return false;
        }
        !build_only_metadata_env_read(Path::new(path), key)
    });
    assert!(
        offenders.is_empty(),
        "these sites read an INFR_* knob straight from the process environment — route it through \
         `config/env.rs` and take the value off the `Config` the caller already owns (R3): \
         {offenders:#?}"
    );
}

/// Keep ignored test inputs scoped to their owning source files. A matching key
/// in a production loader or model executor remains an R3 violation.
fn qualification_fixture_env_read(path: &Path, key: &str) -> bool {
    let path = path.to_string_lossy().replace('\\', "/");
    match key {
        "INFR_LOOKUP_BENCH_MODELS" | "INFR_LOOKUP_BENCH_OUTPUT" => {
            path.ends_with("crates/infr-llama/src/seam/ple_lookup_bench.rs")
        }
        "INFR_NPU_MODEL_TEST" => {
            path.ends_with("crates/infr-hexagon/src/persistent.rs")
                || path.ends_with("crates/infr-android/src/app/benchmark.rs")
        }
        "INFR_NPU_MOE_MODEL_TEST" | "INFR_NPU_MODEL_CACHE_MIB" | "INFR_NPU_LOGIT_REPORT" => {
            path.ends_with("crates/infr-hexagon/src/persistent_execution_tests.rs")
        }
        "INFR_GGML_ABI_TEST_DIR" => {
            path.ends_with("crates/infr-hexagon/src/lib.rs")
                || path.ends_with("crates/infr-hexagon/src/persistent.rs")
        }
        "INFR_TEST_DEVICE" => path.ends_with("crates/infr-vulkan/src/deltanet_fusion_contract.rs"),
        _ => false,
    }
}

#[test]
fn qualification_fixture_exceptions_cannot_hide_runtime_reads() {
    for key in [
        "INFR_NPU_MOE_MODEL_TEST",
        "INFR_NPU_MODEL_CACHE_MIB",
        "INFR_NPU_LOGIT_REPORT",
    ] {
        assert!(qualification_fixture_env_read(
            Path::new("crates/infr-hexagon/src/persistent_execution_tests.rs"),
            key
        ));
        assert!(!qualification_fixture_env_read(
            Path::new("crates/infr-hexagon/src/persistent.rs"),
            key
        ));
    }
    for (file, key) in [
        (
            "crates/infr-llama/src/seam/ple_lookup_bench.rs",
            "INFR_LOOKUP_BENCH_MODELS",
        ),
        (
            "crates/infr-hexagon/src/persistent.rs",
            "INFR_NPU_MODEL_TEST",
        ),
        ("crates/infr-hexagon/src/lib.rs", "INFR_GGML_ABI_TEST_DIR"),
        (
            "crates/infr-vulkan/src/deltanet_fusion_contract.rs",
            "INFR_TEST_DEVICE",
        ),
    ] {
        assert!(qualification_fixture_env_read(Path::new(file), key));
        assert!(!qualification_fixture_env_read(
            Path::new("crates/infr-llama/src/seam/runner.rs"),
            key
        ));
        assert!(!qualification_fixture_env_read(
            Path::new(file),
            "INFR_NO_COOPMAT"
        ));
    }
}

fn build_only_metadata_env_read(path: &Path, key: &str) -> bool {
    path.file_name().is_some_and(|name| name == "build.rs")
        && matches!(key, "INFR_PROFILE" | "INFR_GIT_COMMIT")
}

#[test]
fn build_metadata_env_exception_cannot_hide_runtime_knobs() {
    for key in ["INFR_PROFILE", "INFR_GIT_COMMIT"] {
        assert!(build_only_metadata_env_read(
            Path::new("crates/infr-cli/build.rs"),
            key
        ));
        assert!(!build_only_metadata_env_read(
            Path::new("crates/infr-cli/src/main.rs"),
            key
        ));
        assert!(!build_only_metadata_env_read(
            Path::new("crates/infr-core/src/build.rs.bak"),
            key
        ));
    }
    assert!(!build_only_metadata_env_read(
        Path::new("build.rs"),
        "INFR_KV_TYPE_K"
    ));
}

#[test]
fn diagnostic_bootstrap_directory_uses_an_injected_os_reader() {
    assert_eq!(env::diagnostic_directory(&|_| None), None);
    assert_eq!(
        env::diagnostic_directory(&|_| Some(std::ffi::OsString::new())),
        None,
    );
    assert_eq!(
        env::diagnostic_directory(&|key| {
            assert_eq!(key, "INFR_DIAGNOSTIC_DIR");
            Some(std::ffi::OsString::from("reports with spaces"))
        }),
        Some(std::path::PathBuf::from("reports with spaces")),
    );
}

fn scan_for_env_reads(dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_for_env_reads(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            scan_file_for_env_reads(&path, out);
        }
    }
}

/// Every `std::env` var/var_os read of an `INFR_*` literal in `path` that is not inside a
/// comment, reported as `"<path> <KEY>"`. Comment lines are skipped so the campaign's own prose
/// (which names the reads it replaced) does not fail the check — a real read is never
/// comment-only.
fn scan_file_for_env_reads(path: &Path, out: &mut Vec<String>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    for line in text.lines() {
        let code = line.trim_start();
        if code.starts_with("//") {
            continue;
        }
        for needle in ["env::var(\"INFR_", "env::var_os(\"INFR_"] {
            let mut from = 0;
            while let Some(rel) = code[from..].find(needle) {
                let start = from + rel + needle.len() - "INFR_".len();
                let end = code[start..]
                    .find('"')
                    .map(|n| start + n)
                    .unwrap_or(code.len());
                out.push(format!("{} {}", path.display(), &code[start..end]));
                from = end.max(from + 1);
            }
        }
    }
}

// ── §8.10 — `--set` path validation ──────────────────────────────────────────

/// `--set` with a typo'd path is a HARD error with a did-you-mean, never a silent no-op: it was
/// typed for THIS run, so ignoring it would give a wrong result with no second chance to notice
/// (§11 [DECIDE-5]/[DECIDE-6]).
#[test]
fn dotted_path_setter_rejects_unknown_paths() {
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kernels.vulkan.flash_splt=2".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    match err {
        ConfigError::UnknownPath { path, suggestion } => {
            assert_eq!(path, "kernels.vulkan.flash_splt");
            assert_eq!(suggestion.as_deref(), Some("kernels.vulkan.flash_splits"));
        }
        other => panic!("expected an unknown-path error, got {other:?}"),
    }

    // A KNOWN path with a bad value is a value error, not an unknown-path error.
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kv.slots=banana".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(err, ConfigError::Value { .. }), "{err:?}");

    // A section is not a settable path.
    let mut p = PartialConfig::default();
    assert_eq!(
        p.set_path("kernels.vulkan", "1"),
        Err(SetPathError::Unknown)
    );

    // …and env NAMES are deliberately not accepted (§11 [DECIDE-6]): they are not 1:1 with fields.
    assert_eq!(
        p.set_path("INFR_NO_GEMM_WARP", "1"),
        Err(SetPathError::Unknown)
    );
}

/// `--set` reaches the knobs with no dedicated flag, across every value grammar.
#[test]
fn set_path_covers_every_value_grammar() {
    let cfg = Config::load_from_layers(&[cli_layer(&[
        "kernels.vulkan.gemm_warp=false",   // bool
        "kv.slots=7",                       // usize
        "sampling.temp=0.6",                // f32
        "device.ctx=32k",                   // SizeSpec
        "kv.type_k=q8_0",                   // DType
        "spec.draft=/tmp/draft.gguf",       // PathBuf
        "multi.pipeline=Vulkan0,Vulkan1",   // Vec<usize>
        "kernels.vulkan.gemv.variant=none", // Option<String> → cleared
        "serve.api_key=hunter2",            // Option<String> → set
    ])]);
    assert!(!cfg.kernels.vulkan.gemm_warp);
    assert_eq!(cfg.kv.slots, 7);
    assert!((cfg.sampling.temp - 0.6).abs() < 1e-6);
    assert_eq!(cfg.device.ctx, Some(crate::SizeSpec::Bytes(32 * 1024)));
    assert_eq!(cfg.kv.type_k, Some(crate::DType::Q8_0));
    assert_eq!(
        cfg.spec.draft.as_deref(),
        Some(Path::new("/tmp/draft.gguf"))
    );
    assert_eq!(cfg.multi.pipeline.as_deref(), Some(&[0usize, 1][..]));
    assert_eq!(cfg.kernels.vulkan.gemv.variant, None);
    assert_eq!(cfg.serve.api_key.as_deref(), Some("hunter2"));
}

// ── §11 [DECIDE-7] — the file layer announces diagnostics ────────────────────

/// A `prof.*` / `debug.*` knob turned on by the FILE is announced at startup, naming the file and
/// the fields — otherwise "why is my server printing timings" is unanswerable.
#[test]
fn file_set_diagnostics_are_announced() {
    let layer = file_layer("[prof]\nops = true\n\n[debug]\npoison_uninit = true\n");
    let line = super::announce_file_diagnostics(&layer, Path::new("/etc/infr/config.toml"))
        .expect("a file that enables diagnostics must announce it");
    assert!(line.contains("/etc/infr/config.toml"), "{line}");
    assert!(line.contains("prof.ops"), "{line}");
    assert!(line.contains("debug.poison_uninit"), "{line}");

    // A file that touches nothing diagnostic says nothing.
    let quiet = file_layer("[kv]\nslots = 2\n");
    assert_eq!(
        super::announce_file_diagnostics(&quiet, Path::new("infr.toml")),
        None
    );
    // Neither does one that sets a diagnostic knob to its DEFAULT.
    let noop = file_layer("[prof]\nops = false\n");
    assert_eq!(
        super::announce_file_diagnostics(&noop, Path::new("infr.toml")),
        None
    );
}

// ── the TOML schema itself ───────────────────────────────────────────────────

/// The file speaks the POSITIVE field names, and the sections nest exactly like the structs (§4).
#[test]
fn toml_sections_mirror_the_struct_paths() {
    let cfg = Config::load_from_layers(&[file_layer(
        "[device]\n\
         dev = \"vulkan1\"\n\
         ctx = \"32k\"\n\
         \n\
         [kv]\n\
         type_k = \"q8_0\"\n\
         \n\
         [kernels.vulkan]\n\
         flash_splits = 2\n\
         gemm_warp = false\n\
         \n\
         [kernels.vulkan.gemv]\n\
         rm = 4\n\
         \n\
         [multi]\n\
         pipeline = [0, 1]\n",
    )]);
    assert_eq!(cfg.device.dev.as_deref(), Some("vulkan1"));
    assert_eq!(cfg.device.ctx, Some(crate::SizeSpec::Bytes(32 * 1024)));
    assert_eq!(cfg.kv.type_k, Some(crate::DType::Q8_0));
    assert_eq!(cfg.kernels.vulkan.flash_splits, Some(2));
    assert!(!cfg.kernels.vulkan.gemm_warp);
    assert_eq!(cfg.kernels.vulkan.gemv.rm, 4);
    assert_eq!(cfg.multi.pipeline.as_deref(), Some(&[0usize, 1][..]));
}

/// `prof.ops` is THE per-op profiling switch, on every backend, and it is reachable three ways.
///
/// Each backend used to have its own: `INFR_PROF2` reached only vulkan, `INFR_PROF_OPS` only the
/// cpu backend, and `INFR_METAL_PROFILE` only metal — so whether
/// `INFR_PROF_OPS=1 infr bench …` profiled anything depended on `--dev`, silently. Any future
/// backend gates on this field (through `infr_core::prof::enabled`, which also ANDs warmup
/// suppression), never on a knob of its own.
#[test]
fn prof_ops_is_the_one_knob_reachable_by_env_set_and_file() {
    let d = Config::default();
    assert!(!d.prof.ops, "diagnostic — off by default");

    // All three layers reach the same field.
    assert!(
        Config::load_from_layers(&[env_layer(&[("INFR_PROF_OPS", "1")])])
            .prof
            .ops
    );
    assert!(
        Config::load_from_layers(&[cli_layer(&["prof.ops=true"])])
            .prof
            .ops
    );
    assert!(
        Config::load_from_layers(&[file_layer("[prof]\nops = true\n")])
            .prof
            .ops
    );
}

/// **Every** `prof.*` knob is reachable by `--set` (and therefore by the TOML file), with the
/// documented spelling. The profiling knobs are the ones people reach for from a shell mid-debug,
/// so a `prof.*` path that only the environment can set is a gap, not a detail.
#[test]
fn every_prof_knob_is_reachable_by_set() {
    let cfg = Config::load_from_layers(&[cli_layer(&[
        "prof.ops=true",
        "prof.op_shapes=true",
        "prof.stages=true",
        "prof.vram=true",
        "prof.diffusion_trace=true",
        "prof.pager_profile=true",
        "prof.out=/tmp/p.json",
        "prof.metal_device_time=counters",
        "prof.metal_debug=true",
    ])]);
    assert!(cfg.prof.ops);
    assert!(cfg.prof.op_shapes);
    assert!(cfg.prof.stages);
    assert!(cfg.prof.vram);
    assert!(cfg.prof.diffusion_trace);
    assert!(cfg.prof.pager_profile);
    assert_eq!(cfg.prof.out.as_deref(), Some(Path::new("/tmp/p.json")));
    assert_eq!(cfg.prof.metal_device_time, MetalDeviceTime::Counters);
    assert!(cfg.prof.metal_debug);
}

/// Metal's device-timing mode is NAMED, not an integer level.
///
/// Its predecessor `INFR_METAL_PROFILE` compared against the exact string literals `"2"` and
/// `"3"`, so `=20` silently meant "profiling on, level unrecognized" rather than "≥ 2" — a footgun
/// the docs had to carry a paragraph about. Named modes remove the class: a value either parses to
/// a mode or does not.
#[test]
fn metal_device_time_is_named_modes_not_a_level() {
    assert_eq!(
        Config::default().prof.metal_device_time,
        MetalDeviceTime::Off
    );

    for (value, want) in [
        ("off", MetalDeviceTime::Off),
        ("flush", MetalDeviceTime::Flush),
        ("counters", MetalDeviceTime::Counters),
        ("COUNTERS", MetalDeviceTime::Counters),
    ] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PROF_METAL_DEVICE_TIME", value)])]);
        assert_eq!(cfg.prof.metal_device_time, want, "{value:?}");
    }

    // The old grammar's trap: a numeric-looking value is not a level. It does not parse to a mode,
    // so it leaves the default rather than turning something half-on.
    for junk in ["2", "3", "20", "banana"] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PROF_METAL_DEVICE_TIME", junk)])]);
        assert_eq!(
            cfg.prof.metal_device_time,
            MetalDeviceTime::Off,
            "{junk:?} must not select a mode"
        );
    }

    // `--set` is strict where the env layer is lenient (the file/`--set` rule for known keys).
    let mut p = PartialConfig::default();
    assert!(p.set_path("prof.metal_device_time", "2").is_err());
}

/// The migrated set, pinned key by key. A slice flips its own entries AND updates this list, so
/// "which knobs have actually moved" is one diff away and a stray flip cannot ride along
/// unnoticed. Every key below must come back clean from the three R3 greps
/// (`docs/config-plan.md` §3) — its read site takes the value from a `Config`.
#[test]
fn migrated_keys_are_exactly_the_landed_slices() {
    /// S2 — `infr-core`'s own knobs: the two `tier::EnvRows` tables, the six `budget` spill knobs,
    /// the pager ring, and the three `fusion` escape hatches.
    const S2: &[&str] = &[
        "INFR_CANVAS_CHUNK_N",
        "INFR_KV_OVERFLOW",
        "INFR_KV_OVERFLOW_RESERVE_MB",
        "INFR_KV_OVERFLOW_VRAM_MB",
        "INFR_MOE_SMALL_M",
        "INFR_NO_FUSE_ADD",
        "INFR_PAGER_RING",
        "INFR_PAGER_RING_SLOTS",
        "INFR_PAGER_PROFILE",
    ];

    /// S3 — `infr-cpu`: the three `kernels.cpu` knobs plus the three diagnostics its interpreter
    /// gates. (`kernels.cpu.reference` is on the same struct but has no env key — it was never a
    /// variable, so it is not in `KEYS`.)
    const S3: &[&str] = &[
        "INFR_CPU_NO_SPINPOOL",
        "INFR_CPU_REPACK_MB",
        "INFR_CPU_SPIN",
        "INFR_MOE_COUNTS_DEBUG",
        "INFR_MOE_COUNTS_DUMP",
    ];

    /// S4 — `infr-llama`'s seam: the whole `kv`, `spec` and `multi` sections, `device.ubatch*`,
    /// `paging.cache` (read ONLY in the seam's placement
    /// binders), the two graph-shape gates, and the seam's own `prof.*` diagnostics.
    ///
    /// NOT here, deliberately: `sampling.*` — the SEAM reads it from `Config` now
    /// (`Sampler::from_cfg`), but `infr-cli`'s model-recommendation bridge
    /// (`set_default_sampling_env` + the DG bench arm) still reads `INFR_TEMP`/`INFR_TOP_K`/
    /// `INFR_TOP_P`/`INFR_SEED`/`INFR_IGNORE_EOS`/`INFR_MAX_NEW` from the environment until S8
    /// deletes it, and `INFR_NO_THINK` is `infr-chat`'s until S7. Likewise `prof.prof`
    /// (`infr-vulkan`'s recorder still reads it) and `kernels.vulkan.{delta_strided, no_replay,
    /// gpu_pos}` (§6.12's two-crate knobs — the llama half moved, S5 takes the Vulkan half).
    const S4: &[&str] = &[
        "INFR_CACHE",
        "INFR_AUTO_PROFILE",
        "INFR_DECODE_CHAIN",
        "INFR_MOE_SIZE_CACHE_BIAS",
        "INFR_PROF_STAGES",
        "INFR_PROF_DIFFUSION_TRACE",
        "INFR_EP_HOST",
        "INFR_EXPERT_PARALLEL",
        "INFR_KV_Q8",
        "INFR_KV_SLOTS",
        "INFR_KV_TYPE_K",
        "INFR_KV_TYPE_V",
        "INFR_MTP",
        "INFR_NO_DYNAMIC_KV",
        "INFR_NO_DELTA_AB_FUSE",
        "INFR_NO_QWEN_HC_DOWN_INJECT",
        "INFR_NO_QWEN_HC_DOWN_PREFETCH",
        "INFR_NO_GATED_RMSNORM",
        "INFR_NO_GPU_ARGMAX",
        "INFR_NO_GPU_DRAFT_PROB",
        "INFR_NO_GPU_EMBED",
        "INFR_NO_GPU_MTP_ACCEPT",
        "INFR_NO_GPU_SAMPLE",
        "INFR_NO_KV_RING",
        "INFR_NO_MTP_CKPT",
        "INFR_NO_MTP_DRAFT_CHAIN",
        "INFR_NO_MTP_PLE_OVERLAP",
        "INFR_NO_MTP_REPRIME",
        "INFR_NO_QKV_FUSE",
        "INFR_PIPELINE",
        "INFR_PIPELINE_HOST",
        "INFR_SPEC_DEBUG",
        "INFR_SPEC_DRAFT",
        "INFR_SPEC_K",
        "INFR_TENSOR_PARALLEL",
        "INFR_TP_HOST",
        "INFR_UBATCH",
        "INFR_VRAM_BUDGET",
        "INFR_VRAM_RESERVE",
        "INFR_UBATCH_PARALLEL",
    ];

    /// S5a — `infr-vulkan`'s CONSTRUCTION-time tier: everything `VulkanBackend::new_with` resolves
    /// once, at device selection / capability probing / allocator setup. The six §5.2 capability
    /// maskers fold into the PROBE (they are NOT `Capabilities` fields and nothing downstream
    /// re-reads them), `device.subgroup_pref` + `device.submit_dispatches` are the last two of the
    /// five loud keys, and `device.dev` reaches `pick_default_device` as a parameter.
    ///
    /// NOT here, deliberately: `paging.stats` (`INFR_PAGER_STATS`) — the Vulkan pager reads it
    /// from `Config` now, and the rest of the pager plumbing landed in S6; and the
    /// whole recorder/adapter/gemm hot-path tier, which is S5b.
    const S5A: &[&str] = &[
        "INFR_CM_8X8",
        "INFR_DEBUG_COOPMAT",
        "INFR_DEV",
        "INFR_NO_COOPMAT",
        "INFR_NO_F16",
        "INFR_NO_I8DOT",
        "INFR_NO_PIPELINE_CACHE",
        "INFR_NO_PUSH_DESC",
        "INFR_NO_VRAM_GUARD",
        "INFR_POISON_UNINIT",
        "INFR_SG",
        "INFR_SUBMIT_DISPATCHES",
        "INFR_PROF_VRAM",
    ];

    /// S5b — `infr-vulkan`'s PER-OP / PER-DISPATCH tier: everything `recorder.rs`, `adapter.rs` and
    /// `gemm.rs` used to re-read inside a lowering or dispatch path. `Recorder` borrows
    /// `&VulkanCfg` off the backend that created it (R6), and the two MEMOIZED families are hoisted
    /// rather than de-memoized into per-call `getenv`s (§10.6): the eleven `kernels.vulkan.gemv.*`
    /// keys (was `OnceLock<GemvKnobs>`) come off the borrowed config, and
    /// `kernels.vulkan.bda_chunk_{elems,bytes}` (was two `AtomicU64` cells) become two `Recorder`
    /// fields resolved at construction.
    ///
    /// This also closes the three §6.12 two-crate knobs (`delta_strided`, `no_replay`, `gpu_pos` —
    /// the `infr-llama` halves moved in S4) and `prof.prof`, which S4 had to leave behind.
    ///
    /// NOT here, deliberately: `paging.stats` (`INFR_PAGER_STATS`) — the pager still
    /// reads the environment until S6; `prof.profile_out` (`infr-prof-rt`) and `debug.chat`
    /// (`infr-chat`) are S7.
    const S5B: &[&str] = &[
        "INFR_BDA_CHUNK_BYTES",
        "INFR_BDA_CHUNK_ELEMS",
        "INFR_BF16_COOPMAT",
        "INFR_DEBUG_BDA_CHUNK",
        "INFR_DEBUG_WIDE_DISPATCH",
        "INFR_DELTA_STRIDED",
        "INFR_DN_CHUNK_SCAN",
        "INFR_F8_COOPMAT",
        "INFR_F8_PREPACK",
        "INFR_FLASH_BM",
        "INFR_FLASH_DEQUANT",
        "INFR_FLASH_MIN_ROWS",
        "INFR_FLASH_SPLITS",
        "INFR_FLASH_STAGE",
        "INFR_FULLBARRIER",
        "INFR_GEMM_DIRECT_A",
        "INFR_GEMM_WIDE_TILE",
        "INFR_GEMV_RM",
        "INFR_GEMV_RM_MAXOUT",
        "INFR_GEMV_RM_MINOUT",
        "INFR_GEMV_SG_MAXOUT",
        "INFR_GEMV_SG_MINOUT",
        "INFR_GEMV_SG_NR",
        "INFR_GEMV_ID_GRID_NR",
        "INFR_GEMV_VARIANT",
        "INFR_I8_COOPMAT",
        "INFR_I8_ROW_SCALE",
        "INFR_KV_COOPMAT_BDA",
        "INFR_KV_INLINE",
        "INFR_MMV_DECODE",
        "INFR_MMV_FUSE_QUANT",
        "INFR_MMV_MW",
        "INFR_MMV_MW_WARPS",
        "INFR_MROWS_ATTN",
        "INFR_NOBARRIER",
        "INFR_NO_ATTN_DECODE",
        "INFR_NO_ATTN_HD",
        "INFR_NO_PLE_SINGLE_PAR",
        "INFR_NO_BM16",
        "INFR_NO_DELTA_STRIDED",
        "INFR_NO_DN_CHUNK",
        "INFR_NO_DN_SPLIT",
        "INFR_NO_F32_MROW",
        "INFR_NO_F32_V4",
        "INFR_NO_FLASH_WARP",
        "INFR_NO_GEMM_WARP",
        "INFR_NO_GEMV_ID_SG",
        "INFR_NO_GEMV_REG",
        "INFR_NO_GEMV_RM",
        "INFR_NO_GEMV_SG",
        "INFR_NO_GPU_POS",
        "INFR_NO_MMQ",
        "INFR_NO_MMQ_FALLBACK",
        "INFR_NO_MMV",
        "INFR_NO_MMV_M4",
        "INFR_NO_MMV_O4",
        "INFR_EXPERT_PREFETCH",
        "INFR_NO_MOE_SM_POOL",
        "INFR_NO_MROW",
        "INFR_NO_MROW16",
        "INFR_NO_MROWS_ATTN",
        "INFR_NO_NC_FA",
        "INFR_NO_PV_WARP",
        "INFR_NO_QK_WARP",
        "INFR_NO_Q8_DECODE_D8",
        "INFR_NO_Q8_DECODE_LS128",
        "INFR_NO_Q8_DECODE_LS256",
        "INFR_NO_Q8_QK_F16",
        "INFR_NO_Q8_PV_F16",
        "INFR_NO_SMALL_BM",
        "INFR_PROF_OPS",
        "INFR_PROF_OP_SHAPES",
        "INFR_TIMELINE_RAW_KERNELS",
        "INFR_TIMELINE_RAW_UNKNOWN",
        "INFR_PV_SPLITS",
        "INFR_SEAM_NO_REPLAY",
    ];

    /// S6 — `infr-metal` (20). The backend is now `INFR_*`-free.
    ///
    /// Metal: `MetalBackend::new_with(cfg)`, and `exec.rs` reads `self.metal()` (a borrow of the
    /// backend's `Config`) at each selector. Fifteen of the twenty are `INFR_METAL_NO_*`
    /// `presence-inv` kill-switches; `INFR_METAL_NODELTA`/`INFR_METAL_NOMOE` are §6.12's
    /// read-both-ways pair collapsed onto ONE positive field each; `INFR_METAL_PROFILE` is the
    /// three-derived-boolean literal grammar (`is_ok()` / `== "2"` / `== "3"`), NOT an int level.
    ///
    /// `INFR_PAGER_STATS` is here at last: S5a moved the Vulkan pager.
    const S6: &[&str] = &[
        "INFR_METAL_LMHEAD_MRV",
        "INFR_METAL_NODELTA",
        "INFR_METAL_NOMOE",
        "INFR_METAL_NO_BF16_CMM",
        "INFR_METAL_NO_BF16_NATIVE",
        "INFR_METAL_NO_BF16_RT",
        "INFR_METAL_NO_CONV1D_PAR",
        "INFR_METAL_NO_DN_GATE_PREP",
        "INFR_METAL_NO_DN_NORM_PREP",
        "INFR_METAL_NO_F16_CMM",
        "INFR_METAL_NO_F16_NATIVE",
        "INFR_METAL_NO_F16_RT",
        "INFR_METAL_NO_F32_CMM",
        "INFR_METAL_NO_F32_NATIVE",
        "INFR_METAL_NO_F32_RT",
        "INFR_METAL_NO_KQUANT_NATIVE",
        "INFR_METAL_NO_Q5K_RT",
        "INFR_METAL_NO_RMSNORM_VEC4",
        "INFR_PROF_METAL_DEVICE_TIME",
        "INFR_PROF_METAL_DEBUG",
        "INFR_PAGER_STATS",
    ];

    /// S7 — the last four crates. `device.ctx` moved to the session-backed chats (`chat/mod.rs`'s
    /// `cfg_ctx`/`cfg_ctx_spec` + the diffusion chat's own copy); `sampling.no_think` and
    /// `debug.chat` to `infr-chat`'s renderer, which now takes the `&Config` its callers own;
    /// `prof.profile_out` is PUSHED into `infr-prof-rt` at startup (its report runs from a C
    /// `atexit` hook with nothing to borrow); `serve.*` moved onto `AppState`.
    ///
    /// NOT here: `INFR_DIFFUSION_VISUAL`, which §6.10 sends to a plain clap flag rather than to
    /// `Config` — it stays in `manifest::NOT_MIGRATED`.
    ///
    /// `INFR_REQUEST_TIMEOUT_SECS` and `INFR_SERVE_STATS_SECS` were never migrated — both were BORN
    /// on `Config`, after the campaign, and their only read site is `infr-server`. A knob with no
    /// legacy `std::env::var` site is still `migrated` (the flag means "the read site takes the
    /// value from a `Config`", which is trivially true), so it has to be listed in some slice or
    /// this test fails. They join the slice that owns their section — `serve.*` is S7's — rather
    /// than growing a ninth, empty-by-construction one for post-campaign additions.
    const S7: &[&str] = &[
        "INFR_API_KEY",
        "INFR_CTX",
        "INFR_DEBUG_CHAT",
        "INFR_STATE_TRACE",
        "INFR_MAX_TOKENS_CAP",
        "INFR_NO_THINK",
        "INFR_PROF_OUT",
        "INFR_REQUEST_TIMEOUT_SECS",
        "INFR_SERVE_STATS_SECS",
    ];

    /// S8 — the CLI's own transitional bridge, and with it the LAST unmigrated knob. The six
    /// `sampling.*` keys had migrated READ sites since S4; what kept them `pending` was
    /// `infr-cli`, which re-published the resolved values into the process environment
    /// (`publish_transitional_env`) so that `apply_model_sampling_defaults` could probe
    /// `std::env::var(..).is_ok()` to decide whether a layer had specified them. S8 threads the
    /// `specified` `PartialConfig` down from `main()` instead, and deletes the publication.
    ///
    /// With this list, EVERY key in `KEYS` is migrated — which is what
    /// `no_infr_env_reads_outside_the_config_layer` enforces against the tree.
    const S8: &[&str] = &[
        "INFR_IGNORE_EOS",
        "INFR_MAX_NEW",
        "INFR_SEED",
        "INFR_TEMP",
        "INFR_TOP_K",
        "INFR_TOP_P",
    ];

    /// Keys added AFTER the migration campaign finished. There is no transitional half for these:
    /// they were born reading `Config` (`docs/config-plan.md` R3), so they are `migrated` from
    /// their first commit and this list exists only to keep the count honest.
    const POST_MIGRATION: &[&str] = &[
        "INFR_GEMV_ID_GROUPED",
        "INFR_EMBEDDING_DEVICE",
        "INFR_EMBEDDING_DEVICE_NAME",
        "INFR_EMBEDDING_THREADS",
        "INFR_SUBGROUP_PORTABLE",
        "INFR_NO_NARROW_F32_GEMV",
        "INFR_AMDVLK_HD256_FLASH",
        "INFR_RAM_BUDGET",
        "INFR_DRAM_CACHE",
        "INFR_DRAM_BYPASS",
        "INFR_HF_ENDPOINT",
        "INFR_LAYER_MAJOR",
        "INFR_PULL_JOBS",
        "INFR_NO_MLA_SG",
        "INFR_NO_Q8_DECODE_CHUNK1024",
        "INFR_Q8_DECODE_REPLAY_CHUNK1024",
        "INFR_NO_Q8_QK_I8",
        "INFR_Q8_KV_WRITE_FUSION",
        "INFR_NO_MOE_LAYER_STREAM",
        "INFR_SYNC_PREFILL_UPLOAD",
        "INFR_PAGER_TRACE",
        "INFR_SHUTDOWN_FILE",
        "INFR_EMBEDDING_RUNNER",
        "INFR_VISION_IDLE_TIMEOUT",
        "INFR_VISION_MAX_TOKENS",
        "INFR_NO_HOST_DMA",
        "INFR_NO_DEDICATED_TRANSFER",
        "INFR_KV_SESSION_CACHE_DIR",
        "INFR_KV_SESSION_IDLE_SECS",
        "INFR_KV_SESSION_CACHE_MAX",
        "INFR_KV_SESSION_CACHE_TTL_HOURS",
    ];

    let mut got: Vec<&str> = KEYS.iter().filter(|k| k.migrated).map(|k| k.env).collect();
    got.sort_unstable();
    let mut want: Vec<&str> = S2
        .iter()
        .chain(S3)
        .chain(S4)
        .chain(S5A)
        .chain(S5B)
        .chain(S6)
        .chain(S7)
        .chain(S8)
        .chain(POST_MIGRATION)
        .copied()
        .collect();
    want.sort_unstable();
    assert_eq!(
        got, want,
        "the manifest's `migrated` set drifted from the slices that landed — flip an entry and \
         list it here in the SAME commit"
    );
}
#[test]
fn resident_expert_layer_selection_survives_configuration_merges() {
    assert!(Config::default().paging.resident_layers.is_empty());
    let cfg = Config::load_from_layers(&[
        file_layer("[paging]\nresident_layers='0-3'\n"),
        cli_layer(&["paging.resident_layers=0-3,12,24-27"]),
    ]);
    assert_eq!(cfg.paging.resident_layers, "0-3,12,24-27");
}

#[test]
fn prefill_hit_first_and_lane_modes_are_mutually_exclusive() {
    let mut cfg = Config::default();
    assert!(cfg.paging.uses_prefill_lanes());
    cfg.paging.prefill_hit_first = true;
    assert!(!cfg.paging.uses_prefill_lanes());
    cfg.paging.moe_layer_stream = false;
    assert!(!cfg.paging.uses_prefill_lanes());
    cfg.paging.prefill_hit_first = false;
    assert!(!cfg.paging.uses_prefill_lanes());
}
