use super::*;
use infr_core::DType;

#[test]
fn flash_workspace_matches_recorder_geometry_for_shapes_and_overrides() {
    use crate::recorder::{flash_split_count, FlashStage};
    let mut cfg = infr_core::config::Config::default().kernels.vulkan;
    for rows in [16usize, 24, 64, 70, 128, 256, 512, 1024, 2048, 4096] {
        for heads in [2usize, 24, 40] {
            for hd in [128usize, 256] {
                for kv in [2051usize, 8192, 65536, 150000] {
                    for shared in [32768u32, 49152, 65536] {
                        for warp in [false, true] {
                            cfg.flash_warp = warp;
                            for configured in [None, Some(1), Some(2), Some(8)] {
                                cfg.flash_splits = configured;
                                for safe in [false, true] {
                                    let reg = hd == 256 && warp && rows.is_multiple_of(128) && safe;
                                    let tile = if reg {
                                        if shared >= 128 * crate::FLASH_REG_SHARED_PER_ROW {
                                            128
                                        } else {
                                            64
                                        }
                                    } else if hd == 256 {
                                        16
                                    } else {
                                        64
                                    };
                                    let padded = rows.div_ceil(if reg { 128 } else { 64 })
                                        * if reg { 128 } else { 64 };
                                    let splits = flash_split_count(
                                        configured,
                                        (padded / tile * heads) as u32,
                                        kv,
                                        hd == 256 && kv >= 65536,
                                    ) as usize;
                                    for stage in [
                                        FlashStage::Off,
                                        FlashStage::Stage,
                                        FlashStage::Dequant(DType::Q4_0),
                                    ] {
                                        let got = flash_workspace::bytes(
                                            &cfg,
                                            rows,
                                            kv,
                                            heads,
                                            hd,
                                            shared,
                                            kv >= 65536,
                                            safe,
                                            stage,
                                        );
                                        let want = if hd == 128
                                            && !warp
                                            && splits == 1
                                            && matches!(stage, FlashStage::Off)
                                        {
                                            [4; 3]
                                        } else {
                                            let scalar = splits * padded * heads * 4;
                                            [scalar * hd, scalar, scalar]
                                        };
                                        assert_eq!(
                                            got, want,
                                            "rows={rows} hd={hd} kv={kv} splits={configured:?} warp={warp}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn flash_workspace_short_prefix_saves_seven_of_eight_partials() {
    let cfg = infr_core::config::Config::default().kernels.vulkan;
    for rows in [256usize, 512, 1024, 2048, 4096] {
        let got = flash_workspace::bytes(
            &cfg,
            rows,
            2051,
            24,
            256,
            65536,
            false,
            true,
            crate::recorder::FlashStage::Off,
        );
        let scalars = rows * 24 * 4;
        assert_eq!(got, [scalars * 256, scalars, scalars]);
        assert_eq!(got.iter().sum::<usize>() * 8, 8 * rows * 24 * 258 * 4);
    }
}

#[test]
#[ignore = "requires an explicitly selected idle Vulkan GPU; numeric/canary test, not a benchmark"]
fn exact_flash_workspace_preserves_results_and_buffer_guards_gpu() {
    use crate::recorder::FlashStage;
    for (rows, kv, hd, warp, configured) in [
        (256usize, 512usize, 256usize, true, None),
        (70, 512, 256, true, Some(4)),
        (64, 512, 128, true, Some(8)),
        (128, 512, 128, false, Some(1)),
    ] {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = std::env::var("MOE4ALL_TEST_DEVICE").ok();
        cfg.kernels.vulkan.flash_warp = warp;
        cfg.kernels.vulkan.flash_splits = configured;
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        let be = VulkanBackend::new_with(Arc::new(cfg.clone())).unwrap();
        assert!(be.caps().f16_coopmat());
        let nh = 2;
        let padded = rows.div_ceil(128) * 128;
        let upload = |values: &[half::f16]| {
            let bits = values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let buf = be
                .alloc(std::mem::size_of_val(values), BufferUsage::Activations)
                .unwrap();
            be.upload(buf.as_ref(), bytemuck::cast_slice(&bits))
                .unwrap();
            buf
        };
        let q = upload(&vec![half::f16::from_f32(0.125); padded * nh * hd]);
        let k = upload(&vec![half::f16::from_f32(0.25); kv * hd]);
        let v = upload(
            &(0..kv * hd)
                .map(|i| half::f16::from_f32((i % hd) as f32 / 512.0))
                .collect::<Vec<_>>(),
        );
        let output_bytes = padded * nh * hd * 4;
        let out = be
            .alloc(output_bytes + 256, BufferUsage::Activations)
            .unwrap();
        let sizes = flash_workspace::bytes(
            &cfg.kernels.vulkan,
            rows,
            kv,
            nh,
            hd,
            be.max_shared_memory_bytes(),
            false,
            true,
            FlashStage::Off,
        );
        let scratch = sizes.map(|n| {
            let buf = be.alloc(n + 256, BufferUsage::Activations).unwrap();
            be.upload(buf.as_ref(), &vec![0xa5; n + 256]).unwrap();
            buf
        });
        be.upload(out.as_ref(), &vec![0xa5; output_bytes + 256])
            .unwrap();
        let rec = be.recorder().unwrap();
        if hd == 256 {
            rec.attention_prefill_flash_hd256(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                out.as_ref(),
                scratch[0].as_ref(),
                scratch[1].as_ref(),
                scratch[2].as_ref(),
                rows,
                kv,
                nh,
                1,
                kv - rows,
                false,
                true,
                None,
            );
        } else {
            rec.attention_prefill_flash(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                out.as_ref(),
                scratch[0].as_ref(),
                scratch[1].as_ref(),
                scratch[2].as_ref(),
                rows,
                kv,
                nh,
                1,
                hd,
                kv - rows,
                FlashStage::Off,
                None,
            );
        }
        rec.finish().unwrap();
        let mut actual = vec![0u8; output_bytes + 256];
        be.download(out.as_ref(), &mut actual).unwrap();
        assert!(actual[output_bytes..].iter().all(|&b| b == 0xa5));
        for (i, value) in bytemuck::cast_slice::<u8, f32>(&actual[..rows * nh * hd * 4])
            .iter()
            .enumerate()
        {
            let want = (i % hd) as f32 / 512.0;
            assert!(
                value.is_finite() && (value - want).abs() < 0.002,
                "row={rows} hd={hd} index={i} got={value} want={want}"
            );
        }
        for (buf, n) in scratch.iter().zip(sizes) {
            let mut data = vec![0u8; n + 256];
            be.download(buf.as_ref(), &mut data).unwrap();
            assert!(
                data[n..].iter().all(|&b| b == 0xa5),
                "scratch overflow rows={rows} hd={hd} size={n}"
            );
        }
        println!("device={} rows={rows} hd={hd} splits={configured:?} partial_bytes={sizes:?} numeric/canary passed", be.caps().name);
    }
}
