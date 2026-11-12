//! Isolated timing and exact-output comparison for externally supplied MMV shaders.
//! This is an explicit GPU experiment; it never changes production kernel selection.
use super::*;
use infr_core::backend::BufferUsage;
use infr_core::{config::Config, DType};

fn selected_device_config() -> Config {
    let resolved = VulkanBackend::cfg_from_env().expect("resolve test device configuration");
    let mut config = Config::default();
    config.device.dev = resolved.device.dev.clone();
    config
}

#[test]
#[ignore = "requires a Vulkan GPU with int8 dot and 256-thread workgroups"]
fn q8_i8_gqa2_replay_matches_one_head_partials() {
    let mut config = Config::default();
    config.device.dev =
        infr_core::config::Config::load_from_layers(&[infr_core::config::env::parse(&|key| {
            std::env::var(key).ok()
        })
        .unwrap()])
        .device
        .dev;
    let be = VulkanBackend::new_with(Arc::new(config)).unwrap();
    if !be.caps().i8_dot
        || be.max_shared_memory_bytes() < 16_384
        || be.shared.max_compute_workgroup_invocations < 256
        || be.shared.max_compute_workgroup_size_x < 256
    {
        eprintln!("skip: device cannot execute the INT8 GQA2 specialization");
        return;
    }
    let old = be.kernel_sg(
        "test_q8_i8_one_head_replay",
        crate::gemm::attn_decode_hd256_q8_i8_c512_dynac_spv(),
        7,
        60,
        32,
    );
    let new = be.kernel_sg(
        "test_q8_i8_gqa2_replay",
        crate::gemm::attn_decode_hd256_q8_i8_gqa2_c512_dynac_spv(),
        7,
        60,
        32,
    );
    for (nh, nkv, cap_rows, depths) in [
        (
            16usize,
            2usize,
            32768usize,
            vec![1usize, 127, 2048, 6145, 32767],
        ),
        (8, 4, 8192, vec![65, 4097, 8191]),
    ] {
        let hd = 256usize;
        let cap = cap_rows * nkv * hd;
        let n_chunks = cap_rows.div_ceil(64);
        let q = be.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
        let k = be.alloc(cap + cap / 16, BufferUsage::KvCache).unwrap();
        let v = be.alloc(cap + cap / 16, BufferUsage::KvCache).unwrap();
        let params = be.alloc(8, BufferUsage::Activations).unwrap();
        let args = be.alloc(16, BufferUsage::Activations).unwrap();
        let out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let pm = be
            .alloc(nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let q_data: Vec<u8> = (0..nh * hd)
            .flat_map(|i| {
                let x = if (i / 32).is_multiple_of(7) {
                    0.0
                } else {
                    ((i * 37 % 1001) as f32 - 500.0) / 251.0
                };
                half::f16::from_f32(x).to_bits().to_le_bytes()
            })
            .collect();
        be.upload(q.as_ref(), &q_data).unwrap();
        let make_kv = |salt: usize| {
            let mut data = vec![0u8; cap + cap / 16];
            for (i, byte) in data[..cap].iter_mut().enumerate() {
                *byte = (i.wrapping_mul(17).wrapping_add(salt) % 255) as u8;
            }
            for (i, scale) in data[cap..].chunks_exact_mut(2).enumerate() {
                scale.copy_from_slice(&(0x2000u16 + ((i * 13 + salt) % 1024) as u16).to_le_bytes());
            }
            data
        };
        be.upload(k.as_ref(), &make_kv(3)).unwrap();
        be.upload(v.as_ref(), &make_kv(19)).unwrap();
        let ka = k.device_addr().unwrap();
        let va = v.device_addr().unwrap();
        let buffers = [
            Recorder::vkb(q.as_ref()),
            Recorder::vkb(k.as_ref()),
            Recorder::vkb(v.as_ref()),
            Recorder::vkb(params.as_ref()),
            Recorder::vkb(pm.as_ref()),
            Recorder::vkb(pl.as_ref()),
            Recorder::vkb(pacc.as_ref()),
        ];
        for depth in depths {
            be.upload(
                params.as_ref(),
                bytemuck::cast_slice(&[(depth - 1) as u32, depth as u32]),
            )
            .unwrap();
            let live_chunk = (depth / 32).clamp(64, 512);
            let live_chunks = depth.div_ceil(live_chunk);
            let push = [
                0,
                nh as u32,
                nkv as u32,
                hd as u32,
                64,
                n_chunks as u32,
                0,
                0,
                cap as u32,
                0,
                0,
                ka as u32,
                (ka >> 32) as u32,
                va as u32,
                (va >> 32) as u32,
            ];
            let run = |kernel, heads: usize| {
                for b in [pm.as_ref(), pl.as_ref(), pacc.as_ref()] {
                    be.upload(b, &vec![0; b.len_bytes()]).unwrap();
                }
                let rec = be.recorder().unwrap();
                rec.dispatch3(
                    kernel,
                    &buffers,
                    3,
                    bytemuck::cast_slice(&push),
                    (heads * live_chunks) as u32,
                    1,
                    1,
                );
                rec.finish().unwrap();
                [pm.as_ref(), pl.as_ref(), pacc.as_ref()]
                    .into_iter()
                    .map(|b| {
                        let mut data = vec![0; b.len_bytes()];
                        be.download(b, &mut data).unwrap();
                        data
                    })
                    .collect::<Vec<_>>()
            };
            let expected = run(old, nh);
            let actual = run(new, nh / 2);
            for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
                assert!(
                    a == b,
                    "partial buffer {i}, nh={nh} nkv={nkv} depth={depth}"
                );
            }
            if be.prefers_q8_qk_i8() {
                let run_full = |paired: bool| {
                    be.upload(out.as_ref(), &vec![0xa5; nh * hd * 4]).unwrap();
                    let rec = be.recorder().unwrap();
                    rec.attn_live_prologue(
                        params.as_ref(),
                        args.as_ref(),
                        if paired { nh / 2 } else { nh },
                        64,
                        512,
                        0,
                    );
                    if paired {
                        rec.attention_kv_split_dynac_at_gqa2(
                            q.as_ref(),
                            k.as_ref(),
                            v.as_ref(),
                            ka,
                            va,
                            out.as_ref(),
                            pm.as_ref(),
                            pl.as_ref(),
                            pacc.as_ref(),
                            params.as_ref(),
                            args.as_ref(),
                            nh,
                            nkv,
                            hd,
                            64,
                            n_chunks,
                            0.0,
                            0,
                            cap,
                        );
                    } else {
                        rec.attention_kv_split_dynac_at(
                            q.as_ref(),
                            k.as_ref(),
                            v.as_ref(),
                            ka,
                            va,
                            out.as_ref(),
                            pm.as_ref(),
                            pl.as_ref(),
                            pacc.as_ref(),
                            params.as_ref(),
                            args.as_ref(),
                            nh,
                            nkv,
                            hd,
                            64,
                            n_chunks,
                            0.0,
                            0,
                            true,
                            false,
                            cap,
                        );
                    }
                    rec.finish().unwrap();
                    let mut data = vec![0u8; nh * hd * 4];
                    be.download(out.as_ref(), &mut data).unwrap();
                    data
                };
                let expected = run_full(false);
                assert!(
                    expected == run_full(true),
                    "combined output, nh={nh} nkv={nkv} depth={depth}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn quant_q8_four_matches_scalar_including_partial_workgroups() {
    check_quant_q8_four(false);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn quant_q8_gather_four_matches_scalar_including_duplicate_rows() {
    check_quant_q8_four(true);
}

fn check_quant_q8_four(gather: bool) {
    let mut config = Config::default();
    config.device.dev =
        infr_core::config::Config::load_from_layers(&[infr_core::config::env::parse(&|key| {
            std::env::var(key).ok()
        })
        .unwrap()])
        .device
        .dev;
    let be = VulkanBackend::new_with(Arc::new(config)).unwrap();
    if be.shared.max_compute_workgroup_invocations < 128
        || be.shared.max_compute_workgroup_size_x < 128
    {
        eprintln!("skip: device does not support 128-invocation workgroups");
        return;
    }
    let (old, new) = if gather {
        (
            be.kernel_sg(
                "test_quant_q8_gather_one",
                crate::gemm::quant_q8_gather_spv(),
                5,
                12,
                32,
            ),
            be.kernel_sg(
                "test_quant_q8_gather_four",
                crate::gemm::quant_q8_gather_four_spv(),
                5,
                12,
                32,
            ),
        )
    } else {
        (
            be.kernel_sg("test_quant_q8_one", crate::gemm::quant_q8_spv(), 4, 12, 32),
            be.kernel_sg(
                "test_quant_q8_four",
                crate::gemm::quant_q8_four_spv(),
                4,
                12,
                32,
            ),
        )
    };
    for (m, k) in [(1usize, 32usize), (3, 96), (33, 4096), (128, 1536)] {
        for seed in [1usize, 7, 23] {
            let input: Vec<f32> = (0..m * k)
                .map(|i| {
                    if (i / 32 + seed).is_multiple_of(13) {
                        0.0
                    } else {
                        (((i.wrapping_mul(37).wrapping_add(seed * 19)) % 1001) as f32 - 500.0)
                            / 73.0
                    }
                })
                .collect();
            let blocks = m * k / 32;
            let a = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(a.as_ref(), bytemuck::cast_slice(&input)).unwrap();
            let ids: Vec<u32> = (0..m).map(|i| ((i / 2 * 7) % m) as u32).collect();
            let indices = be.alloc(m * 4, BufferUsage::Activations).unwrap();
            be.upload(indices.as_ref(), bytemuck::cast_slice(&ids))
                .unwrap();
            let q = be.alloc(m * k + 64, BufferUsage::Activations).unwrap();
            let d = be.alloc(blocks * 2 + 64, BufferUsage::Activations).unwrap();
            let s = be.alloc(blocks * 2 + 64, BufferUsage::Activations).unwrap();
            let mut buffers = vec![Recorder::vkb(a.as_ref())];
            if gather {
                buffers.push(Recorder::vkb(indices.as_ref()));
            }
            buffers.extend([
                Recorder::vkb(q.as_ref()),
                Recorder::vkb(d.as_ref()),
                Recorder::vkb(s.as_ref()),
            ]);
            let push = [m as u32, k as u32, 32];
            let run = |kernel, (gx, gy)| {
                for (buffer, size) in [
                    (q.as_ref(), m * k),
                    (d.as_ref(), blocks * 2),
                    (s.as_ref(), blocks * 2),
                ] {
                    be.upload(buffer, &vec![0xa5; size + 64]).unwrap();
                }
                let rec = be.recorder().unwrap();
                rec.dispatch3(kernel, &buffers, 3, bytemuck::cast_slice(&push), gx, gy, 1);
                rec.finish().unwrap();
                [
                    (q.as_ref(), m * k),
                    (d.as_ref(), blocks * 2),
                    (s.as_ref(), blocks * 2),
                ]
                .into_iter()
                .map(|(buffer, size)| {
                    let mut bytes = vec![0; size + 64];
                    be.download(buffer, &mut bytes).unwrap();
                    assert!(bytes[size..].iter().all(|&v| v == 0xa5));
                    bytes
                })
                .collect::<Vec<_>>()
            };
            let expected = run(old, (blocks as u32, 1));
            assert_eq!(
                expected,
                run(new, (blocks.div_ceil(4) as u32, 1)),
                "m={m} k={k} seed={seed} gather={gather}"
            );
            for (kernel, per_group) in [(old, 1), (new, 4)] {
                let grid =
                    crate::quant_dispatch::quant_dispatch_grid(m, k, per_group, [7, 65535, 1])
                        .unwrap();
                assert_eq!(
                    expected,
                    run(kernel, grid),
                    "2D padded grid m={m} k={k} per_group={per_group} gather={gather}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU with buffer device address support"]
fn q8_dequant_packed_matches_scalar_for_flat_and_segmented_kv() {
    let config = selected_device_config();
    let be = VulkanBackend::new_with(Arc::new(config)).unwrap();
    let make_data = |cap: usize, salt: usize| {
        let mut data = vec![0u8; cap + cap / 32 * 2];
        for (i, v) in data[..cap].iter_mut().enumerate() {
            *v = (i.wrapping_mul(37).wrapping_add(salt) & 255) as u8;
        }
        for (i, s) in data[cap..].chunks_exact_mut(2).enumerate() {
            let scale = match i % 7 {
                0 => 0.0,
                1 => 0.000_001,
                2 => -0.25,
                _ => ((i % 100) as f32 + 1.0) / 64.0,
            };
            s.copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        }
        data
    };
    for n in [32usize, 32_768, 32_771, 524_288] {
        let cap = n.next_multiple_of(64);
        let data = make_data(cap, 0);
        let src = be.alloc(data.len(), BufferUsage::KvCache).unwrap();
        be.upload(src.as_ref(), &data).unwrap();
        let out = be.alloc(n * 2 + 64, BufferUsage::Activations).unwrap();
        be.upload(out.as_ref(), &vec![0xa5; n * 2 + 64]).unwrap();
        let addr = src.device_addr().unwrap();
        let push = [n as u32, cap as u32, addr as u32, (addr >> 32) as u32];
        let scalar = be.kernel(
            "test_q8_dequant_scalar",
            crate::gemm::dequant_q8_f16_spv(),
            2,
            16,
        );
        let rec = be.recorder().unwrap();
        rec.dispatch3(
            scalar,
            &[Recorder::vkb(src.as_ref()), Recorder::vkb(out.as_ref())],
            1,
            bytemuck::cast_slice(&push),
            (n as u32).div_ceil(64),
            1,
            1,
        );
        rec.finish().unwrap();
        let mut expected = vec![0u8; n * 2 + 64];
        be.download(out.as_ref(), &mut expected).unwrap();
        be.upload(out.as_ref(), &vec![0xa5; n * 2 + 64]).unwrap();
        let rec = be.recorder().unwrap();
        rec.dequant_q8_f16(src.as_ref(), out.as_ref(), n, cap);
        rec.finish().unwrap();
        let mut actual = vec![0u8; n * 2 + 64];
        be.download(out.as_ref(), &mut actual).unwrap();
        assert!(actual[n * 2..].iter().all(|x| *x == 0xa5));
        assert_eq!(
            expected.iter().zip(&actual).filter(|(a, b)| a != b).count(),
            0,
            "flat n={n}"
        );
    }
    let shift = 12u32;
    let cap = 1usize << shift;
    let segments: Vec<_> = (0..3)
        .map(|i| {
            let data = make_data(cap, i * 17);
            let b = be.alloc(data.len(), BufferUsage::KvCache).unwrap();
            be.upload(b.as_ref(), &data).unwrap();
            b
        })
        .collect();
    let addresses: Vec<u64> = segments.iter().map(|s| s.device_addr().unwrap()).collect();
    let table = be
        .alloc(addresses.len() * 8, BufferUsage::Activations)
        .unwrap();
    be.upload(table.as_ref(), bytemuck::cast_slice(&addresses))
        .unwrap();
    for n in [cap * 2 + 128, cap * 2 + 131] {
        let out = be.alloc(n * 2 + 64, BufferUsage::Activations).unwrap();
        be.upload(out.as_ref(), &vec![0xa5; n * 2 + 64]).unwrap();
        let push = [n as u32, shift, 0u32, 0u32];
        let scalar = be.kernel(
            "test_q8_dequant_segmented_scalar",
            crate::gemm::dequant_q8_f16_seg_spv(),
            2,
            16,
        );
        let rec = be.recorder().unwrap();
        rec.dispatch3(
            scalar,
            &[Recorder::vkb(table.as_ref()), Recorder::vkb(out.as_ref())],
            1,
            bytemuck::cast_slice(&push),
            (n as u32).div_ceil(64),
            1,
            1,
        );
        rec.finish().unwrap();
        let mut expected = vec![0u8; n * 2 + 64];
        be.download(out.as_ref(), &mut expected).unwrap();
        be.upload(out.as_ref(), &vec![0xa5; n * 2 + 64]).unwrap();
        let rec = be.recorder().unwrap();
        rec.dequant_q8_f16_segmented(table.as_ref(), out.as_ref(), n, shift);
        rec.finish().unwrap();
        let mut actual = vec![0u8; n * 2 + 64];
        be.download(out.as_ref(), &mut actual).unwrap();
        assert!(actual[n * 2..].iter().all(|x| *x == 0xa5));
        assert_eq!(
            expected.iter().zip(&actual).filter(|(a, b)| a != b).count(),
            0,
            "segmented n={n}"
        );
    }
}

fn shader(env_name: &str) -> Vec<u32> {
    let path = std::env::var_os(env_name).expect("supply an explicit SPIR-V path");
    let bytes = std::fs::read(path).expect("read SPIR-V");
    assert_eq!(bytes.len() % 4, 0);
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(words.first().copied(), Some(0x0723_0203));
    words
}

struct Fixture {
    be: VulkanBackend,
    w: Box<dyn Buffer>,
    w_plane: Option<Box<dyn Buffer>>,
    qa: Box<dyn Buffer>,
    dact: Box<dyn Buffer>,
    sact: Box<dyn Buffer>,
    y: Box<dyn Buffer>,
    residual: Option<Box<dyn Buffer>>,
    w_base: usize,
    rows: usize,
    k: usize,
    n: usize,
    group_outs: usize,
}

impl Fixture {
    fn new(dt: DType, rows: usize, k: usize, n: usize, group_outs: usize) -> Self {
        let config = selected_device_config();
        let be = VulkanBackend::new_with(Arc::new(config)).unwrap();
        let (block, bytes) = infr_gguf::block_layout(dt);
        let w_base = std::env::var("MOE4ALL_AB_WBASE_BLOCKS")
            .ok()
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(0)
            * block;
        let mut data = vec![0x33u8; (n * k + w_base) / block * bytes];
        let randomized = std::env::var_os("MOE4ALL_AB_RANDOM_WEIGHTS").is_some()
            || (dt == DType::Q6K && std::env::var_os("MOE4ALL_AB_Q6_PLANES").is_some());
        if randomized {
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = (i.wrapping_mul(37).wrapping_add(i / bytes * 13) & 255) as u8;
            }
        }
        let scale = match dt {
            DType::Q4_0 | DType::Q4K => 0,
            DType::Q6K => bytes - 2,
            _ => unreachable!(),
        };
        for (i, block) in data.chunks_exact_mut(bytes).enumerate() {
            let bits = if randomized {
                0x2000u16 + ((i.wrapping_mul(37) % 0x1c00) as u16)
            } else {
                0x2400
            };
            block[scale..scale + 2].copy_from_slice(&bits.to_le_bytes());
            if dt == DType::Q4K {
                block[2..4].copy_from_slice(&(bits + 17).to_le_bytes());
            }
        }
        let w = be
            .alloc(data.len().next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &data).unwrap();
        let w_plane = if dt == DType::Q6K && std::env::var_os("MOE4ALL_AB_Q6_PLANES").is_some() {
            let blocks = data.len() / 210;
            let mut planar = vec![0; data.len().next_multiple_of(4)];
            for (i, block) in data.chunks_exact(210).enumerate() {
                planar[i * 128..(i + 1) * 128].copy_from_slice(&block[..128]);
                let qh = blocks * 128 + i * 64;
                planar[qh..qh + 64].copy_from_slice(&block[128..192]);
                let scales = blocks * 192 + i * 16;
                planar[scales..scales + 16].copy_from_slice(&block[192..208]);
                let d = blocks * 208 + i * 2;
                planar[d..d + 2].copy_from_slice(&block[208..210]);
            }
            let buffer = be.alloc(planar.len(), BufferUsage::Weights).unwrap();
            be.upload(buffer.as_ref(), &planar).unwrap();
            Some(buffer)
        } else {
            None
        };
        drop(data);
        let qa = be.alloc(k * rows, BufferUsage::Activations).unwrap();
        let dact = be
            .alloc(k * rows / 32 * 2, BufferUsage::Activations)
            .unwrap();
        let sact = be
            .alloc(k * rows / 32 * 2, BufferUsage::Activations)
            .unwrap();
        let y = be
            .alloc(n * rows * 4 + 64, BufferUsage::Activations)
            .unwrap();
        let a: Vec<u8> = (0..k * rows)
            .map(|i| (i.wrapping_mul(17) % 255) as u8)
            .collect();
        let scales: Vec<u8> = (0..k * rows / 32)
            .flat_map(|i| {
                let bits = if randomized {
                    0x2000u16 + ((i.wrapping_mul(53) % 0x1c00) as u16)
                } else {
                    0x2400
                };
                bits.to_le_bytes()
            })
            .collect();
        be.upload(qa.as_ref(), &a).unwrap();
        be.upload(dact.as_ref(), &scales).unwrap();
        be.upload(sact.as_ref(), &scales).unwrap();
        be.upload(y.as_ref(), &vec![0xa5; n * rows * 4 + 64])
            .unwrap();
        let residual = if std::env::var_os("MOE4ALL_AB_RESIDUAL").is_some() {
            assert_eq!(rows, 1);
            let buffer = be.alloc(n * 4, BufferUsage::Activations).unwrap();
            let values: Vec<f32> = (0..n).map(|i| (i as f32 - 31.0) / 37.0).collect();
            be.upload(buffer.as_ref(), bytemuck::cast_slice(&values))
                .unwrap();
            Some(buffer)
        } else {
            None
        };
        Self {
            be,
            w,
            w_plane,
            qa,
            dact,
            sact,
            y,
            residual,
            w_base,
            rows,
            k,
            n,
            group_outs,
        }
    }

    fn run(
        &self,
        kernel: ComputeKernel,
        compact: bool,
        reps: usize,
        group_outs: usize,
        use_planes: bool,
    ) -> f64 {
        let device = &self.be.shared.device;
        let pool = unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }
        .unwrap();
        let r = self.be.recorder().unwrap();
        let weight = if use_planes {
            self.w_plane.as_ref().expect("Q6 planes")
        } else {
            &self.w
        };
        let addr = weight.device_addr().unwrap();
        let push = [
            self.rows as u32,
            self.k as u32,
            self.n as u32,
            self.w_base as u32,
            addr as u32,
            (addr >> 32) as u32,
        ];
        let mut buffers = vec![
            Recorder::vkb(self.qa.as_ref()),
            Recorder::vkb(self.qa.as_ref()),
            Recorder::vkb(self.dact.as_ref()),
            Recorder::vkb(self.sact.as_ref()),
            Recorder::vkb(self.y.as_ref()),
        ];
        if let Some(residual) = self.residual.as_ref() {
            buffers.insert(4, Recorder::vkb(residual.as_ref()));
        }
        let groups = (self.n as u32).div_ceil(group_outs as u32);
        let (gx, gy) = if compact {
            compact_wide_grid(groups)
        } else if groups <= 65535 {
            (groups, 1)
        } else {
            (65535, groups.div_ceil(65535))
        };
        unsafe {
            device.cmd_reset_query_pool(r.cmd, pool, 0, 2);
            device.cmd_write_timestamp(r.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
        }
        for _ in 0..reps {
            r.dispatch3(kernel, &buffers, 1, bytemuck::cast_slice(&push), gx, gy, 1);
        }
        unsafe {
            device.cmd_write_timestamp(r.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
        }
        r.finish().unwrap();
        let mut ticks = [0u64; 2];
        unsafe {
            device
                .get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .unwrap();
            device.destroy_query_pool(pool, None);
        }
        assert!(ticks[1] > ticks[0]);
        (ticks[1] - ticks[0]) as f64 * self.be.shared.submit_timestamp_period_ns as f64
            / 1000.0
            / reps as f64
    }

    fn output(&self) -> Vec<u8> {
        let mut result = vec![0u8; self.n * self.rows * 4 + 64];
        self.be.download(self.y.as_ref(), &mut result).unwrap();
        assert!(
            result[result.len() - 64..].iter().all(|x| *x == 0xa5),
            "output guard changed"
        );
        assert!(
            result[..result.len() - 64]
                .chunks_exact(4)
                .all(|x| f32::from_le_bytes(x.try_into().unwrap()).is_finite()),
            "non-finite output"
        );
        result
    }
}

#[test]
#[ignore = "explicit isolated Vulkan GPU A/B with caller-supplied SPIR-V"]
fn portable_mmv_ab() {
    let mode = std::env::var("MOE4ALL_AB_MODE").expect("set q4_o4, q4_pair, q6_pair, or q6_grid");
    let (dt, k, n, outs) = match mode.as_str() {
        "q4_o4" | "q4_o8" => (DType::Q4_0, 960, 2560, 4),
        "q4_o4_1536" => (DType::Q4_0, 1536, 3072, 4),
        "q4_o8_tail" => (DType::Q4_0, 960, 2563, 4),
        "q4_pair" => (DType::Q4_0, 2048, 2048, 2),
        "q6_pair" | "q6_planes" => (DType::Q6K, 2560, 8192, 2),
        "q4_single" => (DType::Q4_0, 2048, 2048, 2),
        "q4k_single" => (DType::Q4K, 2048, 2048, 2),
        "q6_planes_head" => (DType::Q6K, 2048, 248320, 2),
        "q6_planes_4b_head" => (DType::Q6K, 2560, 151936, 2),
        "q6_grid" => (DType::Q6K, 2048, 248320, 2),
        _ => panic!("unknown mode"),
    };
    let k = std::env::var("MOE4ALL_AB_K")
        .ok()
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(k);
    let n = std::env::var("MOE4ALL_AB_N")
        .ok()
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(n);
    let single = mode.ends_with("_single");
    let old_spv = shader("MOE4ALL_AB_OLD_SPV");
    let new_spv = shader("MOE4ALL_AB_NEW_SPV");
    let new_outs = std::env::var("MOE4ALL_AB_NEW_OUTS")
        .ok()
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(outs);
    for rows in if single
        || std::env::var_os("MOE4ALL_AB_RESIDUAL").is_some()
        || matches!(
            mode.as_str(),
            "q6_grid" | "q6_planes_head" | "q6_planes_4b_head"
        ) {
        vec![1]
    } else {
        vec![1, 2]
    } {
        let f = Fixture::new(dt, rows, k, n, outs);
        let nbind = if f.residual.is_some() { 6 } else { 5 };
        let old = f.be.kernel_sg("portable_ab_old", &old_spv, nbind, 24, 32);
        let new = f.be.kernel_sg("portable_ab_new", &new_spv, nbind, 24, 32);
        let compact = mode == "q6_grid";
        let planes = mode.starts_with("q6_planes");
        let large = matches!(
            mode.as_str(),
            "q6_grid" | "q6_planes_head" | "q6_planes_4b_head"
        );
        let reps = if large { 12 } else { 256 };
        let warm = if large { 4 } else { 128 };
        f.run(old, false, warm, f.group_outs, false);
        let expected = f.output();
        f.run(new, compact, warm, new_outs, planes);
        let got = f.output();
        assert!(
            expected == got,
            "old/new shader output must be bit-identical"
        );
        let warm_until = std::time::Instant::now() + std::time::Duration::from_millis(250);
        while std::time::Instant::now() < warm_until {
            f.run(old, false, warm, f.group_outs, false);
            f.run(new, compact, warm, new_outs, planes);
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..4 {
            a.push(f.run(old, false, reps, f.group_outs, false));
            b.push(f.run(new, compact, reps, new_outs, planes));
            b.push(f.run(new, compact, reps, new_outs, planes));
            a.push(f.run(old, false, reps, f.group_outs, false));
        }
        println!("AB mode={mode} rows={rows} old_us={a:?} new_us={b:?}");
    }
}

#[test]
#[ignore = "explicit isolated Vulkan GPU A/B with caller-supplied Q8 attention SPIR-V"]
fn portable_q8_attention_ab() {
    let old_spv = shader("MOE4ALL_AB_OLD_SPV");
    let new_spv = shader("MOE4ALL_AB_NEW_SPV");
    let config = selected_device_config();
    let be = VulkanBackend::new_with(Arc::new(config)).unwrap();
    let old = be.kernel_sg("portable_q8_ab_old", &old_spv, 6, 60, 32);
    let new = be.kernel_sg("portable_q8_ab_new", &new_spv, 6, 60, 32);
    let device = &be.shared.device;
    let (nh, nkv, hd, chunk) = (16usize, 2usize, 256usize, 512usize);
    for depth in [6144usize, 32768] {
        let cap = depth * nkv * hd;
        let chunks = depth.div_ceil(chunk);
        let mut kv = vec![0u8; cap + cap / 32 * 2];
        for (i, code) in kv[..cap].iter_mut().enumerate() {
            *code = (i.wrapping_mul(17) % 255) as u8;
        }
        for (i, pair) in kv[cap..].chunks_exact_mut(2).enumerate() {
            pair.copy_from_slice(&[(i & 0xff) as u8, 0x24]);
        }
        let q = be.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
        let k = be.alloc(kv.len(), BufferUsage::KvCache).unwrap();
        let v = be.alloc(kv.len(), BufferUsage::KvCache).unwrap();
        let pm = be.alloc(nh * chunks * 4, BufferUsage::Activations).unwrap();
        let pl = be.alloc(nh * chunks * 4, BufferUsage::Activations).unwrap();
        let pacc = be
            .alloc(nh * chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let q_data: Vec<u8> = (0..nh * hd).flat_map(|_| [0, 0x34]).collect();
        be.upload(q.as_ref(), &q_data).unwrap();
        be.upload(k.as_ref(), &kv).unwrap();
        be.upload(v.as_ref(), &kv).unwrap();
        let ka = k.device_addr().unwrap();
        let va = v.device_addr().unwrap();
        let push = [
            depth as u32,
            nh as u32,
            nkv as u32,
            hd as u32,
            chunk as u32,
            chunks as u32,
            0,
            0,
            cap as u32,
            (depth - 1) as u32,
            0,
            ka as u32,
            (ka >> 32) as u32,
            va as u32,
            (va >> 32) as u32,
        ];
        let buffers = [
            Recorder::vkb(q.as_ref()),
            Recorder::vkb(k.as_ref()),
            Recorder::vkb(v.as_ref()),
            Recorder::vkb(pm.as_ref()),
            Recorder::vkb(pl.as_ref()),
            Recorder::vkb(pacc.as_ref()),
        ];
        let run = |kernel: ComputeKernel, reps: usize| {
            let pool = unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
            }
            .unwrap();
            let r = be.recorder().unwrap();
            unsafe {
                device.cmd_reset_query_pool(r.cmd, pool, 0, 2);
                device.cmd_write_timestamp(r.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
            }
            for _ in 0..reps {
                r.dispatch3(
                    kernel,
                    &buffers,
                    3,
                    bytemuck::cast_slice(&push),
                    (nh * chunks) as u32,
                    1,
                    1,
                );
            }
            unsafe {
                device.cmd_write_timestamp(r.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
            }
            r.finish().unwrap();
            let mut ticks = [0u64; 2];
            unsafe {
                device
                    .get_query_pool_results(
                        pool,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .unwrap();
                device.destroy_query_pool(pool, None);
            }
            assert!(ticks[1] > ticks[0]);
            (ticks[1] - ticks[0]) as f64 * be.shared.submit_timestamp_period_ns as f64
                / 1000.0
                / reps as f64
        };
        let read = || {
            [pm.as_ref(), pl.as_ref(), pacc.as_ref()]
                .into_iter()
                .map(|b| {
                    let mut data = vec![0; b.len_bytes()];
                    be.download(b, &mut data).unwrap();
                    data
                })
                .collect::<Vec<_>>()
        };
        let reps = if depth > 10000 { 32 } else { 128 };
        run(old, 8);
        let expected = read();
        run(new, 8);
        let got = read();
        assert!(
            expected == got,
            "Q8 attention old/new outputs must be bit-identical"
        );
        assert!(expected
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()));
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..4 {
            a.push(run(old, reps));
            b.push(run(new, reps));
            b.push(run(new, reps));
            a.push(run(old, reps));
        }
        println!("AB mode=q8_attention depth={depth} old_us={a:?} new_us={b:?}");
    }
}
