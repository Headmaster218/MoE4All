//! Expert math must not lose a compute variant when its address provider changes.
use super::*;
use infr_core::{backend::BufferUsage, DType};

#[path = "grouped_expert_contract.rs"]
mod grouped;

fn upload(be: &VulkanBackend, bytes: &[u8]) -> Box<dyn Buffer> {
    let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytes).unwrap();
    b
}
fn read(be: &VulkanBackend, b: &dyn Buffer) -> Vec<u8> {
    let mut bytes = vec![0; b.len_bytes()];
    be.download(b, &mut bytes).unwrap();
    bytes
}
fn backend(buffer: bool, nr: u32) -> VulkanBackend {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select an idle GPU"));
    cfg.kernels.vulkan.gemv.id_grid_buffer = Some(buffer);
    cfg.kernels.vulkan.gemv.id_grid_buffer_nr = Some(nr);
    cfg.kernels.vulkan.gemv.id_grid_nr = nr;
    cfg.kernels.vulkan.gemv.no_id_sg = true;
    cfg.kernels.vulkan.subgroup_portable = std::env::var_os("MOE4ALL_TEST_PORTABLE").is_some();
    VulkanBackend::new_with(Arc::new(cfg)).unwrap()
}

#[test]
#[ignore = "parent serial GPU; direct/indirect expert GEMV, CPU oracle and row masks"]
fn gpu_expert_address_gemv_variants() {
    const GUARD: usize = 64;
    const POISON: u8 = 0x59;
    for buffer in [false, true] {
        for nr in [1, 2, 4, 8] {
            let be = backend(buffer, nr);
            for (dtype, k, n) in [
                (DType::Iq2S, 2560, 640),
                (DType::Iq3S, 2560, 640),
                (DType::Q4K, 2048, 512),
                (DType::Q6K, 512, 2048),
            ] {
                let data = infr_testkit::synth_weight(dtype, 4 * k * n, 519);
                let stride = data.len() / 4;
                let bank = upload(&be, &data);
                let mut shifted = vec![0u8; data.len() + 256];
                for e in 0..4 {
                    shifted[256 + (3 - e) * stride..256 + (4 - e) * stride]
                        .copy_from_slice(&data[e * stride..(e + 1) * stride]);
                }
                let indirect = upload(&be, &shifted);
                let mut lut = vec![0u64; 7];
                for e in 0..4 {
                    lut[2 + e] = indirect.device_addr().unwrap() + (256 + (3 - e) * stride) as u64;
                }
                let lut = upload(&be, bytemuck::cast_slice(&lut));
                let weights = infr_testkit::dequant_oracle(dtype, &data);
                for rows in [1, 2, 4, 8] {
                    let ids_data: Vec<u32> =
                        (0..rows * 3).map(|i| [2, 0, 2, 3, 1][i % 5]).collect();
                    // Extra words are the per-row hit masks used by the indexed provider.
                    let mut ids_words = ids_data.clone();
                    ids_words.extend((0..rows).map(|r| if r % 2 == 0 { 5 } else { 2 }));
                    let ids = upload(&be, bytemuck::cast_slice(&ids_words));
                    for per_slot in [false, true] {
                        let inputs =
                            infr_testkit::gen_f32(rows * if per_slot { 3 * k } else { k }, 13);
                        let x = upload(&be, bytemuck::cast_slice(&inputs));
                        let outs: Vec<_> = (0..3)
                            .map(|_| upload(&be, &vec![POISON; rows * 3 * n * 4 + GUARD]))
                            .collect();
                        let rec = be.recorder().unwrap();
                        rec.linear_native_id_multi(
                            dtype,
                            bank.as_ref(),
                            ids.as_ref(),
                            3,
                            k * n,
                            x.as_ref(),
                            per_slot,
                            outs[0].as_ref(),
                            k,
                            n,
                            rows,
                        );
                        for i in [1, 2] {
                            rec.linear_native_id_multi_paged(
                                dtype,
                                0,
                                0,
                                lut.as_ref(),
                                ids.as_ref(),
                                3,
                                2,
                                x.as_ref(),
                                per_slot,
                                outs[i].as_ref(),
                                k,
                                n,
                                rows,
                                u32::MAX,
                                if i == 2 { 1 } else { 0 },
                            );
                        }
                        rec.finish().unwrap();
                        let native = read(&be, outs[0].as_ref());
                        let paged = read(&be, outs[1].as_ref());
                        let masked = read(&be, outs[2].as_ref());
                        assert_eq!(
                            native, paged,
                            "{dtype:?} rows={rows} per_slot={per_slot} buffer={buffer} nr={nr}"
                        );
                        for (r, ids_row) in ids_data.chunks_exact(3).enumerate() {
                            for (slot, &expert) in ids_row.iter().enumerate() {
                                let off = (r * 3 + slot) * n * 4;
                                let active = (if r % 2 == 0 { 5 } else { 2 }) & (1 << slot) != 0;
                                if active {
                                    assert_eq!(
                                        &masked[off..off + n * 4],
                                        &native[off..off + n * 4]
                                    );
                                } else {
                                    assert!(masked[off..off + n * 4].iter().all(|&v| v == POISON));
                                }
                                for col in [0, n / 2, n - 1] {
                                    let row = if per_slot { r * 3 + slot } else { r };
                                    let woff = (expert as usize * n + col) * k;
                                    let dot: f64 = (0..k)
                                        .map(|j| {
                                            f64::from(inputs[row * k + j])
                                                * f64::from(weights[woff + j])
                                        })
                                        .sum();
                                    let magnitude: f64 = (0..k)
                                        .map(|j| {
                                            (f64::from(inputs[row * k + j])
                                                * f64::from(weights[woff + j]))
                                            .abs()
                                        })
                                        .sum();
                                    let actual = f32::from_le_bytes(
                                        native[off + col * 4..off + col * 4 + 4]
                                            .try_into()
                                            .unwrap(),
                                    );
                                    assert!(
                                        actual.is_finite()
                                            && (f64::from(actual) - dot).abs()
                                                < 2e-4 + 2e-5 * magnitude,
                                        "oracle {dtype:?} rows={rows} col={col}: {actual} vs {dot}"
                                    );
                                }
                            }
                        }
                        assert!(native[rows * 3 * n * 4..].iter().all(|&v| v == POISON));
                        assert!(masked[rows * 3 * n * 4..].iter().all(|&v| v == POISON));
                    }
                }
                for indexed in [false, true] {
                    if let Some((name, _)) =
                        crate::gemm::native_idm_optimized_spv(dtype, nr, buffer, indexed)
                    {
                        let name = if be.portable_subgroups() {
                            crate::gemm::portable_subgroup_spv(name)
                                .expect("portable compute twin")
                                .0
                        } else {
                            name
                        };
                        assert!(
                            be.built_kernel_names().contains(&name),
                            "requested variant was not executed: {name}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "parent serial GPU; expert MMQ wide/narrow, padding and shuffled addresses"]
fn gpu_expert_address_mmq_variants() {
    let be = backend(false, 1);
    for dtype in [DType::Q4K, DType::Q6K] {
        for (k, n) in [(512, 256), (2048, 128), (256, 192)] {
            let bytes = infr_testkit::synth_weight(dtype, 3 * k * n, 471);
            let stride = bytes.len() / 3;
            let bank = upload(&be, &bytes);
            let mut shuffled = vec![0u8; bytes.len() + 256];
            let mut addresses = vec![0u64; 7];
            for e in 0..3 {
                shuffled[256 + (2 - e) * stride..256 + (3 - e) * stride]
                    .copy_from_slice(&bytes[e * stride..(e + 1) * stride]);
            }
            let other = upload(&be, &shuffled);
            for e in 0..3 {
                addresses[e + 2] = other.device_addr().unwrap() + (256 + (2 - e) * stride) as u64;
            }
            let lut = upload(&be, bytemuck::cast_slice(&addresses));
            let weights = infr_testkit::dequant_oracle(dtype, &bytes);
            for counts in [[0u32, 5, 3], [17, 256, 239]] {
                let rows = counts.iter().sum::<u32>() as usize;
                let offsets = [0u32, counts[0], counts[0] + counts[1]];
                let cnt = upload(&be, bytemuck::cast_slice(&counts));
                let offs = upload(&be, bytemuck::cast_slice(&offsets));
                let x = upload(
                    &be,
                    bytemuck::cast_slice(&infr_testkit::gen_f32(rows * k, 27)),
                );
                let qa = upload(&be, &vec![0; (rows + 64) * k]);
                let da = upload(&be, &vec![0; (rows + 64) * k / 16]);
                let sa = upload(&be, &vec![0; (rows + 64) * k / 16]);
                let rec = be.recorder().unwrap();
                rec.quant_q8(x.as_ref(), qa.as_ref(), da.as_ref(), sa.as_ref(), rows, k);
                rec.finish().unwrap();
                let outs: Vec<_> = (0..2)
                    .map(|_| upload(&be, &vec![0x59; (rows * n + 32) * 4]))
                    .collect();
                let sum = (dtype == DType::Q4K).then_some(sa.as_ref());
                let rec = be.recorder().unwrap();
                rec.matmul_mmq_experts(
                    dtype,
                    "address_contract",
                    qa.as_ref(),
                    da.as_ref(),
                    sum,
                    bank.as_ref(),
                    0,
                    k * n,
                    cnt.as_ref(),
                    offs.as_ref(),
                    outs[0].as_ref(),
                    rows,
                    k,
                    n,
                    3,
                    1,
                );
                rec.matmul_mmq_experts_paged(
                    dtype,
                    "address_contract",
                    qa.as_ref(),
                    da.as_ref(),
                    sum,
                    0,
                    0,
                    lut.as_ref(),
                    2,
                    cnt.as_ref(),
                    offs.as_ref(),
                    outs[1].as_ref(),
                    rows,
                    k,
                    n,
                    3,
                    1,
                );
                rec.finish().unwrap();
                let native = read(&be, outs[0].as_ref());
                let paged = read(&be, outs[1].as_ref());
                assert_eq!(native, paged, "{dtype:?} k={k} n={n} rows={rows}");
                assert!(native[rows * n * 4..].iter().all(|&v| v == 0x59));
                let q = read(&be, qa.as_ref());
                let d = read(&be, da.as_ref());
                for e in 0..3 {
                    if counts[e] == 0 {
                        continue;
                    }
                    for row in [offsets[e] as usize, (offsets[e] + counts[e] - 1) as usize] {
                        for col in [0, n / 2, n - 1] {
                            let mut expected = 0.0f64;
                            let mut magnitude = 0.0f64;
                            for j in 0..k {
                                let i = (row * k + j) / 32 * 2;
                                let scale = half::f16::from_le_bytes([d[i], d[i + 1]]).to_f32();
                                let term = f64::from(q[row * k + j] as i8)
                                    * f64::from(scale)
                                    * f64::from(weights[(e * n + col) * k + j]);
                                expected += term;
                                magnitude += term.abs();
                            }
                            let i = (row * n + col) * 4;
                            let actual = f32::from_le_bytes(native[i..i + 4].try_into().unwrap());
                            assert!(
                                actual.is_finite()
                                    && (f64::from(actual) - expected).abs()
                                        < 2e-4 + 2e-5 * magnitude,
                                "MMQ oracle {dtype:?} rows={rows}: {actual} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn gpu_us(be: &VulkanBackend, f: impl Fn(&Recorder<'_>)) -> f64 {
    let device = &be.shared.device;
    let query = unsafe {
        device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )
    }
    .unwrap();
    let period = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    }
    .limits
    .timestamp_period;
    let warm = be.recorder().unwrap();
    for _ in 0..16 {
        f(&warm);
        warm.global_barrier();
    }
    warm.finish().unwrap();
    let mut values = Vec::new();
    for _ in 0..10 {
        let rec = be.recorder().unwrap();
        rec.timestamp_bookend(query, true);
        for _ in 0..8 {
            f(&rec);
            rec.global_barrier();
        }
        rec.timestamp_bookend(query, false);
        rec.finish().unwrap();
        let mut ticks = [0u64; 2];
        unsafe {
            device.get_query_pool_results(
                query,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        values.push((ticks[1] - ticks[0]) as f64 * f64::from(period) / 8000.0);
    }
    unsafe { device.destroy_query_pool(query, None) };
    values[2..].sort_by(f64::total_cmp);
    (values[5] + values[6]) * 0.5
}

#[test]
#[ignore = "parent serial GPU; module-only timestamp comparison against retained shader oracles"]
fn gpu_expert_address_compute_timings() {
    let be = backend(false, 8);
    for dtype in [DType::Iq2S, DType::Iq3S] {
        let (k, n, used) = (2560usize, 640usize, 10usize);
        let bytes = infr_testkit::synth_weight(dtype, 4 * k * n, 71);
        let stride = bytes.len() / 4;
        let w = upload(&be, &bytes);
        for rows in [1usize, 2, 4, 8] {
            let ids = upload(
                &be,
                bytemuck::cast_slice(&(0..rows * used).map(|i| (i % 4) as u32).collect::<Vec<_>>()),
            );
            let x = upload(
                &be,
                bytemuck::cast_slice(&infr_testkit::gen_f32(rows * k, 4)),
            );
            let y = upload(&be, &vec![0u8; rows * used * n * 4]);
            let old = |rec: &Recorder<'_>| {
                let (name, spv) = crate::gemm::native_idm_build_spv(dtype).unwrap();
                let kernel = rec.kernel(name, spv, 4, 32);
                let a = w.device_addr().unwrap();
                let push = [
                    k as u32,
                    n as u32,
                    used as u32,
                    stride as u32,
                    0,
                    rows as u32,
                    a as u32,
                    (a >> 32) as u32,
                ];
                rec.dispatch_wide(
                    kernel,
                    &[
                        Recorder::vkb(x.as_ref()),
                        Recorder::vkb(x.as_ref()),
                        Recorder::vkb(ids.as_ref()),
                        Recorder::vkb(y.as_ref()),
                    ],
                    1,
                    bytemuck::cast_slice(&push),
                    (rows * used * n) as u32,
                );
            };
            let new = |rec: &Recorder<'_>| {
                rec.linear_native_id_multi(
                    dtype,
                    w.as_ref(),
                    ids.as_ref(),
                    used,
                    k * n,
                    x.as_ref(),
                    false,
                    y.as_ref(),
                    k,
                    n,
                    rows,
                )
            };
            // Alternate ABBA to avoid assigning all clock ramp or cache warming to one variant.
            let a = gpu_us(&be, old);
            let b = gpu_us(&be, new);
            let b2 = gpu_us(&be, new);
            let a2 = gpu_us(&be, old);
            eprintln!(
                "EXPERT_GEMV {dtype:?} rows={rows} old_us={:.3} new_us={:.3}",
                (a + a2) * 0.5,
                (b + b2) * 0.5
            );
        }
    }
    for dtype in [DType::Q4K, DType::Q6K] {
        for experts in [4usize, 256] {
            let used = if experts == 4 { 1 } else { 8 };
            for (k, n) in [(2048usize, 512usize), (512, 2048)] {
                let bytes = infr_testkit::synth_weight(dtype, experts * k * n, 77);
                let stride = bytes.len() / experts;
                let w = upload(&be, &bytes);
                let addresses: Vec<u64> = (0..experts)
                    .map(|i| w.device_addr().unwrap() + (i * stride) as u64)
                    .collect();
                let lut = upload(&be, bytemuck::cast_slice(&addresses));
                for rows in [512usize, 1024, 2048, 3072] {
                    let packed = rows * used;
                    let cnt = vec![(packed / experts) as u32; experts];
                    let counts = upload(&be, bytemuck::cast_slice(&cnt));
                    let offsets: Vec<u32> = (0..experts)
                        .map(|i| (i * packed / experts) as u32)
                        .collect();
                    let offs = upload(&be, bytemuck::cast_slice(&offsets));
                    let x = upload(
                        &be,
                        bytemuck::cast_slice(&infr_testkit::gen_f32(packed * k, 5)),
                    );
                    let qa = upload(&be, &vec![0; (packed + 64) * k]);
                    let da = upload(&be, &vec![0; (packed + 64) * k / 16]);
                    let sa = upload(&be, &vec![0; (packed + 64) * k / 16]);
                    let y = upload(&be, &vec![0; packed * n * 4]);
                    let rec = be.recorder().unwrap();
                    rec.quant_q8(x.as_ref(), qa.as_ref(), da.as_ref(), sa.as_ref(), packed, k);
                    rec.finish().unwrap();
                    let sums = (dtype == DType::Q4K).then_some(sa.as_ref());
                    let old = |rec: &Recorder<'_>| {
                        let desc = moe_mmq_desc(dtype).unwrap();
                        let small = rows * used / experts <= MOE_EXPERT_SMALL_TILE_AVG_ROWS;
                        let (name, spv) = if kquant_packed_applies(
                            be.cfg().kernels.vulkan.kquant_packed_decode,
                            be.prefers_kquant_packed_decode(),
                            small,
                            true,
                            false,
                            dtype,
                            k,
                            n,
                        ) {
                            crate::gemm::kquant_packed_kernel(dtype, true, false)
                        } else if small {
                            desc.xpg32
                        } else {
                            desc.xpg
                        };
                        let kern = rec.kernel(name, spv, desc.resident_nb + 1, 28);
                        let push = [0, n as u32, k as u32, 0, 0, 0, 0];
                        let mut bufs = vec![Recorder::vkb(qa.as_ref()), Recorder::vkb(da.as_ref())];
                        if let Some(sa) = sums {
                            bufs.push(Recorder::vkb(sa));
                        }
                        bufs.extend([
                            Recorder::vkb(lut.as_ref()),
                            Recorder::vkb(lut.as_ref()),
                            Recorder::vkb(counts.as_ref()),
                            Recorder::vkb(offs.as_ref()),
                            Recorder::vkb(y.as_ref()),
                        ]);
                        rec.dispatch3(
                            kern,
                            &bufs,
                            1,
                            bytemuck::cast_slice(&push),
                            (rows.div_ceil(if small { 32 } else { 64 }) * (n / 64)) as u32,
                            experts as u32,
                            1,
                        );
                    };
                    let new = |rec: &Recorder<'_>| {
                        rec.matmul_mmq_experts_paged(
                            dtype,
                            "address_bench",
                            qa.as_ref(),
                            da.as_ref(),
                            sums,
                            0,
                            0,
                            lut.as_ref(),
                            0,
                            counts.as_ref(),
                            offs.as_ref(),
                            y.as_ref(),
                            rows,
                            k,
                            n,
                            experts,
                            used,
                        )
                    };
                    if experts == 256 && rows >= 1024 && k == 512 {
                        let native_old = |rec: &Recorder<'_>| {
                            let desc = moe_mmq_desc(dtype).unwrap();
                            let small = rows * used / experts <= MOE_EXPERT_SMALL_TILE_AVG_ROWS;
                            let wide =
                                n.is_multiple_of(128) && (small || k <= MOE_EXPERT_WIDE_BN_MAX_K);
                            let (name, spv) = if wide {
                                let (big, little) = desc.wide.unwrap()[0];
                                if small {
                                    little
                                } else {
                                    big
                                }
                            } else if small {
                                desc.xp32
                            } else {
                                desc.xp
                            };
                            let (name, spv) = if kquant_packed_applies(
                                be.cfg().kernels.vulkan.kquant_packed_decode,
                                be.prefers_kquant_packed_decode(),
                                small,
                                false,
                                wide,
                                dtype,
                                k,
                                n,
                            ) {
                                crate::gemm::kquant_packed_kernel(dtype, false, wide)
                            } else {
                                (name, spv)
                            };
                            let kern = rec.kernel(name, spv, desc.resident_nb, 24);
                            let address = w.device_addr().unwrap();
                            let push = [
                                stride as u32,
                                n as u32,
                                k as u32,
                                0,
                                address as u32,
                                (address >> 32) as u32,
                            ];
                            let mut bufs =
                                vec![Recorder::vkb(qa.as_ref()), Recorder::vkb(da.as_ref())];
                            if let Some(sa) = sums {
                                bufs.push(Recorder::vkb(sa));
                            }
                            bufs.extend([
                                Recorder::vkb(qa.as_ref()),
                                Recorder::vkb(counts.as_ref()),
                                Recorder::vkb(offs.as_ref()),
                                Recorder::vkb(y.as_ref()),
                            ]);
                            rec.dispatch3(
                                kern,
                                &bufs,
                                1,
                                bytemuck::cast_slice(&push),
                                (rows.div_ceil(if small { 32 } else { 64 })
                                    * (n / if wide { 128 } else { 64 }))
                                    as u32,
                                experts as u32,
                                1,
                            );
                        };
                        let native_narrow = |rec: &Recorder<'_>| {
                            let desc = moe_mmq_desc(dtype).unwrap();
                            let small = rows * used / experts <= MOE_EXPERT_SMALL_TILE_AVG_ROWS;
                            let wide = false;
                            let (name, spv) = if wide {
                                let (big, little) = desc.wide.unwrap()[0];
                                if small {
                                    little
                                } else {
                                    big
                                }
                            } else if small {
                                desc.xp32
                            } else {
                                desc.xp
                            };
                            let (name, spv) = if kquant_packed_applies(
                                be.cfg().kernels.vulkan.kquant_packed_decode,
                                be.prefers_kquant_packed_decode(),
                                small,
                                false,
                                wide,
                                dtype,
                                k,
                                n,
                            ) {
                                crate::gemm::kquant_packed_kernel(dtype, false, wide)
                            } else {
                                (name, spv)
                            };
                            let kern = rec.kernel(name, spv, desc.resident_nb, 24);
                            let address = w.device_addr().unwrap();
                            let push = [
                                stride as u32,
                                n as u32,
                                k as u32,
                                0,
                                address as u32,
                                (address >> 32) as u32,
                            ];
                            let mut bufs =
                                vec![Recorder::vkb(qa.as_ref()), Recorder::vkb(da.as_ref())];
                            if let Some(sa) = sums {
                                bufs.push(Recorder::vkb(sa));
                            }
                            bufs.extend([
                                Recorder::vkb(qa.as_ref()),
                                Recorder::vkb(counts.as_ref()),
                                Recorder::vkb(offs.as_ref()),
                                Recorder::vkb(y.as_ref()),
                            ]);
                            rec.dispatch3(
                                kern,
                                &bufs,
                                1,
                                bytemuck::cast_slice(&push),
                                (rows.div_ceil(if small { 32 } else { 64 })
                                    * (n / if wide { 128 } else { 64 }))
                                    as u32,
                                experts as u32,
                                1,
                            );
                        };
                        let a = gpu_us(&be, native_old);
                        let b = gpu_us(&be, native_narrow);
                        let b2 = gpu_us(&be, native_narrow);
                        let a2 = gpu_us(&be, native_old);
                        eprintln!("EXPERT_NATIVE_WIDTH {dtype:?} rows={rows} wide_us={:.3} narrow_us={:.3}",(a+a2)*0.5,(b+b2)*0.5);
                    }
                    let a = gpu_us(&be, old);
                    let b = gpu_us(&be, new);
                    let b2 = gpu_us(&be, new);
                    let a2 = gpu_us(&be, old);
                    eprintln!(
                    "EXPERT_MMQ {dtype:?} experts={experts} used={used} k={k} n={n} rows={rows} old_us={:.3} new_us={:.3}",
                    (a + a2) * 0.5,
                    (b + b2) * 0.5
                );
                }
            }
        }
    }
}

#[test]
#[ignore = "parent serial GPU; actual default native GEMV vs its previous production choices"]
fn gpu_expert_default_native_selection_timings() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select idle GPU"));
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    for dtype in [DType::Iq2S, DType::Iq3S] {
        let (k, n, used) = (2560usize, 640usize, 10usize);
        let data = infr_testkit::synth_weight(dtype, 4 * k * n, 71);
        let stride = data.len() / 4;
        let w = upload(&be, &data);
        for rows in [1usize, 2, 4, 8] {
            let ids = upload(
                &be,
                bytemuck::cast_slice(&(0..rows * used).map(|i| (i % 4) as u32).collect::<Vec<_>>()),
            );
            let x = upload(
                &be,
                bytemuck::cast_slice(&infr_testkit::gen_f32(rows * k, 4)),
            );
            let y = upload(&be, &vec![0u8; rows * used * n * 4]);
            let old = |rec: &Recorder<'_>| {
                let sg = if rows == 1 && rec.fixed_decode_subgroup() {
                    native_id_sg_choice(dtype, k, n, rec.gemv()).and_then(|nr| {
                        crate::gemm::native_idm_sg_build_spv(dtype, nr, rec.sg16())
                            .map(|(name, spv)| (name, spv, nr))
                    })
                } else {
                    None
                };
                let (name, spv, nr) = sg.unwrap_or_else(|| {
                    let (name, spv) = crate::gemm::native_idm_build_spv(dtype).unwrap();
                    (name, spv, 1)
                });
                let kernel = if sg.is_some() {
                    rec.kernel_sg(name, spv, 4, 32, rec.sgp())
                } else {
                    rec.kernel(name, spv, 4, 32)
                };
                let address = w.device_addr().unwrap();
                let push = [
                    k as u32,
                    n as u32,
                    used as u32,
                    stride as u32,
                    0,
                    rows as u32,
                    address as u32,
                    (address >> 32) as u32,
                ];
                rec.dispatch_wide(
                    kernel,
                    &[
                        Recorder::vkb(x.as_ref()),
                        Recorder::vkb(x.as_ref()),
                        Recorder::vkb(ids.as_ref()),
                        Recorder::vkb(y.as_ref()),
                    ],
                    1,
                    bytemuck::cast_slice(&push),
                    (rows * used * n.div_ceil(nr as usize)) as u32,
                );
            };
            let new = |rec: &Recorder<'_>| {
                rec.linear_native_id_multi(
                    dtype,
                    w.as_ref(),
                    ids.as_ref(),
                    used,
                    k * n,
                    x.as_ref(),
                    false,
                    y.as_ref(),
                    k,
                    n,
                    rows,
                )
            };
            let a = gpu_us(&be, old);
            let b = gpu_us(&be, new);
            let b2 = gpu_us(&be, new);
            let a2 = gpu_us(&be, old);
            eprintln!(
                "EXPERT_DEFAULT {dtype:?} rows={rows} old_us={:.3} new_us={:.3}",
                (a + a2) * 0.5,
                (b + b2) * 0.5
            );
        }
    }
}
