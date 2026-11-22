use super::*;
use infr_core::{backend::BufferUsage, DType};

fn backend() -> VulkanBackend {
    let mut c = infr_core::config::Config::default();
    c.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("explicit GPU"));
    c.kernels.vulkan.pipeline_cache_disk = false;
    c.kernels.vulkan.gemv.id_grid_buffer = Some(true);
    VulkanBackend::new_with(Arc::new(c)).unwrap()
}
fn upload(be: &VulkanBackend, data: &[u8]) -> Box<dyn Buffer> {
    let b = be.alloc(data.len(), BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), data).unwrap();
    b
}
fn read(be: &VulkanBackend, b: &dyn Buffer) -> Vec<f32> {
    let mut bytes = vec![0; b.len_bytes()];
    be.download(b, &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
}

fn stable_samples(
    be: &VulkanBackend,
    count: usize,
    record: impl Fn(&Recorder<'_>, usize),
) -> Vec<f64> {
    let warm = std::time::Instant::now();
    while warm.elapsed().as_millis() < 150 {
        gpu_us(be, 256, &record);
    }
    (0..9).map(|_| gpu_us(be, count, &record)).collect()
}

// Two timestamps enclose only recorded GPU work, including dispatch barriers and both split passes.
pub(crate) fn gpu_us(
    be: &VulkanBackend,
    count: usize,
    record: impl Fn(&Recorder<'_>, usize),
) -> f64 {
    let device = &be.shared.device;
    let pool = unsafe {
        device
            .create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
            .unwrap()
    };
    let rec = be.recorder().unwrap();
    unsafe {
        device.cmd_reset_query_pool(rec.cmd, pool, 0, 2);
        device.cmd_write_timestamp(rec.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
    }
    for i in 0..count {
        record(&rec, i);
    }
    unsafe {
        device.cmd_write_timestamp(rec.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
    }
    rec.finish().unwrap();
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
    (ticks[1] - ticks[0]) as f64 * be.shared.submit_timestamp_period_ns as f64
        / 1000.0
        / count as f64
}

#[test]
#[ignore = "selected GPU and performance lease; real one-row six-expert masks"]
fn down_nr_real_shape_masks_and_ab() {
    let be = backend();
    let (k, n, used) = (2304usize, 5120usize, 6usize);
    for dtype in [DType::Iq1M, DType::Iq2Xxs, DType::Iq2Xs] {
        let data = infr_testkit::synth_weight(dtype, k * n * used, 481);
        let stride = data.len() / used;
        let weight = be.upload_weight_bytes(&data).unwrap();
        let address = weight.device_addr().unwrap();
        let mut addresses = vec![0u64; 2];
        addresses.extend((0..used).map(|e| address + (e * stride) as u64));
        let lut = upload(&be, bytemuck::cast_slice(&addresses));
        let ids = upload(&be, bytemuck::cast_slice(&[5u32, 1, 3, 0, 4, 2]));
        let input: Vec<f32> = (0..used * k)
            .map(|i| (i as f32 * 0.013).sin() * 0.15)
            .collect();
        let x = upload(&be, bytemuck::cast_slice(&input));
        let y = upload(&be, &vec![0xa5; used * n * 4]);
        for mask in [0x3fu32, 0x15, 0x2a, 0] {
            let mut reference = Vec::new();
            for nr in [1u32, 4] {
                let (name, spv) =
                    crate::gemm::native_idm_optimized_spv(dtype, nr, true, true).unwrap();
                let record = |rec: &Recorder<'_>, _: usize| {
                    let kernel = rec.kernel(name, spv, 5, 44);
                    rec.dispatch_wide(
                        kernel,
                        &[
                            SelfBuf::vkb(be.expert_grid(dtype).unwrap().as_ref()),
                            SelfBuf::vkb(x.as_ref()),
                            SelfBuf::vkb(ids.as_ref()),
                            SelfBuf::vkb(lut.as_ref()),
                            SelfBuf::vkb(y.as_ref()),
                        ],
                        1,
                        bytemuck::cast_slice(&[
                            k as u32,
                            n as u32,
                            used as u32,
                            2,
                            1,
                            1,
                            address as u32,
                            (address >> 32) as u32,
                            stride as u32,
                            mask,
                            0,
                        ]),
                        (used * n.div_ceil(nr as usize)) as u32,
                    );
                };
                be.upload(y.as_ref(), &vec![0xa5; used * n * 4]).unwrap();
                let rec = be.recorder().unwrap();
                record(&rec, 0);
                rec.finish().unwrap();
                let actual = read(&be, y.as_ref());
                if nr == 1 {
                    reference = actual;
                } else {
                    assert!(
                        actual
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "NR output/mask mismatch {dtype:?} mask={mask}"
                    );
                }
                for slot in 0..used {
                    if mask & (1 << slot) == 0 {
                        assert!(read(&be, y.as_ref())[slot * n..(slot + 1) * n]
                            .iter()
                            .all(|v| v.to_bits() == 0xa5a5a5a5));
                    }
                }
                let samples = stable_samples(&be, 32, record);
                println!("THREE_PROBE down dtype={dtype:?} mask={mask} nr={nr} gpu_us={samples:?}");
            }
        }
        assert_eq!(be.expert_grid_nr_for(dtype, 5120, 2304, 1, false), 1);
        assert_eq!(be.expert_grid_nr_for(dtype, k, n, 2, true), 1);
    }
}
type SelfBuf = Recorder<'static>;

#[test]
#[ignore = "selected GPU and performance lease; F64 oracle plus split and reduce timing"]
fn hc_split_f32_oracle_and_ab() {
    let be = backend();
    for (k, n) in [(20480usize, 24usize), (20480, 4), (8192, 24)] {
        let input: Vec<f32> = (0..k).map(|i| (i as f32 * 0.011).sin() * 0.2).collect();
        let weights: Vec<f32> = (0..k * n)
            .map(|i| (i as f32 * 0.019).cos() * 0.03)
            .collect();
        let w = be
            .upload_weight_bytes(bytemuck::cast_slice(&weights))
            .unwrap();
        let x = upload(&be, bytemuck::cast_slice(&input));
        let y = upload(&be, &vec![0; n * 4]);
        let part = upload(&be, &vec![0; n * 32 * 4]);
        let oracle: Vec<f64> = weights
            .chunks_exact(k)
            .map(|ws| {
                ws.iter()
                    .zip(&input)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum()
            })
            .collect();
        for splits in [1usize, 4, 8, 16] {
            let record = |rec: &Recorder<'_>, _: usize| {
                if splits == 1 {
                    rec.linear_f32(w.as_ref(), x.as_ref(), y.as_ref(), 1, k, n);
                } else {
                    rec.linear_f32_split(
                        w.as_ref(),
                        x.as_ref(),
                        part.as_ref(),
                        y.as_ref(),
                        k,
                        n,
                        splits,
                    );
                }
            };
            let rec = be.recorder().unwrap();
            record(&rec, 0);
            rec.finish().unwrap();
            let got = read(&be, y.as_ref());
            let error = got
                .iter()
                .zip(&oracle)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0f64, f64::max);
            assert!(error < 2e-5, "F32 K={k} N={n} S={splits} error={error}");
            let samples = stable_samples(&be, 64, record);
            println!(
                "THREE_PROBE hc k={k} n={n} splits={splits} max_abs={error:e} gpu_us={samples:?}"
            );
        }
    }
}

#[test]
#[ignore = "selected Vulkan device; actual Linear graph adoption and old-path fallback"]
fn hc_split_actual_graph_adoption() {
    use infr_core::{
        graph::{Graph, Op},
        TensorDesc,
    };
    let (k, n) = (20480usize, 24usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![k], DType::F32));
    let w = g.weight(TensorDesc::new(vec![k * n], DType::F32));
    let y = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst: y,
        m: 1,
        in_f: k as u32,
        out_f: n as u32,
        w_off: 0,
    });
    let input: Vec<f32> = (0..k).map(|i| (i as f32 * 0.011).sin() * 0.2).collect();
    let weight: Vec<f32> = (0..k * n)
        .map(|i| (i as f32 * 0.019).cos() * 0.03)
        .collect();
    let bound = vec![
        (x, bytemuck::cast_slice(&input).to_vec()),
        (w, bytemuck::cast_slice(&weight).to_vec()),
    ];
    let mut reference = Vec::new();
    for enabled in [false, true] {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("selected GPU"));
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        cfg.kernels.vulkan.f32_narrow_split = if enabled { None } else { Some(0) };
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        let got = infr_testkit::run_graph(&be, &g, &bound, y, n);
        assert_eq!(
            be.built_kernel_names().contains(&"linear_f32_split"),
            enabled
        );
        if !enabled {
            reference = got;
        } else {
            assert!(got
                .iter()
                .zip(&reference)
                .all(|(a, b)| (a - b).abs() < 2e-5));
        }
    }
}
