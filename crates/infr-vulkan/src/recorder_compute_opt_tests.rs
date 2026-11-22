use super::*;
use infr_core::backend::{Backend, BufferUsage};
use infr_core::DType;

fn backend() -> VulkanBackend {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    cfg.kernels.vulkan.gemv.id_grid_buffer = Some(true);
    VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
}

fn upload(be: &VulkanBackend, data: &[u8]) -> Box<dyn Buffer> {
    let b = be.alloc(data.len(), BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), data).unwrap();
    b
}

fn read(be: &VulkanBackend, b: &dyn Buffer) -> Vec<u8> {
    let mut data = vec![0; b.len_bytes()];
    be.download(b, &mut data).unwrap();
    data
}

fn probe(be: &VulkanBackend, name: &str, record: impl Fn(&Recorder<'_>)) {
    if std::env::var("MOE4ALL_COMPUTE_PROBE").as_deref() != Ok("1") {
        return;
    }
    let mut samples = Vec::new();
    for _ in 0..1 {
        let rec = be.recorder().unwrap();
        for _ in 0..128 {
            record(&rec);
        }
        rec.finish().unwrap();
    }
    for _ in 0..5 {
        let rec = be.recorder().unwrap();
        for _ in 0..32 {
            record(&rec);
        }
        let start = std::time::Instant::now();
        rec.finish().unwrap();
        samples.push(start.elapsed().as_secs_f64() * 1e6 / 32.0);
    }
    println!("COMPUTE_PROBE {name} us={samples:?}");
}

#[test]
#[ignore = "requires selected Vulkan GPU; optional probe requires performance lease"]
fn low_bit_iq_codebooks_preserve_masks_offsets_and_output_tails() {
    let be = backend();
    for dtype in [DType::Iq1M, DType::Iq2Xxs, DType::Iq2Xs] {
        for (k, n) in [(5120usize, 2305usize), (2304, 5121)] {
            let (experts, used, rows) = (4usize, 3usize, 2usize);
            let bytes = infr_testkit::synth_weight(dtype, k * n * experts, 719);
            let stride = bytes.len() / experts;
            let weight = be.upload_weight_bytes(&bytes).unwrap();
            let address = weight.device_addr().unwrap();
            // Nonzero LUT base, shuffled experts, distinct active masks in the row tail.
            let mut lut = vec![0u64; 2];
            lut.extend([2usize, 0, 3, 1].map(|id| address + (id * stride) as u64));
            let lut = upload(&be, bytemuck::cast_slice(&lut));
            let ids = upload(&be, bytemuck::cast_slice(&[2u32, 1, 3, 0, 3, 2, 5, 2]));
            for per_slot in [false, true] {
                let x: Vec<f32> = (0..rows * if per_slot { used } else { 1 } * k)
                    .map(|i| (i as f32 * 0.017).sin() * 0.2)
                    .collect();
                let x = upload(&be, bytemuck::cast_slice(&x));
                let output = upload(&be, &vec![0xa5; rows * used * n * 4]);
                let push = [
                    k as u32,
                    n as u32,
                    used as u32,
                    2,
                    u32::from(per_slot),
                    rows as u32,
                    address as u32,
                    (address >> 32) as u32,
                    stride as u32,
                    0,
                    1,
                ];
                let (base_name, base_spv) = (
                    crate::linear::native_idm_paged_kernel_name(dtype).unwrap(),
                    crate::gemm::native_idm_paged_build_spv(dtype).unwrap(),
                );
                let baseline = |rec: &Recorder<'_>| {
                    let kernel = rec.kernel(base_name, base_spv, 5, 44);
                    rec.dispatch_wide(
                        kernel,
                        &[
                            SelfBuf::vkb(lut.as_ref()),
                            SelfBuf::vkb(x.as_ref()),
                            SelfBuf::vkb(ids.as_ref()),
                            SelfBuf::vkb(lut.as_ref()),
                            SelfBuf::vkb(output.as_ref()),
                        ],
                        1,
                        bytemuck::cast_slice(&push),
                        (rows * used * n) as u32,
                    );
                };
                let rec = be.recorder().unwrap();
                baseline(&rec);
                rec.finish().unwrap();
                let expected = read(&be, output.as_ref());
                probe(
                    &be,
                    &format!("{dtype:?} {k}x{n} per_slot={per_slot} base"),
                    baseline,
                );
                for nr in [1u32, 2, 4, 8] {
                    let (name, spv) =
                        crate::gemm::native_idm_optimized_spv(dtype, nr, true, true).unwrap();
                    let record = |rec: &Recorder<'_>| {
                        let kernel = rec.kernel(name, spv, 5, 44);
                        rec.dispatch_wide(
                            kernel,
                            &[
                                SelfBuf::vkb(be.expert_grid(dtype).unwrap().as_ref()),
                                SelfBuf::vkb(x.as_ref()),
                                SelfBuf::vkb(ids.as_ref()),
                                SelfBuf::vkb(lut.as_ref()),
                                SelfBuf::vkb(output.as_ref()),
                            ],
                            1,
                            bytemuck::cast_slice(&push),
                            (rows * used * n.div_ceil(nr as usize)) as u32,
                        );
                    };
                    be.upload(output.as_ref(), &vec![0xa5; rows * used * n * 4])
                        .unwrap();
                    let rec = be.recorder().unwrap();
                    record(&rec);
                    rec.finish().unwrap();
                    assert_eq!(
                        read(&be, output.as_ref()),
                        expected,
                        "{dtype:?} {k}x{n} nr={nr} per_slot={per_slot}"
                    );
                    probe(
                        &be,
                        &format!("{dtype:?} {k}x{n} per_slot={per_slot} nr={nr}"),
                        record,
                    );
                }
                be.upload(output.as_ref(), &vec![0xa5; rows * used * n * 4])
                    .unwrap();
                let rec = be.recorder().unwrap();
                rec.linear_native_id_multi_paged(
                    dtype,
                    address,
                    stride as u32,
                    lut.as_ref(),
                    ids.as_ref(),
                    used,
                    2,
                    x.as_ref(),
                    per_slot,
                    output.as_ref(),
                    k,
                    n,
                    rows,
                    0,
                    1,
                );
                rec.finish().unwrap();
                assert_eq!(
                    read(&be, output.as_ref()),
                    expected,
                    "production indexed selection"
                );
                // The contiguous provider shares compute kernels, but carries an expert-byte
                // stride rather than a LUT base. Validate its distinct address contract too.
                let push = [
                    k as u32,
                    n as u32,
                    used as u32,
                    stride as u32,
                    u32::from(per_slot),
                    rows as u32,
                    address as u32,
                    (address >> 32) as u32,
                ];
                let (name, spv) = crate::gemm::native_idm_build_spv(dtype).unwrap();
                let rec = be.recorder().unwrap();
                let kernel = rec.kernel(name, spv, 4, 32);
                rec.dispatch_wide(
                    kernel,
                    &[
                        SelfBuf::vkb(x.as_ref()),
                        SelfBuf::vkb(x.as_ref()),
                        SelfBuf::vkb(ids.as_ref()),
                        SelfBuf::vkb(output.as_ref()),
                    ],
                    1,
                    bytemuck::cast_slice(&push),
                    (rows * used * n) as u32,
                );
                rec.finish().unwrap();
                let contiguous = read(&be, output.as_ref());
                let rec = be.recorder().unwrap();
                rec.linear_native_id_expert_bank(
                    dtype,
                    ExpertWeights::Contiguous {
                        address,
                        stride: stride as u32,
                        offset: 0,
                    },
                    ids.as_ref(),
                    used,
                    x.as_ref(),
                    per_slot,
                    output.as_ref(),
                    k,
                    n,
                    rows,
                    u32::MAX,
                    0,
                );
                rec.finish().unwrap();
                assert_eq!(
                    read(&be, output.as_ref()),
                    contiguous,
                    "production contiguous selection"
                );
            }
        }
    }
}

// A type alias keeps recorder-private buffer conversion in this child module.
type SelfBuf<'a> = Recorder<'a>;
