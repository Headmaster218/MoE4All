//! Opt-in all-hit component attribution. No expert payload is allocated or dereferenced.
//! Runtime-disabled checks are diagnostic controls, never production candidates.
use super::*;

const PROD: u32 = u32::MAX;
const NATIVE: u32 = 512;
const EMPTY: u32 = 256;
const MODES: &[(&str, u32)] = &[
    ("production", PROD),
    ("diagnostic_full", 0),
    ("native_topk", NATIVE),
    ("same_wg_topk", 128),
    ("control_skeleton", 63),
    ("plus_lookup", 61),
    ("plus_checks", 60),
    ("plus_dedup", 56),
    ("plus_lru", 48),
    ("plus_stats", 32),
    ("without_checks", 1),
    ("without_lookup", 2),
    ("without_dedup", 4),
    ("without_lru", 8),
    ("without_stats", 16),
    ("without_publication", 32),
    ("empty", EMPTY),
];

fn word_file(path: &std::path::Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap();
    ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap()
}

fn full_queue(probe: &mut Probe) {
    for pool in 0..2 {
        let base = probe.seed[5][(POOL_BASE + 2 * pool) * 4] as usize;
        let n = probe.slots;
        let records = probe.seed[5][(base + 1) * 4..(base + 1 + n) * 4].to_vec();
        probe.seed[5][(base + 1 + n) * 4..(base + 1 + 2 * n) * 4].copy_from_slice(&records);
        for i in 0..n {
            let at = (base + 1 + i) * 4;
            let old = u64::from(records[i * 4]) | (u64::from(records[i * 4 + 1]) << 32);
            let stamp = pair(old - n as u64);
            probe.seed[5][at..at + 2].copy_from_slice(&stamp);
        }
        probe.seed[5][base * 4 + 1] = (2 * n) as u32;
    }
}

pub(super) fn inputs(be: &VulkanBackend, shape: Shape, frames: usize) -> Box<dyn Buffer> {
    let words = shape.rows * shape.experts;
    let mut all = Vec::with_capacity(frames * words);
    for frame in 0..frames {
        for row in 0..shape.rows {
            let start = (frame * 37 + row * shape.used) % shape.experts;
            for expert in 0..shape.experts {
                let distance = (expert + shape.experts - start) % shape.experts;
                let value = if distance < shape.used {
                    2.0 - distance as f32 / 32.0
                } else {
                    -12.0 - expert as f32 / 1024.0
                };
                all.push(value);
            }
        }
    }
    let b = be.alloc_mapped_arena_bda(all.len() * 4).unwrap().0;
    be.upload(b.as_ref(), bytemuck::cast_slice(&all)).unwrap();
    b
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute(
    be: &VulkanBackend,
    p: &Probe,
    native: ComputeKernel,
    production: ComputeKernel,
    diagnostic: ComputeKernel,
    mode: u32,
    repetitions: usize,
    frames: usize,
    logits: &dyn Buffer,
    queries: &Queries<'_>,
    full_read: bool,
) -> (Raw, f64) {
    for (b, seed) in p.buffers.iter().zip(&p.seed) {
        upload(be, b.as_ref(), seed);
    }
    let rec = be.recorder().unwrap();
    rec.owned_copy_barrier(true, false);
    unsafe {
        be.shared
            .device
            .cmd_reset_query_pool(rec.cmd, queries.pool, 0, 2);
        be.shared.device.cmd_write_timestamp(
            rec.cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            queries.pool,
            0,
        );
    }
    let mut push = p.push;
    push[16] = if mode == PROD { 0 } else { mode };
    push[17] = EXPERTS as u32;
    for i in 0..repetitions {
        if mode == EMPTY {
            continue;
        }
        let mut descriptor = Recorder::vkb_exact(logits);
        descriptor.offset += ((i % frames) * p.shape.rows * p.shape.experts * 4) as u64;
        descriptor.range = (p.shape.rows * p.shape.experts * 4) as u64;
        if mode == NATIVE {
            let pc = [
                p.shape.experts as u32,
                p.shape.used as u32,
                SCALE.to_bits(),
                p.shape.gating,
                1,
                0,
                0,
                0,
                0,
            ];
            rec.dispatch(
                native,
                &[
                    descriptor,
                    descriptor,
                    descriptor,
                    Recorder::vkb_exact(p.buffers[0].as_ref()),
                    Recorder::vkb_exact(p.buffers[10].as_ref()),
                ],
                2,
                bytemuck::cast_slice(&pc),
                p.shape.rows as u32,
            );
        } else {
            let mut buffers = p.bindings(true);
            buffers[9] = descriptor;
            rec.dispatch(
                if mode == PROD { production } else { diagnostic },
                &buffers,
                buffers.len(),
                bytemuck::cast_slice(&push),
                1,
            );
        }
        if i + 1 < repetitions {
            rec.owned_copy_barrier(false, false);
        }
    }
    unsafe {
        be.shared.device.cmd_write_timestamp(
            rec.cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            queries.pool,
            1,
        );
    }
    rec.owned_copy_barrier(false, true);
    rec.finish().unwrap();
    let mut ticks = [0u64; 2];
    unsafe {
        be.shared
            .device
            .get_query_pool_results(
                queries.pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
            .unwrap();
    }
    let mut delta = ticks[1].wrapping_sub(ticks[0]);
    if be.shared.submit_timestamp_valid_bits < 64 {
        delta &= (1u64 << be.shared.submit_timestamp_valid_bits) - 1;
    }
    let us =
        delta as f64 * be.shared.submit_timestamp_period_ns as f64 / 1000.0 / repetitions as f64;
    // Read via one device copy into host-cached Readback memory. Direct CPU reads
    // from large ReBAR metadata can dominate the test's wall time, outside timing.
    let sizes: Vec<_> = p
        .buffers
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if full_read || matches!(i, 0 | 1 | 2 | 3 | 8 | 10) {
                b.len_bytes()
            } else {
                0
            }
        })
        .collect();
    let total: usize = sizes.iter().sum();
    let staging = be
        .alloc(total, infr_core::backend::BufferUsage::Readback)
        .unwrap();
    let dst = Recorder::vkb_exact(staging.as_ref());
    be.one_shot(|cmd| unsafe {
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        be.shared.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[before],
            &[],
            &[],
        );
        let mut at = 0u64;
        for (b, &size) in p.buffers.iter().zip(&sizes) {
            if size == 0 {
                continue;
            }
            let src = Recorder::vkb_exact(b.as_ref());
            be.shared.device.cmd_copy_buffer(
                cmd,
                src.buffer,
                dst.buffer,
                &[vk::BufferCopy::default()
                    .src_offset(src.offset)
                    .dst_offset(dst.offset + at)
                    .size(size as u64)],
            );
            at += size as u64;
        }
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        be.shared.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[after],
            &[],
            &[],
        );
    })
    .unwrap();
    let mut words = vec![0u32; total / 4];
    be.download(staging.as_ref(), bytemuck::cast_slice_mut(&mut words))
        .unwrap();
    let mut at = 0;
    let raw = sizes
        .iter()
        .map(|bytes| {
            let n = bytes / 4;
            let out = words[at..at + n].to_vec();
            at += n;
            out
        })
        .collect();
    (raw, us)
}

fn expected(p: &Probe, reference: &Raw, mode: u32) -> Raw {
    if mode == PROD || mode == 0 || matches!(mode, 1 | 2 | 4) {
        return reference.clone();
    }
    if mode == EMPTY {
        return p.seed.clone();
    }
    let count = p.shape.count();
    if mode == NATIVE || mode == 128 {
        let mut out = p.seed.clone();
        out[0][..count].copy_from_slice(&reference[0][..count]);
        out[10].clone_from(&reference[10]);
        return out;
    }
    let mut out = reference.clone();
    if mode & 8 != 0 {
        out[5].clone_from(&p.seed[5]);
        if mode & 16 == 0 {
            for pool in 0..2 {
                let at = (POOL_BASE + 2 * pool + 1) * 4;
                out[5][at..at + 4].copy_from_slice(&reference[5][at..at + 4]);
            }
            out[5][8..10].copy_from_slice(&reference[5][8..10]);
        }
    } else if mode & 16 != 0 {
        for pool in 0..2 {
            let at = (POOL_BASE + 2 * pool + 1) * 4;
            out[5][at..at + 4].copy_from_slice(&p.seed[5][at..at + 4]);
        }
        out[5][8..10].copy_from_slice(&p.seed[5][8..10]);
    }
    if mode & 32 != 0 {
        for i in [1usize, 2, 3, 8] {
            out[i].clone_from(&p.seed[i]);
        }
        out[0][count..].copy_from_slice(&p.seed[0][count..]);
    }
    out
}

fn check_raw(actual: &Raw, expected: &Raw, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (buffer, (got, want)) in actual.iter().zip(expected).enumerate() {
        if got.is_empty() {
            continue;
        } // Explicit small-output timed sample; full check ran first.
        assert_eq!(got.len(), want.len(), "{context} buffer={buffer}");
        if let Some((word, (a, b))) = got.iter().zip(want).enumerate().find(|(_, (a, b))| a != b) {
            panic!("{context}: buffer={buffer} word={word} got={a:#x} expected={b:#x}");
        }
    }
}

#[test]
#[ignore = "explicit idle GPU and MOE4ALL_OWNER_COST_DIR required; metadata-only diagnostic"]
fn gpu_owned_all_hit_component_cost() {
    let be = backend();
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    assert!(name.contains("7900 XTX"), "wrong measurement GPU: {name}");
    eprintln!("OWNER_COST_DEVICE {name}");
    let dir = std::path::PathBuf::from(std::env::var_os("MOE4ALL_OWNER_COST_DIR").unwrap());
    let native = [
        be.kernel_sg(
            "owner_cost_native_selected_norm",
            crate::gemm::moe_topk_sigmoid_wave32_spv(),
            5,
            36,
            32,
        ),
        be.kernel_sg(
            "owner_cost_native_topk_general",
            crate::gemm::moe_topk_sg_spv(),
            5,
            36,
            32,
        ),
    ];
    let production = [
        crate::gemm::gpu_owned_prepare_topk_fused_overlap_spv(),
        crate::gemm::gpu_owned_prepare_topk_fused_two_row_overlap_spv(),
        crate::gemm::gpu_owned_prepare_topk_fused_many_row_spv(true),
    ];
    let names = [
        "owner_cost_diag_wg64",
        "owner_cost_diag_wg128",
        "owner_cost_diag_wg256",
    ];
    let prodnames = [
        "owner_cost_prod_wg64",
        "owner_cost_prod_wg128",
        "owner_cost_prod_wg256",
    ];
    let shaders: Vec<_> = [1usize, 2, 4]
        .into_iter()
        .enumerate()
        .map(|(i, rows)| {
            let words = word_file(&dir.join(format!("owner-cost-{rows}.spv")));
            (
                be.kernel_sg(
                    prodnames[i],
                    production[i],
                    11,
                    GPU_OWNED_FAST_PUSH_BYTES,
                    32,
                ),
                be.kernel_sg(names[i], &words, 11, GPU_OWNED_FAST_PUSH_BYTES, 32),
            )
        })
        .collect();
    let queries = Queries {
        be: &be,
        pool: unsafe {
            be.shared
                .device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
                .unwrap()
        },
    };
    let quick = std::env::var_os("MOE4ALL_OWNER_COST_QUICK").is_some();
    for (model, experts, used) in [("35b", 256usize, 8usize), ("flash", 512, 10)] {
        for (si, rows) in [1usize, 2, 4].into_iter().enumerate() {
            let shape = Shape {
                experts,
                gating: 0, // qwen35moe and qwen4exp use Softmax + selected-weight renormalization.
                overlap: true,
                ..Shape::new(rows, used)
            };
            let logits = inputs(&be, shape, 16);
            for &(slots, layer, saturated, reps) in if quick {
                &[(4096usize, 47usize, false, 1usize)][..]
            } else {
                &[
                    (4096usize, 0usize, false, 1usize),
                    (4096, 23, false, 1),
                    (4096, 47, false, 1),
                    (4096, 47, false, 512),
                    (4096, 23, true, 1),
                    (16384, 47, false, 1),
                ][..]
            } {
                let mut p = Probe::new_geometry(&be, shape, slots, EXPERTS, layer);
                if saturated {
                    full_queue(&mut p);
                }
                let run = |mode, full_read| {
                    execute(
                        &be,
                        &p,
                        native[usize::from(rows != 1)],
                        shaders[si].0,
                        shaders[si].1,
                        mode,
                        reps,
                        16,
                        logits.as_ref(),
                        &queries,
                        full_read,
                    )
                };
                eprintln!("OWNER_COST_START model={model} rows={rows} slots={slots} layer={layer} saturated={saturated} reps={reps}");
                let (reference, _) = run(PROD, true);
                assert_eq!(
                    reference[3]
                        [shape.ordinal * RESIDENT_JOURNAL_WORDS + RESIDENT_JOURNAL_WORDS - 1],
                    1
                );
                for &(label, mode) in MODES {
                    let (raw, _) = run(mode, true);
                    check_raw(&raw, &expected(&p, &reference, mode), &format!("model={model} rows={rows} slots={slots} layer={layer} saturated={saturated} reps={reps} mode={label}"));
                }
                let mut samples: Vec<Vec<f64>> = vec![Vec::new(); MODES.len()];
                for round in 0..6 {
                    for j in 0..MODES.len() {
                        let i = if round % 2 == 0 {
                            j
                        } else {
                            MODES.len() - 1 - j
                        };
                        let (raw, us) = run(MODES[i].1, false);
                        check_raw(
                            &raw,
                            &expected(&p, &reference, MODES[i].1),
                            &format!("timed model={model} rows={rows} mode={}", MODES[i].0),
                        );
                        samples[i].push(us);
                    }
                }
                for (i, &(mode, _)) in MODES.iter().enumerate() {
                    eprintln!("OWNER_COST {{\"model\":\"{model}\",\"rows\":{rows},\"used\":{used},\"gating\":\"softmax\",\"slots_per_pool\":{slots},\"layer\":{layer},\"queue_full\":{saturated},\"repetitions\":{reps},\"mode\":\"{mode}\",\"samples_us\":{:?},\"raw_validation\":\"full_before_mode;timed_small_outputs_exact\"}}", samples[i]);
                }
            }
        }
    }
}
