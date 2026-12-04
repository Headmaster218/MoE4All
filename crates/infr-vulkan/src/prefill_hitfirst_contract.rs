//! Compute-only Prefill experiment: real MMQ, compact expert partitions, one submission.
//! All payload stays in VRAM. No fake host-ready wait or copy is inserted between H and M.
use super::*;
use infr_core::decode_spec::block_spec;
use infr_core::{BufferUsage, DType};
use infr_testkit::synth_weight;
use std::time::Instant;

const ROWS: usize = 256;
const EXPERTS: usize = 512;
const USED: usize = 10;
const NE: usize = 2560;
const NFF: usize = 640;
const PAIRS: usize = ROWS * USED;
const PER_EXPERT: usize = PAIRS / EXPERTS;
const GUARD: usize = 256;
// MMQ stages complete tiles before masking invalid output rows.
const PAD_ROWS: usize = 64;
const REPEATS: usize = 4;

fn make(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
    let b = be.alloc(bytes + GUARD, BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), &vec![0xa5; bytes + GUARD]).unwrap();
    b
}

fn upload<T: bytemuck::Pod>(be: &VulkanBackend, values: &[T]) -> Box<dyn Buffer> {
    let b = make(be, std::mem::size_of_val(values));
    be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
    b
}

fn bank_bytes(dtype: DType, seed: u32) -> Vec<u8> {
    bank_bytes_count(dtype, seed, EXPERTS)
}

fn bank_bytes_count(dtype: DType, seed: u32, experts: usize) -> Vec<u8> {
    let spec = block_spec(dtype);
    let stride = NE * NFF / spec.block_elems * spec.block_bytes;
    let pattern_blocks = 64;
    let mut bytes = vec![0u8; stride * experts];
    for e in 0..experts {
        type Patterns = std::collections::HashMap<(DType, u32), Arc<Vec<u8>>>;
        static PATTERNS: std::sync::OnceLock<std::sync::Mutex<Patterns>> =
            std::sync::OnceLock::new();
        let patterns = PATTERNS.get_or_init(Default::default);
        let key = (dtype, seed + e as u32);
        let cached = patterns.lock().unwrap().get(&key).cloned();
        let pattern = cached.unwrap_or_else(|| {
            let pattern = Arc::new(synth_weight(
                dtype,
                spec.block_elems * pattern_blocks,
                key.1,
            ));
            patterns.lock().unwrap().insert(key, pattern.clone());
            pattern
        });
        for chunk in bytes[e * stride..(e + 1) * stride].chunks_mut(pattern.len()) {
            chunk.copy_from_slice(&pattern[..chunk.len()]);
        }
    }
    bytes
}

fn bank(be: &VulkanBackend, dtype: DType, seed: u32, experts: usize) -> Box<dyn Buffer> {
    let bytes = bank_bytes_count(dtype, seed, experts);
    let b = if be.shared.test_aux_compute_family.is_some()
        || be.shared.auxiliary_compute_family.is_some()
    {
        // Raw test arena buffers use the same explicit concurrent families as the imported sources.
        // Static packed weight blocks are intentionally exclusive in the production allocator.
        let (b, _) = be.alloc_arena_bda(bytes.len()).unwrap();
        be.upload(b.as_ref(), &bytes).unwrap();
        b
    } else {
        be.upload_weight_bytes(&bytes).unwrap()
    };
    fn local(b: &VkBuffer) -> bool {
        match &b.backing {
            Backing::BdaSub(block) => local(&block.buf),
            Backing::Vram { spilled, .. } => !spilled,
            Backing::Device { .. } => true,
            Backing::Pooled(a) => a
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            _ => false,
        }
    }
    assert!(
        local(as_vk_buf(b.as_ref()).unwrap()),
        "all weights must be device-local"
    );
    assert!(b.device_addr().is_some());
    b
}

/// Recording-only subrange, not an allocation. Parents and aliases outlive every replay.
fn view(parent: &dyn Buffer, offset: usize, bytes: usize, alignment: usize) -> VkBuffer {
    assert!(offset + bytes <= parent.len_bytes());
    assert_eq!(offset % alignment, 0);
    // SAFETY: Fixture owns the backing until all tapes have drained and been dropped.
    // These aliases are used only to record descriptors, never for host access or allocation.
    let mut b = unsafe { as_vk_buf(parent).unwrap().recording_alias() };
    // Ordinary allocation aliases normally retain WHOLE_SIZE bindings. A sliced recording
    // alias needs a backing extent so vkb() uses its offset/range instead of binding at zero.
    if let Backing::RecordingAlias { backing_len, .. } = &mut b.backing {
        if backing_len.is_none() {
            *backing_len = Some(b.sub_offset + parent.len_bytes());
        }
    }
    b.sub_offset += offset;
    b.size = bytes;
    b.own_addr = parent.device_addr().map(|base| base + offset as u64);
    b
}

struct FixtureShape<'a, const ROWS: usize, const EXPERTS: usize, const USED: usize> {
    be: &'a VulkanBackend,
    dtypes: [DType; 3],
    weights: [Box<dyn Buffer>; 3],
    lut: [Box<dyn Buffer>; 3],
    x: Box<dyn Buffer>,
    ids: Box<dyn Buffer>,
    wts: Box<dyn Buffer>,
    counts: Box<dyn Buffer>,
    offsets: Box<dyn Buffer>,
    fill: Box<dyn Buffer>,
    bucket_rows: Box<dyn Buffer>,
    bucket_wts: Box<dyn Buffer>,
    inv: Box<dyn Buffer>,
    scratch: Vec<Box<dyn Buffer>>,
    dst: Box<dyn Buffer>,
}

type Fixture<'a> = FixtureShape<'a, 256, 512, 10>;

impl<'a, const ROWS: usize, const EXPERTS: usize, const USED: usize>
    FixtureShape<'a, ROWS, EXPERTS, USED>
{
    const PAIRS: usize = ROWS * USED;
    const PER_EXPERT: usize = Self::PAIRS / EXPERTS;
    fn new(be: &'a VulkanBackend, dtypes: [DType; 3]) -> Self {
        let x: Vec<f32> = (0..ROWS * NE)
            .map(|i| ((i * 17 % 113) as f32 - 56.) * 0.0003)
            .collect();
        let ids: Vec<u32> = (0..Self::PAIRS).map(|i| (i % EXPERTS) as u32).collect();
        let wts: Vec<f32> = (0..Self::PAIRS)
            .map(|i| (i % USED + 1) as f32 / 55.)
            .collect();
        let padded = Self::PAIRS.div_ceil(64) * 64 + PAD_ROWS;
        let mut sizes = vec![padded * NE, padded * (NE / 32) * 2, padded * (NE / 32) * 2];
        sizes.extend([padded * NFF * 4, padded * NFF * 4]);
        sizes.extend([
            padded * NFF,
            padded * (NFF / 32) * 2,
            padded * (NFF / 32) * 2,
        ]);
        sizes.push(padded * NE * 4);
        let weights: [Box<dyn Buffer>; 3] =
            std::array::from_fn(|i| bank(be, dtypes[i], 70 + i as u32 * 1000, EXPERTS));
        let lut = std::array::from_fn(|role| {
            let spec = block_spec(dtypes[role]);
            let stride = NE * NFF / spec.block_elems * spec.block_bytes;
            let base = weights[role].device_addr().unwrap();
            upload(
                be,
                &(0..EXPERTS)
                    .map(|e| base + (e * stride) as u64)
                    .collect::<Vec<_>>(),
            )
        });
        Self {
            be,
            dtypes,
            weights,
            lut,
            x: upload(be, &x),
            ids: upload(be, &ids),
            wts: upload(be, &wts),
            counts: make(be, EXPERTS * 4),
            offsets: make(be, EXPERTS * 4),
            fill: make(be, EXPERTS * 4),
            bucket_rows: make(be, Self::PAIRS * 4),
            bucket_wts: make(be, Self::PAIRS * 4),
            inv: make(be, Self::PAIRS * 4),
            scratch: sizes.into_iter().map(|n| make(be, n)).collect(),
            dst: make(be, ROWS * NE * 4),
        }
    }

    fn prefix(&self, r: &Recorder<'_>) {
        r.zero(self.counts.as_ref(), EXPERTS);
        r.zero(self.fill.as_ref(), EXPERTS);
        r.moe_bucket_count(self.ids.as_ref(), self.counts.as_ref(), Self::PAIRS);
        r.moe_bucket_scan(self.counts.as_ref(), self.offsets.as_ref(), EXPERTS);
        r.moe_bucket_scatter(
            self.ids.as_ref(),
            self.wts.as_ref(),
            self.offsets.as_ref(),
            self.fill.as_ref(),
            self.bucket_rows.as_ref(),
            self.bucket_wts.as_ref(),
            self.inv.as_ref(),
            None,
            Self::PAIRS,
            USED,
        );
        r.quant_q8_gather(
            self.x.as_ref(),
            self.bucket_rows.as_ref(),
            self.scratch[0].as_ref(),
            self.scratch[1].as_ref(),
            self.scratch[2].as_ref(),
            Self::PAIRS,
            NE,
        );
    }

    fn chain(
        &self,
        r: &Recorder<'_>,
        first: usize,
        experts: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
    ) {
        if experts == 0 {
            return;
        }
        let pairs = experts * Self::PER_EXPERT;
        let pair_start = first * Self::PER_EXPERT;
        let per_row = [
            NE,
            (NE / 32) * 2,
            (NE / 32) * 2,
            NFF * 4,
            NFF * 4,
            NFF,
            (NFF / 32) * 2,
            (NFF / 32) * 2,
            NE * 4,
        ];
        let alignment = self.be.shared.resident_weight_alignment as usize;
        let v: Vec<_> = self
            .scratch
            .iter()
            .zip(per_row)
            .map(|(b, stride)| {
                view(
                    b.as_ref(),
                    pair_start * stride,
                    (pairs + PAD_ROWS) * stride,
                    alignment,
                )
            })
            .collect();
        // Each expert keeps all its assignments. The used value affects only tile policy;
        // the dispatched expert grid and counts/offsets define the actual matrix work.
        let tile_used = pairs.div_ceil(ROWS).max(1);
        for role in 0..2 {
            let dtype = self.dtypes[role];
            let spec = block_spec(dtype);
            let stride = NE * NFF / spec.block_elems * spec.block_bytes;
            if role == 1 {
                r.suppress_sync(true);
            }
            r.matmul_mmq_experts_paged(
                dtype,
                "split256_gu",
                &v[0],
                &v[1],
                infr_core::tensor::moe_mmq_needs_sact(dtype).then_some(&v[2] as &dyn Buffer),
                self.weights[role].device_addr().unwrap(),
                stride as u32,
                self.lut[role].as_ref(),
                first,
                counts,
                offsets,
                &v[3 + role],
                ROWS,
                NE,
                NFF,
                experts,
                tile_used,
            );
            if role == 1 {
                r.suppress_sync(false);
            }
        }
        assert!(r.can_silu_quant_q8(pairs, NFF));
        r.silu_mul_quant_q8(&v[3], Some(&v[4]), &v[5], &v[6], &v[7], pairs, NFF, None);
        let dtype = self.dtypes[2];
        let spec = block_spec(dtype);
        let stride = NE * NFF / spec.block_elems * spec.block_bytes;
        r.matmul_mmq_experts_paged(
            dtype,
            "split256_down",
            &v[5],
            &v[6],
            infr_core::tensor::moe_mmq_needs_sact(dtype).then_some(&v[7] as &dyn Buffer),
            self.weights[2].device_addr().unwrap(),
            stride as u32,
            self.lut[2].as_ref(),
            first,
            counts,
            offsets,
            &v[8],
            ROWS,
            NFF,
            NE,
            experts,
            tile_used,
        );
    }

    fn reduce(&self, r: &Recorder<'_>) {
        r.moe_scatter_reduce(
            self.scratch[8].as_ref(),
            self.bucket_wts.as_ref(),
            self.inv.as_ref(),
            self.dst.as_ref(),
            ROWS,
            NE,
            USED,
            false,
        );
    }

    fn check_guard(&self) {
        for b in self.scratch.iter().chain([
            &self.counts,
            &self.offsets,
            &self.fill,
            &self.bucket_rows,
            &self.bucket_wts,
            &self.inv,
            &self.dst,
        ]) {
            let mut bytes = vec![0; b.len_bytes()];
            self.be.download(b.as_ref(), &mut bytes).unwrap();
            assert!(bytes[bytes.len() - GUARD..].iter().all(|&v| v == 0xa5));
        }
    }

    fn output(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; ROWS * NE * 4];
        self.be.download(self.dst.as_ref(), &mut bytes).unwrap();
        bytes
    }
}

fn median(x: &mut [f64]) -> f64 {
    x.sort_by(f64::total_cmp);
    (x[(x.len() - 1) / 2] + x[x.len() / 2]) * 0.5
}

#[test]
#[ignore = "explicit idle GPU; 256-token original-shape MMQ split, synthetic weights fully in VRAM"]
fn prefill_hitfirst_256_compact_compute() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select an idle GPU"));
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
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
    for dtypes in [[DType::Q4K; 3], [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]] {
        let fixture = Fixture::new(&be, dtypes);
        for hit_experts in [0, 64, 128, 256, 384, 448, 512] {
            let first = hit_experts;
            let last = EXPERTS - first;
            let count_h = upload(&be, &vec![PER_EXPERT as u32; first.max(1)]);
            let offset_h = upload(
                &be,
                &(0..first.max(1))
                    .map(|i| (i * PER_EXPERT) as u32)
                    .collect::<Vec<_>>(),
            );
            let count_m = upload(&be, &vec![PER_EXPERT as u32; last.max(1)]);
            let offset_m = upload(
                &be,
                &(0..last.max(1))
                    .map(|i| (i * PER_EXPERT) as u32)
                    .collect::<Vec<_>>(),
            );
            let tapes: Vec<_> = [false, true]
                .into_iter()
                .map(|split| {
                    let r = be.recorder_persistent().unwrap();
                    r.seed_barrier();
                    unsafe {
                        device.cmd_reset_query_pool(r.cmd, query, 0, 2);
                        device.cmd_write_timestamp(
                            r.cmd,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            query,
                            0,
                        );
                    }
                    for _ in 0..REPEATS {
                        fixture.prefix(&r);
                        if split {
                            fixture.chain(&r, 0, first, count_h.as_ref(), offset_h.as_ref());
                            fixture.chain(&r, first, last, count_m.as_ref(), offset_m.as_ref());
                        } else {
                            fixture.chain(
                                &r,
                                0,
                                EXPERTS,
                                fixture.counts.as_ref(),
                                fixture.offsets.as_ref(),
                            );
                        }
                        fixture.reduce(&r);
                    }
                    unsafe {
                        device.cmd_write_timestamp(
                            r.cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            query,
                            1,
                        );
                    }
                    r.publish_host_reads();
                    r.finish_record().unwrap()
                })
                .collect();
            assert!(
                tapes.iter().all(|tape| tape.segments.len() == 1),
                "no host split is permitted"
            );
            // Independent candidate replay on poisoned intermediates, before timing.
            tapes[0].replay().unwrap();
            let reference = fixture.output();
            assert!(bytemuck::cast_slice::<u8, f32>(&reference)
                .iter()
                .all(|v| v.is_finite()));
            assert!(bytemuck::cast_slice::<u8, f32>(&reference)
                .iter()
                .any(|v| v.abs() > 1e-9));
            for b in &fixture.scratch {
                be.upload(b.as_ref(), &vec![0xa5; b.len_bytes()]).unwrap();
            }
            tapes[1].replay().unwrap();
            let actual = fixture.output();
            let max_abs = bytemuck::cast_slice::<u8, f32>(&reference)
                .iter()
                .zip(bytemuck::cast_slice::<u8, f32>(&actual))
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                actual == reference,
                "split changed output: {dtypes:?} H={first}, max_abs={max_abs}"
            );
            fixture.check_guard();
            let warm = Instant::now();
            while warm.elapsed().as_millis() < 180 {
                for tape in &tapes {
                    tape.replay().unwrap();
                }
            }
            let mut times = [Vec::new(), Vec::new()];
            for _ in 0..6 {
                for side in [0, 1, 1, 0] {
                    tapes[side].replay().unwrap();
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
                    times[side].push(
                        (ticks[1] - ticks[0]) as f64 * be.shared.submit_timestamp_period_ns as f64
                            / 1000.
                            / REPEATS as f64,
                    );
                }
            }
            let base = median(&mut times[0]);
            let split = median(&mut times[1]);
            println!("PREFILL_SPLIT256 dtypes={dtypes:?} rows={ROWS} experts={EXPERTS} topk={USED} hit_experts={first} miss_experts={last} baseline_us={base} split_us={split} delta_us={} delta_pct={} max_abs={max_abs} repeats={REPEATS} samples=12 compact=true mid_cpu_sync=false transfer=false full_chain=true order=ABBA baseline_samples={:?} split_samples={:?}", split-base, 100.*(split/base-1.), times[0], times[1]);
            fixture.check_guard();
            drop(tapes);
        }
    }
    unsafe {
        device.destroy_query_pool(query, None);
    }
}

/// Existing exact top-k implementations, not an approximate selection algorithm.
/// The current parallel radix path uses four histogram/select pairs plus collect per lane.
#[test]
#[ignore = "explicit idle GPU; compare exact QSA top-k launch policy at 30K/150K"]
fn qsa_topk_decode_launch_policy() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select an idle GPU"));
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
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
    for blocks in [7680usize, 38400] {
        // The existing batched shader describes causal rows. Within ratio=4 these two
        // rows share exactly the same visible block count. Arbitrary independent lengths
        // require explicit per-lane visibility metadata before extending the runtime.
        for lanes in [1usize, 2, 4, 8] {
            let mut random = 177u32;
            let values: Vec<f32> = (0..blocks * lanes)
                .map(|_| {
                    random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                    (random >> 8) as f32 * (1. / 8388608.) - 1.
                })
                .collect();
            let scores = upload(&be, &values);
            let work = make(&be, QSA_TOPK_PARALLEL_WORK_BYTES);
            let outputs: Vec<_> = (0..3).map(|_| make(&be, lanes * 512 * 4)).collect();
            let score_views: Vec<_> = (0..lanes)
                .map(|row| {
                    view(
                        scores.as_ref(),
                        row * blocks * 4,
                        blocks * 4,
                        be.shared.resident_weight_alignment as usize,
                    )
                })
                .collect();
            let tapes: Vec<_> = (0..3)
                .map(|arm| {
                    let r = be.recorder_persistent().unwrap();
                    r.seed_barrier();
                    unsafe {
                        device.cmd_reset_query_pool(r.cmd, query, 0, 2);
                        device.cmd_write_timestamp(
                            r.cmd,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            query,
                            0,
                        );
                    }
                    for _ in 0..32 {
                        if arm == 2 {
                            if lanes >= 2 {
                                r.qsa_indexer_topk_rows(
                                    scores.as_ref(),
                                    outputs[arm].as_ref(),
                                    blocks as u32,
                                    512,
                                    &vec![blocks as u32; lanes],
                                );
                            } else {
                                r.qsa_indexer_topk(
                                    scores.as_ref(),
                                    None,
                                    outputs[arm].as_ref(),
                                    blocks as u32,
                                    512,
                                    lanes as u32,
                                    (blocks * 4 + lanes) as u32,
                                    4,
                                    0,
                                    true,
                                );
                            }
                        } else {
                            for (row, score) in score_views.iter().enumerate() {
                                r.qsa_indexer_topk(
                                    score,
                                    (arm == 0).then_some(work.as_ref()),
                                    outputs[arm].as_ref(),
                                    blocks as u32,
                                    512,
                                    1,
                                    (blocks * 4) as u32,
                                    4,
                                    row * 512 * 4,
                                    true,
                                );
                            }
                        }
                    }
                    unsafe {
                        device.cmd_write_timestamp(
                            r.cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            query,
                            1,
                        );
                    }
                    r.publish_host_reads();
                    r.finish_record().unwrap()
                })
                .collect();
            let mut reference = Vec::new();
            for row in 0..lanes {
                let mut indices: Vec<u32> = (0..blocks as u32).collect();
                indices.sort_unstable_by(|&a, &b| {
                    values[row * blocks + b as usize]
                        .total_cmp(&values[row * blocks + a as usize])
                        .then(a.cmp(&b))
                });
                indices.truncate(512);
                indices.sort_unstable();
                reference.extend(indices);
            }
            for (arm, tape) in tapes.iter().enumerate() {
                tape.replay().unwrap();
                let mut got = vec![0u32; lanes * 512];
                be.download(outputs[arm].as_ref(), bytemuck::cast_slice_mut(&mut got))
                    .unwrap();
                assert_eq!(
                    got, reference,
                    "QSA exact topk blocks={blocks} lanes={lanes} arm={arm}"
                );
            }
            for candidate in [1usize, 2] {
                let warm = Instant::now();
                while warm.elapsed().as_millis() < 120 {
                    tapes[0].replay().unwrap();
                    tapes[candidate].replay().unwrap();
                }
                let mut times = [Vec::new(), Vec::new()];
                for _ in 0..6 {
                    for side in [0, 1, 1, 0] {
                        tapes[if side == 0 { 0 } else { candidate }]
                            .replay()
                            .unwrap();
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
                        times[side].push(
                            (ticks[1] - ticks[0]) as f64
                                * be.shared.submit_timestamp_period_ns as f64
                                / 1000.
                                / 32.,
                        );
                    }
                }
                let base = median(&mut times[0]);
                let other = median(&mut times[1]);
                println!("QSA_TOPK_POLICY blocks={blocks} lanes={lanes} candidate={candidate} baseline_us={base} candidate_us={other} delta_us={} delta_pct={} exact=true order=ABBA",other-base,100.*(other/base-1.));
            }
            drop(tapes);
        }
    }
    unsafe {
        device.destroy_query_pool(query, None);
    }
}

#[test]
#[ignore = "explicit idle GPU; multirow HC numerical and paired timing qualification"]
fn hc_up_mix_multirow_contract() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let bytes = synth_weight(DType::Q8_0, 320 * 10240, 928);
    let w = be.upload_weight_bytes(&bytes).unwrap();
    for rows in [1usize, 2, 3, 4, 8] {
        let low = upload(
            &be,
            &(0..rows * 320)
                .map(|i| ((i * 17 % 97) as f32 - 48.) * 0.0002)
                .collect::<Vec<_>>(),
        );
        let x = upload(
            &be,
            &(0..rows * 10240)
                .map(|i| ((i * 7 % 103) as f32 - 51.) * 0.001)
                .collect::<Vec<_>>(),
        );
        let gate = make(&be, rows * 10240 * 4);
        let dst = [make(&be, rows * 2560 * 4), make(&be, rows * 2560 * 4)];
        let mut tapes = Vec::new();
        for (arm, destination) in dst.iter().enumerate() {
            let rec = be.recorder_persistent().unwrap();
            rec.seed_barrier();
            for _ in 0..128 {
                if arm == 0 {
                    if rows == 1 {
                        rec.linear_native(
                            DType::Q8_0,
                            w.as_ref(),
                            0,
                            low.as_ref(),
                            gate.as_ref(),
                            rows,
                            320,
                            10240,
                        );
                    } else {
                        rec.linear_native_mrow(
                            DType::Q8_0,
                            w.as_ref(),
                            0,
                            low.as_ref(),
                            gate.as_ref(),
                            rows,
                            320,
                            10240,
                        );
                    }
                    rec.qwen_hc_mix(
                        x.as_ref(),
                        gate.as_ref(),
                        destination.as_ref(),
                        rows as u32,
                        4,
                        2560,
                    );
                } else {
                    rec.qwen_hc_up_mix_rows(
                        low.as_ref(),
                        w.as_ref(),
                        x.as_ref(),
                        destination.as_ref(),
                        rows,
                        (320, 2560),
                    );
                }
            }
            rec.publish_host_reads();
            tapes.push(rec.finish_record().unwrap());
        }
        let mut values = [vec![0f32; rows * 2560], vec![0f32; rows * 2560]];
        for arm in 0..2 {
            tapes[arm].replay().unwrap();
            be.download(
                dst[arm].as_ref(),
                bytemuck::cast_slice_mut(&mut values[arm]),
            )
            .unwrap();
        }
        let err = values[0]
            .iter()
            .zip(&values[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-7, "HC rows={rows} error={err}");
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..6 {
            for arm in [0, 1, 1, 0] {
                let start = Instant::now();
                tapes[arm].replay().unwrap();
                times[arm].push(start.elapsed().as_secs_f64() * 1e6 / 128.);
            }
        }
        let a = median(&mut times[0]);
        let b = median(&mut times[1]);
        println!(
            "HC_BATCH rows={rows} base_us={a} fused_us={b} delta_us={} max_abs={err}",
            b - a
        );
    }
}

#[test]
#[ignore = "explicit idle GPU; independent QSA lengths, dense prefix, ties and bounds"]
fn qsa_independent_rows_visibility_contract() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let stride = 38400usize;
    for lanes in [2usize, 3, 4, 8] {
        let visible: Vec<u32> = [0, 3, 512, 513, 7680, 8193, 32768, 38400]
            .into_iter()
            .cycle()
            .skip(if lanes == 2 { 6 } else { 0 })
            .take(lanes)
            .collect();
        let values: Vec<f32> = (0..lanes * stride)
            .map(|i| ((i * 7919 % 1009) as f32 - 504.) * 0.001)
            .collect();
        let scores = upload(&be, &values);
        let dst = upload(&be, &vec![0xdeadbeefu32; lanes * 512]);
        let r = be.recorder().unwrap();
        r.qsa_indexer_topk_rows(scores.as_ref(), dst.as_ref(), stride as u32, 512, &visible);
        r.publish_host_reads();
        r.finish().unwrap();
        let mut got = vec![0u32; lanes * 512];
        be.download(dst.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for (row, &len) in visible.iter().enumerate() {
            let mut ids: Vec<u32> = (0..len).collect();
            ids.sort_unstable_by(|&a, &b| {
                values[row * stride + b as usize]
                    .total_cmp(&values[row * stride + a as usize])
                    .then(a.cmp(&b))
            });
            ids.truncate(512);
            ids.sort_unstable();
            assert_eq!(&got[row * 512..row * 512 + ids.len()], ids.as_slice());
            assert!(got[row * 512 + ids.len()..(row + 1) * 512]
                .iter()
                .all(|&v| v == 0xdeadbeef));
        }
        println!("QSA_VISIBILITY lanes={lanes} visible={visible:?} exact=true guard=true");
    }
}

#[test]
#[ignore = "explicit idle GPU; production compact masks, mixed expert formats and guards"]
fn prefill_hitfirst_compact_partition_contract() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    for dtypes in [
        [DType::Q4K; 3],
        [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
    ] {
        let f = Fixture::new(&be, dtypes);
        let hf = [
            make(&be, EXPERTS * 4),
            make(&be, EXPERTS * 4),
            make(&be, EXPERTS * 4),
            make(&be, EXPERTS * 4),
            make(&be, (PAIRS + 2) * 4),
            make(&be, EXPERTS * 6 * 8),
            make(&be, 128),
        ];
        let table: Vec<u64> = (0..3)
            .flat_map(|role| {
                let spec = block_spec(dtypes[role]);
                let stride = NE * NFF / spec.block_elems * spec.block_bytes;
                let base = f.weights[role].device_addr().unwrap();
                (0..EXPERTS).map(move |e| base + (e * stride) as u64)
            })
            .collect();
        let tape = upload(&be, &table);
        let base = be.recorder_persistent().unwrap();
        base.seed_barrier();
        f.prefix(&base);
        f.chain(&base, 0, EXPERTS, f.counts.as_ref(), f.offsets.as_ref());
        f.reduce(&base);
        base.publish_host_reads();
        let baseline = base.finish_record().unwrap();
        baseline.replay().unwrap();
        for gpu_layout in [false, true] {
            for pattern in [1usize, 2, 3, 7, 8, 9] {
                let ids: Vec<u32> = (0..PAIRS).map(|i| (i % EXPERTS) as u32).collect();
                be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
                    .unwrap();
                let mut mask = [0u32; 16];
                let mut hits = 0;
                for e in 0..EXPERTS {
                    if if pattern == 8 {
                        e >= 64
                    } else if pattern == 9 {
                        e < 64
                    } else {
                        (e * 37 + 13) % 8 < pattern
                    } {
                        mask[e / 32] |= 1 << (e % 32);
                        hits += 1;
                    }
                }
                if pattern >= 8 {
                    let ids: Vec<u32> = (0..PAIRS).map(|i| (i % USED) as u32).collect();
                    be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
                        .unwrap();
                }
                baseline.replay().unwrap();
                let expected = f.output();
                let mut work = vec![0u32; 32];
                work[0] = 1;
                work[16..32].copy_from_slice(&mask);
                let work = upload(&be, &work);
                let rec = be.recorder_persistent().unwrap();
                rec.seed_barrier();
                f.prefix(&rec);
                rec.moe_prefill_partition(
                    f.counts.as_ref(),
                    f.offsets.as_ref(),
                    tape.as_ref(),
                    hf.each_ref().map(|b| b.as_ref()),
                    EXPERTS,
                    hits,
                    [0, EXPERTS, EXPERTS * 2],
                    mask,
                    NFF,
                    gpu_layout.then_some(work.as_ref()),
                );
                for prepare_only in [true, false] {
                    if prepare_only && !gpu_layout {
                        continue;
                    }
                    for miss in [false, true] {
                        let count = if gpu_layout {
                            EXPERTS
                        } else if miss {
                            EXPERTS - hits
                        } else {
                            hits
                        };
                        let counts = hf[if miss { 2 } else { 0 }].as_ref();
                        let offsets = hf[if miss { 3 } else { 1 }].as_ref();
                        for (role, &dtype) in dtypes.iter().take(2).enumerate() {
                            if role == 1 && !prepare_only {
                                rec.suppress_sync(true);
                            }
                            rec.matmul_mmq_experts_partition(
                                dtype,
                                "hf_gu",
                                f.scratch[0].as_ref(),
                                f.scratch[1].as_ref(),
                                infr_core::tensor::moe_mmq_needs_sact(dtype)
                                    .then_some(f.scratch[2].as_ref()),
                                0,
                                0,
                                hf[5].as_ref(),
                                role * EXPERTS
                                    + if miss {
                                        if gpu_layout {
                                            3 * EXPERTS
                                        } else {
                                            hits
                                        }
                                    } else {
                                        0
                                    },
                                counts,
                                offsets,
                                f.scratch[3 + role].as_ref(),
                                ROWS,
                                NE,
                                NFF,
                                count,
                                USED,
                                EXPERTS,
                                gpu_layout.then_some((
                                    hf[6].as_ref(),
                                    u32::from(miss),
                                    role as u32,
                                    prepare_only,
                                )),
                            );
                            if role == 1 {
                                rec.suppress_sync(false);
                            }
                        }
                        if !prepare_only {
                            rec.silu_mul_quant_q8_partition(
                                f.scratch[3].as_ref(),
                                Some(f.scratch[4].as_ref()),
                                f.scratch[5].as_ref(),
                                f.scratch[6].as_ref(),
                                f.scratch[7].as_ref(),
                                hf[4].as_ref(),
                                hf[6].as_ref(),
                                PAIRS,
                                NFF,
                                None,
                                u32::from(miss),
                                gpu_layout,
                            );
                        }
                        rec.matmul_mmq_experts_partition(
                            dtypes[2],
                            "hf_down",
                            f.scratch[5].as_ref(),
                            f.scratch[6].as_ref(),
                            infr_core::tensor::moe_mmq_needs_sact(dtypes[2])
                                .then_some(f.scratch[7].as_ref()),
                            0,
                            0,
                            hf[5].as_ref(),
                            2 * EXPERTS
                                + if miss {
                                    if gpu_layout {
                                        3 * EXPERTS
                                    } else {
                                        hits
                                    }
                                } else {
                                    0
                                },
                            counts,
                            offsets,
                            f.scratch[8].as_ref(),
                            ROWS,
                            NFF,
                            NE,
                            count,
                            USED,
                            EXPERTS,
                            gpu_layout.then_some((
                                hf[6].as_ref(),
                                u32::from(miss),
                                2,
                                prepare_only,
                            )),
                        );
                    }
                }
                f.reduce(&rec);
                rec.publish_host_reads();
                let candidate = rec.finish_record().unwrap();
                candidate.replay().unwrap();
                let got = f.output();
                let err = got
                    .chunks_exact(4)
                    .zip(expected.chunks_exact(4))
                    .map(|(a, b)| {
                        (f32::from_le_bytes(a.try_into().unwrap())
                            - f32::from_le_bytes(b.try_into().unwrap()))
                        .abs()
                    })
                    .fold(0f32, f32::max);
                assert!(
                    err < 1e-7,
                    "partition output dtypes={dtypes:?} hits={hits} error={err}"
                );
                for buffer in &hf {
                    let mut bytes = vec![0u8; buffer.len_bytes()];
                    be.download(buffer.as_ref(), &mut bytes).unwrap();
                    assert!(
                        bytes[bytes.len() - GUARD..].iter().all(|&b| b == 0xa5),
                        "compact metadata guard"
                    );
                }
                if gpu_layout {
                    println!("PREFILL_GPU_COMPACT pattern={pattern} dtypes={dtypes:?} exact={} max_abs={err}",got==expected);
                    f.check_guard();
                    continue;
                }
                if pattern >= 8 {
                    println!("PREFILL_EMPTY_PHASE pattern={pattern} dtypes={dtypes:?} exact={} max_abs={err}",got==expected);
                    continue;
                }
                let mut times = [Vec::new(), Vec::new()];
                for _ in 0..4 {
                    for arm in [0, 1, 1, 0] {
                        let start = Instant::now();
                        if arm == 0 {
                            baseline.replay().unwrap()
                        } else {
                            candidate.replay().unwrap()
                        };
                        times[arm].push(start.elapsed().as_secs_f64() * 1e6);
                    }
                }
                let a = median(&mut times[0]);
                let b = median(&mut times[1]);
                println!("PREFILL_COMPACT dtypes={dtypes:?} hits={hits} base_us={a} split_us={b} delta_us={} exact={} max_abs={err} no_mid_cpu=true",b-a,got==expected);
                f.check_guard();
            }
        }
    }
}

#[path = "prefill_overlap_contract.rs"]
mod overlap;
