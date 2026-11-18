//! Native Decode GEMV isolation; no MMQ, routing replay, or CPU wait between H/M.
//! Copy API, queue and math order are independent factors. Synthetic legal quantized weights.
use super::*;
use infr_core::decode_spec::block_spec;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[path = "full_expert_shared_contract.rs"]
mod full_shared;

const U: usize = 8;
const G: usize = 256;
const JOBS: usize = 384;

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    (x[(x.len() - 1) / 2] + x[x.len() / 2]) * 0.5
}
fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}
fn raw(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
    let b = be.alloc_arena_bda(bytes + G).unwrap().0;
    be.upload(b.as_ref(), &vec![0xa5; bytes + G]).unwrap();
    b
}
fn data<T: bytemuck::Pod>(be: &VulkanBackend, x: &[T]) -> Box<dyn Buffer> {
    let b = raw(be, std::mem::size_of_val(x));
    be.upload(b.as_ref(), bytemuck::cast_slice(x)).unwrap();
    b
}
fn fetch(be: &VulkanBackend, b: &dyn Buffer) -> Vec<u8> {
    let mut x = vec![0; b.len_bytes()];
    be.download(b, &mut x).unwrap();
    x
}
fn backend() -> VulkanBackend {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("explicit GPU"));
    cfg.kernels.vulkan.decode_gpu_resident_copy = Some(true);
    VulkanBackend::new_with(Arc::new(cfg)).unwrap()
}

struct Layer<'a> {
    be: &'a VulkanBackend,
    name: &'static str,
    ne: usize,
    ff: usize,
    rows: usize,
    experts: usize,
    cohorts: usize,
    dt: [DType; 3],
    weights: Vec<Box<dyn Buffer>>,
    strides: Vec<usize>,
    lut: Box<dyn Buffer>,
    ids: Box<dyn Buffer>,
    x: Box<dyn Buffer>,
    gate: Box<dyn Buffer>,
    up: Box<dyn Buffer>,
    act: Box<dyn Buffer>,
    down: Box<dyn Buffer>,
    out: Box<dyn Buffer>,
    wts: Box<dyn Buffer>,
    inverse: Box<dyn Buffer>,
    journal: Box<dyn Buffer>,
    jobs: Box<dyn Buffer>,
    commands: Box<dyn Buffer>,
    dummy: Box<dyn Buffer>,
    host: Arc<crate::AlignedHostBuffer>,
    _import: Arc<dyn Buffer>,
    source: u64,
    frame: usize,
    frames: usize,
    role_offsets: Vec<usize>,
    miss: usize,
}
impl<'a> Layer<'a> {
    fn with_rows(
        be: &'a VulkanBackend,
        name: &'static str,
        ne: usize,
        ff: usize,
        dt: [DType; 3],
        rows: usize,
    ) -> Self {
        Self::with_cohorts(be, name, ne, ff, dt, rows, 1)
    }
    fn with_cohorts(
        be: &'a VulkanBackend,
        name: &'static str,
        ne: usize,
        ff: usize,
        dt: [DType; 3],
        rows: usize,
        cohorts: usize,
    ) -> Self {
        assert!((1..=8).contains(&rows));
        assert!(cohorts == 1 || cohorts == rows);
        let experts = U * cohorts;
        let strides: Vec<_> = dt
            .iter()
            .map(|&d| {
                let s = block_spec(d);
                ne * ff / s.block_elems * s.block_bytes
            })
            .collect();
        let mut role_offsets = Vec::new();
        let mut frame = 0;
        for &stride in &strides {
            role_offsets.push(frame);
            frame += stride * experts;
        }
        let frames = (192 * 1024 * 1024usize).div_ceil(frame).max(3);
        let host = crate::AlignedHostBuffer::new(frame * frames).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts_mut(host.as_ptr(), frame * frames) };
        for role in 0..3 {
            let spec = block_spec(dt[role]);
            for e in 0..experts {
                let pattern = infr_testkit::synth_weight(
                    dt[role],
                    spec.block_elems * 64,
                    41 + (role * 31 + e) as u32,
                );
                let at = role_offsets[role] + e * strides[role];
                for chunk in bytes[at..at + strides[role]].chunks_mut(pattern.len()) {
                    chunk.copy_from_slice(&pattern[..chunk.len()]);
                }
            }
        }
        for f in 1..frames {
            bytes.copy_within(0..frame, f * frame);
        }
        let imported = be
            .try_import_host_shard(
                be.shared.external_memory_host.as_ref().unwrap(),
                host.clone(),
                0,
                host.allocated_len(),
            )
            .unwrap()
            .buffer;
        assert!(matches!(
            as_vk_buf(imported.as_ref()).unwrap().backing,
            Backing::ImportedHost { .. }
        ));
        let source = imported.device_addr().unwrap();
        let weights: Vec<_> = (0..3)
            .map(|r| {
                let b = raw(be, strides[r] * experts);
                be.upload(
                    b.as_ref(),
                    &bytes[role_offsets[r]..role_offsets[r] + strides[r] * experts],
                )
                .unwrap();
                b
            })
            .collect();
        let table: Vec<u64> = (0..3)
            .flat_map(|r| {
                let w = &weights;
                let s = &strides;
                (0..experts).map(move |e| w[r].device_addr().unwrap() + (e * s[r]) as u64)
            })
            .collect();
        let x: Vec<f32> = (0..rows * ne)
            .map(|i| ((i as f32 * 0.037).sin() + (i as f32 * 0.013).cos()) * 0.005)
            .collect();
        Self {
            be,
            name,
            ne,
            ff,
            rows,
            experts,
            cohorts,
            dt,
            weights,
            strides,
            lut: data(be, &table),
            ids: data(be, &vec![0u32; rows * (U + 2)]),
            x: data(be, &x),
            gate: raw(be, rows * U * ff * 4),
            up: raw(be, rows * U * ff * 4),
            act: raw(be, rows * U * ff * 4),
            down: raw(be, rows * U * ne * 4),
            out: raw(be, rows * ne * 4),
            wts: data(
                be,
                &(0..rows * U)
                    .map(|i| (i % U + 1) as f32 / 36.)
                    .collect::<Vec<_>>(),
            ),
            inverse: data(be, &(0..(rows * U) as u32).collect::<Vec<_>>()),
            journal: data(be, &vec![0u32; RESIDENT_JOURNAL_WORDS]),
            jobs: data(be, &vec![0u32; JOBS * 8]),
            commands: raw(be, JOBS * 32),
            dummy: raw(be, 16 + JOBS * 16),
            host,
            _import: imported,
            source,
            frame,
            frames,
            role_offsets,
            miss: 0,
        }
    }
    fn set(&mut self, miss: usize, frame: usize) {
        self.miss = miss;
        let hit = U - miss;
        // Shared cohorts hold copy bytes fixed; disjoint cohorts model an increasing expert
        // union. Both have row permutations and distinct inputs, and copy each expert once.
        let mut ids: Vec<u32> = (0..self.rows)
            .flat_map(|row| {
                let base = row % self.cohorts * U;
                (0..U).map(move |slot| (base + (slot + 3 * row) % U) as u32)
            })
            .collect();
        let hits: Vec<u32> = ids
            .chunks_exact(U)
            .map(|row| {
                row.iter().enumerate().fold(0, |mask, (slot, &id)| {
                    mask | (u32::from((id as usize) % U < hit) << slot)
                })
            })
            .collect();
        ids.extend_from_slice(&hits);
        ids.extend(hits.iter().map(|h| 255 ^ h));
        self.be
            .upload(self.ids.as_ref(), bytemuck::cast_slice(&ids))
            .unwrap();
        let mut jobs = vec![0u32; JOBS * 8];
        let mut n = 0;
        for r in 0..3 {
            for e in (0..self.experts).filter(|e| e % U >= hit) {
                let src = self.source
                    + (frame % self.frames * self.frame
                        + self.role_offsets[r]
                        + e * self.strides[r]) as u64;
                let dst = self.weights[r].device_addr().unwrap() + (e * self.strides[r]) as u64;
                jobs[n * 8..n * 8 + 8].copy_from_slice(&[
                    src as u32,
                    (src >> 32) as u32,
                    dst as u32,
                    (dst >> 32) as u32,
                    self.strides[r] as u32,
                    (r * self.experts + e) as u32,
                    n as u32,
                    (r * self.experts + e) as u32,
                ]);
                n += 1;
            }
        }
        self.be
            .upload(self.jobs.as_ref(), bytemuck::cast_slice(&jobs))
            .unwrap();
        let mut journal = vec![0u32; RESIDENT_JOURNAL_WORDS];
        journal[RESIDENT_JOURNAL_STATUS_WORD] = 4;
        journal[RESIDENT_JOURNAL_JOB_COUNT_WORD] = n as u32;
        self.be
            .upload(self.journal.as_ref(), bytemuck::cast_slice(&journal))
            .unwrap();
    }
    fn gu(&self, r: &Recorder<'_>, bank: u32) {
        for role in 0..2 {
            r.linear_native_id_multi_paged(
                self.dt[role],
                0,
                0,
                self.lut.as_ref(),
                self.ids.as_ref(),
                U,
                role * self.experts,
                self.x.as_ref(),
                false,
                if role == 0 {
                    self.gate.as_ref()
                } else {
                    self.up.as_ref()
                },
                self.ne,
                self.ff,
                self.rows,
                255,
                bank,
            );
        }
    }
    fn post(&self, r: &Recorder<'_>, bank: u32) {
        if bank == 0 {
            r.silu_mul(
                self.gate.as_ref(),
                self.up.as_ref(),
                self.act.as_ref(),
                self.rows * U * self.ff,
                None,
            );
        } else {
            r.gpu_resident_silu_bank(
                self.gate.as_ref(),
                self.up.as_ref(),
                self.ids.as_ref(),
                self.act.as_ref(),
                [self.rows as u32, U as u32, U as u32, self.ff as u32],
                bank == 2,
            );
        }
        r.linear_native_id_multi_paged(
            self.dt[2],
            0,
            0,
            self.lut.as_ref(),
            self.ids.as_ref(),
            U,
            2 * self.experts,
            self.act.as_ref(),
            true,
            self.down.as_ref(),
            self.ff,
            self.ne,
            self.rows,
            255,
            bank,
        );
    }
    fn head(&self, r: &Recorder<'_>, full: bool) {
        self.gu(r, 1);
        if full {
            self.post(r, 1);
        }
    }
    fn tail(&self, r: &Recorder<'_>, full: bool) {
        self.gu(r, 2);
        self.post(r, if full { 2 } else { 0 });
        self.reduce(r);
    }
    fn reduce(&self, r: &Recorder<'_>) {
        r.moe_scatter_reduce(
            self.down.as_ref(),
            self.wts.as_ref(),
            self.inverse.as_ref(),
            self.out.as_ref(),
            self.rows,
            self.ne,
            U,
            false,
        );
    }
    fn copy(&self, r: &Recorder<'_>, khr: bool) {
        if khr {
            r.begin_owned_indirect_copy(
                self.journal.as_ref(),
                self.jobs.as_ref(),
                self.commands.as_ref(),
                self.dummy.as_ref(),
                0,
                (3 * self.experts) as u32,
            )
            .unwrap();
        } else {
            let k = r.kernel(
                "gpu_resident_copy_payload1024",
                crate::gemm::gpu_resident_copy_payload_spv(true),
                2,
                4,
            );
            r.dispatch(
                k,
                &[
                    Recorder::vkb(self.journal.as_ref()),
                    Recorder::vkb(self.jobs.as_ref()),
                ],
                0,
                bytemuck::bytes_of(&0u32),
                8,
            );
        }
    }
    fn check(&self, expected: &[u8]) {
        let host = unsafe { std::slice::from_raw_parts(self.host.as_ptr(), self.frame) };
        for role in 0..3 {
            let x = fetch(self.be, self.weights[role].as_ref());
            let want = &host[self.role_offsets[role]
                ..self.role_offsets[role] + self.strides[role] * self.experts];
            if let Some(i) = x[..want.len()].iter().zip(want).position(|(a, b)| a != b) {
                panic!(
                    "weight copy mismatch role={role} expert={} byte={i} got={} want={}",
                    i / self.strides[role],
                    x[i],
                    want[i]
                );
            }
        }
        let actual = fetch(self.be, self.out.as_ref());
        if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
            let at = i / 4 * 4;
            panic!(
                "{} miss={} native GEMV output first differing word={} got={:?} want={:?}",
                self.name,
                self.miss,
                i / 4,
                &actual[at..at + 4],
                &expected[at..at + 4]
            );
        }
        for b in [
            &self.gate,
            &self.up,
            &self.act,
            &self.down,
            &self.out,
            &self.commands,
            &self.dummy,
        ] {
            let x = fetch(self.be, b.as_ref());
            assert!(x[x.len() - G..].iter().all(|&v| v == 0xa5), "guard");
        }
        let host = unsafe { std::slice::from_raw_parts(self.host.as_ptr(), self.frame) };
        for role in 0..3 {
            let x = fetch(self.be, self.weights[role].as_ref());
            assert_eq!(
                &x[..self.strides[role] * self.experts],
                &host[self.role_offsets[role]
                    ..self.role_offsets[role] + self.strides[role] * self.experts]
            );
        }
    }
    fn poison_misses(&self) {
        let host = unsafe { std::slice::from_raw_parts(self.host.as_ptr(), self.frame) };
        for role in 0..3 {
            let start = self.role_offsets[role];
            let mut bytes = host[start..start + self.experts * self.strides[role]].to_vec();
            for cohort in 0..self.cohorts {
                bytes[(cohort * U + U - self.miss) * self.strides[role]
                    ..(cohort + 1) * U * self.strides[role]]
                    .fill(0xa5);
            }
            self.be.upload(self.weights[role].as_ref(), &bytes).unwrap();
        }
    }
}

struct Detail {
    shared: Arc<VulkanShared>,
    q: vk::QueryPool,
}
impl Detail {
    fn new(be: &VulkanBackend) -> Self {
        Self {
            shared: be.shared.clone(),
            q: unsafe {
                be.shared.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(8),
                    None,
                )
            }
            .unwrap(),
        }
    }
    fn reset(&self, r: &Recorder<'_>) {
        unsafe { self.shared.device.cmd_reset_query_pool(r.cmd, self.q, 0, 8) }
    }
    fn stamp(&self, r: &Recorder<'_>, i: u32, end: bool) {
        unsafe {
            self.shared.device.cmd_write_timestamp(
                r.cmd,
                if i == 5 {
                    // Completion of H compute, without an unnecessary bottom-of-pipe drain.
                    vk::PipelineStageFlags::COMPUTE_SHADER
                } else if end {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                self.q,
                i,
            )
        }
    }
    fn values(&self) -> [f64; 8] {
        let mut v = [0u64; 8];
        unsafe {
            self.shared.device.get_query_pool_results(
                self.q,
                0,
                &mut v,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        let base = v[0];
        v.map(|x| {
            x.wrapping_sub(base) as f64 * self.shared.submit_timestamp_period_ns as f64 / 1000.
        })
    }
}
impl Drop for Detail {
    fn drop(&mut self) {
        unsafe { self.shared.device.destroy_query_pool(self.q, None) }
    }
}

struct DecodeTapes {
    single: Vec<RecordedCmd>,
    isolated: Vec<RecordedCmd>,
    pre: RecordedCmd,
    heads: Vec<RecordedCmd>,
    tails: Vec<RecordedCmd>,
    _copy_owner: Vec<RecordedCmd>,
    copies: Vec<AuxRecord>,
    _solo_owner: Vec<RecordedCmd>,
    solo: Vec<AuxRecord>,
}
impl DecodeTapes {
    fn new(f: &Layer<'_>, s: &Sync, d: &Detail, detailed: bool) -> Self {
        let mut single = Vec::new();
        // Index khr*4 + full*2 + overlap. Barriers at dependencies, no CPU joins.
        for khr in [false, true] {
            for full in [false, true] {
                for overlap in [false, true] {
                    single.push(record(f.be, |r| {
                        s.begin(r);
                        let independent = overlap.then(|| r.independent_dispatch_scope());
                        f.copy(r, khr);
                        if !overlap {
                            r.global_barrier();
                        }
                        f.head(r, full);
                        drop(independent);
                        r.global_barrier();
                        f.tail(r, full);
                        s.end(r);
                    }));
                }
            }
        }
        // Isolated copy CU/KHR, hit GU/full, tail GU/full, all resident baseline.
        let isolated = (0..7)
            .map(|mode| {
                record(f.be, |r| {
                    s.begin(r);
                    match mode {
                        0 | 1 => {
                            f.copy(r, mode == 1);
                            r.global_barrier();
                        }
                        2 | 3 => f.head(r, mode == 3),
                        4 | 5 => f.tail(r, mode == 5),
                        _ => {
                            f.gu(r, 0);
                            f.post(r, 0);
                            f.reduce(r);
                        }
                    }
                    s.end(r);
                })
            })
            .collect();
        let pre = record(f.be, |r| {
            s.begin(r);
            if detailed {
                d.reset(r);
                d.stamp(r, 0, false);
                d.stamp(r, 1, true);
            }
        });
        let heads = [false, true]
            .into_iter()
            .map(|full| {
                record(f.be, |r| {
                    if detailed {
                        d.stamp(r, 4, false);
                    }
                    f.head(r, full);
                    if detailed {
                        d.stamp(r, 5, true);
                    }
                })
            })
            .collect();
        let tails = [false, true]
            .into_iter()
            .map(|full| {
                record(f.be, |r| {
                    if detailed {
                        d.stamp(r, 6, false);
                    }
                    r.seed_barrier();
                    f.tail(r, full);
                    if detailed {
                        d.stamp(r, 7, true);
                    }
                    s.end(r);
                })
            })
            .collect();
        let mut owners = Vec::new();
        let copies = [false, true]
            .into_iter()
            .map(|khr| {
                let (c, a) =
                    AuxRecord::record(f.be, f.be.shared.test_aux_compute_family.unwrap(), |r| {
                        if detailed {
                            d.stamp(r, 2, false);
                        }
                        f.copy(r, khr);
                        r.global_barrier();
                        if detailed {
                            d.stamp(r, 3, true);
                        }
                    });
                owners.push(c);
                a
            })
            .collect();
        let mut solo_owner = Vec::new();
        let solo = [false, true]
            .into_iter()
            .map(|khr| {
                let (c, a) =
                    AuxRecord::record(f.be, f.be.shared.test_aux_compute_family.unwrap(), |r| {
                        s.begin(r);
                        f.copy(r, khr);
                        r.global_barrier();
                        s.end(r);
                    });
                solo_owner.push(c);
                a
            })
            .collect();
        Self {
            single,
            isolated,
            pre,
            heads,
            tails,
            _copy_owner: owners,
            copies,
            _solo_owner: solo_owner,
            solo,
        }
    }
    fn run(&self, s: &Sync, mode: usize, full: bool, serial: u64) -> (f64, f64) {
        // mode 0/1 = same-queue CU/KHR overlap, 2/3 = independent CU/KHR,
        // 4/5 = serialized CU/KHR, 10..16 = isolated main components, 17/18 aux copy.
        let _lock = s.shared.queue_access.lock().unwrap();
        let d = &s.shared.device;
        let _drain = Draining(&s.shared);
        unsafe { d.reset_fences(&[s.fence]) }.unwrap();
        let wall = Instant::now();
        if mode >= 17 {
            let aux = unsafe { d.get_device_queue(s.shared.test_aux_compute_family.unwrap(), 0) };
            unsafe {
                d.queue_submit(
                    aux,
                    &[vk::SubmitInfo::default().command_buffers(&[self.solo[mode - 17].cmd])],
                    s.fence,
                )
            }
            .unwrap();
        } else if matches!(mode, 2 | 3) {
            let value = [serial];
            let ready = [s.ready];
            let done = [s.done];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let cp = [self.copies[mode - 2].cmd];
            let mut bridge = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&value)
                .signal_semaphore_values(&value);
            // Queue the auxiliary wait first, then one batched main submit: no host gap H->M.
            let aux = unsafe { d.get_device_queue(s.shared.test_aux_compute_family.unwrap(), 0) };
            unsafe {
                d.queue_submit(
                    aux,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&cp)
                        .wait_semaphores(&ready)
                        .wait_dst_stage_mask(&stages)
                        .signal_semaphores(&done)
                        .push_next(&mut bridge)],
                    vk::Fence::null(),
                )
            }
            .unwrap();
            let pre = [handle(&self.pre)];
            let head = [handle(&self.heads[usize::from(full)])];
            let tail = [handle(&self.tails[usize::from(full)])];
            let mut signal =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&value);
            let mut wait = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&value);
            let submits = [
                vk::SubmitInfo::default()
                    .command_buffers(&pre)
                    .signal_semaphores(&ready)
                    .push_next(&mut signal),
                vk::SubmitInfo::default().command_buffers(&head),
                vk::SubmitInfo::default()
                    .command_buffers(&tail)
                    .wait_semaphores(&done)
                    .wait_dst_stage_mask(&stages)
                    .push_next(&mut wait),
            ];
            unsafe { d.queue_submit(s.shared.queue, &submits, s.fence) }.unwrap();
        } else {
            let cmd = if mode >= 10 {
                handle(&self.isolated[mode - 10])
            } else {
                let khr = mode % 2;
                let overlap = mode < 2;
                handle(&self.single[khr * 4 + usize::from(full) * 2 + usize::from(overlap)])
            };
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    s.fence,
                )
            }
            .unwrap();
        }
        unsafe { d.wait_for_fences(&[s.fence], true, u64::MAX) }.unwrap();
        (s.micros(), wall.elapsed().as_secs_f64() * 1e6)
    }
}

#[test]
#[ignore = "explicit idle XTX; native GEMV 8-expert miss0..8 compute/copy isolation"]
fn decode_native_copy_factorial() {
    decode_matrix(MatrixCases::Single);
}

#[test]
#[ignore = "explicit idle XTX; 1/2/4 rows and 8-row smoke with identical unique miss bytes"]
fn decode_native_multi_copy_factorial() {
    decode_matrix(MatrixCases::Shared);
}

#[test]
#[ignore = "explicit idle XTX; 2/4 distinct expert cohorts, one payload per unique expert"]
fn decode_native_disjoint_copy_factorial() {
    decode_matrix(MatrixCases::Disjoint);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MatrixCases {
    Single,
    Shared,
    Disjoint,
}

fn decode_matrix(cases: MatrixCases) {
    let multi = cases != MatrixCases::Single;
    let disjoint = cases == MatrixCases::Disjoint;
    let be = backend();
    assert!(be.shared.test_aux_compute_family.is_some());
    assert!(be.shared.indirect_copy.is_some());
    println!(
        "DECODE_DEVICE main_family={} aux_family={:?} period_ns={}",
        be.shared.queue_family_index,
        be.shared.test_aux_compute_family,
        be.shared.submit_timestamp_period_ns
    );
    for (name, ne, ff, dt) in [
        ("35b_q5k", 2048, 512, [DType::Q5K; 3]),
        (
            "flash_iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        ),
        (
            "flash_iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        ),
    ] {
        let row_counts: &[usize] = if disjoint {
            &[2, 4]
        } else if multi {
            &[1, 2, 4, 8]
        } else {
            &[1]
        };
        for &rows in row_counts {
            let mut f = if disjoint {
                Layer::with_cohorts(&be, name, ne, ff, dt, rows, rows)
            } else {
                Layer::with_rows(&be, name, ne, ff, dt, rows)
            };
            let s = Sync::new(&be);
            let detail = Detail::new(&be);
            f.set(0, 0);
            let baseline = record(&be, |r| {
                f.gu(r, 0);
                f.post(r, 0);
                f.reduce(r);
            });
            baseline.replay().unwrap();
            let expected = fetch(&be, f.out.as_ref());
            let vals: &[f32] = bytemuck::cast_slice(&expected[..rows * ne * 4]);
            assert!(vals.iter().all(|v| v.is_finite()));
            assert!(vals.iter().any(|v| v.abs() > 1e-8));
            // Values belong to Sync, not a miss case: resetting here would let an old done
            // value release a later tail before that case's payload actually completed.
            let mut seq = 0u64;
            let miss_cases: Vec<usize> = if multi {
                if disjoint || rows == 1 || rows == 8 {
                    vec![4]
                } else {
                    vec![0, 1, 4, 7, 8]
                }
            } else {
                (0..=U).collect()
            };
            for miss in miss_cases {
                f.set(miss, 0);
                let tapes = DecodeTapes::new(&f, &s, &detail, false);
                let mut values: Vec<Vec<(f64, f64)>> = (0..21).map(|_| Vec::new()).collect();
                // Each round rotates imported physical source pages and reverses the variant order.
                for round in 0..16 {
                    f.set(miss, round);
                    let mut cases: Vec<(usize, bool)> = (0..6)
                        .flat_map(|m| [false, true].map(|full| (m, full)))
                        .chain((10..19).map(|m| (m, false)))
                        .collect();
                    if round % 2 == 1 {
                        cases.reverse();
                    }
                    for (mode, full) in cases {
                        if round == 0 && mode < 6 {
                            // A missing/no-op payload must not pass using already-resident weights.
                            // This correctness round is excluded from every timing statistic.
                            f.poison_misses();
                            println!(
                                "DECODE_VERIFY name={name} miss={miss} mode={mode} full={full}"
                            );
                        }
                        seq += 1;
                        let x = tapes.run(&s, mode, full, seq);
                        if round >= 4 {
                            let i = if mode >= 10 {
                                12 + mode - 10
                            } else {
                                mode * 2 + usize::from(full)
                            };
                            values[i].push(x);
                        }
                        if round == 0 && mode < 6 {
                            f.check(&expected);
                        }
                    }
                }
                let gpu: Vec<_> = values
                    .iter()
                    .map(|x| median(x.iter().map(|v| v.0).collect()))
                    .collect();
                let wall: Vec<_> = values
                    .iter()
                    .map(|x| median(x.iter().map(|v| v.1).collect()))
                    .collect();
                println!("DECODE_CASE name={name} rows={rows} cohorts={} ne={ne} ff={ff} miss={miss} bytes={} gpu_us={gpu:?} wall_us={wall:?}",f.cohorts,f.strides.iter().sum::<usize>()*miss*f.cohorts);
                if multi {
                    println!(
                        "DECODE_SAMPLES name={name} rows={rows} miss={miss} samples={values:?}"
                    );
                }
                // Diagnostic timestamps are separate from the uninstrumented timings above.
                if !multi && [1, 4, 7, 8].contains(&miss) {
                    let detailed = DecodeTapes::new(&f, &s, &detail, true);
                    for mode in [2, 3] {
                        for full in [false, true] {
                            let mut samples = Vec::new();
                            for _ in 0..6 {
                                seq += 1;
                                detailed.run(&s, mode, full, seq);
                                samples.push(detail.values());
                            }
                            println!("DECODE_INTERVAL name={name} miss={miss} mode={mode} full={full} samples_us={samples:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit idle GPU; sustained VRAM GEMM GPU timestamps and CPU wall"]
fn f16_sustained_isolation() {
    let be = backend();
    let s = Sync::new(&be);
    println!(
        "F16_DEVICE main_family={} aux_family={:?}",
        be.shared.queue_family_index, be.shared.test_aux_compute_family
    );
    for m in [1024usize, 4096] {
        let k = 4096;
        let n = 4096;
        let repeats = 16;
        let x = raw(&be, m * k * 4);
        let w = raw(&be, n * k * 2);
        let y = raw(&be, m * n * 4);
        be.upload(x.as_ref(), bytemuck::cast_slice(&vec![0.03125f32; m * k]))
            .unwrap();
        be.upload(
            w.as_ref(),
            bytemuck::cast_slice(&vec![half::f16::from_f32(0.015625).to_bits(); n * k]),
        )
        .unwrap();
        let c = record(&be, |r| {
            s.begin(r);
            for _ in 0..repeats {
                r.matmul_proj(x.as_ref(), w.as_ref(), y.as_ref(), m, k, n);
            }
            s.end(r);
        });
        let start = Instant::now();
        while start.elapsed().as_secs_f64() < 2. {
            c.replay().unwrap();
        }
        let begin = epoch();
        let mut gpu = Vec::new();
        let mut wall = Vec::new();
        for _ in 0..24 {
            let t = Instant::now();
            c.replay().unwrap();
            wall.push(t.elapsed().as_secs_f64() * 1e6);
            gpu.push(s.micros());
        }
        let end = epoch();
        let flops = 2. * m as f64 * k as f64 * n as f64 * repeats as f64;
        let a = fetch(&be, y.as_ref());
        let v: &[f32] = bytemuck::cast_slice(&a[..m * n * 4]);
        assert!(v.iter().all(|x| (*x - 2.).abs() < 0.01));
        let tflops = flops / (median(gpu.clone()) * 1e6);
        println!("F16_ISOLATION m={m} k={k} n={n} repeats={repeats} groups={} start={begin} end={end} gpu_us={gpu:?} wall_us={wall:?} tflops={tflops}",m.div_ceil(64)*(n/256));
    }
}

#[test]
#[ignore = "explicit idle GPU; external arithmetic-only WMMA control"]
fn f16_arithmetic_control() {
    let be = backend();
    let s = Sync::new(&be);
    let path = std::env::var_os("MOE4ALL_F16_CONTROL_SPV").expect("external SPIR-V");
    let bytes = std::fs::read(path).unwrap();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let k = be.kernel_sg("diagnostic_wmma_peak", &words, 2, 4, 32);
    let groups = 384usize;
    let loops = 4096u32;
    let count = groups * 8 * 8 * 256;
    let x = data(&be, &[1f32]);
    let y = raw(&be, count * 4);
    let c = record(&be, |r| {
        s.begin(r);
        r.dispatch(
            k,
            &[Recorder::vkb(x.as_ref()), Recorder::vkb(y.as_ref())],
            0,
            bytemuck::bytes_of(&loops),
            groups as u32,
        );
        s.end(r);
    });
    let t = Instant::now();
    while t.elapsed().as_secs_f64() < 2. {
        c.replay().unwrap();
    }
    let begin = epoch();
    let mut gpu = Vec::new();
    let mut wall = Vec::new();
    for _ in 0..32 {
        let t = Instant::now();
        c.replay().unwrap();
        wall.push(t.elapsed().as_secs_f64() * 1e6);
        gpu.push(s.micros());
    }
    let end = epoch();
    let flops = (groups * 8 * 8 * 8192) as f64 * loops as f64;
    let tflops = flops / (median(gpu.clone()) * 1e6);
    let a = fetch(&be, y.as_ref());
    let v: &[f32] = bytemuck::cast_slice(&a[..count * 4]);
    for (i, &v) in v.iter().enumerate() {
        let j = (i / 256) % 8;
        let want = j as f32 + loops as f32 * (j + 1) as f32 / 256.;
        assert!((v - want).abs() < 0.01, "WMMA element {i}: {v} vs {want}");
    }
    println!("F16_ARITHMETIC groups={groups} loops={loops} start={begin} end={end} gpu_us={gpu:?} wall_us={wall:?} tflops={tflops}");
}
