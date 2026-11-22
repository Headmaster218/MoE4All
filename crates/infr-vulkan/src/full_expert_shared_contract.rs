//! Optimized complete-H experiments, including a fixed Q8 Shared expert and scaling.
//! Test-only kernels are built by scripts/build-full-expert-probes.py, never model tests.
use super::*;

#[path = "decoupled_expert_contract.rs"]
mod decoupled;

const P: usize = U + 1;
const ABS: f32 = 2e-6;
const REL: f32 = 1e-4;

fn external(be: &VulkanBackend, name: &str, nb: usize, push: u32) -> ComputeKernel {
    let root = std::path::PathBuf::from(
        std::env::var_os("MOE4ALL_FULL_PROBE_DIR").expect("explicit external SPVs"),
    );
    let b = std::fs::read(root.join(format!("{name}.spv"))).unwrap();
    assert_eq!(b.len() % 4, 0);
    let words: Vec<u32> = b
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    assert_eq!(words[0], 0x07230203);
    let key = Box::leak(format!("full_shared_probe_{name}").into_boxed_str());
    be.kernel_sg(key, &words, nb, push, 32)
}

struct FullLayer<'a> {
    f: Layer<'a>,
    shared: Vec<Box<dyn Buffer>>,
    scales: Box<dyn Buffer>,
    gate: Box<dyn Buffer>,
    partial: Box<dyn Buffer>,
    counters: Box<dyn Buffer>,
    reference: Box<dyn Buffer>,
    sum: ComputeKernel,
    phase: usize,
    input_values: Vec<f32>,
    source_hash: u64,
}
fn fingerprint(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}
impl<'a> FullLayer<'a> {
    fn new(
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
        let mut f = Layer::with_cohorts(be, name, ne, ff, dt, rows, cohorts);
        f.gate = raw(be, rows * P * ff * 4);
        f.up = raw(be, rows * P * ff * 4);
        f.act = raw(be, rows * P * ff * 4);
        f.down = raw(be, rows * P * ne * 4);
        let shared = (0..3)
            .map(|role| {
                let spec = block_spec(DType::Q8_0);
                let n = ne * ff / spec.block_elems * spec.block_bytes;
                let pattern =
                    infr_testkit::synth_weight(DType::Q8_0, spec.block_elems * 64, 771 + role);
                let mut bytes = vec![0u8; n];
                for x in bytes.chunks_mut(pattern.len()) {
                    x.copy_from_slice(&pattern[..x.len()]);
                }
                let b = raw(be, n);
                be.upload(b.as_ref(), &bytes).unwrap();
                b
            })
            .collect();
        let mut scales = Vec::new();
        let mut gates = Vec::new();
        for row in 0..rows {
            scales.extend((1..=U).map(|s| s as f32 / 36.));
            let g = row as f32 * 0.7 - 0.85;
            scales.push(g);
            gates.push(g);
        }
        let source_hash =
            fingerprint(unsafe { std::slice::from_raw_parts(f.host.as_ptr(), f.frame * f.frames) });
        Self {
            partial: raw(be, rows * P * ff.div_ceil(32) * ne * 4),
            counters: data(be, &vec![0u32; rows * P]),
            reference: raw(be, rows * P * ne * 4),
            sum: external(be, "sum", 3, 16),
            f,
            shared,
            scales: data(be, &scales),
            gate: data(be, &gates),
            phase: 0,
            input_values: Vec::new(),
            source_hash,
        }
    }
    fn setup(&mut self, miss: usize, frame: usize) {
        self.f.set(miss, frame);
        let hit = U - miss;
        let mut ids: Vec<u32> = (0..self.f.rows)
            .flat_map(|row| {
                let shift = (3 * row + self.phase) % U;
                let base = row % self.f.cohorts * U;
                (0..U).map(move |slot| (base + (slot + shift) % U) as u32)
            })
            .collect();
        let masks: Vec<u32> = ids
            .chunks_exact(U)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold(0, |m, (s, &id)| m | (u32::from((id as usize) % U < hit) << s))
            })
            .collect();
        ids.extend(masks.iter().map(|m| m | (1 << U)));
        ids.extend(masks.iter().map(|m| 255 ^ m));
        self.f
            .be
            .upload(self.f.ids.as_ref(), bytemuck::cast_slice(&ids))
            .unwrap();
    }
    fn input(&mut self, phase: usize, amp: f32) {
        self.phase = phase;
        let x: Vec<f32> = (0..self.f.rows * self.f.ne)
            .map(|i| {
                let a = i as f32;
                ((a * 0.037 + phase as f32 * 0.51).sin() + (a * 0.013 + phase as f32 * 0.19).cos())
                    * 0.005
                    * amp
            })
            .collect();
        self.f
            .be
            .upload(self.f.x.as_ref(), bytemuck::cast_slice(&x))
            .unwrap();
        self.input_values = x;
    }
    fn restore(&self) {
        let b = unsafe { std::slice::from_raw_parts(self.f.host.as_ptr(), self.f.frame) };
        for role in 0..3 {
            let at = self.f.role_offsets[role];
            self.f
                .be
                .upload(
                    self.f.weights[role].as_ref(),
                    &b[at..at + self.f.experts * self.f.strides[role]],
                )
                .unwrap();
        }
    }
    fn poison(&self) {
        self.f.poison_misses();
        for b in [&self.f.gate, &self.f.up, &self.f.act, &self.f.down] {
            let n = b.len_bytes() - G;
            self.f
                .be
                .upload(
                    b.as_ref(),
                    bytemuck::cast_slice(&vec![0x7fc051abu32; n / 4]),
                )
                .unwrap();
        }
    }
    fn projection(&self, r: &Recorder<'_>, role: usize, bank: u32) {
        let f = &self.f;
        let (x, slot, y, k, n) = match role {
            0 => (f.x.as_ref(), false, f.gate.as_ref(), f.ne, f.ff),
            1 => (f.x.as_ref(), false, f.up.as_ref(), f.ne, f.ff),
            _ => (f.act.as_ref(), true, f.down.as_ref(), f.ff, f.ne),
        };
        r.linear_native_id_multi_paged_shared(
            f.dt[role],
            0,
            0,
            f.lut.as_ref(),
            f.ids.as_ref(),
            U,
            role * f.experts,
            self.shared[role].as_ref(),
            x,
            slot,
            y,
            k,
            n,
            f.rows,
            511,
            bank,
        );
    }
    fn gu(&self, r: &Recorder<'_>, bank: u32) {
        self.projection(r, 0, bank);
        self.projection(r, 1, bank);
    }
    fn act(&self, r: &Recorder<'_>, bank: u32) {
        let f = &self.f;
        if bank == 0 {
            r.silu_mul(
                f.gate.as_ref(),
                f.up.as_ref(),
                f.act.as_ref(),
                f.rows * P * f.ff,
                None,
            );
        } else {
            r.gpu_resident_silu_bank(
                f.gate.as_ref(),
                f.up.as_ref(),
                f.ids.as_ref(),
                f.act.as_ref(),
                [f.rows as u32, U as u32, P as u32, f.ff as u32],
                bank == 2,
            );
        }
    }
    fn sum(&self, r: &Recorder<'_>, kind: u32) {
        let f = &self.f;
        let (input, output, count) = if kind == 2 {
            (f.down.as_ref(), self.reference.as_ref(), f.rows * P * f.ne)
        } else {
            (f.down.as_ref(), f.out.as_ref(), f.rows * f.ne)
        };
        r.dispatch(
            self.sum,
            &[
                Recorder::vkb(input),
                Recorder::vkb(self.scales.as_ref()),
                Recorder::vkb(output),
            ],
            1,
            bytemuck::cast_slice(&[f.ne as u32, U as u32, f.rows as u32, kind]),
            (count as u32).div_ceil(64),
        );
    }
    fn original_sum(&self, r: &Recorder<'_>) {
        let f = &self.f;
        r.moe_accumulate_shared(
            f.down.as_ref(),
            f.wts.as_ref(),
            self.gate.as_ref(),
            f.out.as_ref(),
            f.ne,
            U,
            f.rows,
        );
    }
    fn push(&self, param: u32) -> [u32; 16] {
        let f = &self.f;
        let mut p = [
            f.ne as u32,
            f.ff as u32,
            f.rows as u32,
            U as u32,
            f.experts as u32,
            P as u32,
            0,
            f.experts as u32,
            (2 * f.experts) as u32,
            param,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        for role in 0..3 {
            let a = self.shared[role].device_addr().unwrap();
            p[10 + role * 2] = a as u32;
            p[11 + role * 2] = (a >> 32) as u32;
        }
        p
    }
    fn copy(&self, r: &Recorder<'_>, groups: u32) {
        let k = r.kernel(
            "gpu_resident_copy_payload1024",
            crate::gemm::gpu_resident_copy_payload_spv(true),
            2,
            4,
        );
        r.dispatch(
            k,
            &[
                Recorder::vkb(self.f.journal.as_ref()),
                Recorder::vkb(self.f.jobs.as_ref()),
            ],
            0,
            bytemuck::bytes_of(&0u32),
            groups,
        );
    }
    fn reference(&self) -> (Vec<f32>, Vec<f32>) {
        self.restore();
        let r = record(self.f.be, |r| {
            self.gu(r, 0);
            self.act(r, 0);
            self.projection(r, 2, 0);
            self.sum(r, 2);
            self.original_sum(r);
        });
        r.replay().unwrap();
        let read = |b: &dyn Buffer, n: usize| -> Vec<f32> {
            let v = fetch(self.f.be, b);
            bytemuck::cast_slice(&v[..n * 4]).to_vec()
        };
        let a = read(self.reference.as_ref(), self.f.rows * P * self.f.ne);
        let y = read(self.f.out.as_ref(), self.f.rows * self.f.ne);
        assert!(a.iter().chain(&y).all(|v| v.is_finite()));
        assert!(y.iter().any(|x| x.abs() > 1e-3));
        (a, y)
    }
    fn check(&self, want: &[f32], hit_only: bool, expert: bool) -> (f32, f32) {
        let f = &self.f;
        let b = if expert {
            f.down.as_ref()
        } else {
            f.out.as_ref()
        };
        let bytes = fetch(f.be, b);
        let n = want.len();
        let a: &[f32] = bytemuck::cast_slice(&bytes[..n * 4]);
        let ids_bytes = fetch(f.be, f.ids.as_ref());
        let ids: &[u32] = bytemuck::cast_slice(&ids_bytes[..f.rows * (U + 2) * 4]);
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        for (i, (&a, &b)) in a.iter().zip(want).enumerate() {
            if expert {
                let asn = i / f.ne;
                let row = asn / P;
                let slot = asn % P;
                let h = slot == U || (ids[f.rows * U + row] & (1 << slot)) != 0;
                if hit_only && !h {
                    continue;
                }
            }
            let e = (a - b).abs();
            assert!(
                a.is_finite() && e <= ABS + REL * b.abs(),
                "numeric i={i} a={a} b={b} abs={e}"
            );
            max_abs = max_abs.max(e);
            max_rel = max_rel.max(e / (b.abs().max(ABS)));
        }
        assert!(bytes[bytes.len() - G..].iter().all(|&b| b == 0xa5));
        (max_abs, max_rel)
    }
    fn guards(&self) {
        for b in [
            &self.f.gate,
            &self.f.up,
            &self.f.act,
            &self.f.down,
            &self.f.out,
            &self.partial,
            &self.counters,
        ] {
            let x = fetch(self.f.be, b.as_ref());
            assert!(x[x.len() - G..].iter().all(|&x| x == 0xa5));
        }
        let counts = fetch(self.f.be, self.counters.as_ref());
        assert!(counts[..self.f.rows * P * 4].iter().all(|&v| v == 0));
        let h = unsafe { std::slice::from_raw_parts(self.f.host.as_ptr(), self.f.frame) };
        for role in 0..3 {
            let x = fetch(self.f.be, self.f.weights[role].as_ref());
            let at = self.f.role_offsets[role];
            assert_eq!(
                &x[..self.f.strides[role] * self.f.experts],
                &h[at..at + self.f.strides[role] * self.f.experts]
            );
            assert!(x[x.len() - G..].iter().all(|&x| x == 0xa5));
        }
    }
    fn readonly_guards(&self) {
        let f = &self.f;
        let x = fetch(f.be, f.x.as_ref());
        assert_eq!(
            &x[..self.input_values.len() * 4],
            bytemuck::cast_slice::<f32, u8>(&self.input_values)
        );
        assert!(x[x.len() - G..].iter().all(|&v| v == 0xa5));
        let host = unsafe { std::slice::from_raw_parts(f.host.as_ptr(), f.frame * f.frames) };
        assert_eq!(
            fingerprint(host),
            self.source_hash,
            "imported source changed"
        );
        for (role, b) in self.shared.iter().enumerate() {
            let spec = block_spec(DType::Q8_0);
            let pattern =
                infr_testkit::synth_weight(DType::Q8_0, spec.block_elems * 64, 771 + role as u32);
            let got = fetch(f.be, b.as_ref());
            let n = f.ne * f.ff / spec.block_elems * spec.block_bytes;
            for chunk in got[..n].chunks(pattern.len()) {
                assert_eq!(chunk, &pattern[..chunk.len()], "Shared weights changed");
            }
            assert!(got[got.len() - G..].iter().all(|&v| v == 0xa5));
        }
    }
    fn missing_output_is_poison(&self) {
        let f = &self.f;
        let bytes = fetch(f.be, f.down.as_ref());
        let v: &[f32] = bytemuck::cast_slice(&bytes[..f.rows * P * f.ne * 4]);
        let ids_bytes = fetch(f.be, f.ids.as_ref());
        let ids: &[u32] = bytemuck::cast_slice(&ids_bytes[..f.rows * (U + 2) * 4]);
        for row in 0..f.rows {
            for slot in 0..U {
                if ids[f.rows * U + row] & (1 << slot) == 0 {
                    assert!(
                        v[(row * P + slot) * f.ne..(row * P + slot + 1) * f.ne]
                            .iter()
                            .all(|v| v.is_nan()),
                        "M output changed during H"
                    );
                }
            }
        }
    }
}

#[derive(Clone)]
struct Down {
    k: ComputeKernel,
    nr: u32,
    tree: bool,
    name: String,
}
impl Down {
    fn record(&self, f: &FullLayer<'_>, r: &Recorder<'_>, bank: u32) {
        let a = &f.f;
        let addr = f.shared[2].device_addr().unwrap();
        let push = [
            a.ff as u32,
            a.ne as u32,
            P as u32,
            (2 * a.experts) as u32,
            1,
            a.rows as u32,
            0,
            0,
            0,
            511,
            bank,
            addr as u32,
            (addr >> 32) as u32,
            U as u32,
        ];
        r.dispatch(
            self.k,
            &[
                Recorder::vkb(a.lut.as_ref()),
                Recorder::vkb(a.act.as_ref()),
                Recorder::vkb(a.ids.as_ref()),
                Recorder::vkb(a.lut.as_ref()),
                Recorder::vkb(f.scales.as_ref()),
                Recorder::vkb(a.down.as_ref()),
            ],
            1,
            bytemuck::cast_slice(&push),
            (a.rows * P * a.ne.div_ceil(self.nr as usize)) as u32,
        );
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HType {
    Native,
    GuAct,
    Tiled,
    Split,
    Last,
}
#[derive(Clone)]
struct Head {
    kind: HType,
    k: ComputeKernel,
    k2: ComputeKernel,
    param: u32,
    local: u32,
    grid: bool,
    name: String,
}
impl Head {
    fn gu_activation(&self, f: &FullLayer<'_>, r: &Recorder<'_>, bank: u32) {
        let a = &f.f;
        let mut b = Vec::new();
        if self.grid {
            b.push(Recorder::vkb(match a.dt[0] {
                DType::Iq2S => a.be.iq2s_grid.as_ref().unwrap().as_ref(),
                _ => a.be.iq3s_grid.as_ref().unwrap().as_ref(),
            }));
        }
        b.extend([
            Recorder::vkb(a.x.as_ref()),
            Recorder::vkb(a.ids.as_ref()),
            Recorder::vkb(a.lut.as_ref()),
            Recorder::vkb(a.act.as_ref()),
        ]);
        let outputs = self.local / 64 * self.param;
        r.dispatch(
            self.k,
            &b,
            1,
            bytemuck::cast_slice(&f.push(bank)),
            (a.rows * P * a.ff.div_ceil(outputs as usize)) as u32,
        );
    }
    fn record(&self, f: &FullLayer<'_>, r: &Recorder<'_>, down: &Down) {
        let a = &f.f;
        match self.kind {
            HType::Native => {
                f.gu(r, 1);
                f.act(r, 1);
                down.record(f, r, 1);
            }
            HType::GuAct => {
                self.gu_activation(f, r, 1);
                down.record(f, r, 1);
            }
            HType::Tiled => {
                r.dispatch(
                    self.k,
                    &[
                        Recorder::vkb(a.x.as_ref()),
                        Recorder::vkb(a.ids.as_ref()),
                        Recorder::vkb(a.lut.as_ref()),
                        Recorder::vkb(f.scales.as_ref()),
                        Recorder::vkb(a.down.as_ref()),
                    ],
                    1,
                    bytemuck::cast_slice(&f.push(self.param)),
                    (a.rows * P * self.param as usize) as u32,
                );
            }
            HType::Split | HType::Last => {
                let parts = a.ff.div_ceil(self.param as usize);
                let push = f.push(parts as u32);
                let mut bindings = vec![
                    Recorder::vkb(a.x.as_ref()),
                    Recorder::vkb(a.ids.as_ref()),
                    Recorder::vkb(a.lut.as_ref()),
                    Recorder::vkb(f.partial.as_ref()),
                ];
                if self.kind == HType::Last {
                    bindings.extend([
                        Recorder::vkb(f.counters.as_ref()),
                        Recorder::vkb(f.scales.as_ref()),
                        Recorder::vkb(a.down.as_ref()),
                    ]);
                }
                r.dispatch(
                    self.k,
                    &bindings,
                    if self.kind == HType::Last { 4 } else { 1 },
                    bytemuck::cast_slice(&push),
                    (a.rows * P * parts) as u32,
                );
                if self.kind == HType::Last {
                    return;
                }
                r.dispatch(
                    self.k2,
                    &[
                        Recorder::vkb(f.partial.as_ref()),
                        Recorder::vkb(a.ids.as_ref()),
                        Recorder::vkb(a.lut.as_ref()),
                        Recorder::vkb(f.scales.as_ref()),
                        Recorder::vkb(a.down.as_ref()),
                    ],
                    1,
                    bytemuck::cast_slice(&push),
                    ((a.rows * P * a.ne) as u32).div_ceil(128),
                );
            }
        }
    }
}
#[derive(Clone)]
struct Tail {
    k: ComputeKernel,
    local: u32,
    nr: u32,
    name: String,
    fused: bool,
    gu: Option<Head>,
}
impl Tail {
    fn record(&self, f: &FullLayer<'_>, r: &Recorder<'_>, down: &Down) {
        let a = &f.f;
        if let Some(gu) = &self.gu {
            gu.gu_activation(f, r, 2);
        } else {
            f.gu(r, 2);
            f.act(r, 2);
        }
        if self.fused {
            r.dispatch(
                self.k,
                &[
                    Recorder::vkb(a.act.as_ref()),
                    Recorder::vkb(a.ids.as_ref()),
                    Recorder::vkb(a.lut.as_ref()),
                    Recorder::vkb(a.down.as_ref()),
                    Recorder::vkb(f.scales.as_ref()),
                    Recorder::vkb(a.out.as_ref()),
                ],
                1,
                bytemuck::cast_slice(&[
                    a.ne as u32,
                    a.ff as u32,
                    a.rows as u32,
                    U as u32,
                    a.experts as u32,
                    (2 * a.experts) as u32,
                ]),
                (a.rows * a.ne.div_ceil((self.local / 32 * self.nr) as usize)) as u32,
            );
        } else {
            down.record(f, r, 2);
            f.sum(r, 1);
        }
    }
}

#[derive(Clone)]
struct Plan {
    old: bool,
    original: bool,
    head: Head,
    tail: Tail,
    down: Down,
    aux: bool,
    groups: u32,
    name: String,
}
impl Plan {
    fn head(&self, f: &FullLayer<'_>, r: &Recorder<'_>) {
        if self.old {
            f.gu(r, 1);
        } else {
            self.head.record(f, r, &self.down);
        }
    }
    fn tail(&self, f: &FullLayer<'_>, r: &Recorder<'_>) {
        if self.old {
            if let Some(gu) = &self.tail.gu {
                gu.gu_activation(f, r, 2);
                f.act(r, 1);
            } else {
                f.gu(r, 2);
                f.act(r, 0);
            }
            if self.original {
                f.projection(r, 2, 0);
                f.original_sum(r);
            } else {
                self.down.record(f, r, 0);
                f.sum(r, 1);
            }
        } else {
            self.tail.record(f, r, &self.down);
        }
    }
    fn independent_full(&self) -> bool {
        !self.old && (self.aux || matches!(self.head.kind, HType::Tiled | HType::Last))
    }
}
struct Frames {
    one: RecordedCmd,
    pre: RecordedCmd,
    hit: RecordedCmd,
    tail: RecordedCmd,
    _owner: RecordedCmd,
    copy: AuxRecord,
}
impl Frames {
    fn new(f: &FullLayer<'_>, s: &Sync, p: &Plan) -> Self {
        let one = record(f.f.be, |r| {
            s.begin(r);
            let independent = r.independent_dispatch_scope();
            f.copy(r, p.groups);
            p.head(f, r);
            drop(independent);
            r.global_barrier();
            p.tail(f, r);
            s.end(r);
        });
        let pre = record(f.f.be, |r| s.begin(r));
        let hit = record(f.f.be, |r| p.head(f, r));
        let tail = record(f.f.be, |r| {
            r.seed_barrier();
            p.tail(f, r);
            s.end(r);
        });
        let (owner, copy) = AuxRecord::record(
            f.f.be,
            f.f.be.shared.test_aux_compute_family.unwrap(),
            |r| f.copy(r, p.groups),
        );
        Self {
            one,
            pre,
            hit,
            tail,
            _owner: owner,
            copy,
        }
    }
    fn run(&self, s: &Sync, aux: bool, seq: u64) -> (f64, f64) {
        let _lock = s.shared.queue_access.lock().unwrap();
        let d = &s.shared.device;
        let _drain = Draining(&s.shared);
        unsafe { d.reset_fences(&[s.fence]) }.unwrap();
        let clock = Instant::now();
        if aux {
            let value = [seq];
            let ready = [s.ready];
            let done = [s.done];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let cp = [self.copy.cmd];
            let mut bridge = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&value)
                .signal_semaphore_values(&value);
            let queue = unsafe { d.get_device_queue(s.shared.test_aux_compute_family.unwrap(), 0) };
            unsafe {
                d.queue_submit(
                    queue,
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
            let hit = [handle(&self.hit)];
            let tail = [handle(&self.tail)];
            let mut signal =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&value);
            let mut wait = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&value);
            let submits = [
                vk::SubmitInfo::default()
                    .command_buffers(&pre)
                    .signal_semaphores(&ready)
                    .push_next(&mut signal),
                vk::SubmitInfo::default().command_buffers(&hit),
                vk::SubmitInfo::default()
                    .command_buffers(&tail)
                    .wait_semaphores(&done)
                    .wait_dst_stage_mask(&stages)
                    .push_next(&mut wait),
            ];
            unsafe { d.queue_submit(s.shared.queue, &submits, s.fence) }.unwrap();
        } else {
            let cmds = [handle(&self.one)];
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    s.fence,
                )
            }
            .unwrap();
        }
        unsafe { d.wait_for_fences(&[s.fence], true, u64::MAX) }.unwrap();
        (s.micros(), clock.elapsed().as_secs_f64() * 1e6)
    }
}

fn bench(f: &FullLayer<'_>, s: &Sync, body: impl Fn(&Recorder<'_>)) -> f64 {
    const REPEAT: usize = 4;
    let tape = record(f.f.be, |r| {
        s.begin(r);
        for _ in 0..REPEAT {
            body(r);
            r.global_barrier();
        }
        s.end(r);
    });
    for _ in 0..3 {
        tape.replay().unwrap();
    }
    let mut samples = Vec::new();
    for _ in 0..8 {
        tape.replay().unwrap();
        samples.push(s.micros() / REPEAT as f64);
    }
    median(samples)
}
fn down_candidates(be: &VulkanBackend, fmt: &str) -> Vec<Down> {
    let mut v = Vec::new();
    for tree in [false, true] {
        for nr in [1, 2, 4, 8] {
            let name = format!("down-{fmt}-{}-n{nr}", if tree { "tree" } else { "sg" });
            v.push(Down {
                k: external(be, &name, 6, 56),
                nr,
                tree,
                name,
            });
        }
    }
    v
}
fn heads(be: &VulkanBackend, fmt: &str, down: &Down) -> Vec<Head> {
    let mut v = vec![Head {
        kind: HType::Native,
        k: down.k,
        k2: down.k,
        param: 0,
        local: 0,
        grid: false,
        name: "native-full".into(),
    }];
    for local in [64, 128, 256] {
        for nr in [1, 2, 4, 8] {
            for grid in [false, true] {
                if grid && (fmt == "q5k" || local == 256 || nr == 1) {
                    continue;
                }
                let name = format!(
                    "guact-{fmt}-l{local}-n{nr}{}",
                    if grid { "-buffer" } else { "" }
                );
                v.push(Head {
                    kind: HType::GuAct,
                    k: external(be, &name, if grid { 5 } else { 4 }, 64),
                    k2: down.k,
                    param: nr,
                    local,
                    grid,
                    name,
                });
            }
        }
    }
    for local in [128, 256, 512, 1024] {
        let name = format!("tiled-{fmt}-l{local}");
        let k = external(be, &name, 5, 64);
        for tiles in [1, 2, 4, 8, 16, 32] {
            v.push(Head {
                kind: HType::Tiled,
                k,
                k2: k,
                param: tiles,
                local,
                grid: false,
                name: format!("{name}-tiles{tiles}"),
            });
        }
    }
    let reduce = external(be, "reduce32", 5, 64);
    for chunk in [32, 64, 128] {
        let name = format!("partial-{fmt}-b{chunk}");
        v.push(Head {
            kind: HType::Split,
            k: external(be, &name, 4, 64),
            k2: reduce,
            param: chunk,
            local: 128,
            grid: false,
            name,
        });
        for tile in [0, 16, 32, 64, 128] {
            let name = format!("last-{fmt}-b{chunk}-t{tile}");
            v.push(Head {
                kind: HType::Last,
                k: external(be, &name, 7, 64),
                k2: reduce,
                param: chunk,
                local: 128,
                grid: false,
                name,
            });
        }
    }
    v
}
fn tails(be: &VulkanBackend, fmt: &str, down: &Down) -> Vec<Tail> {
    let mut v = vec![Tail {
        k: down.k,
        local: 0,
        nr: 0,
        name: "native-down-sum".into(),
        fused: false,
        gu: None,
    }];
    for local in [32, 64, 128] {
        for nr in [1, 2, 4, 8] {
            let name = format!("misssum-{fmt}-l{local}-n{nr}");
            v.push(Tail {
                k: external(be, &name, 6, 24),
                local,
                nr,
                name,
                fused: true,
                gu: None,
            });
        }
    }
    v
}

#[test]
#[ignore = "explicit idle XTX; fully optimized Shared+weighted FFN comparison, no models"]
fn full_hit_shared_optimized_matrix() {
    let be = backend();
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    assert!(be.shared.test_aux_compute_family.is_some());
    for (name, fmt, ne, ff, dt) in [
        ("35b_q5k", "q5k", 2048, 512, [DType::Q5K; 3]),
        (
            "flash_iq2s",
            "iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        ),
        (
            "flash_iq3s",
            "iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        ),
    ] {
        for rows in [1usize, 2, 4] {
            let mut f = FullLayer::new(&be, name, ne, ff, dt, rows);
            let s = Sync::new(&be);
            let mut seq = 0u64;
            f.input(0, 1.);
            f.setup(4, 0);
            let (ref_h, _) = f.reference();
            let down_fmt = if fmt == "q5k" { "q5k" } else { "iq4nl" };
            let mut dscore = Vec::new();
            for down in down_candidates(&be, down_fmt) {
                f.poison();
                record(&be, |r| {
                    f.gu(r, 1);
                    f.act(r, 1);
                    down.record(&f, r, 1);
                })
                .replay()
                .unwrap();
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    f.missing_output_is_poison();
                    f.check(&ref_h, true, true)
                }))
                .is_err()
                {
                    println!(
                        "FULL_REJECT device={device} fmt={fmt} rows={rows} stage=down name={}",
                        down.name
                    );
                    continue;
                }
                let us = bench(&f, &s, |r| down.record(&f, r, 1));
                println!(
                    "FULL_DOWN device={device} fmt={fmt} rows={rows} name={} gpu_us={us}",
                    down.name
                );
                dscore.push((us, down));
            }
            dscore.sort_by(|a, b| a.0.total_cmp(&b.0));
            let down = dscore
                .first()
                .expect("valid weighted native Down")
                .1
                .clone();
            let mut hscore = Vec::new();
            for h in heads(&be, fmt, &down) {
                let mut valid = true;
                let mut time = 0.;
                let mut err = (0f32, 0f32);
                for amp in [1f32, 512.] {
                    f.input(0, amp);
                    f.setup(4, 0);
                    let (ref_h, _) = f.reference();
                    f.poison();
                    let tape = record(&be, |r| h.record(&f, r, &down));
                    tape.replay().unwrap();
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        f.missing_output_is_poison();
                        f.check(&ref_h, true, true)
                    })) {
                        Ok(e) => {
                            err.0 = err.0.max(e.0);
                            err.1 = err.1.max(e.1);
                        }
                        Err(_) => {
                            valid = false;
                            break;
                        }
                    }
                    if amp == 1. {
                        time = bench(&f, &s, |r| h.record(&f, r, &down));
                    }
                }
                if valid {
                    println!("FULL_HEAD device={device} fmt={fmt} rows={rows} name={} gpu_us={time} abs={} rel={}",h.name,err.0,err.1);
                    hscore.push((time, h));
                } else {
                    println!(
                        "FULL_REJECT device={device} fmt={fmt} rows={rows} stage=head name={}",
                        h.name
                    );
                }
            }
            hscore.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut finalists = Vec::new();
            for kind in [
                HType::Native,
                HType::GuAct,
                HType::Tiled,
                HType::Split,
                HType::Last,
            ] {
                if let Some((us, h)) = hscore.iter().find(|(_, h)| h.kind == kind) {
                    println!("FULL_HEAD_WIN device={device} fmt={fmt} rows={rows} kind={kind:?} name={} gpu_us={us}",h.name);
                    finalists.push(h.clone());
                }
            }
            assert!(finalists.iter().any(|h| h.kind == HType::Native));
            f.input(0, 1.);
            f.setup(4, 0);
            let mut tscore = Vec::new();
            let mut tail_candidates = tails(&be, down_fmt, &down);
            if let Some(gu) = finalists.iter().find(|h| h.kind == HType::GuAct) {
                let fused_gu: Vec<_> = tail_candidates
                    .iter()
                    .cloned()
                    .map(|mut t| {
                        t.gu = Some(gu.clone());
                        t.name += "+guact";
                        t
                    })
                    .collect();
                tail_candidates.extend(fused_gu);
            }
            for tail in tail_candidates {
                let mut valid = true;
                for amp in [512f32, 1.] {
                    f.input(0, amp);
                    f.setup(4, 0);
                    let (_, ref_y) = f.reference();
                    record(&be, |r| {
                        r.copy(
                            f.reference.as_ref(),
                            0,
                            f.f.down.as_ref(),
                            0,
                            f.f.rows * P * f.f.ne * 4,
                        );
                        r.global_barrier();
                        tail.record(&f, r, &down);
                    })
                    .replay()
                    .unwrap();
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        f.check(&ref_y, false, false)
                    }))
                    .is_err()
                    {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    println!(
                        "FULL_REJECT device={device} fmt={fmt} rows={rows} stage=tail name={}",
                        tail.name
                    );
                    continue;
                }
                let us = bench(&f, &s, |r| tail.record(&f, r, &down));
                println!(
                    "FULL_TAIL device={device} fmt={fmt} rows={rows} name={} gpu_us={us}",
                    tail.name
                );
                tscore.push((us, tail));
            }
            tscore.sort_by(|a, b| a.0.total_cmp(&b.0));
            let native_tail = tscore
                .iter()
                .find(|(_, t)| !t.fused && t.gu.is_none())
                .unwrap()
                .1
                .clone();
            let mut tail_final = Vec::new();
            for fused in [false, true] {
                for gu in [false, true] {
                    if let Some((_, t)) = tscore
                        .iter()
                        .find(|(_, t)| t.fused == fused && t.gu.is_some() == gu)
                    {
                        tail_final.push(t.clone());
                    }
                }
            }
            let native_head = finalists
                .iter()
                .find(|h| h.kind == HType::Native)
                .unwrap()
                .clone();
            let make = |old: bool,
                        original: bool,
                        head: Head,
                        tail: Tail,
                        aux: bool,
                        groups: u32|
             -> Plan {
                let name = if old {
                    format!(
                        "old-{}{}-{}-g{groups}",
                        if original { "original" } else { "weighted" },
                        if tail.gu.is_some() { "+guact" } else { "" },
                        if aux { "aux" } else { "main" }
                    )
                } else {
                    format!(
                        "new-{}-{}-{}-g{groups}",
                        head.name,
                        tail.name,
                        if aux { "aux" } else { "main" }
                    )
                };
                Plan {
                    old,
                    original,
                    head,
                    tail,
                    down: down.clone(),
                    aux,
                    groups,
                    name,
                }
            };
            let production = make(
                true,
                true,
                native_head.clone(),
                native_tail.clone(),
                false,
                8,
            );
            let mut plans = Vec::new();
            for aux in [false, true] {
                for groups in [4, 8, 16] {
                    for original in [true, false] {
                        for t in tail_final
                            .iter()
                            .filter(|t| !t.fused && (!original || t.gu.is_none()))
                        {
                            plans.push(make(
                                true,
                                original,
                                native_head.clone(),
                                t.clone(),
                                aux,
                                groups,
                            ));
                        }
                    }
                    for head in &finalists {
                        for tail in &tail_final {
                            plans.push(make(false, false, head.clone(), tail.clone(), aux, groups));
                        }
                    }
                }
            }
            f.input(0, 1.);
            let frames: Vec<_> = plans.iter().map(|p| Frames::new(&f, &s, p)).collect();
            let train_miss = [1usize, 4, 7];
            let mut times = vec![vec![Vec::new(); plans.len()]; train_miss.len()];
            for (case, &miss) in train_miss.iter().enumerate() {
                f.setup(miss, 0);
                let (_, ref_y) = f.reference();
                for round in 0..10 {
                    let order: Vec<_> = if round % 2 == 0 {
                        (0..plans.len()).collect()
                    } else {
                        (0..plans.len()).rev().collect()
                    };
                    // Every paired arm must read the same physical RAM frame.
                    f.setup(miss, round * plans.len());
                    for i in order {
                        if round == 0 {
                            f.poison();
                        }
                        seq += 1;
                        let t = frames[i].run(&s, plans[i].aux, seq);
                        if round == 0 {
                            f.check(&ref_y, false, false);
                            f.guards();
                        }
                        if round >= 2 {
                            times[case][i].push(t.0);
                        }
                    }
                }
            }
            let mut ranked: Vec<_> = (0..plans.len())
                .map(|i| {
                    (
                        times.iter().map(|v| median(v[i].clone())).sum::<f64>()
                            / train_miss.len() as f64,
                        i,
                    )
                })
                .collect();
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (us, i) in &ranked {
                let cases: Vec<_> = times.iter().map(|v| median(v[*i].clone())).collect();
                println!("FULL_JOINT device={device} fmt={fmt} rows={rows} plan={} old={} complete={} gpu_us={us} train_miss={train_miss:?} cases_us={cases:?}",plans[*i].name,plans[*i].old,plans[*i].independent_full());
            }
            let old_best = plans[ranked.iter().find(|(_, i)| plans[*i].old).unwrap().1].clone();
            let new_best = plans[ranked
                .iter()
                .find(|(_, i)| plans[*i].independent_full())
                .expect("independent full H candidate")
                .1]
                .clone();
            let control = plans[ranked
                .iter()
                .find(|(_, i)| !plans[*i].old && !plans[*i].independent_full())
                .unwrap()
                .1]
                .clone();
            println!("FULL_FROZEN device={device} fmt={fmt} rows={rows} down={} old={} new={} partial={}",down.name,old_best.name,new_best.name,control.name);
            drop(frames);
            // Fresh input and routed-slot order. Choices are frozen before this sweep.
            f.input(1, 1.);
            for miss in 0..=U {
                f.setup(miss, 1000 + miss);
                let (ref_h, ref_y) = f.reference();
                let validation = [
                    production.clone(),
                    old_best.clone(),
                    new_best.clone(),
                    control.clone(),
                ];
                let frames: Vec<_> = validation.iter().map(|p| Frames::new(&f, &s, p)).collect();
                let mut samples = vec![Vec::new(); 4];
                let mut max_abs = 0f32;
                let mut max_rel = 0f32;
                for round in 0..20 {
                    let order: Vec<_> = if round % 2 == 0 {
                        (0..4).collect()
                    } else {
                        (0..4).rev().collect()
                    };
                    f.setup(miss, 2000 + round * 4);
                    for i in order {
                        if round == 0 {
                            f.poison();
                        }
                        seq += 1;
                        let t = frames[i].run(&s, validation[i].aux, seq);
                        if round == 0 {
                            let e = f.check(&ref_y, false, false);
                            max_abs = max_abs.max(e.0);
                            max_rel = max_rel.max(e.1);
                            f.guards();
                            if !validation[i].old {
                                let e = f.check(&ref_h, true, true);
                                max_abs = max_abs.max(e.0);
                                max_rel = max_rel.max(e.1);
                            }
                        }
                        if round >= 4 {
                            samples[i].push(t);
                        }
                    }
                }
                let gpu: Vec<_> = samples
                    .iter()
                    .map(|v| median(v.iter().map(|t| t.0).collect()))
                    .collect();
                let wall: Vec<_> = samples
                    .iter()
                    .map(|v| median(v.iter().map(|t| t.1).collect()))
                    .collect();
                let delta = median(
                    samples[2]
                        .iter()
                        .zip(&samples[1])
                        .map(|(n, o)| n.0 - o.0)
                        .collect(),
                );
                println!("FULL_RESULT device={device} fmt={fmt} rows={rows} miss={miss} bytes={} gpu_us={gpu:?} wall_us={wall:?} new_minus_old_paired_us={delta} max_abs={max_abs} max_rel={max_rel} samples={samples:?}",f.f.strides.iter().sum::<usize>()*miss);
                // Separate bookend-only probes are explanatory lower bounds,
                // not an assertion that subtracting them proves overlap.
                for (label, p) in [("old", &old_best), ("new", &new_best)] {
                    let _ = f.reference();
                    let head = bench(&f, &s, |r| p.head(&f, r));
                    let copy = bench(&f, &s, |r| f.copy(r, p.groups));
                    let tail = bench(&f, &s, |r| p.tail(&f, r));
                    println!("FULL_COMPONENT device={device} fmt={fmt} rows={rows} miss={miss} plan={label} head_us={head} copy_us={copy} tail_us={tail} ideal_overlap_us={} serial_us={}",head.max(copy)+tail,head+copy+tail);
                }
            }
            f.readonly_guards();
            f.guards();
            println!("FULL_READONLY_OK device={device} fmt={fmt} rows={rows}");
        }
    }
}
