//! Unit-only GPU recipe selection. The policy is frozen from an earlier run,
//! indexed by device task contents; every token reuses the same recording.
use super::*;

struct Selector {
    policy: Box<dyn Buffer>,
    args: Box<dyn Buffer>,
    kernel: ComputeKernel,
    ilp: ComputeKernel,
    choices: Vec<[u32; 4]>,
}
fn probe(
    be: &VulkanBackend,
    file: &str,
    name: &'static str,
    nb: usize,
    push: u32,
) -> ComputeKernel {
    let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_ADAPTIVE_SPV").unwrap());
    let bytes = std::fs::read(root.join(file)).unwrap();
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    be.kernel_sg(name, &words, nb, push, 32)
}
impl Selector {
    fn new(f: &FullLayer<'_>, fmt: &str, rows: usize) -> Self {
        let input =
            std::fs::read_to_string(std::env::var_os("MOE4ALL_ADAPTIVE_POLICY").unwrap()).unwrap();
        let choices: Vec<[u32; 4]> = (0..=8)
            .map(|miss| {
                let fields: Vec<_> = input
                    .lines()
                    .map(|l| l.split_whitespace().collect::<Vec<_>>())
                    .find(|v| {
                        v.len() == 5
                            && v[0] == fmt
                            && v[1] == rows.to_string()
                            && v[2] == miss.to_string()
                    })
                    .unwrap();
                [fields[3].parse().unwrap(), fields[4].parse().unwrap(), 0, 0]
            })
            .collect();
        let policy = raw(f.f.be, 9 * 16);
        f.f.be
            .upload(policy.as_ref(), bytemuck::cast_slice(&choices))
            .unwrap();
        Self {
            policy,
            args: raw(f.f.be, 80),
            kernel: probe(f.f.be, "select.spv", "adaptive_copy_select", 4, 4),
            ilp: probe(f.f.be, "copy-compute-ilp4.spv", "adaptive_copy_ilp4", 2, 4),
            choices,
        }
    }
    fn prepare(&self, f: &FullLayer<'_>, payload: &Payloads, r: &Recorder<'_>, force: u32) {
        r.dispatch(
            self.kernel,
            &[
                Recorder::vkb(f.f.journal.as_ref()),
                Recorder::vkb(payload.jobs[0].as_ref()),
                Recorder::vkb(self.policy.as_ref()),
                Recorder::vkb(self.args.as_ref()),
            ],
            1,
            bytemuck::bytes_of(&force),
            1,
        );
        // Task-list and parameter writes must reach both indirect command fetch
        // and vertex/compute consumers before either possible copy starts.
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier(
                r.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ,
                    )],
                &[],
                &[],
            );
        }
    }
    fn copy(&self, f: &FullLayer<'_>, payload: &Payloads, r: &Recorder<'_>) {
        let args = Recorder::vkb_exact(self.args.as_ref());
        let bs = [
            Recorder::vkb(f.f.journal.as_ref()),
            Recorder::vkb(payload.jobs[0].as_ref()),
        ];
        let k = r.kernel(
            "gpu_resident_copy_payload1024",
            crate::gemm::gpu_resident_copy_payload_spv(true),
            2,
            4,
        );
        r.dispatch_indirect(
            k,
            &bs,
            0,
            bytemuck::bytes_of(&0u32),
            args.buffer,
            args.offset + 16,
        );
        r.dispatch_indirect(
            self.ilp,
            &bs,
            0,
            bytemuck::bytes_of(&0u32),
            args.buffer,
            args.offset + 28,
        );
    }
    fn check(&self, f: &FullLayer<'_>, miss: usize, force: u32) {
        let bytes = fetch(f.f.be, self.args.as_ref());
        assert!(bytes[bytes.len() - G..].iter().all(|&x| x == 0xa5));
        let a: &[u32] = bytemuck::cast_slice(&bytes[..80]);
        assert_eq!(a[14], 0, "GPU task-list validation failed");
        assert_eq!(a[10], miss as u32);
        let expected_vertex =
            miss != 0 && (force == 2 || (force == 0 && self.choices[miss][0] != 0));
        assert_eq!(a[12] != 0, expected_vertex);
        assert_eq!(a[0], if expected_vertex { 4096 } else { 0 });
        assert_eq!(a[15], (miss * 3) as u32);
        assert_eq!(a[11] as usize, miss * f.f.strides.iter().sum::<usize>());
        assert_eq!(a[16], 1);
        assert!(
            usize::from(a[0] != 0) + usize::from(a[4] != 0) + usize::from(a[7] != 0)
                == usize::from(miss != 0)
        );
    }
}

struct Guard {
    vertex: VertexCopy,
    cu: ComputeKernel,
    ilp: ComputeKernel,
    policy: Box<dyn Buffer>,
    metadata: Box<dyn Buffer>,
    choices: Vec<[u32; 4]>,
}
impl Guard {
    fn new(
        f: &FullLayer<'_>,
        payload: &Payloads,
        sel: &Selector,
        force_cu: bool,
        audit: bool,
    ) -> Self {
        let mut choices = sel.choices.clone();
        if force_cu {
            for c in &mut choices {
                c[0] = 0;
            }
        }
        let policy = raw(f.f.be, 9 * 16);
        let metadata = raw(f.f.be, 32);
        f.f.be
            .upload(policy.as_ref(), bytemuck::cast_slice(&choices))
            .unwrap();
        let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_ADAPTIVE_SPV").unwrap());
        let suffix = if audit { "-audit" } else { "" };
        let bytes = std::fs::read(root.join(format!("guard-vertex{suffix}.spv"))).unwrap();
        Self {
            vertex: VertexCopy::from_bytes(
                f,
                payload,
                &bytes,
                Some([policy.as_ref(), metadata.as_ref()]),
            ),
            cu: probe(
                f.f.be,
                &format!("guard-cu{suffix}.spv"),
                if audit {
                    "adaptive_guard_cu_audit"
                } else {
                    "adaptive_guard_cu"
                },
                4,
                4,
            ),
            ilp: probe(
                f.f.be,
                &format!("guard-ilp{suffix}.spv"),
                if audit {
                    "adaptive_guard_ilp_audit"
                } else {
                    "adaptive_guard_ilp"
                },
                4,
                4,
            ),
            policy,
            metadata,
            choices,
        }
    }
    fn record(&self, f: &FullLayer<'_>, payload: &Payloads, r: &Recorder<'_>) {
        self.vertex.record(r, 4096);
        let bs = [
            Recorder::vkb(f.f.journal.as_ref()),
            Recorder::vkb(payload.jobs[0].as_ref()),
            Recorder::vkb(self.policy.as_ref()),
            Recorder::vkb(self.metadata.as_ref()),
        ];
        r.dispatch(self.cu, &bs, 1, bytemuck::bytes_of(&0u32), 4);
        r.dispatch(self.ilp, &bs, 1, bytemuck::bytes_of(&0u32), 32);
    }
    fn check(&self, f: &FullLayer<'_>, miss: usize) {
        let bytes = fetch(f.f.be, self.metadata.as_ref());
        assert!(bytes[bytes.len() - G..].iter().all(|&x| x == 0xa5));
        let a: &[u32] = bytemuck::cast_slice(&bytes[..32]);
        let c = self.choices[miss];
        let want = if miss == 0 {
            0
        } else if c[0] != 0 {
            2
        } else {
            c[1]
        };
        assert_eq!(a[0], miss as u32);
        assert_eq!(a[1], want);
        assert_eq!(a[2] as usize, miss * f.f.strides.iter().sum::<usize>());
        assert_eq!(a[3], (miss * 3) as u32);
        assert_eq!(&a[4..6], &c[..2]);
        assert_eq!(a[6], 0);
        assert_eq!(a[7], 0xadc0ffee);
    }
}
fn guarded_tape(
    f: &FullLayer<'_>,
    p: &Plan,
    payload: &Payloads,
    g: &Guard,
    s: &Sync,
) -> RecordedCmd {
    record(f.f.be, |r| {
        s.begin(r);
        event_reset_boundary(r);
        let scope = r.independent_dispatch_scope();
        g.record(f, payload, r);
        p.head.gu_activation(f, r, 1);
        r.global_barrier();
        p.down.record(f, r, 1);
        join_vertex(r);
        drop(scope);
        p.tail.record(f, r, &p.down);
        publish(r);
        s.end(r);
    })
}

#[derive(Clone, Copy, Debug)]
enum Adaptive {
    Cu,
    Auto,
    ForcedCu,
    ForcedVertex,
}
impl Adaptive {
    fn force(self) -> u32 {
        match self {
            Self::Cu | Self::ForcedCu => 1,
            Self::Auto => 0,
            Self::ForcedVertex => 2,
        }
    }
}
fn publish(r: &Recorder<'_>) {
    unsafe {
        r.be.shared.device.cmd_pipeline_barrier(
            r.cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)],
            &[],
            &[],
        );
    }
}
fn adaptive_tape(
    f: &FullLayer<'_>,
    p: &Plan,
    payload: &Payloads,
    vertex: &VertexCopy,
    sel: &Selector,
    s: &Sync,
    kind: Adaptive,
) -> RecordedCmd {
    record(f.f.be, |r| {
        s.begin(r);
        event_reset_boundary(r);
        sel.prepare(f, payload, r, kind.force());
        // Explicit parameter publication above replaces the generic entry
        // barrier. H and the copy destinations are proved disjoint by Payloads.
        r.suppress_sync(true);
        let scope = IndependentScope(r);
        if !matches!(kind, Adaptive::Cu) {
            vertex.record_inner(r, 4096, Some(sel.args.as_ref()));
        }
        sel.copy(f, payload, r);
        p.head.gu_activation(f, r, 1);
        r.global_barrier();
        p.down.record(f, r, 1);
        if !matches!(kind, Adaptive::Cu) {
            join_vertex(r);
        }
        drop(scope);
        p.tail.record(f, r, &p.down);
        publish(r);
        s.end(r);
    })
}

#[test]
#[ignore = "explicit locked GPU; adaptive expert-copy unit only"]
fn gpu_selects_expert_copy_schedule() {
    let be = backend();
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let s = Sync::new(&be);
    let full = std::env::var("MOE4ALL_ADAPTIVE_MATRIX").as_deref() == Ok("1");
    let shapes = [
        ("q5k", 2048, 512, [DType::Q5K; 3]),
        ("iq2s", 2560, 640, [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]),
        ("iq3s", 2560, 640, [DType::Iq3S, DType::Iq3S, DType::Iq4Nl]),
    ];
    let specs = [
        (Schedule::ComputeUg, 4096),
        (Schedule::ComputeUg, 8192),
        (Schedule::ComputeUg256, 4096),
        (Schedule::ComputeUg256, 8192),
        (Schedule::ComputeUgIlp4, 4096),
        (Schedule::ComputeUgIlp4, 8192),
        (Schedule::VertexFull, 4096),
    ];
    let kinds = [
        Adaptive::Cu,
        Adaptive::Auto,
        Adaptive::ForcedCu,
        Adaptive::ForcedVertex,
    ];
    for (fmt, ne, ff, dt) in shapes {
        for rows in [1, 2, 4] {
            if !full
                && ((fmt == "q5k" && rows != 1) || (fmt == "iq2s" && rows == 2) || fmt == "iq3s")
            {
                continue;
            }
            let mut f = FullLayer::new(&be, fmt, ne, ff, dt, rows);
            f.input(1, 1.);
            let p = selected(&be, &device, fmt, rows);
            let mut payload = Payloads::new(&f, 1);
            payload.update(&mut f, 4, 0);
            let vertex = VertexCopy::new(&f, &payload, false);
            let sel = Selector::new(&f, fmt, rows);
            let guards = [
                Guard::new(&f, &payload, &sel, false, false),
                Guard::new(&f, &payload, &sel, true, false),
            ];
            let audits = [
                Guard::new(&f, &payload, &sel, false, true),
                Guard::new(&f, &payload, &sel, true, true),
            ];
            let audit_tapes: Vec<_> = audits
                .iter()
                .map(|g| guarded_tape(&f, &p, &payload, g, &s))
                .collect();
            let mut cmds: Vec<_> = specs
                .iter()
                .map(|&(k, n)| tape(&f, &p, &payload, &vertex, &s, k, n, None))
                .collect();
            cmds.extend(
                kinds
                    .iter()
                    .map(|&k| adaptive_tape(&f, &p, &payload, &vertex, &sel, &s, k)),
            );
            cmds.extend(guards.iter().map(|g| guarded_tape(&f, &p, &payload, g, &s)));
            let misses = if full {
                (0..=8).collect::<Vec<_>>()
            } else {
                vec![0, 1, 4, 8]
            };
            // Each graph remains identical across misses, source frames and tokens.
            // Alternate the request contents; never tell the GPU which branch won.
            let miss_order: Vec<_> = misses
                .iter()
                .step_by(2)
                .chain(misses.iter().skip(1).step_by(2))
                .copied()
                .collect();
            for miss in miss_order {
                payload.update(&mut f, miss, 0);
                let (experts, want) = f.reference();
                // Branch telemetry is a separate audited shader variant. It
                // never adds register pressure/stores to formal copy timing.
                for (g, cmd) in audits.iter().zip(&audit_tapes) {
                    f.poison();
                    cmd.replay().unwrap();
                    g.check(&f, miss);
                    f.check(&want, false, false);
                    f.check(&experts, true, true);
                    f.guards();
                }
                let warm = std::time::Instant::now();
                while warm.elapsed() < std::time::Duration::from_millis(300) {
                    for cmd in &cmds {
                        cmd.replay().unwrap();
                    }
                }
                let mut samples = vec![vec![]; cmds.len()];
                for round in 0..40 {
                    payload.update(&mut f, miss, round + 171);
                    let mut order: Vec<_> =
                        (0..cmds.len()).map(|i| (i + round) % cmds.len()).collect();
                    if round % 2 == 1 {
                        order.reverse();
                    }
                    for i in order {
                        if round == 0 {
                            f.poison();
                        }
                        cmds[i].replay().unwrap();
                        let us = s.micros();
                        if round == 0 {
                            f.check(&want, false, false);
                            f.check(&experts, true, true);
                            f.guards();
                        }
                        if i >= specs.len()
                            && i < specs.len() + kinds.len()
                            && (round == 0 || round == 39)
                        {
                            sel.check(&f, miss, kinds[i - specs.len()].force());
                        }
                        if round >= 8 {
                            samples[i].push(us);
                        }
                    }
                }
                for (i, sample) in samples.iter().enumerate() {
                    let name = if i < specs.len() {
                        format!("{:?}-{}", specs[i].0, specs[i].1)
                    } else if i < specs.len() + kinds.len() {
                        format!("GPU{:?}", kinds[i - specs.len()])
                    } else {
                        ["GPUGuardAuto", "GPUGuardCu"][i - specs.len() - kinds.len()].into()
                    };
                    println!("ADAPTIVE_RESULT fmt={fmt} rows={rows} miss={miss} kind={name} gpu_us={} samples={sample:?}",median(sample.clone()));
                }
            }
            f.readonly_guards();
        }
    }
}
