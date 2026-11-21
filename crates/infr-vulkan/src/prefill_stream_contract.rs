//! Same production quantized kernels for monolithic and streamed Miss work.
use super::*;
use crate::recorder::prefill_stream::{Policy, State, FLAGS};

struct WavePart {
    hf: [Box<dyn Buffer>; 7],
    table: Box<dyn Buffer>,
}
impl WavePart {
    fn new<const R: usize>(f: &FixtureShape<'_, R, 512, 10>) -> Self {
        let p = Partition::new(f, 0);
        let mut hf = p.hf;
        hf[5] = make(f.be, 6 * 512 * 8);
        hf[6] = make(f.be, 128);
        Self { hf, table: p.table }
    }
    fn partition<const R: usize>(
        &self,
        f: &FixtureShape<'_, R, 512, 10>,
        r: &Recorder<'_>,
        mask: &dyn Buffer,
    ) {
        r.moe_prefill_partition(
            f.counts.as_ref(),
            f.offsets.as_ref(),
            self.table.as_ref(),
            self.hf.each_ref().map(|b| b.as_ref()),
            512,
            0,
            [0, 512, 1024],
            [0; 16],
            NFF,
            Some(mask),
        );
    }
    fn math<const R: usize>(
        &self,
        f: &FixtureShape<'_, R, 512, 10>,
        r: &Recorder<'_>,
        prepare: bool,
        phase: u32,
    ) {
        for role in 0..3 {
            if role == 2 && !prepare {
                r.silu_mul_quant_q8_partition(
                    f.scratch[3].as_ref(),
                    Some(f.scratch[4].as_ref()),
                    f.scratch[5].as_ref(),
                    f.scratch[6].as_ref(),
                    f.scratch[7].as_ref(),
                    self.hf[4].as_ref(),
                    self.hf[6].as_ref(),
                    R * 10,
                    NFF,
                    None,
                    phase,
                    true,
                );
            }
            if role == 1 && !prepare {
                r.suppress_sync(true);
            }
            let (qa, da, sa, out, k, n) = if role == 2 {
                (5, 6, 7, 8, NFF, NE)
            } else {
                (0, 1, 2, 3 + role, NE, NFF)
            };
            r.matmul_mmq_experts_partition(
                f.dtypes[role],
                "stream_unit_math",
                f.scratch[qa].as_ref(),
                f.scratch[da].as_ref(),
                infr_core::tensor::moe_mmq_needs_sact(f.dtypes[role])
                    .then_some(f.scratch[sa].as_ref()),
                0,
                0,
                self.hf[5].as_ref(),
                role * 512 + if phase == 0 { 0 } else { 3 * 512 },
                self.hf[phase as usize * 2].as_ref(),
                self.hf[phase as usize * 2 + 1].as_ref(),
                f.scratch[out].as_ref(),
                R,
                k,
                n,
                512,
                10,
                512,
                Some((self.hf[6].as_ref(), phase, role as u32, prepare)),
            );
            if role == 1 && !prepare {
                r.suppress_sync(false);
            }
        }
    }
}

#[test]
#[ignore = "explicit idle Native SDMA GPU; real quantized FFN, complete-expert waves and CU fallback"]
fn prefill_stream_copy_and_math_contract() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    cfg.paging.prefill_hit_first = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 << 20).unwrap();
    // The reference's sliced chain requires uniform assignments per expert (256*10/512=5).
    let f = FixtureShape::<256, 512, 10>::new(&be, [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]);
    let reference = record(&be, |r| {
        f.prefix(r);
        f.chain(r, 0, 512, f.counts.as_ref(), f.offsets.as_ref());
        f.reduce(r);
        r.publish_host_reads();
    });
    reference.replay().unwrap();
    let want = f.output();
    let pool = crate::native_sdma::Pool::new(&be).expect("Native SDMA required by explicit test");
    for missing in [0, 1, 7, 64, 256, 512] {
        println!("STREAM_QUALIFY missing={missing}");
        let hits = 512 - missing;
        let p = Payload::new(&f, hits);
        let part = WavePart::new(&f);
        let mut header = [0u32; 32];
        header[0] = 1;
        header[1] = (missing * 3) as u32;
        header[6] = missing as u32;
        for e in 0..hits {
            header[16 + e / 32] |= 1 << (e % 32);
        }
        be.upload(p.work.as_ref(), bytemuck::cast_slice(&header))
            .unwrap();
        let state = State::new(&be, Policy::default()).unwrap();
        let recording = pool.checkout().unwrap();
        let entry = recording.add_progress(512 * 3).unwrap();
        let command = record(&be, |r| {
            for role in 0..3 {
                let stride = f.weights[role].len_bytes() / 512;
                r.zero_bytes(f.weights[role].as_ref(), hits * stride, missing * stride);
            }
            f.prefix(r);
            part.partition(&f, r, p.work.as_ref());
            part.math(&f, r, true, 0);
            let independent = r.independent_dispatch_scope();
            let stream = state.prepare(
                r,
                recording.clone(),
                entry,
                p.jobs.as_ref(),
                p.work.as_ref(),
                p.directory.as_ref(),
                p.spans.as_ref(),
                [0, 512, 1024],
                512,
            );
            part.math(&f, r, false, 0);
            drop(independent);
            for wave in 0..state.policy.waves {
                r.begin_immutable_conditional_at(state.buffer.as_ref(), FLAGS + wave);
                stream.collect(r, p.work.as_ref(), Some(part.hf[6].as_ref()), wave);
                part.partition(&f, r, state.buffer.as_ref());
                part.math(&f, r, false, 0);
                r.end_conditional();
            }
            entry.wait(r, &recording);
            f.reduce(r);
            r.publish_host_reads();
        });
        for replay in 0..3 {
            command.replay().unwrap();
            let got = f.output();
            assert!(
                got == want,
                "missing={missing} replay={replay} first differing byte={:?}",
                got.iter().zip(&want).position(|(a, b)| a != b)
            );
            let mut bytes = vec![0u8; state.buffer.len_bytes()];
            be.download(state.buffer.as_ref(), &mut bytes).unwrap();
            let v: &[u32] = bytemuck::cast_slice(&bytes);
            assert_eq!(v[6], 0);
            assert_eq!(v[1], missing as u32);
            assert_eq!(v[2], missing as u32);
        }
        if missing == 512 {
            be.shared.native_sdma.disable();
            command.replay().unwrap();
            assert!(f.output() == want, "CU prearm fallback");
        }
        f.check_guard();
        println!(
            "STREAM_EXACT missing={missing} repeated=true fallback={}",
            missing == 512
        );
    }
}
