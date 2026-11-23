use std::io::Write;
use std::sync::{Arc, OnceLock};

use super::*;
use infr_cpu::CpuBackend;

#[test]
fn projection_fusion_keeps_each_layers_dtype_boundary() {
    let layers = [
        [Some(DType::Q4K), Some(DType::Q4K), Some(DType::Q4K)],
        [Some(DType::Q4K), Some(DType::Q4K), Some(DType::Q6K)],
        [None, None, None],
        [Some(DType::Q6K), Some(DType::Q6K), Some(DType::Q6K)],
    ];
    let qkv: Vec<_> = layers
        .iter()
        .map(|d| matching_projection_dtypes(d))
        .collect();
    let gu: Vec<_> = layers
        .iter()
        .map(|d| matching_projection_dtypes(&d[..2]))
        .collect();
    assert_eq!(qkv, [true, false, false, true]);
    assert_eq!(gu, [true, true, false, true]);
    assert!(!matching_projection_dtypes(&[]));
}

#[test]
fn mixed_layer_upload_and_graph_fusions_match_split_runner() -> AResult<()> {
    let (file, c) = fixture_layout(false, false, 32, false, true);
    let g = Gguf::open(file.path())?;
    let embedding = OnceLock::new();
    let mut outputs = Vec::new();
    for fuse_weights in [false, true] {
        let backend = PreparingCpu {
            inner: CpuBackend::new(),
            next_calls: Default::default(),
            compile_calls: Default::default(),
            fail_after_execute: Default::default(),
            dynamic: false,
            fuse_weights,
        };
        let mut ec = EngineConfig::default();
        ec.device.ubatch = Some(3);
        ec.kv.dynamic = false;
        ec.kv.type_k = Some(DType::F16);
        ec.kv.type_v = Some(DType::F16);
        ec.sampling.temp = 0.;
        ec.sampling.ignore_eos = true;
        let stable = session_stable(&backend, &g, &c, &ec)?;
        assert_eq!(stable.fuse_gu, [fuse_weights, false]);
        assert_eq!(stable.fuse_qkv, [fuse_weights, false]);
        let bind = crate::seam::cpu_upload_bind(&backend.inner);
        let (tokens, _) = generate_dense_backend(
            &backend,
            &bind,
            &g,
            &c,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &[2, 7, 11, 19, 23, 31, 37],
            4,
            |_| {},
            &mut None,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        outputs.push(tokens);
    }
    assert_eq!(
        outputs[0], outputs[1],
        "mixed GU/QKV upload layout changed greedy output"
    );
    Ok(())
}

/// Exercise shared command-preparation policy with a CPU numerical oracle. Future plans are
/// inspected, never executed; the real Vulkan recording/resource guards have separate tests.
struct PreparingCpu {
    inner: CpuBackend,
    next_calls: std::sync::atomic::AtomicUsize,
    compile_calls: std::sync::atomic::AtomicUsize,
    fail_after_execute: std::sync::atomic::AtomicBool,
    dynamic: bool,
    fuse_weights: bool,
}

// Expose the CPU graph to its executor while exercising the device runner's record-once
// lifetime contract. Tests replace a bound buffer between forwards, requiring a fresh plan.
struct DynamicCpuPlan(infr_core::backend::GraphPlan);

impl Plan for DynamicCpuPlan {
    fn as_any(&self) -> &dyn std::any::Any {
        &self.0
    }

    fn dynamic_positions(&self) -> bool {
        true
    }
}

impl Backend for PreparingCpu {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        let mut caps = self.inner.capabilities();
        caps.combined_gu = self.fuse_weights;
        caps
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::error::Result<Box<dyn Buffer>> {
        self.inner.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: BufferUsage,
    ) -> infr_core::error::Result<Box<dyn Buffer>> {
        self.inner.alloc_uninit(bytes, usage)
    }
    fn upload(&self, buffer: &dyn Buffer, bytes: &[u8]) -> infr_core::error::Result<()> {
        self.inner.upload(buffer, bytes)
    }
    fn download(&self, buffer: &dyn Buffer, bytes: &mut [u8]) -> infr_core::error::Result<()> {
        self.inner.download(buffer, bytes)
    }
    fn compile(&self, graph: &Graph) -> infr_core::error::Result<Box<dyn Plan>> {
        self.compile_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if self.dynamic && graph.retarget_single_decode.is_some() {
            return Ok(Box::new(DynamicCpuPlan(infr_core::backend::GraphPlan {
                graph: graph.clone(),
            })));
        }
        self.inner.compile(graph)
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::error::Result<()> {
        self.inner.execute(plan, bindings)?;
        if self
            .fail_after_execute
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Err(infr_core::error::backend(
                "injected failure after KV mutation",
            ));
        }
        Ok(())
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.inner.sync()
    }
    fn supports_async_compile(&self) -> bool {
        true
    }
    fn supports_execution_lookahead(&self) -> bool {
        true
    }
    fn execute_with_lookahead(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
        next: Option<(&dyn Plan, &Bindings, &[usize])>,
    ) -> infr_core::error::Result<()> {
        if let Some((future, _, positions)) = next {
            let graph = &future
                .as_any()
                .downcast_ref::<infr_core::backend::GraphPlan>()
                .unwrap()
                .graph;
            assert_eq!(positions.len(), 1);
            for op in &graph.ops {
                if let Op::Attention { pos, .. } | Op::WriteKv { pos, .. } = op {
                    assert_eq!(*pos as usize, positions[0]);
                }
            }
            self.next_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.execute(plan, bindings)
    }
}

#[test]
fn stage_budget_prices_only_owned_kv_and_checkpoint_layers() {
    for recurrent in [false, true] {
        let (_file, c) = fixture(recurrent, false);
        for ctx in [128, 32769] {
            for dtype in [DType::F16, DType::Q8_0] {
                let total = crate::seam::kv_bytes_estimate_fmt(&c, ctx, false, 256, dtype, dtype);
                let stages = [0..1, 1..2]
                    .into_iter()
                    .map(|layers| {
                        crate::seam::layer_scope::LayerScope {
                            layers,
                            total_layers: 2,
                        }
                        .kv_bytes(&c, ctx, false, 256, dtype, dtype)
                    })
                    .sum::<u64>();
                assert_eq!(
                    stages, total,
                    "recurrent={recurrent}, ctx={ctx}, dtype={dtype:?}"
                );
            }
        }
    }
}

#[test]
fn stage_single_frontier_and_recurrent_state_match_cpu() -> AResult<()> {
    check_stage_batches(None, &[1])
}

#[test]
fn local_session_device_adapter_matches_existing_token_policy() -> AResult<()> {
    for flash in [false, true] {
        let (file, cfg) = fixture(!flash, flash);
        let g = Gguf::open(file.path())?;
        let embedding = OnceLock::new();
        let backend = PreparingCpu {
            inner: CpuBackend::new(),
            next_calls: Default::default(),
            compile_calls: Default::default(),
            fail_after_execute: Default::default(),
            dynamic: false,
            fuse_weights: false,
        };
        let bind = BindWeight::new(|_name, bytes, dtype, _numel| {
            let bytes = bytes.materialize();
            let buffer = backend.alloc(bytes.len().max(4), BufferUsage::Weights)?;
            backend.upload(buffer.as_ref(), &bytes)?;
            Ok((buffer, dtype))
        });
        let mut ec = EngineConfig::default();
        ec.kv.dynamic = false;
        ec.kv.type_k = Some(DType::F16);
        ec.kv.type_v = Some(DType::F16);
        ec.sampling.temp = 0.;
        ec.sampling.ignore_eos = true;
        let mut warm = StageSession::new(&ec);
        let prompt = vec![2, 7, 11, 13];
        generate_dense_backend_stage(
            &backend,
            &bind,
            None,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &prompt[..3],
            None,
            None,
            &mut warm,
            64,
            0..2,
            0,
            3,
            false,
            false,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )?;
        let mut primary = warm.state.take();
        let mut reference_slot = StageSession::new(&ec);
        generate_dense_backend_stage(
            &backend,
            &bind,
            None,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &prompt[..3],
            None,
            None,
            &mut reference_slot,
            64,
            0..2,
            0,
            3,
            false,
            false,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )?;
        let mut reference = reference_slot.state.take();
        let request = crate::sampling::RequestCtx::new(Default::default());
        let prompts = vec![prompt];
        let ends = vec![prompts[0].len()];
        let boundaries = [[None; super::super::TURN_CHECKPOINT_COUNT]];
        let mut samplers = vec![crate::sampling::ParallelSampler::new(
            &request,
            &ec.sampling,
        )];
        let mut guards = [crate::sampling::Qwen4ReasoningEosGuard::default()];
        let mut delivered = Vec::new();
        let mut callback = |_: usize, id| {
            delivered.push(id);
            true
        };
        let mut peer_outputs = Vec::new();
        let mut prompt_secs = Vec::new();
        let mut decode_secs = Vec::new();
        let mut parallel = ParallelDecodeRequest {
            prompts: &prompts,
            prompt_ends: &ends,
            checkpoint_boundaries: &boundaries,
            mrope_plans: &[None],
            peers: &mut [],
            peer_outputs: &mut peer_outputs,
            prompt_secs: &mut prompt_secs,
            decode_secs: &mut decode_secs,
            samplers: &mut samplers,
            reasoning_guards: &mut guards,
            on_token: ParallelTokenCallback::Legacy(&mut callback),
            yield_requested: None,
            hidden: None,
        };
        let got = device_decode::generate(
            &backend,
            &bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            5,
            &mut primary,
            64,
            &mut parallel,
            None,
        )?;
        assert_eq!(
            backend
                .next_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            5
        );
        let (expected, _) = generate_dense_backend(
            &backend,
            &bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &prompts[0],
            5,
            |_| {},
            &mut reference,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        assert_eq!(got, expected, "flash={flash}");
        assert_eq!(delivered, got);
        assert_eq!(
            primary.as_ref().unwrap().cached,
            reference.as_ref().unwrap().cached
        );
        assert_eq!(guards, [crate::sampling::Qwen4ReasoningEosGuard::default()]);
        assert!(decode_secs[0] > 0.);
    }
    Ok(())
}

#[test]
fn device_sampling_uses_request_parameters_after_plan_reuse() -> AResult<()> {
    check_device_sampling(None)
}

#[test]
fn host_sampling_policy_and_completion_use_the_same_device_forward() -> AResult<()> {
    #[derive(Debug)]
    struct Select(std::sync::atomic::AtomicUsize);
    impl crate::pipeline::HostTokenSelector for Select {
        fn select(&self, logits: Vec<f32>) -> AResult<Option<u32>> {
            assert_eq!(logits.len(), 64);
            assert!(logits.iter().any(|value| value.is_finite()));
            Ok(
                match self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) {
                    0 => Some(5),
                    1 => Some(9),
                    _ => None,
                },
            )
        }
    }
    for (qwen35, flashnext) in [(false, false), (true, false), (false, true)] {
        let (file, cfg) = fixture(qwen35, flashnext);
        let g = Gguf::open(file.path())?;
        let embedding = OnceLock::new();
        let mut ec = EngineConfig::default();
        ec.kv.dynamic = false;
        ec.kv.type_k = Some(DType::F16);
        ec.kv.type_v = Some(DType::F16);
        ec.sampling.ignore_eos = true;
        let backend = CpuBackend::new();
        let bind = crate::seam::cpu_upload_bind(&backend);
        let mut slot = StageSession::new(&ec);
        slot.host_selector = Some(Arc::new(Select(std::sync::atomic::AtomicUsize::new(0))));
        let mut history = vec![2, 7, 11];
        for (step, expected) in [Some(5), Some(9), None].into_iter().enumerate() {
            let start = if step == 0 { 0 } else { history.len() - 1 };
            let payload = generate_dense_backend_stage(
                &backend,
                &bind,
                None,
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embedding, &g),
                None,
                &history,
                None,
                None,
                &mut slot,
                64,
                0..2,
                start,
                history.len() - start,
                (history.len() - start) == 1,
                true,
                &mut [],
                &mut Vec::new(),
                None,
                None,
            )?;
            match expected {
                Some(token) => {
                    assert_eq!(payload, StagePayload::Token(token));
                    history.push(token);
                }
                None => assert_eq!(payload, StagePayload::Stopped),
            }
        }
        assert_eq!(slot.state.as_ref().unwrap().cached.len(), history.len());
    }
    Ok(())
}

#[test]
#[ignore = "explicit Vulkan device; checks GPU sampling with request-local overrides"]
fn device_gpu_sampling_keeps_overrides_after_plan_reuse() -> AResult<()> {
    check_device_sampling(Some(
        std::env::var("MOE4ALL_TEST_PIPELINE_DEVICE")?.parse()?,
    ))
}

fn check_device_sampling(device: Option<usize>) -> AResult<()> {
    let (file, cfg) = fixture_width(true, false, if device.is_some() { 128 } else { 32 });
    let g = Gguf::open(file.path())?;
    let embedding = OnceLock::new();
    let mut ec = EngineConfig::default();
    ec.kv.dynamic = false;
    ec.kv.type_k = Some(DType::F16);
    ec.kv.type_v = Some(DType::F16);
    ec.sampling.temp = 0.;
    ec.sampling.ignore_eos = true;
    let backend: Box<dyn Backend> = match device {
        Some(device) => Box::new(infr_vulkan::VulkanBackend::new_on_with(
            device,
            Arc::new(ec.clone()),
        )?),
        None => Box::new(CpuBackend::new()),
    };
    let bind = BindWeight::new(|_name, bytes, dtype, _numel| {
        let bytes = bytes.materialize();
        let buffer = backend.alloc(bytes.len().max(4), BufferUsage::Weights)?;
        backend.upload(buffer.as_ref(), &bytes)?;
        Ok((buffer, dtype))
    });
    let reference_backend = CpuBackend::new();
    let reference_bind = crate::seam::cpu_upload_bind(&reference_backend);
    let mut session = StageSession::new(&ec);
    let mut history = vec![2, 7, 11];
    for (step, (temp, top_k, top_p)) in [(0.8, 7, 0.9), (0.8, 7, 0.9), (0.4, 5, 0.7)]
        .into_iter()
        .enumerate()
    {
        let request = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
            temp: Some(temp),
            top_k: Some(top_k),
            top_p: Some(top_p),
            seed: Some(42),
            ..Default::default()
        });
        let (reference, _) = generate_dense_backend(
            &reference_backend,
            &reference_bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &history,
            1,
            |_| {},
            &mut None,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&request),
            None,
            None,
        )?;
        // Reset just the RNG here to compare against a fresh seeded request at each frontier.
        // KV and the previous graph remain live, including when the sampling constants change.
        session.sampler = crate::sampling::ParallelSampler::new(&request, &ec.sampling);
        let start = if step == 0 { 0 } else { history.len() - 1 };
        let StagePayload::Token(token) = generate_dense_backend_stage(
            backend.as_ref(),
            &bind,
            None,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &history,
            None,
            None,
            &mut session,
            64,
            0..2,
            start,
            history.len() - start,
            (history.len() - start) == 1,
            true,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )?
        else {
            panic!("expected a token");
        };
        assert_eq!(token, reference[0], "request-local sampling at step {step}");
        if step > 0 {
            let io = session.io.as_ref().unwrap();
            let prepared = io.prepared.as_ref().unwrap();
            assert!(
                prepared.stochastic,
                "request overrides must keep GPU sampling"
            );
            assert!(io.gpu_logits, "do not read back the full vocabulary");
            if let Some(plan) = prepared
                .plan
                .as_any()
                .downcast_ref::<infr_core::backend::GraphPlan>()
            {
                assert!(plan.graph.ops.iter().any(|op| matches!(op,
                    Op::Sample { temp: t, top_k: k, top_p: p, .. }
                        if t.to_bits() == temp.to_bits() && *k as usize == top_k
                            && p.to_bits() == top_p.to_bits()
                )));
            }
        }
        history.push(token);
    }
    Ok(())
}

#[test]
fn failed_device_forward_invalidates_kv_and_can_prefill_again() -> AResult<()> {
    let (file, cfg) = fixture(true, false);
    let g = Gguf::open(file.path())?;
    let embedding = OnceLock::new();
    let backend = PreparingCpu {
        inner: CpuBackend::new(),
        next_calls: Default::default(),
        compile_calls: Default::default(),
        fail_after_execute: Default::default(),
        dynamic: false,
        fuse_weights: false,
    };
    let bind = crate::seam::cpu_upload_bind(&backend.inner);
    let mut ec = EngineConfig::default();
    ec.kv.dynamic = false;
    ec.kv.type_k = Some(DType::F16);
    ec.kv.type_v = Some(DType::F16);
    ec.sampling.temp = 0.;
    let mut session = StageSession::new(&ec);
    let run = |session: &mut StageSession, history: &[u32], start, sample| {
        generate_dense_backend_stage(
            &backend,
            &bind,
            None,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            history,
            None,
            None,
            session,
            64,
            0..2,
            start,
            history.len() - start,
            (history.len() - start) == 1,
            sample,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )
    };
    let history = [2, 7, 11, 13];
    run(&mut session, &history[..3], 0, false)?;
    assert_eq!(session.state.as_ref().unwrap().cached, history[..3]);
    // Execute the real recurrent graph, then report an error before the logical frontier commits.
    // Retaining the old prefix would let another turn reuse recurrent state one token ahead.
    backend
        .fail_after_execute
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let error = run(&mut session, &history, 3, true).unwrap_err();
    assert!(error
        .to_string()
        .contains("injected failure after KV mutation"));
    assert!(session.state.as_ref().unwrap().cached.is_empty());
    let StagePayload::Token(retried) = run(&mut session, &history, 0, true)? else {
        panic!("expected retry token");
    };
    let StagePayload::Token(fresh) = run(&mut StageSession::new(&ec), &history, 0, true)? else {
        panic!("expected reference token");
    };
    assert_eq!(retried, fresh);
    assert_eq!(session.state.as_ref().unwrap().cached, history);
    Ok(())
}

#[test]
fn dynamic_device_recording_rebuilds_after_bound_buffer_replacement() -> AResult<()> {
    let (file, cfg) = fixture(true, false);
    let g = Gguf::open(file.path())?;
    let embedding = OnceLock::new();
    let backend = PreparingCpu {
        inner: CpuBackend::new(),
        next_calls: Default::default(),
        compile_calls: Default::default(),
        fail_after_execute: Default::default(),
        dynamic: true,
        fuse_weights: false,
    };
    let bind = BindWeight::new(|_name, bytes, dtype, _numel| {
        let bytes = bytes.materialize();
        let buffer = backend.alloc(bytes.len().max(4), BufferUsage::Weights)?;
        backend.upload(buffer.as_ref(), &bytes)?;
        Ok((buffer, dtype))
    });
    let mut ec = EngineConfig::default();
    ec.kv.dynamic = false;
    ec.kv.type_k = Some(DType::F16);
    ec.kv.type_v = Some(DType::F16);
    ec.sampling.temp = 0.;
    let mut session = StageSession::new(&ec);
    let run = |session: &mut StageSession, history: &[u32], start, sample| {
        generate_dense_backend_stage(
            &backend,
            &bind,
            None,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            history,
            None,
            None,
            session,
            64,
            0..2,
            start,
            history.len() - start,
            (history.len() - start) == 1,
            sample,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )
    };
    let mut history = vec![2, 7, 11];
    run(&mut session, &history, 0, false)?;
    history.push(13);
    let StagePayload::Token(token) = run(&mut session, &history, 3, true)? else {
        panic!("expected a token");
    };
    history.push(token);
    let before = backend
        .compile_calls
        .load(std::sync::atomic::Ordering::Relaxed);
    let state = session.state.as_mut().unwrap();
    let k_identity = state.kbufs[0].as_ref() as *const dyn Buffer as *const ();
    // Preserve bytes but replace V alone: K is deliberately unchanged. Replaying the previous
    // plan would retain the old device buffer; a fresh CPU graph also has the new position.
    let mut bytes = vec![0; state.vbufs[0].len_bytes()];
    backend.download(state.vbufs[0].as_ref(), &mut bytes)?;
    let replacement = backend.alloc(bytes.len(), BufferUsage::KvCache)?;
    backend.upload(replacement.as_ref(), &bytes)?;
    state.vbufs[0] = replacement;
    assert_eq!(
        k_identity,
        state.kbufs[0].as_ref() as *const dyn Buffer as *const ()
    );
    assert!(matches!(
        run(&mut session, &history, 4, true)?,
        StagePayload::Token(_)
    ));
    assert!(
        backend
            .compile_calls
            .load(std::sync::atomic::Ordering::Relaxed)
            > before,
        "buffer replacement must not reuse a record-once plan"
    );
    Ok(())
}

#[test]
#[ignore = "requires MOE4ALL_TEST_PIPELINE_DEVICE; independent-row execution is a Vulkan contract"]
fn stage_batches_keep_one_to_eight_independent_frontiers_and_recurrent_states() -> AResult<()> {
    check_stage_batches(
        Some(std::env::var("MOE4ALL_TEST_PIPELINE_DEVICE")?.parse()?),
        &[1, 2, 4, 8],
    )
}

#[test]
#[ignore = "explicit Vulkan device; validates mixed fixed/paged expert boundaries"]
fn fixed_and_paged_expert_layers_match_full_resident_gpu() -> AResult<()> {
    use crate::seam::{layer_scope::LayerScope, vulkan_moe_binder_scoped};
    let device = std::env::var("MOE4ALL_TEST_PIPELINE_DEVICE")?.parse()?;
    for (qwen35, flash) in [(true, false), (false, true)] {
        let (file, c) = fixture_width(qwen35, flash, 128);
        let g = Gguf::open(file.path())?;
        let embedding = OnceLock::new();
        for pinned in ["0", "1", "all"] {
            let mut ec = EngineConfig::default();
            ec.device.ubatch = Some(8);
            // Exercise resident microtiles on both sides of a same-device paged span.
            ec.device.resident_prefill_ubatch = 2;
            ec.device.ram_budget = Some(infr_core::SizeSpec::Bytes(128 * 1024 * 1024));
            // Keep both simultaneously live backends bounded now that resident MoE also owns
            // an elastic arena; the fixture must not consume all physical room before its peer.
            ec.device.vram_budget = Some(infr_core::SizeSpec::Bytes(6 * 1024 * 1024 * 1024));
            ec.paging.cache = Some(infr_core::SizeSpec::Bytes(8 * 1024 * 1024));
            ec.paging.host_dma = false;
            ec.paging.resident_layers = pinned.to_owned();
            ec.kv.dynamic = false;
            ec.kv.type_k = Some(DType::F16);
            ec.kv.type_v = Some(DType::F16);
            ec.sampling.temp = 0.;
            ec.sampling.seed = Some(1);
            let mut reference_ec = ec.clone();
            reference_ec.device.resident_prefill_ubatch = 0;
            let reference =
                infr_vulkan::VulkanBackend::new_on_with(device, Arc::new(reference_ec.clone()))?;
            let mixed = infr_vulkan::VulkanBackend::new_on_with(device, Arc::new(ec.clone()))?;
            let memory_plan = crate::seam::vulkan_weight_plan_scoped(&mixed, &g, &c, &ec, None)?;
            assert_eq!(
                memory_plan.minimum_pageable_expert_bytes == 0,
                pinned == "all"
            );
            let mut ref_session = StageSession::new(&ec);
            let mut mixed_session = StageSession::new(&ec);
            let mut history = vec![2, 7, 11];
            for step in 0..8 {
                let start = if step == 0 { 0 } else { history.len() - 1 };
                if step == 2 || step == 5 {
                    // Odd Prefill tails after Decode, then back to Decode. The final tile
                    // samples once and must commit the entire logical block, not just its tail.
                    history.extend_from_slice(&[19, 23, 31, 37]);
                }
                let rows = history.len() - start;
                let raw_bind = BindWeight::new(|_name, bytes, dtype, _numel| {
                    let bytes = bytes.materialize();
                    let buffer = reference.alloc(bytes.len().max(4), BufferUsage::Weights)?;
                    reference.upload(buffer.as_ref(), &bytes)?;
                    Ok((buffer, dtype))
                });
                let want = generate_dense_backend_stage(
                    &reference,
                    &raw_bind,
                    None,
                    &g,
                    &c,
                    &reference_ec,
                    TokenEmbd::new(&embedding, &g),
                    None,
                    &history,
                    None,
                    None,
                    &mut ref_session,
                    64,
                    0..2,
                    start,
                    rows,
                    rows == 1,
                    true,
                    &mut [],
                    &mut Vec::new(),
                    None,
                    None,
                )?;
                let (bind, finish) = vulkan_moe_binder_scoped(
                    &mixed,
                    &g,
                    &c,
                    &ec,
                    step == 0,
                    64,
                    Some(LayerScope {
                        layers: 0..2,
                        total_layers: 2,
                    }),
                )?;
                let got = generate_dense_backend_stage(
                    &mixed,
                    &bind,
                    finish.as_deref(),
                    &g,
                    &c,
                    &ec,
                    TokenEmbd::new(&embedding, &g),
                    None,
                    &history,
                    None,
                    None,
                    &mut mixed_session,
                    64,
                    0..2,
                    start,
                    rows,
                    rows == 1,
                    true,
                    &mut [],
                    &mut Vec::new(),
                    None,
                    None,
                )?;
                let (StagePayload::Token(want), StagePayload::Token(got)) = (want, got) else {
                    panic!("expected sampled tokens")
                };
                assert_eq!(
                    got, want,
                    "qwen35={qwen35}, flash={flash}, pinned={pinned}, step={step}"
                );
                if step == 0 {
                    let plan = cold_weight_plan(&g, &c, &mixed.capabilities(), &ec)?;
                    let weights = &mixed_session.state.as_ref().unwrap().weights.wbufs;
                    assert_eq!(plan.specs.len(), weights.len());
                    let mut fixed_banks = 0;
                    let mut paged_banks = 0;
                    for (spec, buffer) in plan.specs.iter().zip(weights) {
                        if let Some(layer) = crate::seam::exps_layer(&spec.name)
                            .filter(|_| crate::seam::moe_role_of(&spec.name).is_some())
                        {
                            if pinned == "all" || layer.to_string() == pinned {
                                assert_eq!(buffer.len_bytes(), spec.bytes.next_multiple_of(4));
                                fixed_banks += 1;
                            } else {
                                assert_eq!(buffer.len_bytes(), 4);
                                paged_banks += 1;
                            }
                        }
                    }
                    assert!(fixed_banks > 0);
                    assert_eq!(paged_banks > 0, pinned != "all");
                    assert_eq!(mixed.moe_paged(), pinned != "all");
                }
                history.push(want);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "explicit Vulkan device; validates live Prefill after load-only fallback"]
fn live_prefill_recovers_load_cap_without_relaxing_ring_layout() -> AResult<()> {
    let device = std::env::var("MOE4ALL_TEST_PIPELINE_DEVICE")?.parse()?;
    let (file, c) = fixture_width(true, false, 128);
    let g = Gguf::open(file.path())?;
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(16);
    ec.device.ubatch_specified = true;
    ec.kv.dynamic = false;
    ec.kv.type_k = Some(DType::F16);
    ec.kv.type_v = Some(DType::F16);
    ec.sampling.temp = 0.;
    let pins = Arc::new(crate::seam::PlacementPins::default());
    let _placement = crate::seam::PlacementScope::enter(pins);
    let backend = infr_vulkan::VulkanBackend::new_on_with(device, Arc::new(ec.clone()))?;
    let embedding = OnceLock::new();
    let bind = BindWeight::new(|_name, bytes, dtype, _numel| {
        let bytes = bytes.materialize();
        let buffer = backend.alloc(bytes.len().max(4), BufferUsage::Weights)?;
        backend.upload(buffer.as_ref(), &bytes)?;
        Ok((buffer, dtype))
    });
    let history = (0..17).map(|i| (i % 29 + 2) as u32).collect::<Vec<_>>();
    let run = |session: &mut StageSession, prompt: &[u32], start, sample| {
        generate_dense_backend_stage(
            &backend,
            &bind,
            None,
            &g,
            &c,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            prompt,
            None,
            None,
            session,
            64,
            0..2,
            start,
            prompt.len() - start,
            false,
            sample,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )
    };
    let mut session = StageSession::new(&ec);
    run(&mut session, &history[..3], 0, false)?;
    crate::seam::cap_moe_ubatch(4);
    assert_eq!(session.runtime_prefill_limit(&backend, &g, &c, &ec)?, 16);
    assert_eq!(
        session.plan_runtime_prefill(&backend, &g, &c, &ec, 17, 3, None, None)?,
        Some(16)
    );
    assert_eq!(
        crate::seam::ubatch_rows(&ec),
        4,
        "live permission must not alter load pins"
    );
    assert_eq!(session.prefill_admitted_rows, Some(16));
    let got = run(&mut session, &history, 3, true)?;
    let want = run(&mut StageSession::new(&ec), &history, 0, true)?;
    let (StagePayload::Token(got), StagePayload::Token(want)) = (got, want) else {
        panic!("expected sampled tokens")
    };
    assert_eq!(
        got, want,
        "larger admitted chunk must preserve the sequence frontier"
    );
    session.state.as_mut().unwrap().kv_ring = true;
    assert_eq!(session.runtime_prefill_limit(&backend, &g, &c, &ec)?, 4);
    session.park_runtime_io();
    assert_eq!(session.prefill_admitted_rows, None);
    Ok(())
}

fn check_stage_batches(device: Option<usize>, lane_counts: &[usize]) -> AResult<()> {
    for (qwen35, flashnext) in [(false, false), (true, false), (false, true)] {
        if let Ok(model) = std::env::var("MOE4ALL_TEST_STAGE_MODEL") {
            if (model == "dense" && (qwen35 || flashnext))
                || (model == "qwen35" && !qwen35)
                || (model == "flash" && !flashnext)
            {
                continue;
            }
        }
        let (file, c) = fixture_width(qwen35, flashnext, if device.is_some() { 128 } else { 32 });
        let g = Gguf::open(file.path())?;
        let embedding = OnceLock::new();
        let mut ec = EngineConfig::default();
        ec.kv.dynamic = false;
        ec.kv.type_k = Some(DType::F16);
        ec.kv.type_v = Some(DType::F16);
        ec.sampling.temp = 0.;
        ec.sampling.seed = Some(1);
        ec.sampling.ignore_eos = true;
        ec.kernels.vulkan.no_replay =
            std::env::var("MOE4ALL_TEST_STAGE_STATIC").is_ok_and(|v| v == "1");
        for &lanes in lane_counts {
            let backends: Vec<Box<dyn Backend>> = (0..2)
                .map(|_| -> AResult<Box<dyn Backend>> {
                    Ok(match device {
                        Some(index) => {
                            let backend = infr_vulkan::VulkanBackend::new_on_with(
                                index,
                                std::sync::Arc::new(ec.clone()),
                            )?;
                            if std::env::var("MOE4ALL_TEST_STAGE_UNIFIED").is_ok_and(|v| v == "1") {
                                backend.init_unified_vram(128 * 1024 * 1024)?;
                            }
                            Box::new(backend)
                        }
                        None => Box::new(CpuBackend::new()),
                    })
                })
                .collect::<AResult<_>>()?;
            let mut slots = (0..2)
                .map(|_| {
                    (0..lanes)
                        .map(|_| StageSession::new(&ec))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let prompts = (0..lanes)
                .map(|lane| {
                    (0..3 + lane % 6)
                        .map(|i| ((i * 7 + lane * 3 + 2) % c.vocab) as u32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut histories = Vec::new();
            let mut expected = Vec::new();
            let mut expected_logits = Vec::new();
            for (lane, prompt) in prompts.iter().enumerate() {
                // Compare the split against a whole-model forward on the SAME backend. CPU
                // and native GPU GDN kernels may legitimately choose different near-tie tokens.
                let reference_be: Box<dyn Backend> = match device {
                    Some(index) => Box::new(infr_vulkan::VulkanBackend::new_on_with(
                        index,
                        std::sync::Arc::new(ec.clone()),
                    )?),
                    None => Box::new(CpuBackend::new()),
                };
                let reference_bind = BindWeight::new(|_name, bytes, dtype, _numel| {
                    let bytes = bytes.materialize();
                    let buffer = reference_be.alloc(bytes.len().max(4), BufferUsage::Weights)?;
                    reference_be.upload(buffer.as_ref(), &bytes)?;
                    Ok((buffer, dtype))
                });
                // Match stage chunk boundaries: ordinary generation prefills N-1 then one,
                // while the stage path prefills N rows. GDN chunk arithmetic differs numerically.
                let mut reference_session = StageSession::new(&ec);
                let mut reference_history = prompt.clone();
                let mut reference = Vec::new();
                let mut logits = Vec::new();
                for step in 0..8 {
                    let start = if step == 0 {
                        0
                    } else {
                        reference_history.len() - 1
                    };
                    let rows = reference_history.len() - start;
                    let output = generate_dense_backend_stage(
                        reference_be.as_ref(),
                        &reference_bind,
                        None,
                        &g,
                        &c,
                        &ec,
                        TokenEmbd::new(&embedding, &g),
                        None,
                        &reference_history,
                        None,
                        None,
                        &mut reference_session,
                        64,
                        0..2,
                        start,
                        rows,
                        rows == 1,
                        true,
                        &mut [],
                        &mut Vec::new(),
                        None,
                        None,
                    )?;
                    let StagePayload::Token(token) = output else {
                        panic!("whole-model reference produced no token")
                    };
                    reference.push(token);
                    reference_history.push(token);
                    let mut values = vec![0f32; c.vocab];
                    if step > 0 {
                        reference_be.download(
                            reference_session.io.as_ref().unwrap().logits.as_ref(),
                            bytemuck::cast_slice_mut(&mut values),
                        )?;
                    } else {
                        // The Prefill frontier token is compared directly below. Its large IO
                        // must already be retired; only later Decode rows need debug logits.
                        assert!(reference_session.io.is_none());
                    }
                    logits.push(values);
                }
                expected_logits.push(logits);
                let mut frame = None;
                for stage in 0..2 {
                    let backend = backends[stage].as_ref();
                    let bind = BindWeight::new(|_name, bytes, dtype, _numel| {
                        let bytes = bytes.materialize();
                        let buffer = backend.alloc(bytes.len().max(4), BufferUsage::Weights)?;
                        backend.upload(buffer.as_ref(), &bytes)?;
                        Ok((buffer, dtype))
                    });
                    let result = generate_dense_backend_stage(
                        backend,
                        &bind,
                        None,
                        &g,
                        &c,
                        &ec,
                        TokenEmbd::new(&embedding, &g),
                        None,
                        prompt,
                        frame.take(),
                        None,
                        &mut slots[stage][lane],
                        64,
                        stage..stage + 1,
                        0,
                        prompt.len(),
                        (prompt.len()) == 1,
                        true,
                        &mut [],
                        &mut Vec::new(),
                        None,
                        None,
                    )?;
                    match result {
                        StagePayload::Activations(value) => frame = Some(value),
                        StagePayload::Token(token) => assert_eq!(token, reference[0],
                            "prefill qwen35={qwen35}, flash={flashnext}, lanes={lanes}, lane={lane}"),
                        _ => panic!("unexpected prompt payload"),
                    }
                }
                let mut history = prompt.clone();
                history.push(reference[0]);
                histories.push(std::sync::Arc::new(history));
                expected.push(reference);
            }
            for step in 1..8 {
                let mut next_tokens = vec![0; lanes];
                let mut inputs = (0..lanes)
                    .map(|_| None)
                    .collect::<Vec<Option<ActivationFrame>>>();
                for stage in 0..2 {
                    let (primary, peer_slots) = slots[stage].split_at_mut(1);
                    let mut peers = peer_slots
                        .iter_mut()
                        .enumerate()
                        .map(|(i, slot)| StagePeer {
                            host_selector: None,
                            state: slot.state.take().unwrap(),
                            history: histories[i + 1].clone(),
                            input: inputs[i + 1].take(),
                            sampler: std::mem::replace(
                                &mut slot.sampler,
                                StageSession::new(&ec).sampler,
                            ),
                            reasoning: slot.reasoning.take(),
                            multimodal: None,
                            mrope_cache: None,
                        })
                        .collect::<Vec<_>>();
                    let backend = backends[stage].as_ref();
                    let bind = BindWeight::new(|_name, bytes, dtype, _numel| {
                        let bytes = bytes.materialize();
                        let buffer = backend.alloc(bytes.len().max(4), BufferUsage::Weights)?;
                        backend.upload(buffer.as_ref(), &bytes)?;
                        Ok((buffer, dtype))
                    });
                    let mut outputs = Vec::new();
                    let output = generate_dense_backend_stage(
                        backend,
                        &bind,
                        None,
                        &g,
                        &c,
                        &ec,
                        TokenEmbd::new(&embedding, &g),
                        None,
                        &histories[0],
                        inputs[0].take(),
                        None,
                        &mut primary[0],
                        64,
                        stage..stage + 1,
                        histories[0].len() - 1,
                        1,
                        true,
                        true,
                        &mut peers,
                        &mut outputs,
                        None,
                        None,
                    )?;
                    for (slot, peer) in peer_slots.iter_mut().zip(peers) {
                        slot.state = Some(peer.state);
                        slot.sampler = peer.sampler;
                        slot.reasoning = peer.reasoning;
                    }
                    let mut stage_logits = vec![0f32; if stage == 1 { lanes * c.vocab } else { 0 }];
                    if stage == 1 {
                        backend.download(
                            primary[0].io.as_ref().unwrap().logits.as_ref(),
                            bytemuck::cast_slice_mut(&mut stage_logits),
                        )?;
                    }
                    for (lane, output) in std::iter::once(output).chain(outputs).enumerate() {
                        match output {
                            StagePayload::Activations(frame) => inputs[lane] = Some(frame),
                            StagePayload::Token(token) => {
                                if token != expected[lane][step] {
                                    let want = &expected_logits[lane][step];
                                    let got = &stage_logits[lane * c.vocab..(lane + 1) * c.vocab];
                                    let top = |values: &[f32]| {
                                        let mut order =
                                            values.iter().copied().enumerate().collect::<Vec<_>>();
                                        order.sort_by(|a, b| b.1.total_cmp(&a.1));
                                        order.truncate(4);
                                        order
                                    };
                                    let max_error = got
                                        .iter()
                                        .zip(want)
                                        .map(|(a, b)| (a - b).abs())
                                        .fold(0f32, f32::max);
                                    eprintln!(
                                        "logits mismatch max_abs={max_error} split={:?} whole={:?}",
                                        top(got),
                                        top(want)
                                    );
                                }
                                assert_eq!(token, expected[lane][step],
                                "qwen35={qwen35}, flash={flashnext}, lanes={lanes}, lane={lane}, step={step}");
                                next_tokens[lane] = token;
                            }
                            _ => panic!("unexpected decode payload"),
                        }
                        assert_eq!(
                            slots[stage][lane].state.as_ref().unwrap().cached,
                            *histories[lane]
                        );
                    }
                }
                for (history, token) in histories.iter_mut().zip(next_tokens) {
                    std::sync::Arc::make_mut(history).push(token);
                }
            }
        }
    }
    Ok(())
}

/// Real runner parity without a GPU or downloaded model: a small, nontrivial F32 transformer.
fn fixture(qwen35: bool, flashnext: bool) -> (tempfile::NamedTempFile, Config) {
    fixture_width(qwen35, flashnext, 32)
}

fn fixture_width(qwen35: bool, flashnext: bool, ne: usize) -> (tempfile::NamedTempFile, Config) {
    fixture_moe_width(qwen35, flashnext, ne, qwen35 || flashnext)
}

fn fixture_moe_width(
    qwen35: bool,
    flashnext: bool,
    ne: usize,
    moe: bool,
) -> (tempfile::NamedTempFile, Config) {
    fixture_layout(qwen35, flashnext, ne, moe, false)
}

fn fixture_layout(
    qwen35: bool,
    flashnext: bool,
    ne: usize,
    moe: bool,
    mixed: bool,
) -> (tempfile::NamedTempFile, Config) {
    let nff = ne * 2;
    let hc = ne * 4;
    let c = Config {
        n_layer: 2,
        n_head: 1,
        n_kv: 1,
        n_embd: ne,
        n_ff: nff,
        n_layer_kv_from_start: 2,
        head_dim: ne,
        rope_dim: ne,
        rope_theta: 10000.,
        rms_eps: 1e-5,
        vocab: 64,
        n_ctx_train: 64,
        eos: 63,
        qwen35,
        qwen4exp: flashnext,
        recurrent_layers: if flashnext { vec![true, false] } else { vec![] },
        hc_mult: 4,
        hc_low_rank: 8,
        compress_ratios: if flashnext { vec![0, 4] } else { vec![] },
        indexer_n_head: 1,
        indexer_head_size: 128,
        // GPU independent-row descriptor views use a 256-byte-aligned index row.
        // Sparse selection itself is covered by the QSA module tests.
        indexer_top_k: if ne >= 128 { 64 } else { 4 },
        ple_conv_kernel: 2,
        ple_ngram_size: 2,
        ple_heads_per_ngram: 1,
        ple_head_dim: ne,
        ple_layers: if flashnext { vec![false, true] } else { vec![] },
        ple_layer_multipliers: vec![31, 37],
        ple_head_offsets: vec![0],
        ple_head_vocab_sizes: vec![64],
        ple_eos: 63,
        qk_norm: qwen35 || flashnext,
        attn_out_gate: qwen35 || flashnext,
        full_attn_interval: 2,
        ssm_d_conv: 4,
        ssm_d_state: ne,
        ssm_d_inner: ne,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        moe: moe.then_some(crate::MoeConfig {
            n_expert: 4,
            n_used: 2,
            n_ff_exp: nff,
            scale: 1.,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        }),
        shexp_ff: if qwen35 || flashnext { ne } else { 0 },
        shexp_gated: qwen35,
        ..Default::default()
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut seed = 17u32;
    let mut add = |name: String, dims: Vec<usize>, norm: bool| {
        let values = (0..dims.iter().product::<usize>())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if norm {
                    1.0
                } else {
                    ((seed >> 16) as f32 / 65536. - 0.5) * 0.2
                }
            })
            .collect();
        tensors.push((name, dims, values));
    };
    add("token_embd.weight".into(), vec![ne, 64], false);
    if flashnext {
        add("per_layer_token_embd.weight".into(), vec![ne, 64], false);
        for (name, dims, norm) in [
            ("output_hc_norm.weight", vec![hc], true),
            ("output_hc_down.weight", vec![hc, 8], false),
            ("output_hc_up.weight", vec![8, hc], false),
        ] {
            add(name.into(), dims, norm);
        }
    } else {
        add("output_norm.weight".into(), vec![ne], true);
    }
    for layer in 0..2 {
        if flashnext {
            if layer == 1 {
                for (name, dims, norm) in [
                    ("ple_key", vec![ne, hc], false),
                    ("ple_value", vec![ne, ne], false),
                    ("ple_norm_key", vec![hc], true),
                    ("ple_norm_query", vec![hc], true),
                    ("ple_norm_conv", vec![hc], true),
                    ("ple_conv1d", vec![2, hc], false),
                ] {
                    add(format!("blk.{layer}.{name}.weight"), dims, norm);
                }
            }
            for block in ["attn", "ffn"] {
                for (name, dims, norm) in [
                    ("norm", vec![hc], true),
                    ("down", vec![hc, 8], false),
                    ("up", vec![8, hc], false),
                    ("inject", vec![hc, 4], false),
                ] {
                    add(format!("blk.{layer}.hc_{block}_{name}.weight"), dims, norm);
                }
            }
        } else {
            for name in [
                "attn_norm",
                if qwen35 {
                    "post_attention_norm"
                } else {
                    "ffn_norm"
                },
            ] {
                add(format!("blk.{layer}.{name}.weight"), vec![ne], true);
            }
        }
        if (flashnext || qwen35) && layer == 0 {
            for (name, dims, norm) in [
                ("attn_qkv.weight", vec![ne, ne * 3], false),
                ("attn_gate.weight", vec![ne, ne], false),
                ("ssm_conv1d.weight", vec![4, ne * 3], false),
                ("ssm_alpha.weight", vec![ne, 1], false),
                ("ssm_beta.weight", vec![ne, 1], false),
                ("ssm_a", vec![1], true),
                ("ssm_dt.bias", vec![1], false),
                ("ssm_norm.weight", vec![ne], true),
                ("ssm_out.weight", vec![ne, ne], false),
            ] {
                add(format!("blk.{layer}.{name}"), dims, norm);
            }
        } else {
            for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                let width = if (qwen35 || flashnext) && name == "attn_q" {
                    ne * 2
                } else {
                    ne
                };
                add(format!("blk.{layer}.{name}.weight"), vec![ne, width], false);
            }
            if qwen35 || flashnext {
                for name in ["attn_q_norm", "attn_k_norm"] {
                    add(format!("blk.{layer}.{name}.weight"), vec![ne], true);
                }
            }
            if flashnext {
                for name in ["k_norm", "q_norm"] {
                    add(
                        format!("blk.{layer}.indexer.{name}.weight"),
                        vec![128],
                        true,
                    );
                }
                for name in ["k_proj", "q_proj"] {
                    add(
                        format!("blk.{layer}.indexer.{name}.weight"),
                        vec![ne, 128],
                        false,
                    );
                }
            }
        }
        if moe {
            add(
                format!("blk.{layer}.ffn_gate_inp.weight"),
                vec![ne, 4],
                false,
            );
            for name in ["ffn_gate_exps", "ffn_up_exps"] {
                add(
                    format!("blk.{layer}.{name}.weight"),
                    vec![ne, nff, 4],
                    false,
                );
            }
            add(
                format!("blk.{layer}.ffn_down_exps.weight"),
                vec![nff, ne, 4],
                false,
            );
            if qwen35 {
                add(
                    format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
                    vec![ne, 1],
                    false,
                );
            }
            for name in ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"] {
                add(format!("blk.{layer}.{name}.weight"), vec![ne, ne], false);
            }
        } else {
            for name in ["ffn_gate", "ffn_up"] {
                add(format!("blk.{layer}.{name}.weight"), vec![ne, nff], false);
            }
            add(format!("blk.{layer}.ffn_down.weight"), vec![nff, ne], false);
        }
    }
    let stored = tensors
        .into_iter()
        .map(|(name, dims, values)| {
            let f16 = mixed && (name == "blk.1.ffn_up.weight" || name == "blk.1.attn_v.weight");
            let quantized = name.contains("_exps.weight")
                || (mixed
                    && !f16
                    && ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
                        .iter()
                        .any(|suffix| name.ends_with(suffix)));
            let data = if quantized {
                values
                    .chunks_exact(32)
                    .flat_map(|block| {
                        let max = block.iter().map(|x| x.abs()).fold(0f32, f32::max);
                        let scale = half::f16::from_f32(max / 127.);
                        let mut data = scale.to_bits().to_le_bytes().to_vec();
                        data.extend(block.iter().map(|x| {
                            if max == 0. {
                                0
                            } else {
                                (x / scale.to_f32()).round().clamp(-127., 127.) as i8 as u8
                            }
                        }));
                        data
                    })
                    .collect::<Vec<_>>()
            } else if f16 {
                values
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                    .collect()
            } else {
                bytemuck::cast_slice(&values).to_vec()
            };
            (
                name,
                dims,
                if quantized {
                    8u32
                } else if f16 {
                    1
                } else {
                    0
                },
                data,
            )
        })
        .collect::<Vec<_>>();
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(stored.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    let mut offset = 0u64;
    for (name, dims, dtype, data) in &stored {
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &dim in dims {
            bytes.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&dtype.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        offset += data.len().next_multiple_of(32) as u64;
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    for (_, _, _, data) in stored {
        bytes.extend_from_slice(&data);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
    }
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    (file, c)
}

#[test]
fn actual_runner_split_and_chunked_prefill_match_unsplit_cpu() -> AResult<()> {
    check_runner(false, false)
}

#[test]
fn actual_recurrent_runner_split_and_chunked_prefill_match_unsplit_cpu() -> AResult<()> {
    check_runner(true, false)
}

#[test]
fn actual_hc_qsa_boundary_and_recurrent_slots_match_unsplit_cpu() -> AResult<()> {
    check_runner(false, true)
}

#[test]
fn actual_classic_moe_stages_and_chunked_prefill_match_unsplit_cpu() -> AResult<()> {
    check_runner_fixture(fixture_moe_width(false, false, 32, true), false)
}

fn check_runner(qwen35: bool, flashnext: bool) -> AResult<()> {
    check_runner_fixture(fixture(qwen35, flashnext), flashnext)
}

fn check_runner_fixture(
    (file, c): (tempfile::NamedTempFile, Config),
    flashnext: bool,
) -> AResult<()> {
    let g = Gguf::open(file.path())?;
    let embedding = OnceLock::new();
    let prompt = vec![2, 7, 11, 19, 23, 31, 37];
    for (fmt, temperature) in [DType::F32, DType::F16, DType::Q8_0]
        .into_iter()
        .flat_map(|fmt| {
            [0.0, 0.8]
                .into_iter()
                .map(move |temperature| (fmt, temperature))
        })
    {
        if flashnext && fmt == DType::F32 {
            continue;
        }
        let mut ec = EngineConfig::default();
        ec.kv.dynamic = false;
        ec.kv.type_k = Some(fmt);
        ec.kv.type_v = Some(fmt);
        ec.sampling.seed = Some(1);
        ec.sampling.temp = temperature;
        ec.sampling.ignore_eos = true;
        let baseline = CpuBackend::new();
        let bind = crate::seam::cpu_upload_bind(&baseline);
        let (reference, _) = generate_dense_backend(
            &baseline,
            &bind,
            &g,
            &c,
            &ec,
            TokenEmbd::new(&embedding, &g),
            None,
            &prompt,
            4,
            |_| {},
            &mut None,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        for chunk in [1, 2, 4, 16] {
            let backends = [CpuBackend::new(), CpuBackend::new()];
            let mut sessions = [StageSession::new(&ec), StageSession::new(&ec)];
            let mut history = prompt.clone();
            let mut start = 0;
            let mut actual = Vec::new();
            loop {
                let end = if start < prompt.len() {
                    (start + chunk).min(prompt.len())
                } else {
                    start + 1
                };
                let sample = end >= prompt.len();
                let mut frame = None;
                for stage in 0..2 {
                    let upload = crate::seam::cpu_upload_bind(&backends[stage]);
                    let bind: Box<BindWeight<'_>> =
                        Box::new(BindWeight::new(|name, bytes, dtype, numel| {
                            let layer = name
                                .strip_prefix("blk.")
                                .and_then(|s| s.split('.').next())
                                .and_then(|s| s.parse::<usize>().ok());
                            if layer.is_some_and(|layer| layer != stage)
                                || (name.starts_with("output") && stage != 1)
                            {
                                Ok((
                                    backends[stage]
                                        .alloc(4, BufferUsage::Weights)
                                        .map_err(|e| anyhow!("{e}"))?,
                                    dtype,
                                ))
                            } else {
                                upload(name, bytes, dtype, numel)
                            }
                        }));
                    let result = generate_dense_backend_stage(
                        &backends[stage],
                        &bind,
                        None,
                        &g,
                        &c,
                        &ec,
                        TokenEmbd::new(&embedding, &g),
                        None,
                        &history[..end],
                        frame.take(),
                        None,
                        &mut sessions[stage],
                        64,
                        stage..stage + 1,
                        start,
                        end - start,
                        (end - start) == 1,
                        sample,
                        &mut [],
                        &mut Vec::new(),
                        None,
                        None,
                    )?;
                    match result {
                        StagePayload::Activations(value) => frame = Some(value),
                        StagePayload::Token(token) => {
                            actual.push(token);
                            history.push(token);
                        }
                        StagePayload::Prefilled => {}
                        StagePayload::Stopped => panic!("unconstrained fixture stopped sampling"),
                    }
                    if sample && end - start > 1 {
                        assert!(
                            sessions[stage].io.is_none(),
                            "completed Prefill must not retain its large IO while peers prefill"
                        );
                    }
                }
                if actual.len() == 4 {
                    break;
                }
                start = end;
            }
            assert_eq!(
                actual, reference,
                "KV={fmt:?}, chunk={chunk}, temp={temperature}"
            );
            let mut changed = history.clone();
            changed[0] = 1;
            let start = changed.len() - 1;
            let bind = crate::seam::cpu_upload_bind(&backends[0]);
            let error = generate_dense_backend_stage(
                &backends[0],
                &bind,
                None,
                &g,
                &c,
                &ec,
                TokenEmbd::new(&embedding, &g),
                None,
                &changed,
                None,
                None,
                &mut sessions[0],
                64,
                0..1,
                start,
                1,
                true,
                true,
                &mut [],
                &mut Vec::new(),
                None,
                None,
            )
            .unwrap_err();
            assert!(error.to_string().contains("history changed"));
            assert_eq!(sessions[0].state.as_ref().unwrap().kbufs[1].len_bytes(), 4);
            assert_eq!(sessions[1].state.as_ref().unwrap().kbufs[0].len_bytes(), 4);
            let mut fork = sessions[0].fork(&backends[0], &c, &ec)?;
            assert!(std::sync::Arc::ptr_eq(
                &fork.state.as_ref().unwrap().weights,
                &sessions[0].state.as_ref().unwrap().weights
            ));
            assert!(fork.state.as_ref().unwrap().cached.is_empty());
            assert_eq!(fork.state.as_ref().unwrap().kbufs[1].len_bytes(), 4);
            fork.reset(&backends[0], &c, 0..1, &ec)?;
            for stage in 0..2 {
                sessions[stage].reset(&backends[stage], &c, stage..stage + 1, &ec)?;
            }
            let mut frame = None;
            for stage in 0..2 {
                let bind = crate::seam::cpu_upload_bind(&backends[stage]);
                match generate_dense_backend_stage(
                    &backends[stage],
                    &bind,
                    None,
                    &g,
                    &c,
                    &ec,
                    TokenEmbd::new(&embedding, &g),
                    None,
                    &prompt,
                    frame.take(),
                    None,
                    &mut sessions[stage],
                    64,
                    stage..stage + 1,
                    0,
                    prompt.len(),
                    (prompt.len()) == 1,
                    true,
                    &mut [],
                    &mut Vec::new(),
                    None,
                    None,
                )? {
                    StagePayload::Activations(value) => frame = Some(value),
                    StagePayload::Token(token) => {
                        assert_eq!(token, reference[0], "reused stage slot")
                    }
                    StagePayload::Prefilled | StagePayload::Stopped => {
                        panic!("expected a sample after slot reset")
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn runtime_warmup_materializes_checkpoint_storage_before_cache_finalization() -> AResult<()> {
    for flash in [false, true] {
        let (file, c) = fixture(!flash, flash);
        let g = Gguf::open(file.path())?;
        let be = CpuBackend::new();
        let binder = crate::seam::cpu_upload_bind(&be);
        let mut ec = EngineConfig::default();
        ec.kv.dynamic = false;
        ec.sampling.temp = 0.;
        let mut session = StageSession::new(&ec);
        generate_dense_backend_stage(
            &be,
            &binder,
            None,
            &g,
            &c,
            &ec,
            TokenEmbd::new(&OnceLock::new(), &g),
            None,
            &[1, 2],
            None,
            None,
            &mut session,
            64,
            0..2,
            0,
            2,
            false,
            false,
            &mut [],
            &mut Vec::new(),
            None,
            None,
        )?;
        let state = session.state.as_ref().unwrap();
        assert!(state.turn_recurrent_ckpts.iter().all(Option::is_some));
        assert!(state
            .turn_recurrent_ckpts
            .iter()
            .flatten()
            .all(|checkpoint| !checkpoint.valid));
    }
    Ok(())
}
