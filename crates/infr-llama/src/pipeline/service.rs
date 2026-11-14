//! Request-facing coordination. Device queues stay on stage workers; clients only exchange tokens.

use std::collections::{HashMap, VecDeque};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, ensure, Result};

use super::{PipelineEvent, PipelinePlacement, PipelineScheduler, SessionId};
use crate::sampling::{RequestCtx, RequestSampling};
use crate::{GenStats, SeamModel};

enum Command {
    Submit {
        id: SessionId,
        tokens: Vec<u32>,
        max_new: usize,
        sampling: Arc<RequestSampling>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
        prefill_only: bool,
        cache_lane: Option<usize>,
        replies: mpsc::Sender<Reply>,
    },
    Cancel(SessionId),
    Acknowledge {
        session: SessionId,
        generated: usize,
        keep_going: bool,
    },
    ClearBenchmark(mpsc::Sender<Result<()>>),
    DeviceControl {
        stage: usize,
        request: super::RuntimeDeviceControl,
        reply: mpsc::Sender<Result<super::RuntimeDeviceReply>>,
    },
    Shutdown,
}

enum Reply {
    Cached(usize),
    Prefill(usize, usize),
    Token(u32),
    Done(GenStats),
    Failed(String),
}

struct Client {
    replies: mpsc::Sender<Reply>,
}

fn decode_budget(prompt: usize, requested: usize, context: usize) -> Result<usize> {
    ensure!(
        prompt > 0 && prompt < context,
        "prompt exceeds multi-device context {context}"
    );
    // Match the ordinary multi-slot backend: an omitted/large reply limit uses the remaining
    // context rather than rejecting an otherwise valid API request.
    Ok(requested.min(context.saturating_sub(prompt + 1)))
}

/// A persistent multi-device service. At most eight active KV slots; excess requests queue without
/// allocating KV or uploading model weights again. One coordinator owns admission/cancellation.
pub struct MoERuntime {
    model: Arc<SeamModel>,
    tx: mpsc::SyncSender<Command>,
    worker: Option<JoinHandle<()>>,
    next_id: std::sync::atomic::AtomicU64,
    max_ctx: usize,
    slots: usize,
}

impl MoERuntime {
    /// Canonical construction: omitted and explicit one-device lists both produce one
    /// worker owning 0..n_layer. N controls partition/edges, never the session scheduler.
    pub fn open(
        model: SeamModel,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
    ) -> Result<Self> {
        Self::open_with_modules(Arc::new(model), slots, want_ctx, None, None)
            .map(|(runtime, _)| runtime)
    }

    pub fn open_with_modules(
        model: Arc<SeamModel>,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        use infr_core::backend::Backend;
        ensure!(
            (1..=8).contains(&slots),
            "runtime supports 1..=8 active sessions"
        );
        let ec = model.engine_cfg();
        let devices = match &ec.multi.pipeline {
            Some(devices) => devices.clone(),
            None => vec![
                infr_vulkan::VulkanBackend::enumerate_devices(ec)?
                    .into_iter()
                    .find(|device| device.is_default_pick)
                    .ok_or_else(|| anyhow!("no selected Vulkan device"))?
                    .index,
            ],
        };
        ensure!(!devices.is_empty(), "runtime requires at least one device");
        let (max_ctx, opened) = if devices.len() == 1 {
            let backend = infr_vulkan::VulkanBackend::new_on_with(devices[0], ec.clone())
                .map_err(|error| anyhow!("open runtime device: {error}"))?;
            let caps = backend.capabilities();
            let pins = Arc::new(crate::seam::PlacementPins::for_device_slots(
                slots,
                infr_vulkan::DeviceClass {
                    integrated: caps.integrated,
                    compute_units: caps.compute_units,
                },
            ));
            let _scope = crate::seam::PlacementScope::enter(pins.clone());
            let context = model.vulkan_slot_ctx(&backend, slots, want_ctx)?;
            (context, Some((backend, pins)))
        } else {
            let context = want_ctx
                .map(|size| size.resolve(model.config().n_ctx_train as u64) as usize)
                .unwrap_or_else(|| model.config().n_ctx_train.min(32 * 1024));
            (context, None)
        };
        let placement = model.plan_vulkan_pipeline(devices, max_ctx, slots)?;
        let (scheduler, modules) = model.vulkan_pipeline_with_preopened(
            placement,
            max_ctx,
            slots,
            crate::seam::ubatch_rows(ec),
            embedding_device,
            vision_device,
            opened,
        )?;
        Self::start(model, scheduler, modules, slots, max_ctx)
    }

    pub fn new(
        model: Arc<SeamModel>,
        placement: PipelinePlacement,
        slots: usize,
        max_ctx: usize,
    ) -> Result<Self> {
        Self::with_modules(model, placement, slots, max_ctx, None, None).map(|(engine, _)| engine)
    }

    pub fn with_modules(
        model: Arc<SeamModel>,
        placement: PipelinePlacement,
        slots: usize,
        max_ctx: usize,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        ensure!(
            (1..=8).contains(&slots),
            "multi-device service supports 1..=8 slots"
        );
        ensure!(max_ctx > 1, "multi-device context must exceed one token");
        let chunk = crate::seam::ubatch_rows(model.engine_cfg());
        let (scheduler, modules) = model.vulkan_pipeline_with_modules(
            placement,
            max_ctx,
            slots,
            chunk,
            embedding_device,
            vision_device,
        )?;
        Self::start(model, scheduler, modules, slots, max_ctx)
    }

    fn start(
        model: Arc<SeamModel>,
        mut scheduler: PipelineScheduler,
        modules: super::PipelineModuleBackends,
        slots: usize,
        max_ctx: usize,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        let max_ctx = scheduler.context_limit().unwrap_or(max_ctx);
        scheduler.require_delivery_ack();
        let (tx, rx) = mpsc::sync_channel(64);
        let eos = if model.engine_cfg().sampling.ignore_eos {
            Vec::new()
        } else {
            let mut ids = model.config().eos_ids.clone();
            ids.push(model.config().eos);
            ids
        };
        let worker = std::thread::Builder::new()
            .name("infr-multidevice".into())
            .spawn(move || coordinate(scheduler, rx, slots, eos))?;
        Ok((
            Self {
                model,
                tx,
                worker: Some(worker),
                next_id: std::sync::atomic::AtomicU64::new(0),
                max_ctx,
                slots,
            },
            modules,
        ))
    }

    pub fn model(&self) -> &Arc<SeamModel> {
        &self.model
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn n_slots(&self) -> usize {
        self.slots
    }

    pub fn clear_benchmark_slots(&self) -> Result<()> {
        let (reply, result) = mpsc::channel();
        self.tx
            .send(Command::ClearBenchmark(reply))
            .map_err(|_| anyhow!("runtime coordinator stopped"))?;
        result
            .recv()
            .map_err(|_| anyhow!("runtime reset response closed"))?
    }

    fn device_control(
        &self,
        stage: usize,
        request: super::RuntimeDeviceControl,
    ) -> Result<super::RuntimeDeviceReply> {
        let (reply, result) = mpsc::channel();
        self.tx
            .send(Command::DeviceControl {
                stage,
                request,
                reply,
            })
            .map_err(|_| anyhow!("runtime coordinator stopped"))?;
        result
            .recv()
            .map_err(|_| anyhow!("runtime device-control response closed"))?
    }

    pub fn device_snapshot(&self, stage: usize) -> Result<super::RuntimeDeviceSnapshot> {
        match self.device_control(stage, super::RuntimeDeviceControl::Snapshot)? {
            super::RuntimeDeviceReply::Snapshot(snapshot) => Ok(snapshot),
            _ => Err(anyhow!("invalid device snapshot response")),
        }
    }

    pub fn fork_module_backend(
        &self,
        stage: usize,
        vision: bool,
    ) -> Result<infr_vulkan::VulkanBackend> {
        match self.device_control(
            stage,
            if vision {
                super::RuntimeDeviceControl::Vision
            } else {
                super::RuntimeDeviceControl::Embedding
            },
        )? {
            super::RuntimeDeviceReply::Module(backend) => Ok(backend),
            _ => Err(anyhow!("invalid module backend response")),
        }
    }

    pub fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        self.generate_turn_with_checkpoints(prompt, Default::default(), max_new, request, on_piece)
    }

    pub fn generate_turn_with_checkpoints(
        &self,
        prompt: &str,
        prefixes: crate::seam::TurnCheckpointPrefixes<'_>,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        let tokens = self.model.encode(prompt)?;
        let checkpoints = self
            .model
            .turn_checkpoints(&tokens, prefixes)?
            .map_or([None; crate::seam::TURN_CHECKPOINT_COUNT], |checkpoint| {
                checkpoint.boundaries()
            });
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            max_new,
            request,
            on_piece,
            true,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    pub fn generate_benchmark_turn(
        &self,
        prompt: &str,
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<GenStats> {
        let tokens = self.model.encode(prompt)?;
        let checkpoints = self
            .model
            .turn_checkpoints(
                &tokens,
                crate::seam::TurnCheckpointPrefixes::benchmark_frontier(),
            )?
            .map_or([None; crate::seam::TURN_CHECKPOINT_COUNT], |checkpoint| {
                checkpoint.boundaries()
            });
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            max_new,
            request,
            |_| {},
            false,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    /// Token-level frontend uses exactly the same admission, cache, sampling and delivery
    /// acknowledgements as API/conversation, without paying for streaming text decoding.
    pub fn generate_ids(
        &self,
        tokens: Vec<u32>,
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<(Vec<u32>, GenStats)> {
        let checkpoint = tokens.len().checked_sub(1).filter(|&position| position > 0);
        self.generate_ids_at_checkpoints(tokens, [None, checkpoint], max_new, request)
    }

    pub(crate) fn generate_ids_at_checkpoints(
        &self,
        tokens: Vec<u32>,
        checkpoints: [Option<usize>; 2],
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<(Vec<u32>, GenStats)> {
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            max_new,
            request,
            |_| {},
            false,
            false,
            None,
        )
    }

    pub fn prefill_ids(&self, tokens: Vec<u32>, request: &RequestCtx) -> Result<GenStats> {
        let checkpoint = tokens.len().checked_sub(1).filter(|&position| position > 0);
        self.prefill_ids_with_lane(tokens, [checkpoint, None], None, request)
    }

    pub fn prepare_benchmark_slots(
        &self,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
    ) -> Result<Vec<GenStats>> {
        ensure!(
            !prompts.is_empty() && prompts.len() <= self.slots,
            "invalid benchmark prompt count"
        );
        ensure!(
            progress.is_none_or(|callbacks| callbacks.len() == prompts.len()),
            "invalid benchmark progress callbacks"
        );
        prompts
            .iter()
            .enumerate()
            .map(|(lane, prompt)| {
                let tokens = self.model.encode(prompt)?;
                let end = tokens.len().checked_sub(1).filter(|&position| position > 0);
                let request = RequestCtx::new(RequestSampling::default())
                    .with_progress(progress.and_then(|callbacks| callbacks.get(lane).cloned()));
                self.prefill_ids_with_lane(tokens, [None, end], Some(lane), &request)
            })
            .collect()
    }

    pub fn prepare_benchmark_shared_slots(
        &self,
        background: &str,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
    ) -> Result<Vec<GenStats>> {
        ensure!(
            !prompts.is_empty() && prompts.len() <= self.slots,
            "invalid shared benchmark prompt count"
        );
        ensure!(
            progress.is_none_or(|callbacks| callbacks.len() == prompts.len()),
            "invalid benchmark progress callbacks"
        );
        let base = self.model.encode(background)?;
        ensure!(base.len() > 1, "benchmark background is empty");
        let boundary = base.len() - 1;
        let tokens = prompts
            .iter()
            .map(|prompt| self.model.encode(prompt))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            tokens
                .iter()
                .all(|prompt| prompt.starts_with(&base[..boundary])),
            "benchmark question changed the shared prefix"
        );
        let request = RequestCtx::new(RequestSampling::default())
            .with_progress(progress.and_then(|callbacks| callbacks.first().cloned()));
        let base_stats = self.prefill_ids(base, &request)?;
        let mut results = Vec::with_capacity(prompts.len());
        for (lane, tokens) in tokens.into_iter().enumerate() {
            let end = tokens.len().checked_sub(1).filter(|&position| position > 0);
            let stats = self.prefill_ids_with_lane(
                tokens,
                [Some(boundary), end],
                Some(lane),
                &RequestCtx::new(RequestSampling::default()),
            )?;
            results.push(if lane == 0 { base_stats } else { stats });
        }
        Ok(results)
    }

    fn prefill_ids_with_lane(
        &self,
        tokens: Vec<u32>,
        checkpoints: [Option<usize>; 2],
        lane: Option<usize>,
        request: &RequestCtx,
    ) -> Result<GenStats> {
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            0,
            request,
            |_| {},
            false,
            true,
            lane,
        )
        .map(|(_, stats)| stats)
    }

    pub fn generate_multimodal(
        &self,
        prompt: &str,
        images: Vec<crate::parallel::MultimodalEmbedding>,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        let image_pad = self
            .model
            .tokenizer()
            .token_to_id("<|image_pad|>")
            .ok_or_else(|| anyhow!("model tokenizer has no image marker"))?;
        let (tokens, plan) = crate::parallel::expand_multimodal_prompt(
            &self.model.encode(prompt)?,
            image_pad,
            images,
            self.model.config().n_embd,
        )?;
        self.generate_tokens(
            tokens,
            Some(Arc::new(plan)),
            [None; crate::seam::TURN_CHECKPOINT_COUNT],
            max_new,
            request,
            on_piece,
            true,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    fn generate_tokens(
        &self,
        tokens: Vec<u32>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
        max_new: usize,
        request: &RequestCtx,
        mut on_piece: impl FnMut(&str),
        stream_text: bool,
        prefill_only: bool,
        cache_lane: Option<usize>,
    ) -> Result<(Vec<u32>, GenStats)> {
        let max_new = decode_budget(tokens.len(), max_new, self.max_ctx)?;
        let n_prompt = tokens.len();
        if max_new == 0 && !prefill_only {
            return Ok((Vec::new(), GenStats::default()));
        }
        let id = self
            .next_id
            .fetch_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |id| id.checked_add(1),
            )
            .map(SessionId)
            .map_err(|_| anyhow!("multi-device request ID exhausted"))?;
        let (replies, rx) = mpsc::channel();
        self.tx
            .send(Command::Submit {
                id,
                tokens,
                max_new,
                sampling: Arc::new(request.sampling().clone()),
                multimodal,
                checkpoints,
                prefill_only,
                cache_lane,
                replies,
            })
            .map_err(|_| anyhow!("multi-device coordinator stopped"))?;
        struct CancelOnDrop<'a> {
            tx: &'a mpsc::SyncSender<Command>,
            id: SessionId,
            done: bool,
        }
        impl Drop for CancelOnDrop<'_> {
            fn drop(&mut self) {
                if !self.done {
                    let _ = self.tx.try_send(Command::Cancel(self.id));
                }
            }
        }
        let mut cancellation = CancelOnDrop {
            tx: &self.tx,
            id,
            done: false,
        };
        let mut ids = Vec::new();
        let mut emitted = String::new();
        let mut cached_tokens = 0usize;
        let completed_stats;
        // Optional aggregate only. The default path performs no per-token clock reads.
        let mut frontend_profile = self.model.engine_cfg().prof.stages.then_some([0u64; 2]);
        loop {
            if crate::sampling::abort_requested(Some(request)) {
                let _ = self.tx.try_send(Command::Cancel(id));
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Reply::Cached(tokens)) => cached_tokens = tokens,
                Ok(Reply::Prefill(completed, total)) => {
                    request.report_progress(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Prefill,
                        prompt_tokens: total as u64,
                        cached_prompt_tokens: cached_tokens as u64,
                        prefill_tokens: completed.saturating_sub(cached_tokens) as u64,
                        completion_tokens: 0,
                        context_tokens: completed as u64,
                        context_limit: self.max_ctx as u64,
                    })
                }
                Ok(Reply::Token(token)) => {
                    ids.push(token);
                    request.report_progress(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Decode,
                        prompt_tokens: n_prompt as u64,
                        cached_prompt_tokens: cached_tokens as u64,
                        prefill_tokens: n_prompt.saturating_sub(cached_tokens) as u64,
                        completion_tokens: ids.len() as u64,
                        context_tokens: (n_prompt + ids.len()) as u64,
                        context_limit: self.max_ctx as u64,
                    });
                    let profile_start = frontend_profile
                        .as_ref()
                        .map(|_| infr_core::timeline::clock_ns());
                    let text = stream_text.then(|| self.model.decode(&ids)).transpose()?;
                    let profile_decoded = profile_start.map(|_| infr_core::timeline::clock_ns());
                    if let Some(suffix) = text.as_ref().and_then(|text| text.strip_prefix(&emitted))
                    {
                        // Token decoders can end on an incomplete UTF-8 scalar. Wait for its next
                        // token instead of exposing a replacement character then retracting it.
                        if !suffix.ends_with('\u{fffd}') {
                            on_piece(suffix);
                            emitted = text.clone().unwrap();
                        }
                    }
                    if let (Some(totals), Some(start), Some(decoded)) =
                        (&mut frontend_profile, profile_start, profile_decoded)
                    {
                        totals[0] += decoded.saturating_sub(start);
                        totals[1] += infr_core::timeline::clock_ns().saturating_sub(decoded);
                    }
                    self.tx
                        .send(Command::Acknowledge {
                            session: id,
                            generated: ids.len(),
                            keep_going: !crate::sampling::abort_requested(Some(request)),
                        })
                        .map_err(|_| {
                            anyhow!("runtime coordinator stopped before token acknowledgement")
                        })?;
                }
                Ok(Reply::Done(stats)) => {
                    completed_stats = stats;
                    cancellation.done = true;
                    let text = stream_text.then(|| self.model.decode(&ids)).transpose()?;
                    if let Some(suffix) = text.as_ref().and_then(|text| text.strip_prefix(&emitted))
                    {
                        if !suffix.is_empty() {
                            on_piece(suffix);
                        }
                    }
                    break;
                }
                Ok(Reply::Failed(message)) => {
                    cancellation.done = true;
                    return Err(anyhow!(message));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(anyhow!("multi-device response channel closed"))
                }
            }
        }
        if let Some([decode_ns, callback_ns]) = frontend_profile {
            use std::io::Write;
            let json = serde_json::json!({"session":id.0,"tokens":ids.len(),"decode_ns":decode_ns,"callback_ns":callback_ns});
            let _ = writeln!(std::io::stderr().lock(), "[prof:pipeline_frontend] {json}");
        }
        Ok((ids, completed_stats))
    }
}

impl Drop for MoERuntime {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn coordinate(
    mut scheduler: PipelineScheduler,
    commands: mpsc::Receiver<Command>,
    slots: usize,
    eos: Vec<u32>,
) {
    let mut clients = HashMap::<SessionId, Client>::new();
    let mut pending = VecDeque::<Command>::new();
    let mut shutdown = false;
    loop {
        if clients.is_empty() && pending.is_empty() && !shutdown {
            match commands.recv_timeout(Duration::from_secs(1)) {
                Ok(command) => pending.push_back(command),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(error) = scheduler.maintain_idle() {
                        tracing::warn!(%error, "idle runtime maintenance unavailable");
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => shutdown = true,
            }
        }
        while let Ok(command) = commands.try_recv() {
            pending.push_back(command);
        }
        let mut deferred = VecDeque::new();
        while let Some(command) = pending.pop_front() {
            match command {
                Command::Shutdown => shutdown = true,
                Command::ClearBenchmark(reply) => {
                    let _ = reply.send(scheduler.clear_benchmark_sessions());
                }
                Command::DeviceControl {
                    stage,
                    request,
                    reply,
                } => {
                    let _ = reply.send(scheduler.device_control(stage, request));
                }
                Command::Cancel(id) => {
                    let _ = scheduler.cancel(id);
                    deferred.retain(|command| {
                        if let Command::Submit {
                            id: queued,
                            replies,
                            ..
                        } = command
                        {
                            if *queued == id {
                                let _ = replies.send(Reply::Done(GenStats::default()));
                                return false;
                            }
                        }
                        true
                    });
                }
                Command::Acknowledge {
                    session,
                    generated,
                    keep_going,
                } => {
                    if let Err(error) = scheduler.acknowledge(session, generated, keep_going) {
                        if let Some(client) = clients.get(&session) {
                            let _ = client.replies.send(Reply::Failed(error.to_string()));
                        }
                        let _ = scheduler.cancel(session);
                    }
                }
                Command::Submit {
                    id,
                    tokens,
                    max_new,
                    sampling,
                    multimodal,
                    checkpoints,
                    prefill_only,
                    cache_lane,
                    replies,
                } if clients.len() < slots && !shutdown => {
                    let admission = if prefill_only {
                        scheduler.admit_prefill_with_lane(id, tokens, checkpoints, cache_lane)
                    } else {
                        scheduler.admit_context_with_checkpoints(
                            id,
                            tokens,
                            max_new,
                            eos.clone(),
                            Some(sampling),
                            multimodal,
                            checkpoints,
                        )
                    };
                    match admission {
                        Ok(()) => {
                            clients.insert(id, Client { replies });
                        }
                        Err(error) => {
                            let _ = replies.send(Reply::Failed(error.to_string()));
                        }
                    }
                }
                Command::Submit { replies, .. } if shutdown => {
                    let _ = replies.send(Reply::Failed("multi-device service is stopping".into()));
                }
                Command::Submit { replies, .. } if deferred.len() >= 64 => {
                    let _ =
                        replies.send(Reply::Failed("multi-device request queue is full".into()));
                }
                command => deferred.push_back(command),
            }
        }
        pending = deferred;
        if shutdown {
            for id in clients.keys() {
                let _ = scheduler.cancel(*id);
            }
        }
        if clients.is_empty() && shutdown {
            break;
        }
        if clients.is_empty() {
            continue;
        }
        let advanced = scheduler.step();
        if let Err(error) = &advanced {
            let message = format!("multi-device execution failed: {error:#}");
            for (_, client) in clients.drain() {
                let _ = client.replies.send(Reply::Failed(message.clone()));
            }
            for command in pending.drain(..) {
                if let Command::Submit { replies, .. } = command {
                    let _ = replies.send(Reply::Failed(message.clone()));
                }
            }
            break;
        }
        let events = scheduler.drain_events().collect::<Vec<_>>();
        for event in events {
            match event {
                PipelineEvent::Cached { session, tokens } => {
                    if let Some(client) = clients.get(&session) {
                        let _ = client.replies.send(Reply::Cached(tokens));
                    }
                }
                PipelineEvent::Prefill {
                    session,
                    completed,
                    total,
                } => {
                    if let Some(client) = clients.get(&session) {
                        let _ = client.replies.send(Reply::Prefill(completed, total));
                    }
                }
                PipelineEvent::Token { session, token, .. } => {
                    if clients
                        .get(&session)
                        .is_some_and(|client| client.replies.send(Reply::Token(token)).is_err())
                    {
                        let _ = scheduler.cancel(session);
                    }
                }
                PipelineEvent::Finished { session, .. } | PipelineEvent::Cancelled { session } => {
                    if let Some(client) = clients.remove(&session) {
                        let stats = scheduler.statistics(session).unwrap_or_default();
                        match scheduler.remove_session(session) {
                            Ok(()) => {
                                let _ = client.replies.send(Reply::Done(stats));
                            }
                            Err(error) => {
                                let _ = client.replies.send(Reply::Failed(error.to_string()));
                            }
                        }
                    }
                }
                PipelineEvent::Failed { session, message } => {
                    if let Some(client) = clients.remove(&session) {
                        let _ = client.replies.send(Reply::Failed(message));
                    }
                    let _ = scheduler.remove_session(session);
                }
            }
        }
        // All device work may be waiting for client ACK. Block on a command instead of
        // spinning, without preventing a new request or cancellation from waking us.
        if matches!(advanced, Ok(false)) && !clients.is_empty() {
            match commands.recv_timeout(Duration::from_millis(50)) {
                Ok(command) => pending.push_back(command),
                Err(mpsc::RecvTimeoutError::Disconnected) => shutdown = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{SimulatedStage, StageExecutor, StageResult, StageSpec, StageTask};

    #[test]
    fn reply_budget_uses_remaining_context_without_overflow() {
        assert_eq!(decode_budget(3, usize::MAX, 8).unwrap(), 4);
        assert_eq!(decode_budget(3, 2, 8).unwrap(), 2);
        assert_eq!(decode_budget(7, 10, 8).unwrap(), 0);
        assert!(decode_budget(0, 1, 8).is_err());
        assert!(decode_budget(8, 1, 8).is_err());
        assert!(decode_budget(usize::MAX, 1, 8).is_err());
    }

    struct GatedStage {
        inner: SimulatedStage,
        gate: Option<mpsc::Receiver<()>>,
        entered: mpsc::Sender<()>,
    }
    impl StageExecutor for GatedStage {
        fn spec(&self) -> &StageSpec {
            self.inner.spec()
        }
        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            if let Some(gate) = self.gate.take() {
                self.entered.send(())?;
                gate.recv_timeout(Duration::from_secs(5))?;
            }
            self.inner.execute(task)
        }
        fn release_session(&mut self, id: SessionId) -> Result<()> {
            self.inner.release_session(id)
        }
    }
    #[test]
    fn queued_cancel_replies_once_and_next_request_reuses_the_slot() -> Result<()> {
        let (open, gate) = mpsc::channel();
        let (entered, ready) = mpsc::channel();
        let stage = GatedStage {
            inner: SimulatedStage::new(StageSpec::new(0, 0..2, 2)?, 8, 0, None)?,
            gate: Some(gate),
            entered,
        };
        let scheduler = PipelineScheduler::with_limits(vec![Box::new(stage)], 1, 1, 2)?;
        let (tx, commands) = mpsc::sync_channel(64);
        let worker = std::thread::spawn(move || coordinate(scheduler, commands, 1, Vec::new()));
        let submit = |id| {
            let (replies, rx) = mpsc::channel();
            tx.send(Command::Submit {
                id: SessionId(id),
                tokens: vec![1, 2, 3],
                max_new: 3,
                sampling: Arc::new(RequestSampling::default()),
                multimodal: None,
                checkpoints: [None; crate::seam::TURN_CHECKPOINT_COUNT],
                prefill_only: false,
                cache_lane: None,
                replies,
            })
            .unwrap();
            rx
        };
        let first = submit(1);
        ready.recv_timeout(Duration::from_secs(5))?;
        let cancelled = submit(2);
        let third = submit(3);
        tx.send(Command::Cancel(SessionId(2)))?;
        open.send(())?;
        assert!(matches!(
            cancelled.recv_timeout(Duration::from_secs(5))?,
            Reply::Done(_)
        ));
        for rx in [first, third] {
            let mut tokens = 0;
            loop {
                match rx.recv_timeout(Duration::from_secs(5))? {
                    Reply::Token(_) => tokens += 1,
                    Reply::Done(_) => break,
                    Reply::Failed(error) => panic!("{error}"),
                    Reply::Prefill(..) | Reply::Cached(_) => {}
                }
            }
            assert_eq!(tokens, 3);
        }
        tx.send(Command::Shutdown)?;
        worker.join().unwrap();
        Ok(())
    }
}
