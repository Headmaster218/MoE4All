//! Request-facing coordination. Device queues stay on stage workers; clients only exchange tokens.

use std::collections::{HashMap, VecDeque};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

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
        replies: mpsc::Sender<Reply>,
    },
    Cancel(SessionId),
    Shutdown,
}

enum Reply {
    Prefill(usize, usize),
    Token(u32),
    Done,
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
pub struct PipelineEngine {
    model: Arc<SeamModel>,
    tx: mpsc::SyncSender<Command>,
    worker: Option<JoinHandle<()>>,
    next_id: std::sync::atomic::AtomicU64,
    max_ctx: usize,
    slots: usize,
}

impl PipelineEngine {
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

    pub fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        let tokens = self.model.encode(prompt)?;
        self.generate_tokens(tokens, None, max_new, request, on_piece)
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
        self.generate_tokens(tokens, Some(Arc::new(plan)), max_new, request, on_piece)
    }

    fn generate_tokens(
        &self,
        tokens: Vec<u32>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        max_new: usize,
        request: &RequestCtx,
        mut on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        let max_new = decode_budget(tokens.len(), max_new, self.max_ctx)?;
        let n_prompt = tokens.len();
        if max_new == 0 {
            return Ok(GenStats::default());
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
        let started = Instant::now();
        self.tx
            .send(Command::Submit {
                id,
                tokens,
                max_new,
                sampling: Arc::new(request.sampling().clone()),
                multimodal,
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
        let mut first = None;
        // Optional aggregate only. The default path performs no per-token clock reads.
        let mut frontend_profile = self.model.engine_cfg().prof.stages.then_some([0u64; 2]);
        loop {
            if crate::sampling::abort_requested(Some(request)) {
                let _ = self.tx.try_send(Command::Cancel(id));
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Reply::Prefill(completed, total)) => {
                    request.report_progress(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Prefill,
                        prompt_tokens: total as u64,
                        cached_prompt_tokens: 0,
                        prefill_tokens: completed as u64,
                        completion_tokens: 0,
                        context_tokens: completed as u64,
                        context_limit: self.max_ctx as u64,
                    })
                }
                Ok(Reply::Token(token)) => {
                    first.get_or_insert_with(Instant::now);
                    ids.push(token);
                    request.report_progress(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Decode,
                        prompt_tokens: n_prompt as u64,
                        cached_prompt_tokens: 0,
                        prefill_tokens: n_prompt as u64,
                        completion_tokens: ids.len() as u64,
                        context_tokens: (n_prompt + ids.len()) as u64,
                        context_limit: self.max_ctx as u64,
                    });
                    let profile_start = frontend_profile
                        .as_ref()
                        .map(|_| infr_core::timeline::clock_ns());
                    let text = self.model.decode(&ids)?;
                    let profile_decoded = profile_start.map(|_| infr_core::timeline::clock_ns());
                    if let Some(suffix) = text.strip_prefix(&emitted) {
                        // Token decoders can end on an incomplete UTF-8 scalar. Wait for its next
                        // token instead of exposing a replacement character then retracting it.
                        if !suffix.ends_with('\u{fffd}') {
                            on_piece(suffix);
                            emitted = text;
                        }
                    }
                    if let (Some(totals), Some(start), Some(decoded)) =
                        (&mut frontend_profile, profile_start, profile_decoded)
                    {
                        totals[0] += decoded.saturating_sub(start);
                        totals[1] += infr_core::timeline::clock_ns().saturating_sub(decoded);
                    }
                }
                Ok(Reply::Done) => {
                    cancellation.done = true;
                    let text = self.model.decode(&ids)?;
                    if let Some(suffix) = text.strip_prefix(&emitted) {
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
        let finished = Instant::now();
        if let Some([decode_ns, callback_ns]) = frontend_profile {
            use std::io::Write;
            let json = serde_json::json!({"session":id.0,"tokens":ids.len(),"decode_ns":decode_ns,"callback_ns":callback_ns});
            let _ = writeln!(std::io::stderr().lock(), "[prof:pipeline_frontend] {json}");
        }
        let first = first.unwrap_or(finished);
        Ok(GenStats {
            n_prompt,
            n_cached: 0,
            prompt_secs: first.duration_since(started).as_secs_f64(),
            n_gen: ids.len(),
            decode_secs: finished.duration_since(first).as_secs_f64(),
        })
    }
}

impl Drop for PipelineEngine {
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
            match commands.recv() {
                Ok(command) => pending.push_back(command),
                Err(_) => shutdown = true,
            }
        }
        while let Ok(command) = commands.try_recv() {
            pending.push_back(command);
        }
        let mut deferred = VecDeque::new();
        while let Some(command) = pending.pop_front() {
            match command {
                Command::Shutdown => shutdown = true,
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
                                let _ = replies.send(Reply::Done);
                                return false;
                            }
                        }
                        true
                    });
                }
                Command::Submit {
                    id,
                    tokens,
                    max_new,
                    sampling,
                    multimodal,
                    replies,
                } if clients.len() < slots && !shutdown => {
                    match scheduler.admit_context(
                        id,
                        tokens,
                        max_new,
                        eos.clone(),
                        Some(sampling),
                        multimodal,
                    ) {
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
        if let Err(error) = scheduler.step() {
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
                        match scheduler.remove_session(session) {
                            Ok(()) => {
                                let _ = client.replies.send(Reply::Done);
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
            Reply::Done
        ));
        for rx in [first, third] {
            let mut tokens = 0;
            loop {
                match rx.recv_timeout(Duration::from_secs(5))? {
                    Reply::Token(_) => tokens += 1,
                    Reply::Done => break,
                    Reply::Failed(error) => panic!("{error}"),
                    Reply::Prefill(..) => {}
                }
            }
            assert_eq!(tokens, 3);
        }
        tx.send(Command::Shutdown)?;
        worker.join().unwrap();
        Ok(())
    }
}
