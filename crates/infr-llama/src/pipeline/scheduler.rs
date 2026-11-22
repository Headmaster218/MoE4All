use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};

use super::{
    validate_stage_specs, Sequence, SessionId, StageExecutor, StagePayload, StageResult, StageSpec,
    StageTask, WorkKind,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionStatus {
    Running,
    Finished,
    Cancelled,
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineEvent {
    Prefill {
        session: SessionId,
        completed: usize,
        total: usize,
    },
    Cached {
        session: SessionId,
        tokens: usize,
    },
    Token {
        session: SessionId,
        token: u32,
        generated: usize,
    },
    Finished {
        session: SessionId,
        tokens: Vec<u32>,
    },
    Cancelled {
        session: SessionId,
    },
    Failed {
        session: SessionId,
        message: String,
    },
}

#[derive(Clone, Copy, Debug)]
struct Flight {
    stage: usize,
    sequence: Sequence,
    position: usize,
    rows: usize,
    prefill: bool,
    sample: bool,
    started: Option<std::time::Instant>,
    dispatched: bool,
}

struct SessionState {
    prefill_rows: usize,
    prefill_only: bool,
    cache_lane: Option<usize>,
    host_selector: Option<Arc<dyn super::HostTokenSelector>>,
    synthetic: bool,
    prompt: Vec<u32>,
    history: Arc<Vec<u32>>,
    generated: Vec<u32>,
    max_new: usize,
    eos: Vec<u32>,
    next_sequence: Sequence,
    next_position: usize,
    flights: VecDeque<Flight>,
    issued_position: usize,
    prefill_started: Option<std::time::Instant>,
    cancel_requested: bool,
    status: SessionStatus,
    sampling: Option<Arc<crate::sampling::RequestSampling>>,
    multimodal: Option<Arc<crate::seam::MropePlan>>,
    prepared: bool,
    cached_tokens: usize,
    checkpoint_boundaries: Vec<usize>,
    requested_checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
    awaiting_ack: bool,
    prompt_secs: f64,
    decode_secs: f64,
}

impl SessionState {
    fn prompt_end(&self) -> usize {
        self.prompt
            .len()
            .saturating_sub(usize::from(self.prefill_only))
    }
}

enum WorkerCommand {
    Control(super::RuntimeDeviceControl),
    MaintainIdle,
    Execute(Vec<StageTask>),
    Release(SessionId),
    Prepare(super::SessionPreparation),
    Park(SessionId),
    Wake {
        at: std::time::Instant,
        expires: std::time::Instant,
    },
}

enum WorkerReply {
    Controlled {
        stage: usize,
        result: Result<super::RuntimeDeviceReply>,
    },
    IdleMaintained {
        stage: usize,
        result: Result<()>,
    },
    /// Control hints occupy bounded queue slots too. Acknowledge consumption so pending
    /// real work cannot be mistaken for a stalled pipeline when queue_depth is one.
    WakeCompleted,
    Prepared {
        stage: usize,
        session: SessionId,
        result: Result<super::PreparedSession>,
    },
    Executed {
        stage: usize,
        results: Vec<(SessionId, Result<StageResult>)>,
        decode_rows: Option<usize>,
        elapsed: std::time::Duration,
    },
    Released {
        stage: usize,
        session: SessionId,
        result: Result<()>,
    },
}

#[derive(Clone)]
struct WorkerReplies {
    tx: mpsc::Sender<WorkerReply>,
    wake: Option<SyncSender<()>>,
}
impl From<mpsc::Sender<WorkerReply>> for WorkerReplies {
    fn from(tx: mpsc::Sender<WorkerReply>) -> Self {
        Self { tx, wake: None }
    }
}
impl WorkerReplies {
    fn send(&self, reply: WorkerReply) -> std::result::Result<(), mpsc::SendError<WorkerReply>> {
        self.tx.send(reply)?;
        if let Some(wake) = &self.wake {
            let _ = wake.try_send(());
        }
        Ok(())
    }
}

#[derive(Clone)]
struct WorkerSender {
    inner: SyncSender<WorkerCommand>,
    wake: Option<std::sync::Arc<super::wake_timer::WakeSignal>>,
}
// Match std channels: return the owned command on backpressure without a heap allocation.
#[allow(clippy::result_large_err)]
impl WorkerSender {
    #[cfg(test)]
    fn send(
        &self,
        command: WorkerCommand,
    ) -> std::result::Result<(), mpsc::SendError<WorkerCommand>> {
        let result = self.inner.send(command);
        if result.is_ok() {
            if let Some(wake) = &self.wake {
                wake.notify();
            }
        }
        result
    }
    fn try_send(
        &self,
        command: WorkerCommand,
    ) -> std::result::Result<(), TrySendError<WorkerCommand>> {
        let result = self.inner.try_send(command);
        if result.is_ok() {
            if let Some(wake) = &self.wake {
                wake.notify();
            }
        }
        result
    }
}

struct StageWorker {
    tx: Option<WorkerSender>,
    join: Option<JoinHandle<()>>,
    wake_delay: Option<std::time::Duration>,
    wake_lead: Option<std::time::Duration>,
    decode_estimates: [Option<std::time::Duration>; 9],
    session_cache: bool,
    prefill_outputs: usize,
}

impl StageWorker {
    fn spawn(
        stage: usize,
        mut executor: Box<dyn StageExecutor>,
        queue_depth: usize,
        replies: impl Into<WorkerReplies>,
    ) -> Result<Self> {
        let replies = replies.into();
        let (tx, rx) = mpsc::sync_channel(queue_depth);
        let wake_delay = executor.decode_wake_delay();
        let mut wake_lead = executor.decode_wake_lead();
        let signal = wake_lead
            .and_then(|_| super::wake_timer::WakeSignal::new())
            .map(std::sync::Arc::new);
        if wake_lead.is_some() && signal.is_none() {
            wake_lead = None;
            tracing::warn!(
                stage,
                "precise wake timer unavailable; retaining immediate wake hints"
            );
        }
        let tx = WorkerSender {
            inner: tx,
            wake: signal.clone(),
        };
        let session_cache = executor.supports_session_cache();
        let prefill_outputs = executor.prefill_output_capacity().max(1);
        let join = std::thread::Builder::new()
            .name(format!("infr-stage-{stage}"))
            .spawn(move || {
                let mut wake_disabled = false;
                while let Ok(command) = rx.recv() {
                    // A hint never advances a session. A consumption ACK preserves bounded
                    // queue liveness without waiting for it before dispatching real work. Drain
                    // ready real work first; a timed wait is interruptible by Execute/Release.
                    let mut command = command;
                    loop {
                        let WorkerCommand::Wake { at, expires } = command else { break; };
                        match signal.as_ref().map_or_else(
                            || rx.recv_timeout(at.saturating_duration_since(std::time::Instant::now())),
                            |signal| signal.recv_until(&rx, at),
                        ) {
                            Ok(next) => {
                                if replies.send(WorkerReply::WakeCompleted).is_err() { return; }
                                command = next;
                            },
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if !wake_disabled && std::time::Instant::now() < expires {
                                    let wake = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                                        executor.decode_wake())).unwrap_or_else(|_|
                                            Err(anyhow!("stage {stage} wake panicked")));
                                    if let Err(error) = wake {
                                        tracing::warn!(stage, %error, "optional Decode wake disabled");
                                        wake_disabled = true;
                                    }
                                }
                                if replies.send(WorkerReply::WakeCompleted).is_err() { return; }
                                // Wait for real work without spinning or producing more pulses.
                                match rx.recv() {
                                    Ok(next) => command = next,
                                    Err(_) => return,
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    }
                    let reply = match command {
                        WorkerCommand::Control(request) => WorkerReply::Controlled {
                            stage,
                            result: std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                                executor.device_control(request)))
                                .unwrap_or_else(|_| Err(anyhow!("stage {stage} control panicked"))),
                        },
                        WorkerCommand::MaintainIdle => WorkerReply::IdleMaintained {
                            stage,
                            result: std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                                executor.maintain_idle()))
                                .unwrap_or_else(|_| Err(anyhow!("stage {stage} idle maintenance panicked"))),
                        },
                        WorkerCommand::Execute(tasks) => {
                            let decode_rows = tasks.iter().all(|task| matches!(task.work, WorkKind::Decode {..})).then_some(tasks.len());
                            let clock = std::time::Instant::now();
                            let sessions =
                                tasks.iter().map(|task| task.session).collect::<Vec<_>>();
                            let count = sessions.len();
                            let results =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    executor.execute_batch(tasks)
                                }))
                                .unwrap_or_else(|_| {
                                    (0..count)
                                        .map(|_| Err(anyhow!("stage {stage} worker panicked")))
                                        .collect()
                                });
                            let results = if results.len() == count {
                                results
                            } else {
                                (0..count)
                                    .map(|_| {
                                        Err(anyhow!("stage {stage} batch result count mismatch"))
                                    })
                                    .collect()
                            };
                            WorkerReply::Executed {
                                stage,
                                results: sessions.into_iter().zip(results).collect(),
                                decode_rows, elapsed: clock.elapsed(),
                            }
                        }
                        WorkerCommand::Release(session) => WorkerReply::Released {
                            stage,
                            session,
                            result: std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                executor.release_session(session)
                            }))
                            .unwrap_or_else(|_| Err(anyhow!("stage {stage} release panicked"))),
                        },
                        WorkerCommand::Park(session) => WorkerReply::Released {
                            stage, session,
                            result: std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                                executor.park_session(session)))
                                .unwrap_or_else(|_| Err(anyhow!("stage {stage} park panicked"))),
                        },
                        WorkerCommand::Prepare(request) => {
                            let session = request.session;
                            WorkerReply::Prepared {
                                stage, session,
                                result: std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                                    executor.prepare_session(request)))
                                    .unwrap_or_else(|_| Err(anyhow!("stage {stage} preparation panicked"))),
                            }
                        },
                        WorkerCommand::Wake { .. } => unreachable!(),
                    };
                    if replies.send(reply).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| anyhow!("spawn stage {stage} worker: {error}"))?;
        Ok(Self {
            tx: Some(tx),
            join: Some(join),
            wake_delay,
            wake_lead,
            decode_estimates: [None; 9],
            session_cache,
            prefill_outputs,
        })
    }
}

/// Coordinator for independent requests flowing through fixed layer stages.
///
/// Decode keeps one token per session in flight. Ordered Prefill ubatches may occupy
/// different stages of the same pipeline concurrently. Worker queues are bounded, so a slow successor naturally
/// propagates backpressure without a lock in any model hot path.
pub struct PipelineScheduler {
    cohort_profile: Option<Vec<[u64; 9]>>,
    executing_batches: Vec<usize>,
    last_prefill_rows: usize,
    event_wake: SyncSender<()>,
    event_ready: Receiver<()>,
    delivery_ack: bool,
    delivery_batch_deadline: Option<std::time::Instant>,
    context_limit: Option<usize>,
    control_reply: Option<(usize, Result<super::RuntimeDeviceReply>)>,
    specs: Vec<StageSpec>,
    workers: Vec<StageWorker>,
    replies: Receiver<WorkerReply>,
    sessions: HashMap<SessionId, SessionState>,
    ready: VecDeque<SessionId>,
    pending: Vec<VecDeque<StageTask>>,
    pending_releases: Vec<VecDeque<SessionId>>,
    releasing: HashMap<SessionId, usize>,
    release_failures: HashMap<SessionId, String>,
    events: VecDeque<PipelineEvent>,
    submitted: usize,
    max_sessions: usize,
    prefill_chunk: usize,
    prefill_owner: Option<SessionId>,
    batch_rows: Vec<usize>,
    decode_batch_cap: usize,
    cache: super::session::SessionCatalog,
    cache_enabled: bool,
    pending_prepares: Vec<VecDeque<super::SessionPreparation>>,
    preparing: Option<SessionPreparationTransaction>,
}

struct SessionPreparationTransaction {
    request: super::SessionPreparation,
    replies: Vec<Option<Result<super::PreparedSession>>>,
}

pub(crate) fn decode_batch_rows(
    active: usize,
    stages: usize,
    requested: usize,
    supported: usize,
) -> usize {
    let active = active.max(1);
    let cap = if requested == 0 {
        active.div_ceil(stages.max(1))
    } else {
        requested
    };
    let cap = cap.clamp(1, supported.clamp(1, 8));
    if requested != 0 {
        return cap;
    }
    // A ragged last microbatch alternates IO/plan row shapes on every round. Keep
    // the same bounded target, but prefer full batches so cached plans stay warm.
    (1..=cap)
        .rev()
        .find(|rows| active.is_multiple_of(*rows))
        .unwrap_or(1)
}

fn predicted_wake_delay(
    estimate: Option<std::time::Duration>,
    lead: Option<std::time::Duration>,
    fallback: std::time::Duration,
) -> std::time::Duration {
    match (estimate, lead) {
        (Some(estimate), Some(lead)) => estimate.saturating_sub(lead),
        _ => fallback,
    }
}

fn wake_successor(stage: usize, stages: usize) -> Option<usize> {
    (stages > 1).then(|| (stage + 1) % stages)
}

fn wake_has_pipeline_slack(active: usize, stages: usize, rows: usize) -> bool {
    stages > 1 && active > 0 && active.div_ceil(rows.max(1)) < stages
}

#[test]
fn pipeline_microbatch_rows_preserve_single_and_hardware_caps() {
    for active in 1..=8 {
        assert_eq!(
            decode_batch_rows(active, 2, 0, 8),
            [1, 1, 1, 2, 1, 3, 1, 4][active - 1]
        );
        assert_eq!(decode_batch_rows(active, 1, 0, 8), active);
        assert_eq!(decode_batch_rows(active, 2, 8, 8), 8);
        assert_eq!(decode_batch_rows(active, 2, 0, 1), 1);
    }
    assert_eq!(decode_batch_rows(0, 0, 0, 0), 1);
    assert_eq!(decode_batch_rows(8, 2, 2, 8), 2);
    for active in 1usize..=8 {
        for stages in 1usize..=8 {
            for supported in 1usize..=8 {
                let rows = decode_batch_rows(active, stages, 0, supported);
                let cap = active.div_ceil(stages).min(supported);
                assert!((1..=cap).contains(&rows));
                assert!(active.is_multiple_of(rows));
                assert!((rows + 1..=cap).all(|n| !active.is_multiple_of(n)));
                for requested in 1usize..=8 {
                    assert_eq!(
                        decode_batch_rows(active, stages, requested, supported),
                        requested.min(supported)
                    );
                }
            }
        }
    }
}

impl PipelineScheduler {
    pub fn new(executors: Vec<Box<dyn StageExecutor>>, queue_depth: usize) -> Result<Self> {
        Self::with_limits(executors, queue_depth, 64, 1)
    }

    pub fn with_limits(
        executors: Vec<Box<dyn StageExecutor>>,
        queue_depth: usize,
        max_sessions: usize,
        prefill_chunk: usize,
    ) -> Result<Self> {
        if queue_depth == 0 {
            return Err(anyhow!("pipeline worker queue depth must be positive"));
        }
        anyhow::ensure!(
            max_sessions > 0 && prefill_chunk > 0,
            "pipeline session and prefill limits must be positive"
        );
        let specs: Vec<_> = executors
            .iter()
            .map(|executor| executor.spec().clone())
            .collect();
        let total_layers = specs
            .first()
            .map(|spec| spec.total_layers)
            .ok_or_else(|| anyhow!("pipeline scheduler needs at least one stage"))?;
        validate_stage_specs(&specs, total_layers)?;

        let batch_rows = executors
            .iter()
            .map(|stage| stage.max_batch_rows().clamp(1, 8))
            .collect();
        let (reply_tx, replies) = mpsc::channel();
        let (event_wake, event_ready) = mpsc::sync_channel(1);
        let mut workers = Vec::with_capacity(executors.len());
        for (stage, executor) in executors.into_iter().enumerate() {
            workers.push(StageWorker::spawn(
                stage,
                executor,
                queue_depth,
                WorkerReplies {
                    tx: reply_tx.clone(),
                    wake: Some(event_wake.clone()),
                },
            )?);
        }
        let cache_enabled = workers.iter().all(|worker| worker.session_cache);
        let stages = specs.len();
        Ok(Self {
            cohort_profile: None,
            executing_batches: vec![0; stages],
            event_wake,
            event_ready,
            delivery_ack: false,
            delivery_batch_deadline: None,
            last_prefill_rows: prefill_chunk,
            context_limit: None,
            control_reply: None,
            pending: (0..workers.len()).map(|_| VecDeque::new()).collect(),
            pending_releases: (0..workers.len()).map(|_| VecDeque::new()).collect(),
            releasing: HashMap::new(),
            release_failures: HashMap::new(),
            specs,
            workers,
            replies,
            sessions: HashMap::new(),
            ready: VecDeque::new(),
            events: VecDeque::new(),
            submitted: 0,
            max_sessions,
            prefill_chunk,
            prefill_owner: None,
            batch_rows,
            decode_batch_cap: 0,
            cache: super::session::SessionCatalog::new(max_sessions),
            cache_enabled,
            pending_prepares: (0..stages).map(|_| VecDeque::new()).collect(),
            preparing: None,
        })
    }

    pub fn set_decode_batch_rows(&mut self, rows: usize) -> Result<()> {
        anyhow::ensure!(rows <= 8, "pipeline Decode batch rows must be 0..=8");
        self.decode_batch_cap = rows;
        Ok(())
    }

    /// Frontends acknowledge delivery before another token may modify this session's KV.
    /// Other sessions/devices remain runnable while a client handles its output.
    pub fn require_delivery_ack(&mut self) {
        self.delivery_ack = true;
    }

    pub(crate) fn set_context_limit(&mut self, limit: usize) {
        self.context_limit = Some(limit);
    }
    pub fn context_limit(&self) -> Option<usize> {
        self.context_limit
    }

    pub fn n_devices(&self) -> usize {
        self.specs.len()
    }
    pub fn prefill_rows(&self) -> usize {
        self.last_prefill_rows
    }

    pub fn device_control(
        &mut self,
        stage: usize,
        request: super::RuntimeDeviceControl,
    ) -> Result<super::RuntimeDeviceReply> {
        anyhow::ensure!(
            stage < self.workers.len() && self.control_reply.is_none(),
            "invalid or overlapping runtime device control"
        );
        let mut command = WorkerCommand::Control(request);
        loop {
            match self.workers[stage]
                .tx
                .as_ref()
                .ok_or_else(|| anyhow!("stage stopped"))?
                .try_send(command)
            {
                Ok(()) => {
                    self.submitted += 1;
                    break;
                }
                Err(TrySendError::Full(returned)) => {
                    command = returned;
                    self.step()?;
                }
                Err(TrySendError::Disconnected(_)) => anyhow::bail!("stage control channel closed"),
            }
        }
        while self.control_reply.is_none() {
            self.step()?;
        }
        let (owner, result) = self.control_reply.take().unwrap();
        anyhow::ensure!(
            owner == stage,
            "device control response has the wrong owner"
        );
        result
    }

    pub fn maintain_idle(&mut self) -> Result<()> {
        if !self.sessions.is_empty() || self.submitted != 0 {
            return Ok(());
        }
        // All shards share one on-disk quota. Serialize writers rather than multiplying the
        // quota or racing several individually valid size checks against the same root.
        for stage in 0..self.workers.len() {
            self.workers[stage]
                .tx
                .as_ref()
                .ok_or_else(|| anyhow!("stage {stage} stopped"))?
                .try_send(WorkerCommand::MaintainIdle)
                .map_err(|_| anyhow!("idle stage {stage} control queue is unavailable"))?;
            self.submitted += 1;
            while self.submitted != 0 {
                self.step()?;
            }
        }
        Ok(())
    }

    pub fn clear_benchmark_sessions(&mut self) -> Result<()> {
        self.clear_sessions(true)
    }

    pub fn clear_sessions(&mut self, benchmark: bool) -> Result<()> {
        anyhow::ensure!(
            self.sessions.is_empty() && self.preparing.is_none(),
            "cannot reset benchmark state while requests are active"
        );
        for stage in 0..self.workers.len() {
            self.device_control(
                stage,
                super::RuntimeDeviceControl::BenchmarkPhase(benchmark),
            )?;
        }
        let ids = self.cache.clear(benchmark);
        for &session in &ids {
            self.releasing.insert(session, self.workers.len());
            for queue in &mut self.pending_releases {
                queue.push_back(session);
            }
        }
        while !self.releasing.is_empty() {
            self.step()?;
        }
        for id in ids {
            if let Some(error) = self.release_failures.remove(&id) {
                return Err(anyhow!(error));
            }
        }
        Ok(())
    }

    pub fn acknowledge(
        &mut self,
        session: SessionId,
        generated: usize,
        keep_going: bool,
    ) -> Result<()> {
        let Some(state) = self.sessions.get_mut(&session) else {
            return Ok(());
        };
        if state.status != SessionStatus::Running {
            return Ok(());
        }
        anyhow::ensure!(
            state.awaiting_ack && state.generated.len() == generated,
            "stale or unsolicited token acknowledgement"
        );
        state.awaiting_ack = false;
        if keep_going {
            self.ready.push_back(session);
        } else {
            self.cancel(session)?;
        }
        Ok(())
    }

    /// Token callbacks acknowledge independently. Allow a bounded join window for siblings
    /// from the just-completed batch, instead of dispatching the first ACK as a scalar graph
    /// and permanently alternating row shapes. Never wait for another GPU forward here.
    pub(crate) fn delivery_batch_wait(&mut self) -> Option<std::time::Duration> {
        let target = self.decode_rows(0);
        let ready = self
            .ready
            .iter()
            .filter(|id| {
                self.sessions.get(id).is_some_and(|state| {
                    state.status == SessionStatus::Running
                        && state.prepared
                        && !state.cancel_requested
                        && !state.awaiting_ack
                        && state.flights.is_empty()
                        && state.next_position >= state.prompt.len()
                })
            })
            .count()
            + self.pending[0]
                .iter()
                .filter(|task| {
                    matches!(task.work, WorkKind::Decode { .. })
                        && self.sessions.get(&task.session).is_some_and(|state| {
                            state.status == SessionStatus::Running && !state.cancel_requested
                        })
                })
                .count();
        let waiting = self
            .sessions
            .values()
            .filter(|state| {
                state.status == SessionStatus::Running
                    && state.awaiting_ack
                    && !state.cancel_requested
            })
            .count();
        let prefill = self.prefill_owner.is_some()
            || self.preparing.is_some()
            || self.sessions.values().any(|state| {
                state.status == SessionStatus::Running
                    && (!state.prepared || state.next_position < state.prompt_end())
            });
        if !self.delivery_ack
            || prefill
            || target <= 1
            || ready == 0
            || ready >= target
            || waiting == 0
        {
            self.delivery_batch_deadline = None;
            return None;
        }
        let now = std::time::Instant::now();
        let deadline = *self
            .delivery_batch_deadline
            .get_or_insert_with(|| now + std::time::Duration::from_micros(200));
        match deadline.checked_duration_since(now) {
            Some(remaining) if !remaining.is_zero() => Some(remaining),
            _ => {
                self.delivery_batch_deadline = None;
                None
            }
        }
    }

    fn decode_rows(&self, stage: usize) -> usize {
        let active = self
            .sessions
            .values()
            .filter(|s| s.status == SessionStatus::Running && s.next_position >= s.prompt.len())
            .count()
            .max(1);
        decode_batch_rows(
            active,
            self.workers.len(),
            self.decode_batch_cap,
            self.batch_rows[stage],
        )
    }

    pub fn admit(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Vec<u32>,
    ) -> Result<()> {
        self.admit_sampled(session, prompt, max_new, eos, None)
    }

    pub fn admit_sampled(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Vec<u32>,
        sampling: Option<Arc<crate::sampling::RequestSampling>>,
    ) -> Result<()> {
        self.admit_context(session, prompt, max_new, eos, sampling, None)
    }

    pub fn admit_context(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Vec<u32>,
        sampling: Option<Arc<crate::sampling::RequestSampling>>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
    ) -> Result<()> {
        self.admit_context_with_checkpoints(
            session,
            prompt,
            max_new,
            eos,
            sampling,
            multimodal,
            [None; crate::seam::TURN_CHECKPOINT_COUNT],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn admit_context_with_checkpoints(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Vec<u32>,
        sampling: Option<Arc<crate::sampling::RequestSampling>>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        requested_checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
    ) -> Result<()> {
        self.admit_work(
            session,
            prompt,
            max_new,
            eos,
            sampling,
            multimodal,
            requested_checkpoints,
            false,
            None,
            false,
        )
    }

    pub fn admit_prefill(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        requested_checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
    ) -> Result<()> {
        self.admit_prefill_with_lane(session, prompt, requested_checkpoints, None)
    }

    pub fn admit_prefill_with_lane(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        checkpoints: [Option<usize>; 2],
        lane: Option<usize>,
    ) -> Result<()> {
        anyhow::ensure!(
            lane.is_none_or(|lane| lane < self.max_sessions),
            "invalid logical cache lane"
        );
        self.admit_work(
            session,
            prompt,
            0,
            vec![],
            None,
            None,
            checkpoints,
            true,
            lane,
            false,
        )
    }

    pub fn admit_synthetic(&mut self, session: SessionId, prompt: Vec<u32>) -> Result<()> {
        self.admit_work(
            session,
            prompt,
            0,
            vec![],
            None,
            None,
            [None; 2],
            true,
            None,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_work(
        &mut self,
        session: SessionId,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Vec<u32>,
        sampling: Option<Arc<crate::sampling::RequestSampling>>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        requested_checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
        prefill_only: bool,
        cache_lane: Option<usize>,
        synthetic: bool,
    ) -> Result<()> {
        anyhow::ensure!(
            cache_lane.is_none_or(|lane| self
                .sessions
                .values()
                .all(|state| state.cache_lane != Some(lane))),
            "logical cache lane is already active"
        );
        if let Some(plan) = &multimodal {
            plan.validate_embeddings(prompt.len(), None)?;
            anyhow::ensure!(
                (if plan.has_linear_positions() {
                    usize::try_from(plan.decode_base).ok() == Some(prompt.len())
                } else {
                    prompt.len().checked_mul(4) == Some(plan.prompt_pos4.len())
                }) && plan.decode_base >= 0
                    && plan.spans.iter().all(|span| span.n_tokens > 0
                        && span
                            .start
                            .checked_add(span.n_tokens)
                            .is_some_and(|end| end <= prompt.len())),
                "invalid multimodal prompt positions or image bounds"
            );
        }
        let max_new = if let Some(limit) = self.context_limit {
            anyhow::ensure!(
                prompt.len() < limit,
                "prompt exceeds runtime context {limit}"
            );
            max_new.min(limit.saturating_sub(prompt.len().saturating_add(1)))
        } else {
            max_new
        };
        if self.sessions.contains_key(&session) {
            return Err(anyhow!("pipeline session {} already exists", session.0));
        }
        anyhow::ensure!(
            self.sessions.len() < self.max_sessions,
            "pipeline session limit {} reached; remove a completed session first",
            self.max_sessions
        );
        let first = *prompt
            .first()
            .ok_or_else(|| anyhow!("pipeline session {} has an empty prompt", session.0))?;
        let status = if max_new == 0 && !prefill_only {
            SessionStatus::Finished
        } else {
            SessionStatus::Running
        };
        self.sessions.insert(
            session,
            SessionState {
                prefill_rows: self.prefill_chunk,
                prefill_only,
                cache_lane,
                host_selector: None,
                synthetic,
                sampling,
                multimodal,
                prepared: !self.cache_enabled,
                cached_tokens: 0,
                checkpoint_boundaries: Vec::new(),
                requested_checkpoints,
                awaiting_ack: false,
                prompt_secs: 0.,
                decode_secs: 0.,
                prompt,
                history: Arc::new(vec![first]),
                generated: Vec::new(),
                max_new,
                eos,
                next_sequence: Sequence(0),
                next_position: 0,
                flights: VecDeque::new(),
                issued_position: 0,
                prefill_started: None,
                cancel_requested: false,
                status: status.clone(),
            },
        );
        if status == SessionStatus::Running {
            self.ready.push_back(session);
        } else {
            self.events.push_back(PipelineEvent::Finished {
                session,
                tokens: Vec::new(),
            });
        }
        Ok(())
    }

    pub fn cancel(&mut self, session: SessionId) -> Result<()> {
        let state = self
            .sessions
            .get_mut(&session)
            .ok_or_else(|| anyhow!("unknown pipeline session {}", session.0))?;
        if state.status != SessionStatus::Running {
            return Ok(());
        }
        state.cancel_requested = true;
        if state.flights.is_empty() {
            if self.prefill_owner == Some(session) {
                self.prefill_owner = None;
            }
            state.status = SessionStatus::Cancelled;
            self.events.push_back(PipelineEvent::Cancelled { session });
        }
        Ok(())
    }

    pub fn status(&self, session: SessionId) -> Option<&SessionStatus> {
        self.sessions.get(&session).map(|state| &state.status)
    }

    pub fn set_host_selector(
        &mut self,
        session: SessionId,
        selector: Option<Arc<dyn super::HostTokenSelector>>,
    ) -> Result<()> {
        let state = self
            .sessions
            .get_mut(&session)
            .ok_or_else(|| anyhow!("unknown sampling session"))?;
        anyhow::ensure!(
            !state.prepared && state.flights.is_empty(),
            "sampling policy changed after execution began"
        );
        state.host_selector = selector;
        Ok(())
    }

    pub fn generated(&self, session: SessionId) -> Option<&[u32]> {
        self.sessions
            .get(&session)
            .map(|state| state.generated.as_slice())
    }

    pub fn statistics(&self, session: SessionId) -> Option<crate::GenStats> {
        self.sessions.get(&session).map(|state| crate::GenStats {
            n_prompt: state
                .next_position
                .min(state.prompt.len())
                .saturating_sub(state.cached_tokens),
            n_cached: state.cached_tokens,
            n_gen: state.generated.len(),
            prompt_secs: state.prompt_secs,
            decode_secs: state.decode_secs,
        })
    }

    pub fn drain_events(&mut self) -> impl Iterator<Item = PipelineEvent> + '_ {
        self.events.drain(..)
    }

    fn start_session_preparation(&mut self, session: SessionId) -> Result<()> {
        let state = self
            .sessions
            .get(&session)
            .ok_or_else(|| anyhow!("missing session"))?;
        let mut request = self.cache.plan_with_lane(
            session,
            Arc::new(state.prompt.clone()),
            self.sessions
                .values()
                .filter(|state| state.prepared)
                .count(),
            state.multimodal.clone(),
            state.requested_checkpoints,
            state.cache_lane,
        );
        request.host_selector = state.host_selector.clone();
        request.synthetic = state.synthetic;
        self.queue_preparation(request);
        Ok(())
    }

    fn queue_preparation(&mut self, request: super::SessionPreparation) {
        for queue in &mut self.pending_prepares {
            queue.push_back(request.clone());
        }
        self.preparing = Some(SessionPreparationTransaction {
            request,
            replies: (0..self.workers.len()).map(|_| None).collect(),
        });
    }

    fn prepared_reply(
        &mut self,
        stage: usize,
        session: SessionId,
        result: Result<super::PreparedSession>,
    ) -> Result<()> {
        let transaction = self
            .preparing
            .as_mut()
            .ok_or_else(|| anyhow!("unexpected preparation reply"))?;
        anyhow::ensure!(
            transaction.request.session == session
                && stage < transaction.replies.len()
                && transaction.replies[stage].is_none(),
            "invalid preparation reply identity"
        );
        transaction.replies[stage] = Some(result);
        if transaction.replies.iter().any(Option::is_none) {
            return Ok(());
        }
        let transaction = self.preparing.take().unwrap();
        let prepared = transaction
            .replies
            .into_iter()
            .map(Option::unwrap)
            .collect::<Result<Vec<_>>>();
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                self.fail_session(session, format!("session preparation failed: {error:#}"));
                return Ok(());
            }
        };
        let prefix = prepared[0].cached_tokens;
        if prepared.iter().any(|state| state.cached_tokens != prefix) {
            if transaction.request.synthetic {
                self.fail_session(session, "synthetic device-shard frontiers disagree".into());
                return Ok(());
            }
            anyhow::ensure!(
                !transaction.request.reset,
                "device prefix reset did not converge"
            );
            let mut reset = transaction.request;
            reset.reset = true;
            reset.prefill_rows = None;
            reset.source = None;
            reset.recycle = None;
            self.queue_preparation(reset);
            return Ok(());
        }
        let rows = prepared
            .iter()
            .filter_map(|state| state.prefill_rows)
            .min()
            .map(|rows| rows.min(self.prefill_chunk))
            .filter(|&rows| rows > 0);
        let needs_selection = rows.is_some()
            && prepared
                .iter()
                .any(|state| state.prefill_rows.is_some() && state.prefill_rows != rows);
        if needs_selection && transaction.request.prefill_rows != rows {
            let mut chosen = transaction.request;
            chosen.prefill_rows = rows;
            self.queue_preparation(chosen);
            return Ok(());
        }
        if needs_selection {
            self.fail_session(
                session,
                "device Prefill row selection did not converge".into(),
            );
            return Ok(());
        }
        let state = self
            .sessions
            .get_mut(&session)
            .ok_or_else(|| anyhow!("prepared session disappeared"))?;
        if state.status != SessionStatus::Running {
            return Ok(());
        }
        anyhow::ensure!(
            prefix < state.prompt.len() && (!transaction.request.reset || prefix == 0),
            "invalid prepared prefix frontier"
        );
        state.prepared = true;
        state.prefill_rows = rows.unwrap_or(self.prefill_chunk);
        self.last_prefill_rows = state.prefill_rows;
        state.cached_tokens = prefix;
        state.next_position = prefix;
        state.issued_position = prefix;
        state.history = Arc::new(state.prompt[..=prefix].to_vec());
        state.checkpoint_boundaries = prepared
            .into_iter()
            .flat_map(|state| state.checkpoint_boundaries)
            .collect();
        state.checkpoint_boundaries.sort_unstable();
        state.checkpoint_boundaries.dedup();
        self.events.push_back(PipelineEvent::Cached {
            session,
            tokens: prefix,
        });
        if state.prefill_only && prefix == state.prompt_end() {
            if self.prefill_owner == Some(session) {
                self.prefill_owner = None;
            }
            state.status = SessionStatus::Finished;
            self.events.push_back(PipelineEvent::Finished {
                session,
                tokens: Vec::new(),
            });
        } else {
            self.ready.push_back(session);
        }
        Ok(())
    }

    fn enqueue_ready(&mut self) -> Result<()> {
        if self.prefill_owner.is_none() {
            if let Some(owner) = self
                .ready
                .iter()
                .find(|session| {
                    self.sessions.get(session).is_some_and(|state| {
                        state.status == SessionStatus::Running
                            && state.next_position < state.prompt.len()
                    })
                })
                .copied()
            {
                // Drain complete Decode forwards before changing phase. A new prompt then runs
                // to completion before another large Prefill or any Decode is admitted.
                if self
                    .sessions
                    .values()
                    .any(|state| !state.flights.is_empty())
                {
                    return Ok(());
                }
                self.prefill_owner = Some(owner);
            }
        }
        // Request threads may ACK a completed cohort in a different order. Stable logical
        // lane order keeps primary/peer bindings and prepared recordings reusable.
        self.ready.make_contiguous().sort_unstable();
        let ready = self.ready.len();
        for _ in 0..ready {
            let session = self.ready.pop_front().expect("bounded ready scan");
            if self.prefill_owner.is_some_and(|owner| owner != session) {
                self.ready.push_back(session);
                continue;
            }
            if self
                .sessions
                .get(&session)
                .is_some_and(|state| !state.prepared && state.status == SessionStatus::Running)
            {
                if self.preparing.is_some() {
                    self.ready.push_back(session);
                } else {
                    self.start_session_preparation(session)?;
                }
                continue;
            }
            let Some(state) = self.sessions.get_mut(&session) else {
                continue;
            };
            if state.status != SessionStatus::Running || state.awaiting_ack {
                continue;
            }
            if !state.flights.is_empty()
                && (state.issued_position >= state.prompt_end()
                    || state.flights.len() >= self.workers.len()
                    || state.flights.iter().any(|flight| flight.stage == 0)
                    || state.checkpoint_boundaries.contains(&state.issued_position))
            {
                self.ready.push_back(session);
                continue;
            }
            if state.cancel_requested {
                if self.prefill_owner == Some(session) {
                    self.prefill_owner = None;
                }
                state.status = SessionStatus::Cancelled;
                self.events.push_back(PipelineEvent::Cancelled { session });
                continue;
            }
            let position = state.issued_position;
            if state.prefill_only && position == state.prompt_end() {
                state.status = SessionStatus::Finished;
                if self.prefill_owner == Some(session) {
                    self.prefill_owner = None;
                }
                self.events.push_back(PipelineEvent::Finished {
                    session,
                    tokens: Vec::new(),
                });
                continue;
            }
            let end = if position < state.prompt.len() {
                let natural = position
                    .saturating_add(state.prefill_rows)
                    .min(state.prompt_end());
                state
                    .checkpoint_boundaries
                    .iter()
                    .copied()
                    .filter(|&boundary| position < boundary && boundary < natural)
                    .min()
                    .unwrap_or(natural)
            } else {
                position + 1
            };
            if state.history.len() < end {
                let have = state.history.len();
                Arc::make_mut(&mut state.history).extend_from_slice(&state.prompt[have..end]);
            }
            let token = *state.history.get(position).ok_or_else(|| {
                anyhow!(
                    "session {} has {} history tokens but needs position {position}",
                    session.0,
                    state.history.len()
                )
            })?;
            let rows = end - position;
            let work = if position < state.prompt.len() {
                WorkKind::Prefill {
                    start: position,
                    tokens: Arc::from(&state.prompt[position..end]),
                    sample: !state.prefill_only && end == state.prompt.len(),
                }
            } else {
                WorkKind::Decode { position, token }
            };
            let prefill = matches!(work, WorkKind::Prefill { .. });
            let sample = work.samples();
            let task = StageTask {
                session,
                sequence: state.next_sequence,
                work,
                sampling: state.sampling.clone(),
                multimodal: state.multimodal.clone(),
                token_history: Arc::clone(&state.history),
                input: None,
            };
            state.flights.push_back(Flight {
                stage: 0,
                sequence: state.next_sequence,
                position,
                rows,
                prefill,
                sample,
                started: None,
                dispatched: false,
            });
            state.next_sequence.0 = state
                .next_sequence
                .0
                .checked_add(1)
                .ok_or_else(|| anyhow!("session sequence overflow"))?;
            state.issued_position = end;
            self.pending[0].push_back(task);
        }
        Ok(())
    }

    fn retire_queued(&mut self, session: SessionId) {
        self.ready.retain(|&id| id != session);
        for queue in &mut self.pending {
            queue.retain(|task| task.session != session);
        }
        if let Some(state) = self.sessions.get_mut(&session) {
            state.flights.retain(|flight| flight.dispatched);
            if state.flights.is_empty() && self.prefill_owner == Some(session) {
                self.prefill_owner = None;
            }
        }
    }

    fn finish_cancelled(&mut self, session: SessionId) {
        if let Some(state) = self.sessions.get_mut(&session) {
            if state.status == SessionStatus::Running {
                state.cancel_requested = true;
                state.status = SessionStatus::Cancelled;
                self.events.push_back(PipelineEvent::Cancelled { session });
            }
        }
        self.retire_queued(session);
    }

    fn pump(&mut self) -> Result<()> {
        self.enqueue_ready()?;
        for stage in 0..self.pending.len() {
            while let Some(request) = self.pending_prepares[stage].pop_front() {
                let tx = self.workers[stage]
                    .tx
                    .as_ref()
                    .ok_or_else(|| anyhow!("stage {stage} worker is closed"))?;
                match tx.try_send(WorkerCommand::Prepare(request)) {
                    Ok(()) => self.submitted += 1,
                    Err(TrySendError::Full(WorkerCommand::Prepare(request))) => {
                        self.pending_prepares[stage].push_front(request);
                        break;
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        return Err(anyhow!("stage {stage} worker disconnected"))
                    }
                    _ => unreachable!(),
                }
            }
            while let Some(session) = self.pending_releases[stage].pop_front() {
                let tx = self.workers[stage]
                    .tx
                    .as_ref()
                    .ok_or_else(|| anyhow!("stage {stage} worker is closed"))?
                    .clone();
                let retain = self.cache_enabled
                    && self
                        .sessions
                        .get(&session)
                        .is_some_and(|state| state.status == SessionStatus::Finished);
                let command = if retain {
                    WorkerCommand::Park(session)
                } else {
                    WorkerCommand::Release(session)
                };
                match tx.try_send(command) {
                    Ok(()) => self.submitted += 1,
                    Err(TrySendError::Full(
                        WorkerCommand::Release(session) | WorkerCommand::Park(session),
                    )) => {
                        self.pending_releases[stage].push_front(session);
                        break;
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        return Err(anyhow!("stage {stage} worker disconnected"))
                    }
                    _ => unreachable!(),
                }
            }
            loop {
                let Some(task) = self.pending[stage].pop_front() else {
                    break;
                };
                if self
                    .sessions
                    .get(&task.session)
                    .is_some_and(|state| state.cancel_requested)
                {
                    self.finish_cancelled(task.session);
                    continue;
                }
                if matches!(task.work, WorkKind::Prefill { .. }) {
                    let output_full = stage + 1 < self.workers.len()
                        && self
                            .sessions
                            .values()
                            .flat_map(|s| &s.flights)
                            .filter(|f| f.prefill && f.stage == stage + 1)
                            .count()
                            >= self.workers[stage].prefill_outputs;
                    if self.executing_batches[stage] > 0 || output_full {
                        self.pending[stage].push_front(task);
                        break;
                    }
                }
                let tx = self.workers[stage]
                    .tx
                    .as_ref()
                    .ok_or_else(|| anyhow!("stage {stage} worker is closed"))?
                    .clone();
                let mut tasks = vec![task];
                if matches!(tasks[0].work, WorkKind::Decode { .. }) {
                    while tasks.len() < self.decode_rows(stage)
                        && self.pending[stage]
                            .front()
                            .is_some_and(|task| matches!(task.work, WorkKind::Decode { .. }))
                    {
                        let next = self.pending[stage].pop_front().unwrap();
                        if self
                            .sessions
                            .get(&next.session)
                            .is_some_and(|state| state.cancel_requested)
                        {
                            self.finish_cancelled(next.session);
                        } else {
                            tasks.push(next);
                        }
                    }
                }
                let decode = tasks
                    .iter()
                    .all(|task| matches!(task.work, WorkKind::Decode { .. }));
                let rows = tasks.len();
                if decode && rows < self.decode_rows(stage) && self.executing_batches[stage] > 0 {
                    // A busy device gains nothing from an eagerly queued half cohort. Leave
                    // these rows joinable until its current batch returns and gets ACKed.
                    // Idle devices still dispatch partial batches after the bounded ACK window.
                    for task in tasks.into_iter().rev() {
                        self.pending[stage].push_front(task);
                    }
                    break;
                }
                if decode {
                    // Sorting each incoming ACK wave is insufficient: separate waves may
                    // already be in pending as [3,4,1,2]. Canonicalize the actual device cohort
                    // so its primary/peer bindings and prepared commands remain reusable.
                    tasks.sort_unstable_by_key(|task| task.session);
                }
                let identities = tasks
                    .iter()
                    .map(|task| (task.session, task.sequence))
                    .collect::<Vec<_>>();
                let started = (stage == 0).then(std::time::Instant::now);
                match tx.try_send(WorkerCommand::Execute(tasks)) {
                    Ok(()) => {
                        self.executing_batches[stage] += 1;
                        if decode {
                            if let Some(profile) = &mut self.cohort_profile {
                                profile[stage][rows] += 1;
                            }
                        }
                        for (session, sequence) in identities {
                            if let Some(state) = self.sessions.get_mut(&session) {
                                if let Some(flight) =
                                    state.flights.iter_mut().find(|f| f.sequence == sequence)
                                {
                                    flight.dispatched = true;
                                    if let Some(started) = started {
                                        flight.started = Some(started);
                                        if flight.prefill {
                                            state.prefill_started.get_or_insert(started);
                                        }
                                    }
                                }
                            }
                        }
                        self.submitted += 1;
                        // Includes the last -> first next-token edge for any N. A single device
                        // has no remote idle interval. Saturated workers skip hints in favor of
                        // queued work. Backpressure must never wait for an optional wake.
                        if let Some(next) = decode
                            .then(|| wake_successor(stage, self.workers.len()))
                            .flatten()
                        {
                            if let (Some(delay), Some(tx)) = (
                                self.workers[next].wake_delay,
                                self.workers[next].tx.as_ref(),
                            ) {
                                let busy = self.sessions.values().any(|state| {
                                    state.flights.iter().any(|flight| flight.stage == next)
                                });
                                // An empty queue between two already-available microbatches is
                                // not a long dependency wait. Enough live batches to fill the
                                // device pipeline keep it hot without synthetic work.
                                let active = self
                                    .sessions
                                    .values()
                                    .filter(|state| {
                                        state.status == SessionStatus::Running
                                            && !state.cancel_requested
                                            && state.next_position >= state.prompt.len()
                                    })
                                    .count();
                                if !busy
                                    && wake_has_pipeline_slack(active, self.workers.len(), rows)
                                {
                                    let now = std::time::Instant::now();
                                    let delay = predicted_wake_delay(
                                        self.workers[stage].decode_estimates[rows.min(8)],
                                        self.workers[next].wake_lead,
                                        delay,
                                    );
                                    if tx
                                        .try_send(WorkerCommand::Wake {
                                            at: now + delay,
                                            expires: now
                                                + delay
                                                + std::time::Duration::from_millis(25),
                                        })
                                        .is_ok()
                                    {
                                        self.submitted += 1;
                                    }
                                }
                            }
                        }
                    }
                    Err(TrySendError::Full(WorkerCommand::Execute(tasks))) => {
                        for task in tasks.into_iter().rev() {
                            self.pending[stage].push_front(task);
                        }
                        break;
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        return Err(anyhow!("stage {stage} worker disconnected"));
                    }
                    Err(TrySendError::Full(
                        WorkerCommand::Release(_)
                        | WorkerCommand::Park(_)
                        | WorkerCommand::Prepare(_)
                        | WorkerCommand::MaintainIdle
                        | WorkerCommand::Control(_)
                        | WorkerCommand::Wake { .. },
                    )) => unreachable!(),
                }
            }
        }
        Ok(())
    }

    fn retire_failed_execution(&mut self, session: SessionId, stage: usize) {
        if let Some(state) = self.sessions.get_mut(&session) {
            if let Some(index) = state
                .flights
                .iter()
                .position(|f| f.stage == stage && f.dispatched)
            {
                state.flights.remove(index);
            }
        }
    }

    fn fail_session(&mut self, session: SessionId, message: String) {
        if let Some(state) = self.sessions.get_mut(&session) {
            if state.status == SessionStatus::Running {
                state.status = SessionStatus::Failed(message.clone());
                self.events
                    .push_back(PipelineEvent::Failed { session, message });
            }
        }
        self.retire_queued(session);
    }

    fn process_result(&mut self, worker_stage: usize, result: StageResult) -> Result<()> {
        if result.stage != self.specs[worker_stage].id {
            return Err(anyhow!(
                "worker {worker_stage} returned result for stage {}",
                result.stage.0
            ));
        }
        let session = result.session;
        let state = self
            .sessions
            .get_mut(&session)
            .ok_or_else(|| anyhow!("stage result names unknown session {}", session.0))?;
        let flight_index = state
            .flights
            .iter()
            .position(|f| f.sequence == result.sequence)
            .ok_or_else(|| anyhow!("session {} has a result but no flight", session.0))?;
        let flight = state.flights[flight_index];
        if flight.stage != worker_stage || flight.sequence != result.sequence {
            return Err(anyhow!(
                "session {} result order mismatch at worker {worker_stage}",
                session.0
            ));
        }
        if state.cancel_requested || state.status != SessionStatus::Running {
            state.flights.remove(flight_index);
            self.finish_cancelled(session);
            return Ok(());
        }

        if worker_stage + 1 < self.workers.len() {
            let input = match result.payload {
                StagePayload::Activations(frame) => frame,
                StagePayload::Token(token) => {
                    return Err(anyhow!(
                        "non-final stage {worker_stage} returned token {token}"
                    ));
                }
                StagePayload::Prefilled => {
                    return Err(anyhow!("non-final stage returned prompt completion"))
                }
                StagePayload::Stopped => {
                    return Err(anyhow!("non-final stage returned sampling completion"))
                }
            };
            let next_stage = worker_stage + 1;
            state.flights[flight_index] = Flight {
                stage: next_stage,
                dispatched: false,
                ..flight
            };
            self.pending[next_stage].push_back(StageTask {
                session,
                sequence: flight.sequence,
                work: if flight.prefill {
                    WorkKind::Prefill {
                        start: flight.position,
                        tokens: Arc::from(
                            &state.history[flight.position..flight.position + flight.rows],
                        ),
                        sample: flight.sample,
                    }
                } else {
                    WorkKind::Decode {
                        position: flight.position,
                        token: state.history[flight.position],
                    }
                },
                sampling: state.sampling.clone(),
                multimodal: state.multimodal.clone(),
                token_history: if state.history.len() == flight.position + flight.rows {
                    Arc::clone(&state.history)
                } else {
                    Arc::new(state.history[..flight.position + flight.rows].to_vec())
                },
                input: Some(input),
            });
            if worker_stage == 0 && flight.prefill && !self.ready.contains(&session) {
                self.ready.push_back(session);
            }
            return Ok(());
        }

        let stopped = matches!(result.payload, StagePayload::Stopped);
        let token = match result.payload {
            StagePayload::Token(token) if flight.sample => Some(token),
            StagePayload::Prefilled if !flight.sample => None,
            StagePayload::Token(_) | StagePayload::Prefilled => {
                return Err(anyhow!("final stage sampling mode differs from its work"));
            }
            StagePayload::Activations(_) => {
                return Err(anyhow!("final stage returned an activation frame"));
            }
            StagePayload::Stopped if flight.sample => None,
            StagePayload::Stopped => {
                return Err(anyhow!("headless work returned sampling completion"))
            }
        };
        anyhow::ensure!(flight_index == 0, "Prefill completed out of order");
        state.flights.pop_front();
        if flight.prefill {
            if state.flights.is_empty() {
                if let Some(started) = state.prefill_started.take() {
                    state.prompt_secs += started.elapsed().as_secs_f64();
                }
            }
        } else if let Some(started) = flight.started {
            state.decode_secs += started.elapsed().as_secs_f64();
        }
        state.next_position = flight
            .position
            .checked_add(flight.rows)
            .ok_or_else(|| anyhow!("session {} position overflow", session.0))?;

        if flight.prefill {
            self.events.push_back(PipelineEvent::Prefill {
                session,
                completed: state.next_position,
                total: state.prompt_end(),
            });
        }

        if state.next_position < state.prompt_end() {
            if !self.ready.contains(&session) {
                self.ready.push_back(session);
            }
            return Ok(());
        }

        if state.prefill_only || stopped {
            if self.prefill_owner == Some(session) {
                self.prefill_owner = None;
            }
            state.status = SessionStatus::Finished;
            self.events.push_back(PipelineEvent::Finished {
                session,
                tokens: Vec::new(),
            });
            return Ok(());
        }

        state.issued_position = state.next_position;
        let token = token.ok_or_else(|| anyhow!("final prompt chunk must produce a token"))?;
        if self.prefill_owner == Some(session) {
            self.prefill_owner = None;
        }
        Arc::make_mut(&mut state.history).push(token);
        state.generated.push(token);
        self.events.push_back(PipelineEvent::Token {
            session,
            token,
            generated: state.generated.len(),
        });
        if state.generated.len() >= state.max_new || state.eos.contains(&token) {
            state.status = SessionStatus::Finished;
            self.events.push_back(PipelineEvent::Finished {
                session,
                tokens: state.generated.clone(),
            });
        } else {
            if self.delivery_ack {
                state.awaiting_ack = true;
            } else {
                self.ready.push_back(session);
            }
        }
        Ok(())
    }

    /// Advance one worker completion. Call between event draining/admission/cancellation.
    /// Returns false when no work remains.
    pub fn step(&mut self) -> Result<bool> {
        if infr_core::shutdown::shutdown_requested() {
            for state in self.sessions.values_mut() {
                if state.status == SessionStatus::Running {
                    state.cancel_requested = true;
                }
            }
        }
        self.pump()?;
        if self.submitted == 0 {
            let pending = !self.ready.is_empty()
                || self.pending.iter().any(|queue| !queue.is_empty())
                || self.pending_releases.iter().any(|queue| !queue.is_empty())
                || self.pending_prepares.iter().any(|queue| !queue.is_empty());
            if pending {
                return Err(anyhow!("pipeline has pending work but no live submission"));
            }
            return Ok(false);
        }
        let reply = self
            .replies
            .recv()
            .map_err(|_| anyhow!("all pipeline workers disconnected"))?;
        self.process_worker_reply(reply)
    }

    pub(crate) fn profile_cohorts(&mut self, enabled: bool) {
        self.cohort_profile = enabled.then(|| vec![[0; 9]; self.workers.len()]);
    }

    pub(crate) fn wake_sender(&self) -> SyncSender<()> {
        self.event_wake.clone()
    }

    pub(crate) fn wait_for_work(&self, timeout: std::time::Duration) {
        let _ = self.event_ready.recv_timeout(timeout);
    }

    /// A request ACK/cancel may arrive while a different GPU is still running. The coordinator
    /// must stay responsive rather than block inside recv() on that GPU's completion.
    pub(crate) fn poll_step(&mut self) -> Result<bool> {
        if infr_core::shutdown::shutdown_requested() {
            for state in self.sessions.values_mut() {
                if state.status == SessionStatus::Running {
                    state.cancel_requested = true;
                }
            }
        }
        self.pump()?;
        match self.replies.try_recv() {
            Ok(reply) => self.process_worker_reply(reply),
            Err(mpsc::TryRecvError::Empty) => Ok(false),
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(anyhow!("all pipeline workers disconnected"))
            }
        }
    }

    fn process_worker_reply(&mut self, reply: WorkerReply) -> Result<bool> {
        match reply {
            WorkerReply::Controlled { stage, result } => {
                self.submitted -= 1;
                self.control_reply = Some((stage, result));
            }
            WorkerReply::IdleMaintained { stage, result } => {
                self.submitted -= 1;
                if let Err(error) = result {
                    tracing::warn!(stage, %error, "optional cold-session maintenance failed; live runtime remains available");
                }
            }
            WorkerReply::WakeCompleted => self.submitted -= 1,
            WorkerReply::Prepared {
                stage,
                session,
                result,
            } => {
                self.submitted -= 1;
                self.prepared_reply(stage, session, result)?;
            }
            WorkerReply::Executed {
                stage,
                results,
                decode_rows,
                elapsed,
            } => {
                if let Some(rows) = decode_rows.filter(|rows| (1..=8).contains(rows)) {
                    if results.iter().all(|(_, result)| result.is_ok()) {
                        let slot = &mut self.workers[stage].decode_estimates[rows];
                        *slot = Some(
                            slot.map_or(elapsed, |old| old.mul_f64(0.75) + elapsed.mul_f64(0.25)),
                        );
                    }
                }
                self.submitted -= 1;
                self.executing_batches[stage] = self.executing_batches[stage]
                    .checked_sub(1)
                    .ok_or_else(|| anyhow!("stage {stage} returned an unsubmitted batch"))?;
                for (session, result) in results {
                    match result {
                        Ok(result) => {
                            if result.session != session {
                                self.retire_failed_execution(session, stage);
                                self.fail_session(
                                    session,
                                    "stage returned a different session".into(),
                                );
                            } else if let Err(error) = self.process_result(stage, result) {
                                self.retire_failed_execution(session, stage);
                                self.fail_session(session, error.to_string());
                            }
                        }
                        Err(error) => {
                            self.retire_failed_execution(session, stage);
                            self.fail_session(session, error.to_string());
                        }
                    }
                }
            }
            WorkerReply::Released {
                stage,
                session,
                result,
            } => {
                self.submitted -= 1;
                if let Err(error) = result {
                    self.release_failures
                        .entry(session)
                        .or_insert_with(|| format!("stage {stage} release failed: {error}"));
                }
                let remaining = self
                    .releasing
                    .get_mut(&session)
                    .ok_or_else(|| anyhow!("unexpected release reply"))?;
                *remaining -= 1;
                if *remaining == 0 {
                    self.releasing.remove(&session);
                    if let Some(state) = self.sessions.remove(&session) {
                        if self.cache_enabled
                            && state.status == SessionStatus::Finished
                            && !self.release_failures.contains_key(&session)
                        {
                            self.cache.park_multimodal(
                                session,
                                Arc::new(state.history[..state.next_position].to_vec()),
                                state.multimodal.as_deref(),
                            );
                            if let Some(lane) = state.cache_lane {
                                self.cache.pin(lane, session);
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    pub fn run_until_idle(&mut self) -> Result<()> {
        while self.step()? {}
        Ok(())
    }

    /// Release a terminal session while other conversations continue to advance.
    pub fn remove_session(&mut self, session: SessionId) -> Result<()> {
        while self
            .preparing
            .as_ref()
            .is_some_and(|transaction| transaction.request.session == session)
        {
            anyhow::ensure!(self.step()?, "session preparation cleanup made no progress");
        }
        let state = self
            .sessions
            .get(&session)
            .ok_or_else(|| anyhow!("unknown pipeline session {}", session.0))?;
        anyhow::ensure!(
            state.status != SessionStatus::Running,
            "cannot remove running session {}",
            session.0
        );
        while self
            .sessions
            .get(&session)
            .is_some_and(|state| !state.flights.is_empty())
        {
            anyhow::ensure!(self.step()?, "session in-flight cleanup made no progress");
        }
        if !self.releasing.contains_key(&session) {
            self.releasing.insert(session, self.workers.len());
            for pending in &mut self.pending_releases {
                pending.push_back(session);
            }
        }
        while self.releasing.contains_key(&session) {
            anyhow::ensure!(self.step()?, "session release made no progress");
        }
        if let Some(error) = self.release_failures.remove(&session) {
            return Err(anyhow!(error));
        }
        Ok(())
    }
}

impl Drop for PipelineScheduler {
    fn drop(&mut self) {
        if let Some(profile) = &self.cohort_profile {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "[prof:cohorts] {}",
                serde_json::json!({"decode_batches_by_rows": profile})
            );
        }
        // Release host-ring leases still waiting in the coordinator before joining workers. A
        // producer may be blocked acquiring the next slot while one of these pending tasks owns
        // the slot it needs.
        for queue in &mut self.pending {
            queue.clear();
        }
        for worker in &mut self.workers {
            worker.tx.take();
        }
        // Replies can themselves own host-ring leases. Keep draining them while workers finish,
        // otherwise a producer blocked on a full ring could wait for a reply-held slot while Drop
        // waits for that producer's thread.
        while self
            .workers
            .iter()
            .any(|worker| worker.join.as_ref().is_some_and(|join| !join.is_finished()))
        {
            while self.replies.try_recv().is_ok() {}
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        while self.replies.try_recv().is_ok() {}
        for worker in &mut self.workers {
            if let Some(join) = worker.join.take() {
                let _ = join.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::pipeline::{ActivationFrame, StageId, StageRole};

    fn receive_real_reply(rx: &Receiver<WorkerReply>) -> WorkerReply {
        loop {
            match rx.recv_timeout(Duration::from_secs(2)).unwrap() {
                WorkerReply::WakeCompleted => continue,
                other => return other,
            }
        }
    }

    #[test]
    fn predictive_wake_uses_time_and_keeps_short_or_unknown_shapes_immediate() {
        use std::time::Duration as D;
        assert_eq!(
            predicted_wake_delay(Some(D::from_millis(17)), Some(D::from_millis(2)), D::ZERO),
            D::from_millis(15)
        );
        assert_eq!(
            predicted_wake_delay(Some(D::from_millis(1)), Some(D::from_millis(2)), D::ZERO),
            D::ZERO
        );
        assert_eq!(
            predicted_wake_delay(None, Some(D::from_millis(2)), D::ZERO),
            D::ZERO
        );
        assert_eq!(
            predicted_wake_delay(Some(D::from_millis(17)), None, D::ZERO),
            D::ZERO
        );
    }

    #[test]
    fn wake_topology_handles_one_to_eight_devices_and_the_next_token_edge() {
        assert_eq!(wake_successor(0, 1), None);
        for count in 2..=8 {
            for stage in 0..count {
                assert_eq!(wake_successor(stage, count), Some((stage + 1) % count));
            }
        }
    }

    #[test]
    fn wake_skips_full_pipelines_and_accounts_for_real_microbatch_rows() {
        for devices in 1..=8 {
            for active in 0usize..=8 {
                for rows in 1..=8 {
                    assert_eq!(
                        wake_has_pipeline_slack(active, devices, rows),
                        devices > 1 && active > 0 && active.div_ceil(rows) < devices
                    );
                }
            }
        }
        assert!(!wake_has_pipeline_slack(2, 2, 1));
        assert!(!wake_has_pipeline_slack(4, 2, 2));
        assert!(wake_has_pipeline_slack(2, 2, 2));
        assert!(wake_has_pipeline_slack(1, 2, 1));
    }

    struct WakeProbe {
        spec: StageSpec,
        wakes: Arc<AtomicUsize>,
        panic_on_wake: bool,
    }

    impl StageExecutor for WakeProbe {
        fn spec(&self) -> &StageSpec {
            &self.spec
        }
        fn decode_wake_delay(&self) -> Option<Duration> {
            Some(Duration::ZERO)
        }
        fn decode_wake(&mut self) -> Result<()> {
            self.wakes.fetch_add(1, Ordering::SeqCst);
            assert!(!self.panic_on_wake, "synthetic optional wake failure");
            Ok(())
        }
        fn execute(&mut self, _: StageTask) -> Result<StageResult> {
            unreachable!()
        }
        fn release_session(&mut self, _: SessionId) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn real_work_interrupts_future_wake_and_expired_hints_are_discarded() {
        for expired in [false, true] {
            let wakes = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = mpsc::channel();
            let mut worker = StageWorker::spawn(
                0,
                Box::new(WakeProbe {
                    spec: StageSpec::new(0, 0..1, 1).unwrap(),
                    wakes: wakes.clone(),
                    panic_on_wake: false,
                }),
                2,
                tx,
            )
            .unwrap();
            let now = std::time::Instant::now();
            worker
                .tx
                .as_ref()
                .unwrap()
                .send(WorkerCommand::Wake {
                    at: if expired {
                        now
                    } else {
                        now + Duration::from_secs(60)
                    },
                    expires: if expired {
                        now
                    } else {
                        now + Duration::from_secs(61)
                    },
                })
                .unwrap();
            worker
                .tx
                .as_ref()
                .unwrap()
                .send(WorkerCommand::Release(SessionId(1)))
                .unwrap();
            assert!(matches!(
                receive_real_reply(&rx),
                WorkerReply::Released {
                    session: SessionId(1),
                    ..
                }
            ));
            worker.tx.take();
            worker.join.take().unwrap().join().unwrap();
            assert_eq!(wakes.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn wake_hint_runs_once_then_waits_without_periodic_work() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let (tx, _rx) = mpsc::channel();
        let mut worker = StageWorker::spawn(
            0,
            Box::new(WakeProbe {
                spec: StageSpec::new(0, 0..1, 1).unwrap(),
                wakes: wakes.clone(),
                panic_on_wake: false,
            }),
            2,
            tx,
        )
        .unwrap();
        let now = std::time::Instant::now();
        worker
            .tx
            .as_ref()
            .unwrap()
            .send(WorkerCommand::Wake {
                at: now,
                expires: now + Duration::from_secs(2),
            })
            .unwrap();
        let deadline = now + Duration::from_secs(1);
        while wakes.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        worker.tx.take();
        worker.join.take().unwrap().join().unwrap();
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn optional_wake_panic_does_not_kill_the_device_worker() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel();
        let mut worker = StageWorker::spawn(
            0,
            Box::new(WakeProbe {
                spec: StageSpec::new(0, 0..1, 1).unwrap(),
                wakes: wakes.clone(),
                panic_on_wake: true,
            }),
            2,
            tx,
        )
        .unwrap();
        let now = std::time::Instant::now();
        worker
            .tx
            .as_ref()
            .unwrap()
            .send(WorkerCommand::Wake {
                at: now,
                expires: now + Duration::from_secs(2),
            })
            .unwrap();
        while wakes.load(Ordering::SeqCst) == 0 && now.elapsed() < Duration::from_secs(1) {
            std::thread::yield_now();
        }
        worker
            .tx
            .as_ref()
            .unwrap()
            .send(WorkerCommand::Release(SessionId(1)))
            .unwrap();
        assert!(matches!(
            receive_real_reply(&rx),
            WorkerReply::Released { .. }
        ));
        worker.tx.take();
        worker.join.take().unwrap().join().unwrap();
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn bounded_wake_queue_always_acknowledges_consumed_hints() {
        let (tx, rx) = mpsc::channel();
        let mut worker = StageWorker::spawn(
            0,
            Box::new(WakeProbe {
                spec: StageSpec::new(0, 0..1, 1).unwrap(),
                wakes: Arc::new(AtomicUsize::new(0)),
                panic_on_wake: false,
            }),
            1,
            tx,
        )
        .unwrap();
        for expired in [false, true] {
            let now = std::time::Instant::now();
            worker
                .tx
                .as_ref()
                .unwrap()
                .send(WorkerCommand::Wake {
                    at: now,
                    expires: if expired {
                        now
                    } else {
                        now + Duration::from_secs(1)
                    },
                })
                .unwrap();
            assert!(matches!(
                rx.recv_timeout(Duration::from_secs(2)).unwrap(),
                WorkerReply::WakeCompleted
            ));
        }
        worker.tx.take();
        worker.join.take().unwrap().join().unwrap();
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Call {
        stage: usize,
        session: u64,
        sequence: u64,
        position: usize,
    }

    struct RunningGuard(Arc<AtomicUsize>);

    impl Drop for RunningGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct MockStage {
        spec: StageSpec,
        calls: Arc<Mutex<Vec<Call>>>,
        releases: Arc<Mutex<Vec<(usize, u64)>>>,
        running: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
    }

    impl StageExecutor for MockStage {
        fn spec(&self) -> &StageSpec {
            &self.spec
        }

        fn prefill_output_capacity(&self) -> usize {
            2
        }

        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            task.validate_for(&self.spec)?;
            let position = task.work.start();
            self.calls.lock().unwrap().push(Call {
                stage: self.spec.id.0,
                session: task.session.0,
                sequence: task.sequence.0,
                position,
            });
            let active = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(active, Ordering::SeqCst);
            let _guard = RunningGuard(Arc::clone(&self.running));
            std::thread::sleep(Duration::from_millis(4));

            let input = match self.spec.role() {
                StageRole::Only | StageRole::First => match &task.work {
                    WorkKind::Decode { token, .. } => *token as f32,
                    WorkKind::Prefill { tokens, .. } => *tokens.last().unwrap() as f32,
                },
                StageRole::Middle | StageRole::Last => task
                    .input
                    .as_ref()
                    .expect("validated non-first input")
                    .residual()[0],
            };
            let value = input + 1.0;
            let payload = match self.spec.role() {
                StageRole::Only | StageRole::Last => {
                    if task.work.samples() {
                        StagePayload::Token(value as u32)
                    } else {
                        StagePayload::Prefilled
                    }
                }
                StageRole::First | StageRole::Middle => StagePayload::Activations(
                    ActivationFrame::new(task.work.rows(), 1, vec![value; task.work.rows()], None)?,
                ),
            };
            Ok(StageResult {
                session: task.session,
                sequence: task.sequence,
                stage: self.spec.id,
                payload,
            })
        }

        fn release_session(&mut self, session: SessionId) -> Result<()> {
            self.releases
                .lock()
                .unwrap()
                .push((self.spec.id.0, session.0));
            Ok(())
        }
    }

    type MockParts = (
        PipelineScheduler,
        Arc<Mutex<Vec<Call>>>,
        Arc<Mutex<Vec<(usize, u64)>>>,
        Arc<AtomicUsize>,
    );

    fn scheduler(stage_count: usize) -> MockParts {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let releases = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let executors = (0..stage_count)
            .map(|stage| {
                Box::new(MockStage {
                    spec: StageSpec::new(stage, stage..stage + 1, stage_count).unwrap(),
                    calls: Arc::clone(&calls),
                    releases: Arc::clone(&releases),
                    running: Arc::clone(&running),
                    peak: Arc::clone(&peak),
                }) as Box<dyn StageExecutor>
            })
            .collect();
        (
            PipelineScheduler::new(executors, 1).unwrap(),
            calls,
            releases,
            peak,
        )
    }

    struct PrefillGate {
        inner: MockStage,
        gate: Option<Receiver<()>>,
        entered: Option<mpsc::Sender<()>>,
    }
    impl StageExecutor for PrefillGate {
        fn spec(&self) -> &StageSpec {
            self.inner.spec()
        }
        fn prefill_output_capacity(&self) -> usize {
            2
        }
        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            if task.sequence == Sequence(0) {
                if let Some(gate) = self.gate.take() {
                    self.entered.take().unwrap().send(())?;
                    gate.recv_timeout(Duration::from_secs(5))?;
                }
            }
            self.inner.execute(task)
        }
        fn release_session(&mut self, id: SessionId) -> Result<()> {
            self.inner.release_session(id)
        }
    }

    #[test]
    fn same_request_prefill_overlaps_stages_and_drains_on_cancel() {
        for stages in [2, 3] {
            for cancel in [false, true] {
                let calls = Arc::new(Mutex::new(Vec::new()));
                let releases = Arc::new(Mutex::new(Vec::new()));
                let running = Arc::new(AtomicUsize::new(0));
                let peak = Arc::new(AtomicUsize::new(0));
                let (unlock, gate) = mpsc::channel();
                let (entered, entry) = mpsc::channel();
                let mut gate = Some(gate);
                let mut entered = Some(entered);
                let executors = (0..stages)
                    .map(|stage| {
                        Box::new(PrefillGate {
                            inner: MockStage {
                                spec: StageSpec::new(stage, stage..stage + 1, stages).unwrap(),
                                calls: calls.clone(),
                                releases: releases.clone(),
                                running: running.clone(),
                                peak: peak.clone(),
                            },
                            gate: if stage == 1 { gate.take() } else { None },
                            entered: if stage == 1 { entered.take() } else { None },
                        }) as Box<dyn StageExecutor>
                    })
                    .collect();
                let mut scheduler = PipelineScheduler::with_limits(executors, 1, 1, 2).unwrap();
                scheduler
                    .admit(SessionId(1), vec![10, 11, 12, 13, 14, 15, 16], 2, vec![])
                    .unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(3);
                let mut blocked = false;
                let mut overlap = false;
                while std::time::Instant::now() < deadline {
                    scheduler.poll_step().unwrap();
                    blocked |= entry.try_recv().is_ok();
                    overlap = calls
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|c| c.stage == 0 && c.sequence == 1);
                    if blocked && overlap {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                if cancel {
                    scheduler.cancel(SessionId(1)).unwrap();
                }
                // Always release the worker before assertions or scheduler Drop.
                unlock.send(()).unwrap();
                assert!(
                    blocked && overlap,
                    "same request did not pipeline across stages"
                );
                scheduler.run_until_idle().unwrap();
                assert_eq!(
                    scheduler.status(SessionId(1)),
                    Some(&if cancel {
                        SessionStatus::Cancelled
                    } else {
                        SessionStatus::Finished
                    })
                );
                if !cancel {
                    assert_eq!(
                        scheduler.generated(SessionId(1)).unwrap(),
                        &[16 + stages as u32, 16 + 2 * stages as u32]
                    );
                    let log = calls.lock().unwrap();
                    for stage in 0..stages {
                        let positions = log
                            .iter()
                            .filter(|c| c.stage == stage)
                            .map(|c| c.position)
                            .collect::<Vec<_>>();
                        assert_eq!(positions, vec![0, 2, 4, 6, 7]);
                    }
                }
                assert!(scheduler.sessions[&SessionId(1)].flights.is_empty());
                scheduler.remove_session(SessionId(1)).unwrap();
                assert_eq!(releases.lock().unwrap().len(), stages);
            }
        }
    }

    struct FailingPrefillStage(MockStage);
    impl StageExecutor for FailingPrefillStage {
        fn spec(&self) -> &StageSpec {
            self.0.spec()
        }
        fn prefill_output_capacity(&self) -> usize {
            2
        }
        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            if self.0.spec.id.0 == 1 && task.sequence == Sequence(1) {
                anyhow::bail!("injected Prefill failure");
            }
            self.0.execute(task)
        }
        fn release_session(&mut self, id: SessionId) -> Result<()> {
            self.0.release_session(id)
        }
    }

    #[test]
    fn failed_prefill_drains_other_chunks_before_releasing_session() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let releases = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let stages = (0..3)
            .map(|stage| {
                Box::new(FailingPrefillStage(MockStage {
                    spec: StageSpec::new(stage, stage..stage + 1, 3).unwrap(),
                    calls: calls.clone(),
                    releases: releases.clone(),
                    running: running.clone(),
                    peak: peak.clone(),
                })) as Box<dyn StageExecutor>
            })
            .collect();
        let mut scheduler = PipelineScheduler::with_limits(stages, 1, 1, 2).unwrap();
        scheduler
            .admit(SessionId(1), (1..20).collect(), 2, vec![])
            .unwrap();
        scheduler.run_until_idle().unwrap();
        assert!(
            matches!(scheduler.status(SessionId(1)), Some(SessionStatus::Failed(message)) if message.contains("injected"))
        );
        assert!(scheduler.sessions[&SessionId(1)].flights.is_empty());
        assert!(scheduler.pending.iter().all(|q| q.is_empty()));
        assert!(scheduler.generated(SessionId(1)).unwrap().is_empty());
        assert_eq!(
            scheduler
                .drain_events()
                .filter(|e| matches!(e, PipelineEvent::Failed { .. }))
                .count(),
            1
        );
        scheduler.remove_session(SessionId(1)).unwrap();
        assert_eq!(releases.lock().unwrap().len(), 3);
        assert_eq!(running.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn prefill_checkpoint_is_a_global_issue_barrier() {
        let (mut scheduler, calls, _, _) = scheduler(3);
        scheduler.prefill_chunk = 2;
        scheduler
            .admit(SessionId(1), vec![1, 2, 3, 4, 5, 6], 1, vec![])
            .unwrap();
        scheduler
            .sessions
            .get_mut(&SessionId(1))
            .unwrap()
            .checkpoint_boundaries = vec![4];
        while scheduler.sessions[&SessionId(1)].next_position < 4 {
            scheduler.step().unwrap();
            if scheduler.sessions[&SessionId(1)].next_position < 4 {
                assert!(!calls.lock().unwrap().iter().any(|c| c.position >= 4));
            }
        }
        scheduler.run_until_idle().unwrap();
        assert_eq!(
            scheduler.status(SessionId(1)),
            Some(&SessionStatus::Finished)
        );
    }

    #[test]
    fn independent_sessions_fill_stages_without_reordering_themselves() {
        let (mut scheduler, calls, releases, peak) = scheduler(3);
        scheduler
            .admit(SessionId(1), vec![10, 11], 2, Vec::new())
            .unwrap();
        scheduler
            .admit(SessionId(2), vec![20, 21], 2, Vec::new())
            .unwrap();
        scheduler
            .admit(SessionId(3), vec![30, 31], 2, Vec::new())
            .unwrap();
        scheduler.run_until_idle().unwrap();

        assert_eq!(scheduler.generated(SessionId(1)), Some(&[14, 17][..]));
        assert_eq!(scheduler.generated(SessionId(2)), Some(&[24, 27][..]));
        assert_eq!(scheduler.generated(SessionId(3)), Some(&[34, 37][..]));
        assert!(peak.load(Ordering::SeqCst) >= 2);

        let calls = calls.lock().unwrap().clone();
        for session in 1..=3 {
            let route: Vec<(u64, usize, usize)> = calls
                .iter()
                .filter(|call| call.session == session)
                .map(|call| (call.sequence, call.position, call.stage))
                .collect();
            // Prefill chunks may overlap across stages; each stage must still see
            // ordered tokens, and each chunk must visit predecessor before successor.
            for stage in 0..3 {
                let local = route
                    .iter()
                    .filter(|r| r.2 == stage)
                    .map(|r| (r.0, r.1))
                    .collect::<Vec<_>>();
                assert_eq!(local, vec![(0, 0), (1, 1), (2, 2)]);
            }
            for sequence in 0..3 {
                let stages = route
                    .iter()
                    .filter(|r| r.0 == sequence)
                    .map(|r| r.2)
                    .collect::<Vec<_>>();
                assert_eq!(stages, vec![0, 1, 2]);
            }
        }

        scheduler.remove_session(SessionId(1)).unwrap();
        assert_eq!(releases.lock().unwrap().len(), 3);
    }

    #[test]
    fn cancellation_before_dispatch_runs_no_stage() {
        let (mut scheduler, calls, releases, _) = scheduler(2);
        scheduler
            .admit(SessionId(9), vec![5], 4, Vec::new())
            .unwrap();
        scheduler.cancel(SessionId(9)).unwrap();
        scheduler.run_until_idle().unwrap();
        assert_eq!(
            scheduler.status(SessionId(9)),
            Some(&SessionStatus::Cancelled)
        );
        assert!(calls.lock().unwrap().is_empty());
        assert_eq!(
            scheduler.drain_events().collect::<Vec<_>>(),
            vec![PipelineEvent::Cancelled {
                session: SessionId(9)
            }]
        );
        scheduler.remove_session(SessionId(9)).unwrap();
        let mut released = releases.lock().unwrap().clone();
        released.sort_unstable();
        assert_eq!(released, vec![(0, 9), (1, 9)]);
    }

    #[test]
    fn final_stage_eos_stops_the_session() {
        let (mut scheduler, _, _, _) = scheduler(1);
        scheduler
            .admit(SessionId(4), vec![40], 8, vec![41])
            .unwrap();
        scheduler.run_until_idle().unwrap();
        assert_eq!(scheduler.generated(SessionId(4)), Some(&[41][..]));
        assert_eq!(
            scheduler.status(SessionId(4)),
            Some(&SessionStatus::Finished)
        );
        assert!(scheduler
            .drain_events()
            .any(|event| matches!(event, PipelineEvent::Finished { .. })));
    }

    #[test]
    fn completed_session_can_be_released_while_a_peer_is_running() {
        let (mut scheduler, _, releases, _) = scheduler(2);
        scheduler.admit(SessionId(1), vec![7], 1, vec![]).unwrap();
        scheduler.admit(SessionId(2), vec![11], 12, vec![]).unwrap();
        while scheduler.status(SessionId(1)) == Some(&SessionStatus::Running) {
            assert!(scheduler.step().unwrap());
        }
        assert_eq!(
            scheduler.status(SessionId(2)),
            Some(&SessionStatus::Running)
        );
        scheduler.remove_session(SessionId(1)).unwrap();
        assert!(scheduler.status(SessionId(1)).is_none());
        assert_eq!(releases.lock().unwrap().len(), 2);
        scheduler.run_until_idle().unwrap();
        assert_eq!(scheduler.generated(SessionId(2)).unwrap().len(), 12);
    }

    #[test]
    fn admission_is_bounded_and_cancelled_sessions_release_capacity() {
        let (mut scheduler, _, _, _) = scheduler(1);
        scheduler.max_sessions = 1;
        scheduler.admit(SessionId(1), vec![5], 2, vec![]).unwrap();
        assert!(scheduler.admit(SessionId(2), vec![5], 2, vec![]).is_err());
        scheduler.cancel(SessionId(1)).unwrap();
        scheduler.remove_session(SessionId(1)).unwrap();
        scheduler.admit(SessionId(2), vec![5], 2, vec![]).unwrap();
        scheduler.run_until_idle().unwrap();
        assert_eq!(scheduler.generated(SessionId(2)).unwrap().len(), 2);
    }

    struct PanickingStage(StageSpec);

    impl StageExecutor for PanickingStage {
        fn spec(&self) -> &StageSpec {
            &self.0
        }
        fn execute(&mut self, _: StageTask) -> Result<StageResult> {
            panic!("synthetic stage failure")
        }
        fn release_session(&mut self, _: SessionId) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn worker_panic_becomes_a_session_error_and_can_be_released() {
        let mut scheduler = PipelineScheduler::new(
            vec![Box::new(PanickingStage(
                StageSpec::new(0, 0..1, 1).unwrap(),
            ))],
            1,
        )
        .unwrap();
        scheduler.admit(SessionId(1), vec![5], 2, vec![]).unwrap();
        scheduler.run_until_idle().unwrap();
        assert!(matches!(
            scheduler.status(SessionId(1)),
            Some(SessionStatus::Failed(_))
        ));
        scheduler.remove_session(SessionId(1)).unwrap();
    }

    struct FailingReleaseStage(StageSpec);

    impl StageExecutor for FailingReleaseStage {
        fn spec(&self) -> &StageSpec {
            &self.0
        }
        fn execute(&mut self, _: StageTask) -> Result<StageResult> {
            unreachable!("zero-generation session")
        }
        fn release_session(&mut self, _: SessionId) -> Result<()> {
            panic!("synthetic release failure")
        }
    }

    #[test]
    fn failed_release_drains_all_workers_without_leaving_a_stuck_session() {
        let stages = (0..2)
            .map(|i| {
                Box::new(FailingReleaseStage(StageSpec::new(i, i..i + 1, 2).unwrap()))
                    as Box<dyn StageExecutor>
            })
            .collect();
        let mut scheduler = PipelineScheduler::with_limits(stages, 1, 1, 1).unwrap();
        scheduler.admit(SessionId(1), vec![5], 0, vec![]).unwrap();
        assert!(scheduler
            .remove_session(SessionId(1))
            .unwrap_err()
            .to_string()
            .contains("release"));
        assert!(scheduler.status(SessionId(1)).is_none());
        assert!(!scheduler.step().unwrap());
        scheduler.admit(SessionId(2), vec![5], 0, vec![]).unwrap();
    }

    #[test]
    fn cancellation_between_stages_does_not_dispatch_the_next_stage() {
        let (mut scheduler, calls, _, _) = scheduler(2);
        scheduler.admit(SessionId(1), vec![5], 8, vec![]).unwrap();
        assert!(scheduler.step().unwrap());
        scheduler.cancel(SessionId(1)).unwrap();
        scheduler.run_until_idle().unwrap();
        assert_eq!(
            scheduler.status(SessionId(1)),
            Some(&SessionStatus::Cancelled)
        );
        assert_eq!(calls.lock().unwrap().len(), 1);
        scheduler.remove_session(SessionId(1)).unwrap();
    }

    #[test]
    fn zero_generation_requires_no_stage_execution() {
        let (mut scheduler, calls, _, _) = scheduler(2);
        scheduler.admit(SessionId(1), vec![5], 0, vec![]).unwrap();
        scheduler.run_until_idle().unwrap();
        assert!(calls.lock().unwrap().is_empty());
        assert_eq!(
            scheduler.status(SessionId(1)),
            Some(&SessionStatus::Finished)
        );
    }

    #[test]
    fn stage_specs_must_form_one_contiguous_partition() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let releases = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let make = |id, layers| {
            Box::new(MockStage {
                spec: StageSpec {
                    id: StageId(id),
                    layers,
                    total_layers: 3,
                },
                calls: Arc::clone(&calls),
                releases: Arc::clone(&releases),
                running: Arc::clone(&running),
                peak: Arc::clone(&peak),
            }) as Box<dyn StageExecutor>
        };
        assert!(PipelineScheduler::new(vec![make(0, 0..1), make(1, 2..3)], 1).is_err());
    }
}

#[cfg(test)]
mod delivery_batch_tests {
    use super::*;
    use crate::pipeline::SimulatedStage;
    struct OrderedStage {
        inner: SimulatedStage,
        batches: Arc<std::sync::Mutex<Vec<Vec<SessionId>>>>,
    }
    impl StageExecutor for OrderedStage {
        fn spec(&self) -> &StageSpec {
            self.inner.spec()
        }
        fn max_batch_rows(&self) -> usize {
            8
        }
        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            self.inner.execute(task)
        }
        fn execute_batch(&mut self, tasks: Vec<StageTask>) -> Vec<Result<StageResult>> {
            if tasks
                .iter()
                .all(|task| matches!(task.work, WorkKind::Decode { .. }))
            {
                self.batches
                    .lock()
                    .unwrap()
                    .push(tasks.iter().map(|task| task.session).collect());
            }
            self.inner.execute_batch(tasks)
        }
        fn release_session(&mut self, session: SessionId) -> Result<()> {
            self.inner.release_session(session)
        }
    }
    #[test]
    fn pending_ack_waves_keep_one_canonical_primary_and_peer_order() -> Result<()> {
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stage = OrderedStage {
            inner: SimulatedStage::new(StageSpec::new(0, 0..2, 2)?, 8, 0, None)?,
            batches: batches.clone(),
        };
        let mut scheduler = PipelineScheduler::with_limits(vec![Box::new(stage)], 1, 4, 4)?;
        scheduler.require_delivery_ack();
        for id in 1..=4 {
            scheduler.admit(SessionId(id), vec![id as u32; 8], 4, vec![])?;
        }
        scheduler.run_until_idle()?;
        // Separately sorted ACK waves must not become a [3,4,1,2] device cohort.
        for ids in [[3, 4], [1, 2]] {
            for id in ids {
                scheduler.acknowledge(SessionId(id), 1, true)?;
            }
            scheduler.enqueue_ready()?;
        }
        scheduler.run_until_idle()?;
        assert_eq!(
            batches.lock().unwrap().last().unwrap(),
            &vec![SessionId(1), SessionId(2), SessionId(3), SessionId(4)]
        );
        Ok(())
    }
    #[test]
    fn partial_batches_do_not_stay_split_when_callbacks_arrive_during_device_work() -> Result<()> {
        let stage = SimulatedStage::new(StageSpec::new(0, 0..2, 2)?, 8, 0, None)?;
        let mut scheduler = PipelineScheduler::with_limits(vec![Box::new(stage)], 1, 4, 4)?;
        scheduler.batch_rows[0] = 8;
        scheduler.require_delivery_ack();
        scheduler.profile_cohorts(true);
        for id in 1..=4 {
            scheduler.admit(SessionId(id), vec![id as u32; 8], 4, vec![])?;
        }
        scheduler.run_until_idle()?;
        // A slow callback may initially require a partial batch. While it is running,
        // the other callbacks arrive; do not permanently enqueue a second half batch.
        for id in [1, 2] {
            scheduler.acknowledge(SessionId(id), 1, true)?;
        }
        scheduler.pump()?;
        for id in [3, 4] {
            scheduler.acknowledge(SessionId(id), 1, true)?;
        }
        scheduler.pump()?;
        assert_eq!(
            scheduler.cohort_profile.as_ref().unwrap()[0][2],
            1,
            "a second partial batch was queued behind the first instead of rejoining"
        );
        assert_eq!(scheduler.pending[0].len(), 2);
        scheduler.step()?;
        assert!(
            scheduler.delivery_batch_wait().is_some(),
            "queued rows must count as ready"
        );
        for id in [1, 2] {
            scheduler.acknowledge(SessionId(id), 2, true)?;
        }
        assert!(scheduler.delivery_batch_wait().is_none());
        scheduler.run_until_idle()?;
        assert_eq!(scheduler.cohort_profile.as_ref().unwrap()[0][4], 1);
        for id in [1, 2] {
            assert_eq!(scheduler.generated(SessionId(id)).unwrap().len(), 3);
        }
        for id in [3, 4] {
            assert_eq!(scheduler.generated(SessionId(id)).unwrap().len(), 2);
        }
        Ok(())
    }
    #[test]
    fn staggered_ack_can_rejoin_a_batch_but_a_slow_client_never_blocks_it_forever() -> Result<()> {
        let stage = SimulatedStage::new(StageSpec::new(0, 0..2, 2)?, 8, 0, None)?;
        let mut scheduler = PipelineScheduler::with_limits(vec![Box::new(stage)], 1, 2, 4)?;
        scheduler.batch_rows[0] = 8;
        scheduler.require_delivery_ack();
        scheduler.admit(SessionId(1), vec![1; 8], 3, vec![])?;
        scheduler.admit(SessionId(2), vec![3; 8], 3, vec![])?;
        scheduler.run_until_idle()?;
        scheduler.acknowledge(SessionId(1), 1, true)?;
        assert!(scheduler.delivery_batch_wait().is_some());
        scheduler.acknowledge(SessionId(2), 1, true)?;
        assert!(scheduler.delivery_batch_wait().is_none());
        scheduler.run_until_idle()?;
        assert_eq!(scheduler.generated(SessionId(1)).unwrap().len(), 2);
        assert_eq!(scheduler.generated(SessionId(2)).unwrap().len(), 2);
        scheduler.acknowledge(SessionId(1), 2, true)?;
        assert!(scheduler.delivery_batch_wait().is_some());
        scheduler.delivery_batch_deadline = Some(std::time::Instant::now());
        assert!(scheduler.delivery_batch_wait().is_none());
        scheduler.run_until_idle()?;
        assert_eq!(scheduler.generated(SessionId(1)).unwrap().len(), 3);
        assert_eq!(scheduler.generated(SessionId(2)).unwrap().len(), 2);
        scheduler.acknowledge(SessionId(2), 2, false)?;
        scheduler.run_until_idle()?;
        Ok(())
    }
}
