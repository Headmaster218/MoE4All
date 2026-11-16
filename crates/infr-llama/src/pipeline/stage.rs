use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use infr_core::backend::Backend;

use super::{
    HostActivationRing, Sequence, SessionId, StageExecutor, StagePayload, StageResult, StageRole,
    StageSpec, StageTask, WorkKind,
};
use crate::seam::model::SeamModel;

#[derive(Clone, Copy, Debug)]
struct ActiveSession {
    id: SessionId,
    next_sequence: Sequence,
    next_position: usize,
}

fn restore_cold_slot(
    cache: &mut Option<crate::session_cache::SessionCache>,
    slot: &mut crate::seam::StageSession,
    backend: &infr_vulkan::VulkanBackend,
    config: &crate::Config,
    prompt: &[u32],
) -> Result<()> {
    let Some(cache) = cache.as_mut() else {
        return Ok(());
    };
    let state = slot
        .state
        .as_mut()
        .ok_or_else(|| anyhow!("cold restore target has no state"))?;
    if cache.best_continuation_len(prompt) <= state.continuation_prefix_len(prompt).unwrap_or(0) {
        return Ok(());
    }
    if let Some(entry) = cache.take_best_continuation(prompt) {
        slot.park_runtime_io();
        let state = slot.state.as_mut().unwrap();
        if let Err(error) = cache.restore(entry, state, backend, config, None) {
            // The codec clears incomplete state. Every shard will agree on a fresh frontier,
            // or the coordinator will reset them together before executing model work.
            tracing::warn!(%error, "cold device-shard restore failed; recomputing the prompt");
        }
    }
    Ok(())
}

fn validate_stage_order(
    active: Option<ActiveSession>,
    max_ctx: usize,
    stage: usize,
    task: &StageTask,
    position: usize,
    token: u32,
) -> Result<()> {
    if position
        .checked_add(task.work.rows())
        .is_none_or(|end| end >= max_ctx)
    {
        return Err(anyhow!(
            "session {} position {position} exceeds stage KV capacity {max_ctx}",
            task.session.0
        ));
    }
    if task.token_history.len() != position + task.work.rows() {
        return Err(anyhow!(
            "session {} decode at {position} carries {} history tokens, expected {}",
            task.session.0,
            task.token_history.len(),
            position + task.work.rows()
        ));
    }
    if task.token_history[position] != token {
        return Err(anyhow!(
            "session {} frontier token {} does not match work token {token}",
            task.session.0,
            task.token_history[position]
        ));
    }
    match active {
        Some(active)
            if active.id == task.session
                && active.next_sequence == task.sequence
                && active.next_position == position =>
        {
            Ok(())
        }
        Some(active) if active.id != task.session => Err(anyhow!(
            "stage {stage} is serving session {}; release it before admitting session {}",
            active.id.0,
            task.session.0
        )),
        Some(active) => Err(anyhow!(
            "session {} stage order mismatch: got sequence {} at position {position}, \
             expected sequence {} at position {}",
            task.session.0,
            task.sequence.0,
            active.next_sequence.0,
            active.next_position
        )),
        None if task.sequence == Sequence(0) && position == 0 => Ok(()),
        None => Err(anyhow!(
            "new session {} must start at sequence 0, position 0",
            task.session.0
        )),
    }
}

/// One long-lived Vulkan endpoint for one contiguous model-layer span.
///
/// Supports ordered Prefill chunks and independent conversations. This device owns only its span;
/// the ordinary GPU-owned expert pager remains responsible when those weights cannot all reside.
pub struct VulkanStageRunner {
    model: Arc<SeamModel>,
    backend: infr_vulkan::VulkanBackend,
    spec: StageSpec,
    max_ctx: usize,
    runtime: HashMap<SessionId, crate::seam::StageSession>,
    active: HashMap<SessionId, ActiveSession>,
    idle: Vec<crate::seam::StageSession>,
    cached: HashMap<SessionId, crate::seam::StageSession>,
    idle_since: HashMap<SessionId, std::time::Instant>,
    cold_released: HashSet<SessionId>,
    cold: Option<crate::session_cache::SessionCache>,
    benchmark_mode: bool,
    max_sessions: usize,
    batch_rows: usize,
    outbound: Option<HostActivationRing>,
    pins: Arc<crate::seam::PlacementPins>,
    transport: super::DeviceStageTransport,
    wake: Option<infr_vulkan::DecodeWake>,
    /// Local compute capacity; scheduler/transport blocks retain their own larger row bound.
    resident_prefill_rows: Option<usize>,
    prefill_logical_ceiling: usize,
}

impl Drop for VulkanStageRunner {
    fn drop(&mut self) {
        // The worker is drained before its executor is dropped. Report while
        // device state and its GPU-owned directory are still alive; ordinary
        // inference performs no additional statistics reads.
        self.report_paging_stats();
    }
}

impl VulkanStageRunner {
    fn report_paging_stats(&self) {
        if self.model.engine_cfg().paging.stats && !infr_core::prof::suppressed() {
            tracing::info!(
                device = self.backend.device_index(),
                first_layer = self.spec.layers.start,
                end_layer = self.spec.layers.end,
                "stage pager counters"
            );
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.backend.print_moe_pager_stats();
                self.backend.print_dense_pager_stats();
            }));
            if result.is_err() {
                tracing::warn!("optional stage pager report failed; preserving inference result");
            }
        }
    }

    pub(crate) fn use_placement_pins(&mut self, pins: Arc<crate::seam::PlacementPins>) {
        self.pins = pins;
        if let Some(rows) = self.resident_prefill_rows {
            let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
            crate::seam::cap_moe_ubatch(rows);
        }
    }

    pub(crate) fn cap_resident_prefill(&mut self, rows: usize) {
        let _scope = crate::seam::PlacementScope::enter(self.pins.clone());
        crate::seam::cap_moe_ubatch(rows);
        self.enable_resident_prefill(rows);
    }

    fn enable_resident_prefill(&mut self, rows: usize) {
        let configured = self.model.engine_cfg().device.resident_prefill_ubatch;
        if configured <= 1 || self.model.config().moe.is_none() {
            return;
        }
        if !crate::seam::stage_prefill_rows(
            &self.backend,
            self.model.gguf(),
            self.model.config(),
            self.model.engine_cfg(),
        )
        .is_ok_and(|rows| rows > 1)
        {
            return;
        }
        let rows = crate::seam::resident_prefill_compute_rows(self.model.engine_cfg(), rows).max(1);
        self.resident_prefill_rows = Some(rows);
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        crate::seam::cap_moe_ubatch(rows);
    }

    fn logical_prefill_rows(&self) -> usize {
        self.prefill_logical_ceiling
            .min(self.max_ctx.saturating_sub(1).max(1))
    }

    pub(crate) fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub(crate) fn new(
        model: Arc<SeamModel>,
        backend: infr_vulkan::VulkanBackend,
        spec: StageSpec,
        max_ctx: usize,
        max_sessions: usize,
        batch_rows: usize,
    ) -> Self {
        let caps = infr_core::backend::Backend::capabilities(&backend);
        let pins = Arc::new(crate::seam::PlacementPins::for_device_slots(
            max_sessions,
            infr_vulkan::DeviceClass {
                integrated: caps.integrated,
                compute_units: caps.compute_units,
            },
        ));
        let prefill_logical_ceiling = {
            let _placement = crate::seam::PlacementScope::enter(pins.clone());
            crate::seam::prefill_ubatch_ceiling(model.engine_cfg())
        };
        // Record before device workers and auxiliary clients start. Recording lazily in a
        // handoff could contend with an auxiliary recorder using the shared command pool.
        let wake = if spec.role() != StageRole::Only
            && model.engine_cfg().device.decode_prewake_dispatches > 0
        {
            match infr_vulkan::DecodeWake::new(
                &backend,
                model.engine_cfg().device.decode_prewake_dispatches,
            ) {
                Ok(wake) => Some(wake),
                Err(error) => {
                    tracing::warn!(stage=spec.id.0, %error, "optional Decode wake unavailable");
                    None
                }
            }
        } else {
            None
        };
        let pinned = model
            .stage_experts_are_pinned(&spec.layers)
            .unwrap_or(false);
        let mut runner = Self {
            model,
            backend,
            spec,
            max_ctx,
            runtime: HashMap::new(),
            active: HashMap::new(),
            idle: Vec::new(),
            cached: HashMap::new(),
            idle_since: HashMap::new(),
            cold_released: HashSet::new(),
            cold: None,
            benchmark_mode: false,
            max_sessions,
            batch_rows,
            outbound: None,
            pins,
            transport: Default::default(),
            wake,
            resident_prefill_rows: None,
            prefill_logical_ceiling,
        };
        if pinned {
            let _placement = crate::seam::PlacementScope::enter(runner.pins.clone());
            let rows = crate::seam::ubatch_rows(runner.model.engine_cfg());
            runner.enable_resident_prefill(rows);
        }
        runner
    }

    pub fn with_outbound_host_ring(mut self, ring: HostActivationRing) -> Result<Self> {
        if matches!(self.spec.role(), StageRole::Last | StageRole::Only) {
            return Err(anyhow!(
                "final stage {} has no outbound activation boundary",
                self.spec.id.0
            ));
        }
        self.outbound = Some(ring);
        Ok(self)
    }

    pub(crate) fn connect(&mut self, next: &mut Self) -> Result<()> {
        if !self.model.engine_cfg().multi.pipeline_p2p {
            return Ok(());
        }
        let c = self.model.config();
        let capacity = c
            .n_embd
            .checked_mul(4)
            .and_then(|n| {
                n.checked_mul(
                    1 + if c.qwen4exp || c.deepseek4 {
                        c.hc_mult
                    } else {
                        0
                    },
                )
            })
            .ok_or_else(|| anyhow!("activation link capacity overflow"))?;
        match infr_vulkan::activation_link::shared_activation_link(
            &self.backend,
            &next.backend,
            capacity,
            self.max_sessions,
        ) {
            Ok((sender, receiver)) => {
                tracing::info!(from=%self.device_name(), to=%next.device_name(), host_bytes=sender.host_bytes(),
                    "Decode activation transport: shared RAM, GPU copy, host completion witnesses");
                self.transport.outbound = Some(sender);
                next.transport.inbound = Some(receiver);
                Ok(())
            }
            Err(infr_core::error::Error::Unsupported(reason)) => {
                tracing::info!(%reason, "Decode activation transport: persistent host-buffer fallback");
                Ok(())
            }
            Err(error) => Err(anyhow!("initialize activation link: {error}")),
        }
    }

    pub fn device_name(&self) -> String {
        use infr_core::backend::Backend;
        self.backend.capabilities().name
    }

    pub(crate) fn device_index(&self) -> usize {
        self.backend.device_index()
    }

    /// Allocate this device's weights, slots and pager before serving requests. Kernel choices
    /// are warmed with bounded work; the synthetic state is reset before entering the idle pool.
    pub(crate) fn warmup(&mut self) -> Result<usize> {
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        let prefill_rows = crate::seam::stage_prefill_rows(
            &self.backend,
            self.model.gguf(),
            self.model.config(),
            self.model.engine_cfg(),
        )?;
        let rows = prefill_rows
            .min(256)
            .min(self.max_ctx.saturating_sub(2).max(1));
        let session = SessionId(u64::MAX);
        let tokens = Arc::new(vec![0u32; rows]);
        let c = self.model.config().clone();
        let input = if self.spec.layers.start == 0 {
            None
        } else {
            Some(super::ActivationFrame::new(
                rows,
                c.n_embd,
                vec![0.; rows * c.n_embd],
                (c.qwen4exp || c.deepseek4).then(|| vec![0.; rows * c.hc_mult * c.n_embd]),
            )?)
        };
        self.execute(StageTask {
            session,
            sequence: Sequence(0),
            sampling: None,
            multimodal: None,
            work: WorkKind::Prefill {
                start: 0,
                tokens: Arc::from(tokens.as_slice()),
                sample: false,
            },
            token_history: tokens,
            input,
        })?;
        // An automatic all-resident load may not have had an explicit layer mask. Confirm
        // the provider before enabling tiling; never shrink a pageable stage's upload block.
        if self.model.config().moe.is_some()
            && !self.backend.moe_paged()
            && !self.backend.dense_paged()
        {
            self.enable_resident_prefill(crate::seam::ubatch_rows(self.model.engine_cfg()));
        }
        self.max_ctx = self
            .runtime
            .get(&session)
            .and_then(|slot| slot.state.as_ref())
            .ok_or_else(|| anyhow!("warmup left no primary state"))?
            .max_ctx();
        if rows + 1 < self.max_ctx {
            let history = Arc::new(vec![0u32; rows + 1]);
            let c = self.model.config();
            let input = if self.spec.layers.start == 0 {
                None
            } else {
                Some(super::ActivationFrame::new(
                    1,
                    c.n_embd,
                    vec![0.; c.n_embd],
                    (c.qwen4exp || c.deepseek4).then(|| vec![0.; c.hc_mult * c.n_embd]),
                )?)
            };
            self.execute(StageTask {
                session,
                sequence: Sequence(1),
                sampling: None,
                multimodal: None,
                work: WorkKind::Decode {
                    position: rows,
                    token: 0,
                },
                token_history: history,
                input,
            })?;
        }
        self.release_session(session)?;
        while self.idle.len() < self.max_sessions {
            let template = self
                .idle
                .first()
                .ok_or_else(|| anyhow!("warmup produced no stage state"))?;
            self.idle.push(template.fork(
                &self.backend,
                self.model.config(),
                self.model.engine_cfg(),
            )?);
        }
        // Warm the independent-row kernel family before accepting requests. These are cached
        // pipelines, not a hardware probe or per-token autotuner. All synthetic state is reset.
        let lanes = self.max_sessions.min(self.batch_rows);
        if lanes > 1 && rows + 1 < self.max_ctx {
            for lane in 0..lanes {
                let history = Arc::new(vec![0u32; rows]);
                let input = (self.spec.layers.start != 0)
                    .then(|| {
                        super::ActivationFrame::new(
                            rows,
                            c.n_embd,
                            vec![0.; rows * c.n_embd],
                            (c.qwen4exp || c.deepseek4)
                                .then(|| vec![0.; rows * c.hc_mult * c.n_embd]),
                        )
                    })
                    .transpose()?;
                self.execute(StageTask {
                    session: SessionId(u64::MAX - lane as u64),
                    sequence: Sequence(0),
                    sampling: None,
                    multimodal: None,
                    work: WorkKind::Prefill {
                        start: 0,
                        tokens: Arc::from(history.as_slice()),
                        sample: false,
                    },
                    token_history: history,
                    input,
                })?;
            }
            let tasks = (0..lanes)
                .map(|lane| {
                    let history = Arc::new(vec![0u32; rows + 1]);
                    let input = (self.spec.layers.start != 0)
                        .then(|| {
                            super::ActivationFrame::new(
                                1,
                                c.n_embd,
                                vec![0.; c.n_embd],
                                (c.qwen4exp || c.deepseek4).then(|| vec![0.; c.hc_mult * c.n_embd]),
                            )
                        })
                        .transpose()?;
                    Ok(StageTask {
                        session: SessionId(u64::MAX - lane as u64),
                        sequence: Sequence(1),
                        sampling: None,
                        multimodal: None,
                        work: WorkKind::Decode {
                            position: rows,
                            token: 0,
                        },
                        token_history: history,
                        input,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            for result in self.execute_batch(tasks) {
                result?;
            }
            for lane in 0..lanes {
                self.release_session(SessionId(u64::MAX - lane as u64))?;
            }
        }
        let state = self
            .idle
            .first()
            .and_then(|slot| slot.state.as_ref())
            .ok_or_else(|| anyhow!("warmup left no device state"))?;
        if state.can_release_session_state() {
            self.cold = crate::session_cache::SessionCache::open_scoped(
                self.model.engine_cfg(),
                self.model.gguf(),
                &state.session_state_meta(),
                (self.spec.role() != StageRole::Only).then(|| self.spec.layers.clone()),
            )?;
        }
        // Transport/scheduler capacity is a ceiling, not the load-time fallback.
        // Each request still negotiates live rows on every stage before issuing work.
        let rows = self
            .idle
            .first()
            .ok_or_else(|| anyhow!("warmup left no session"))?
            .runtime_prefill_limit(
                &self.backend,
                self.model.gguf(),
                self.model.config(),
                self.model.engine_cfg(),
            )?;
        let rows = if self.resident_prefill_rows.is_some() {
            self.logical_prefill_rows()
        } else {
            rows
        };
        tracing::info!(device=%self.device_name(), first_layer=self.spec.layers.start,
            end_layer=self.spec.layers.end, rows, compute_rows=?self.resident_prefill_rows,
            slots=self.max_sessions, "multi-GPU stage initialized");
        Ok(rows)
    }

    pub(crate) fn module_backend(&self, vision: bool) -> Result<infr_vulkan::VulkanBackend> {
        // Fully resident stages do not create an expert arena. After every slot's fixed state is
        // resident, the measured remainder can back LLM scratch and whole auxiliary modules.
        if self.backend.unified_vram().is_none() {
            self.backend
                .init_unified_vram_from_available(crate::seam::POST_KV_DEVICE_RESERVE)
                .map_err(|e| anyhow!("initialize stage module arena: {e}"))?;
        }
        if vision {
            self.backend.fork_vision_client()
        } else {
            self.backend.fork_embedding_client()
        }
        .map_err(|e| anyhow!("derive stage module backend: {e}"))
    }

    pub(crate) fn unified_memory(&self) -> bool {
        use infr_core::backend::Backend;
        self.backend.capabilities().unified_memory
    }

    fn validate_order(&self, task: &StageTask, position: usize, token: u32) -> Result<()> {
        validate_stage_order(
            self.active.get(&task.session).copied(),
            self.max_ctx,
            self.spec.id.0,
            task,
            position,
            token,
        )
    }

    fn commit_order(
        &mut self,
        session: SessionId,
        sequence: Sequence,
        position: usize,
        rows: usize,
    ) -> Result<()> {
        let next_sequence = sequence
            .0
            .checked_add(1)
            .map(Sequence)
            .ok_or_else(|| anyhow!("session {} sequence overflow", session.0))?;
        let next_position = position
            .checked_add(rows)
            .ok_or_else(|| anyhow!("session {} position overflow", session.0))?;
        self.active.insert(
            session,
            ActiveSession {
                id: session,
                next_sequence,
                next_position,
            },
        );
        Ok(())
    }
}

impl StageExecutor for VulkanStageRunner {
    fn device_control(
        &mut self,
        request: super::RuntimeDeviceControl,
    ) -> Result<super::RuntimeDeviceReply> {
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        match request {
            super::RuntimeDeviceControl::BenchmarkPhase(benchmark) => {
                self.benchmark_mode = benchmark;
                Ok(super::RuntimeDeviceReply::Acknowledged)
            }
            super::RuntimeDeviceControl::Snapshot => {
                let formats = self
                    .runtime
                    .values()
                    .chain(self.cached.values())
                    .chain(self.idle.iter())
                    .map(|slot| slot.state.as_ref().map(crate::seam::SeamKv::kv_formats))
                    .collect();
                Ok(super::RuntimeDeviceReply::Snapshot(Box::new(
                    super::RuntimeDeviceSnapshot {
                        name: self.device_name(),
                        vram: self.backend.vram(),
                        footprint: crate::seam::planned_weight_footprint(
                            &self.backend,
                            self.model.gguf(),
                            self.model.config(),
                            self.model.engine_cfg(),
                        )?,
                        configuration: crate::parallel::parallel_report::device_configuration(
                            &self.backend,
                            &self.model,
                            formats,
                            None,
                        ),
                        unified: self.backend.unified_vram().map(|pool| pool.stats()),
                    },
                )))
            }
            super::RuntimeDeviceControl::Embedding => self
                .module_backend(false)
                .map(|backend| super::RuntimeDeviceReply::Module(Box::new(backend))),
            super::RuntimeDeviceControl::Vision => self
                .module_backend(true)
                .map(|backend| super::RuntimeDeviceReply::Module(Box::new(backend))),
        }
    }
    fn maintain_idle(&mut self) -> Result<()> {
        if self.benchmark_mode {
            return Ok(());
        }
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        let Some(cache) = self.cold.as_mut() else {
            return Ok(());
        };
        let idle = std::time::Duration::from_secs(self.model.engine_cfg().kv.session_idle_secs);
        for (&id, slot) in &mut self.cached {
            // The established file format has no projected-image identity. Keep visual
            // prefixes in memory rather than publishing token-identical but unsafe files.
            if slot.runtime_has_images()
                || self.cold_released.contains(&id)
                || self
                    .idle_since
                    .get(&id)
                    .is_none_or(|since| since.elapsed() < idle)
            {
                continue;
            }
            if let Some(state) = slot.state.as_mut() {
                if state.can_release_session_state()
                    && cache.spill(state, &self.backend, self.model.config(), None)?
                {
                    self.cold_released.insert(id);
                }
            }
        }
        cache.gc()?;
        Ok(())
    }
    fn supports_session_cache(&self) -> bool {
        true
    }

    fn prepare_session(
        &mut self,
        request: super::SessionPreparation,
    ) -> Result<super::PreparedSession> {
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        // Admission happens after complete Decode forwards drain. Retire only prepared IO;
        // each request's sampler/grammar and authoritative KV remain owned by its session.
        for slot in self.runtime.values_mut() {
            slot.release_execution_io();
        }
        self.benchmark_mode |= !request.allow_cold;
        if request.allow_cold && !request.synthetic && !request.reset && request.copy_source {
            if let Some(source) = request.source.filter(|id| self.cold_released.remove(id)) {
                if let Some(slot) = self.cached.get_mut(&source) {
                    restore_cold_slot(
                        &mut self.cold,
                        slot,
                        &self.backend,
                        self.model.config(),
                        &request.prompt,
                    )?;
                }
            }
        }
        let released = request
            .recycle
            .is_some_and(|id| self.cold_released.remove(&id));
        if let Some(id) = request.recycle {
            self.idle_since.remove(&id);
        }
        let mut target = self
            .runtime
            .remove(&request.session)
            .or_else(|| request.recycle.and_then(|id| self.cached.remove(&id)))
            .or_else(|| self.idle.pop())
            .ok_or_else(|| {
                anyhow!(
                    "no physical runtime slot available for session {}",
                    request.session.0
                )
            })?;
        let result = (|| {
            if !request.synthetic && !request.reset && request.copy_source {
                let source = self
                    .cached
                    .get(
                        &request
                            .source
                            .ok_or_else(|| anyhow!("missing prefix source"))?,
                    )
                    .ok_or_else(|| anyhow!("prefix source is not idle"))?;
                target.clone_runtime_prefix(
                    &self.backend,
                    self.model.config(),
                    self.model.engine_cfg(),
                    source,
                    &request.prompt,
                )?;
            } else if !request.reset && request.source.is_none() {
                target.reset(
                    &self.backend,
                    self.model.config(),
                    self.spec.layers.clone(),
                    self.model.engine_cfg(),
                )?;
            }
            if request.allow_cold
                && !request.synthetic
                && !request.reset
                && request.multimodal.is_none()
                && (released || request.source.is_none())
            {
                restore_cold_slot(
                    &mut self.cold,
                    &mut target,
                    &self.backend,
                    self.model.config(),
                    &request.prompt,
                )?;
            }
            let mut prepared = target.prepare_runtime_session(
                &self.backend,
                self.model.config(),
                self.model.engine_cfg(),
                &request,
            )?;
            let logical_rows = self.resident_prefill_rows.map(|_| {
                request
                    .prefill_rows
                    .unwrap_or_else(|| self.logical_prefill_rows())
                    .min(self.logical_prefill_rows())
            });
            let compute_rows = match (logical_rows, self.resident_prefill_rows) {
                (Some(logical), Some(compute)) => Some(logical.min(compute)),
                _ => request.prefill_rows,
            };
            let admitted_rows = target.plan_runtime_prefill(
                &self.backend,
                self.model.gguf(),
                self.model.config(),
                self.model.engine_cfg(),
                request.prompt.len(),
                prepared.cached_tokens,
                compute_rows,
            )?;
            prepared.prefill_rows = logical_rows
                .filter(|_| admitted_rows.is_some_and(|n| n > 1))
                .or(admitted_rows);
            Ok(prepared)
        })();
        if let Ok(prepared) = &result {
            self.active.insert(
                request.session,
                ActiveSession {
                    id: request.session,
                    next_sequence: Sequence(0),
                    next_position: prepared.cached_tokens,
                },
            );
        }
        // Retain ownership even after an error so the common release path can drain/reset it.
        self.runtime.insert(request.session, target);
        result
    }

    fn park_session(&mut self, session: SessionId) -> Result<()> {
        self.active.remove(&session);
        if let Some(mut runtime) = self.runtime.remove(&session) {
            runtime.park_runtime_io();
            self.cached.insert(session, runtime);
            self.idle_since.insert(session, std::time::Instant::now());
        }
        if self.active.is_empty() {
            self.report_paging_stats();
        }
        Ok(())
    }

    fn decode_wake_delay(&self) -> Option<std::time::Duration> {
        self.wake.as_ref().map(|_| std::time::Duration::ZERO)
    }

    fn decode_wake(&mut self) -> Result<()> {
        if let Some(wake) = &mut self.wake {
            wake.run(&self.backend)?;
        }
        Ok(())
    }
    fn prefill_output_capacity(&self) -> usize {
        self.outbound.as_ref().map_or(1, HostActivationRing::slots)
    }
    fn max_batch_rows(&self) -> usize {
        self.batch_rows
    }
    fn spec(&self) -> &StageSpec {
        &self.spec
    }

    fn execute(&mut self, task: StageTask) -> Result<StageResult> {
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        task.validate_for(&self.spec)?;
        let (position, token) = match &task.work {
            WorkKind::Decode { position, token } => (*position, *token),
            WorkKind::Prefill { start, tokens, .. } => (*start, tokens[0]),
        };
        self.validate_order(&task, position, token)?;
        let c = self.model.config();
        let rows = task.work.rows();
        let row_limit = if matches!(task.work, WorkKind::Prefill { .. }) {
            self.runtime
                .get(&task.session)
                .and_then(|s| s.prefill_admitted_rows)
        } else {
            None
        }
        .unwrap_or_else(|| crate::seam::ubatch_rows(self.model.engine_cfg()));
        let compute_rows = if matches!(task.work, WorkKind::Prefill { .. }) {
            self.resident_prefill_rows.map(|tile| tile.min(row_limit))
        } else {
            None
        };
        let logical_limit = if compute_rows.is_some() {
            self.logical_prefill_rows()
        } else {
            row_limit
        };
        anyhow::ensure!(
            rows <= logical_limit,
            "stage work exceeds its admitted ubatch"
        );
        let sample = task.work.samples();
        if let Some(input) = &task.input {
            anyhow::ensure!(input.hidden() == c.n_embd, "stage hidden width mismatch");
            let wide = if c.qwen4exp || c.deepseek4 {
                Some(rows * c.hc_mult * c.n_embd)
            } else {
                None
            };
            anyhow::ensure!(input.wide_len() == wide, "stage HC sideband shape mismatch");
        }
        if !self.runtime.contains_key(&task.session) {
            anyhow::ensure!(
                self.runtime.len() < self.max_sessions,
                "stage session limit reached"
            );
            let runtime = if let Some(runtime) = self.idle.pop() {
                runtime
            } else if let Some(template) = self.runtime.values().find(|s| s.state.is_some()) {
                template.fork(&self.backend, c, self.model.engine_cfg())?
            } else {
                crate::seam::StageSession::new(self.model.engine_cfg())
            };
            self.runtime.insert(task.session, runtime);
        }

        if task.sequence == Sequence(0) {
            if let Some(sampling) = &task.sampling {
                self.runtime.get_mut(&task.session).unwrap().sampler =
                    crate::sampling::ParallelSampler::new(
                        &crate::sampling::RequestCtx::new((**sampling).clone()),
                        &self.model.engine_cfg().sampling,
                    );
            }
        }
        let runtime = self.runtime.get_mut(&task.session).unwrap();
        // Internal tiles are not separate handoffs. A one-row tail must return host rows,
        // while ordinary one-row Prefill and Decode retain the existing device transport.
        let tile_transport = super::DeviceStageTransport::default();
        let mut forward = |range: std::ops::Range<usize>,
                           input,
                           sample,
                           outbound: Option<&HostActivationRing>,
                           tiled: bool| {
            self.model.execute_vulkan_pipeline_stage(
                &self.backend,
                &self.spec,
                runtime,
                &task.token_history[..position + range.end],
                input,
                outbound,
                self.max_ctx,
                position + range.start,
                range.end - range.start,
                matches!(task.work, WorkKind::Decode { .. }),
                sample,
                &mut [],
                &mut Vec::new(),
                task.multimodal.as_deref(),
                if tiled {
                    &tile_transport
                } else {
                    &self.transport
                },
            )
        };
        let payload = if let Some(tile) = compute_rows.filter(|&tile| rows > tile) {
            super::prefill::execute_tiles(
                rows,
                tile,
                c.n_embd,
                (c.qwen4exp || c.deepseek4).then_some(c.hc_mult * c.n_embd),
                task.input.as_ref(),
                self.outbound.as_ref(),
                matches!(self.spec.role(), StageRole::Last | StageRole::Only),
                sample,
                |range, input, sample| forward(range, input, sample, None, true),
            )?
        } else {
            forward(0..rows, task.input, sample, self.outbound.as_ref(), false)?
        };
        self.idle.extend(
            self.runtime
                .get_mut(&task.session)
                .unwrap()
                .take_preallocated(self.model.engine_cfg()),
        );
        match (self.spec.role(), &payload) {
            (StageRole::Last | StageRole::Only, StagePayload::Token(_)) => {}
            (StageRole::Last | StageRole::Only, StagePayload::Stopped) if sample => {}
            (StageRole::Last | StageRole::Only, StagePayload::Prefilled) if !sample => {}
            (StageRole::First | StageRole::Middle, StagePayload::Activations(_)) => {}
            (role, payload) => {
                return Err(anyhow!(
                    "stage {} role {role:?} returned incompatible payload {payload:?}",
                    self.spec.id.0
                ));
            }
        }
        self.commit_order(task.session, task.sequence, position, rows)?;
        Ok(StageResult {
            session: task.session,
            sequence: task.sequence,
            stage: self.spec.id,
            payload,
        })
    }

    fn release_session(&mut self, session: SessionId) -> Result<()> {
        self.idle_since.remove(&session);
        self.cold_released.remove(&session);
        self.active.remove(&session);
        if let Some(mut runtime) = self
            .runtime
            .remove(&session)
            .or_else(|| self.cached.remove(&session))
        {
            if self.benchmark_mode {
                if let Some(state) = runtime.state.as_mut() {
                    state.reset_benchmark_session_state(&self.backend, self.model.config())?;
                }
            }
            runtime.reset(
                &self.backend,
                self.model.config(),
                self.spec.layers.clone(),
                self.model.engine_cfg(),
            )?;
            self.idle.push(runtime);
        }
        if self.active.is_empty() {
            self.report_paging_stats();
        }
        Ok(())
    }

    fn execute_batch(&mut self, tasks: Vec<StageTask>) -> Vec<Result<StageResult>> {
        // No positions allocation, TLS changes or GPU queries when trace is disabled.
        let _timeline = infr_core::timeline::enabled().then(|| {
            let positions = tasks
                .iter()
                .map(|task| task.work.start())
                .collect::<Vec<_>>();
            let mut step = infr_core::timeline::begin_stage_step(
                &positions,
                Some(self.backend.device_index()),
                self.spec.layers.start as i32,
            );
            if let Some(step) = &mut step {
                step.stage_batch(
                    self.spec.layers.end,
                    tasks.iter().map(|task| (task.session.0, task.sequence.0)),
                );
            }
            step
        });
        let mut measure = super::profile::StageMeasure::new(
            self.model.engine_cfg().prof.stages,
            "stage_worker",
            self.spec.layers.start,
            self.spec.layers.end,
            tasks.first().map_or(0, |task| task.work.start()),
            if tasks.len() == 1 {
                tasks[0].work.rows()
            } else {
                tasks.len()
            },
        );
        measure.sessions(tasks.iter().map(|task| task.session.0));
        let _placement = crate::seam::PlacementScope::enter(self.pins.clone());
        if tasks.len() <= 1
            || self.batch_rows == 1
            || tasks
                .iter()
                .any(|task| !matches!(task.work, WorkKind::Decode { .. }))
        {
            return tasks.into_iter().map(|task| self.execute(task)).collect();
        }
        let original_order = tasks.iter().map(|task| task.session).collect::<Vec<_>>();
        // Keep lane/transport order. A plain primary in a mixed cohort carries a linear history
        // table; visual peers bind their own tables without moving a request to another row.
        let count = tasks.len();
        let identities = tasks
            .iter()
            .map(|task| (task.session, task.sequence, task.work.start()))
            .collect::<Vec<_>>();
        let validate = || -> Result<()> {
            anyhow::ensure!(count <= 8, "stage batch exceeds eight lanes");
            let mut sessions = std::collections::HashSet::new();
            for task in &tasks {
                task.validate_for(&self.spec)?;
                anyhow::ensure!(
                    sessions.insert(task.session),
                    "duplicate session in stage batch"
                );
                let position = task.work.start();
                self.validate_order(task, position, task.token_history[position])?;
                anyhow::ensure!(
                    self.runtime
                        .get(&task.session)
                        .is_some_and(|runtime| runtime.state.is_some()),
                    "stage batch requires completed per-session Prefill"
                );
                if let Some(input) = &task.input {
                    anyhow::ensure!(
                        input.hidden() == self.model.config().n_embd,
                        "stage hidden width mismatch"
                    );
                    let wide = self
                        .model
                        .config()
                        .stage_has_wide_residual()
                        .then_some(self.model.config().hc_mult * input.hidden());
                    anyhow::ensure!(input.wide_len() == wide, "stage HC sideband shape mismatch");
                }
            }
            Ok(())
        };
        if let Err(error) = validate() {
            let message = error.to_string();
            return (0..count).map(|_| Err(anyhow!("{message}"))).collect();
        }
        if tasks.iter().any(|task| task.multimodal.is_some()) {
            for task in &tasks {
                if let Err(error) = self
                    .runtime
                    .get_mut(&task.session)
                    .unwrap()
                    .prepare_mrope_table(&self.backend, task.multimodal.as_deref(), self.max_ctx)
                {
                    let message = error.to_string();
                    return (0..count).map(|_| Err(anyhow!("{message}"))).collect();
                }
            }
        }
        let mut tasks = tasks.into_iter();
        let primary = tasks.next().unwrap();
        let mut runtime = self.runtime.remove(&primary.session).unwrap();
        let mut peer_runtimes = Vec::with_capacity(count - 1);
        let mut peers = Vec::with_capacity(count - 1);
        for task in tasks {
            let mut slot = self.runtime.remove(&task.session).unwrap();
            let fresh = crate::seam::StageSession::new(self.model.engine_cfg());
            peers.push(crate::seam::StagePeer {
                state: slot.state.take().unwrap(),
                history: task.token_history,
                input: task.input,
                sampler: std::mem::replace(&mut slot.sampler, fresh.sampler),
                host_selector: slot.host_selector.clone(),
                reasoning: slot.reasoning.take(),
                multimodal: task.multimodal,
                mrope_cache: slot.mrope_cache.clone(),
            });
            peer_runtimes.push((task.session, slot));
        }
        let mut peer_outputs = Vec::new();
        let output = self.model.execute_vulkan_pipeline_stage(
            &self.backend,
            &self.spec,
            &mut runtime,
            &primary.token_history,
            primary.input,
            None,
            self.max_ctx,
            primary.work.start(),
            1,
            true,
            true,
            &mut peers,
            &mut peer_outputs,
            primary.multimodal.as_deref(),
            &self.transport,
        );
        // Restore all owners on both success and error. A failed session is released/reset by the
        // scheduler; never orphan state or let another conversation inherit a partial forward.
        self.runtime.insert(primary.session, runtime);
        for ((session, mut slot), peer) in peer_runtimes.into_iter().zip(peers) {
            slot.state = Some(peer.state);
            slot.sampler = peer.sampler;
            slot.reasoning = peer.reasoning;
            self.runtime.insert(session, slot);
        }
        if output.is_ok() {
            for session in &original_order {
                if let Err(error) = self
                    .runtime
                    .get_mut(session)
                    .unwrap()
                    .capture_runtime_checkpoints(&self.backend)
                {
                    for session in &original_order {
                        if let Some(state) = self
                            .runtime
                            .get_mut(session)
                            .and_then(|slot| slot.state.as_mut())
                        {
                            state.reset();
                        }
                    }
                    let message = format!("runtime checkpoint capture: {error:#}");
                    return (0..count).map(|_| Err(anyhow!("{message}"))).collect();
                }
            }
        }
        match output {
            Err(error) => {
                let message = error.to_string();
                (0..count).map(|_| Err(anyhow!("{message}"))).collect()
            }
            Ok(primary_output) => {
                if peer_outputs.len() + 1 != count {
                    return (0..count)
                        .map(|_| Err(anyhow!("stage batch output count mismatch")))
                        .collect();
                }
                let mut results = identities
                    .into_iter()
                    .zip(std::iter::once(primary_output).chain(peer_outputs))
                    .map(|((session, sequence, position), payload)| {
                        let result = self.commit_order(session, sequence, position, 1).map(|_| {
                            StageResult {
                                session,
                                sequence,
                                stage: self.spec.id,
                                payload,
                            }
                        });
                        (
                            original_order.iter().position(|id| *id == session).unwrap(),
                            result,
                        )
                    })
                    .collect::<Vec<_>>();
                results.sort_by_key(|(order, _)| *order);
                results.into_iter().map(|(_, result)| result).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::pipeline::{StageId, StageTask};

    fn decode_task(session: u64, sequence: u64, tokens: &[u32]) -> StageTask {
        let position = tokens.len() - 1;
        StageTask {
            session: SessionId(session),
            sequence: Sequence(sequence),
            work: WorkKind::Decode {
                position,
                token: tokens[position],
            },
            sampling: None,
            multimodal: None,
            token_history: tokens.to_vec().into(),
            input: None,
        }
    }

    #[test]
    fn resident_stage_order_is_append_only() {
        let first = decode_task(7, 0, &[11]);
        validate_stage_order(None, 8, 0, &first, 0, 11).unwrap();

        let active = Some(ActiveSession {
            id: SessionId(7),
            next_sequence: Sequence(1),
            next_position: 1,
        });
        let second = decode_task(7, 1, &[11, 12]);
        validate_stage_order(active, 8, 0, &second, 1, 12).unwrap();
        assert!(validate_stage_order(active, 8, 0, &first, 0, 11).is_err());
        assert!(validate_stage_order(active, 8, 0, &decode_task(8, 0, &[9]), 0, 9).is_err());
    }

    #[test]
    fn stage_order_advances_by_prefill_rows_and_checks_the_reserved_frontier() {
        let task = StageTask {
            session: SessionId(7),
            sequence: Sequence(0),
            work: WorkKind::Prefill {
                start: 0,
                tokens: Arc::from([11, 12, 13]),
                sample: false,
            },
            sampling: None,
            multimodal: None,
            token_history: Arc::new(vec![11, 12, 13]),
            input: None,
        };
        validate_stage_order(None, 8, 0, &task, 0, 11).unwrap();
        let active = Some(ActiveSession {
            id: SessionId(7),
            next_sequence: Sequence(1),
            next_position: 3,
        });
        let decode = decode_task(7, 1, &[11, 12, 13, 14]);
        validate_stage_order(active, 8, 0, &decode, 3, 14).unwrap();
        assert!(validate_stage_order(active, 4, 0, &decode, 3, 14).is_err());
    }

    /// Optional hardware oracle. Set `MOE4ALL_TEST_PIPELINE_DEVICE` explicitly and point
    /// `MOE4ALL_TEST_PIPELINE_MODEL` at a small, fully resident GGUF
    /// and run this ignored test to compare the new one-stage path with ordinary Vulkan greedy
    /// generation. Large paged models are intentionally unsuitable for this resident-stage test.
    #[test]
    #[ignore = "requires Vulkan, MOE4ALL_TEST_PIPELINE_MODEL and MOE4ALL_TEST_PIPELINE_DEVICE"]
    fn full_span_matches_normal_vulkan_greedy() -> Result<()> {
        let path = std::env::var_os("MOE4ALL_TEST_PIPELINE_MODEL")
            .ok_or_else(|| anyhow!("set MOE4ALL_TEST_PIPELINE_MODEL to a small GGUF"))?;
        let device = std::env::var("MOE4ALL_TEST_PIPELINE_DEVICE")
            .map_err(|_| {
                anyhow!("set MOE4ALL_TEST_PIPELINE_DEVICE to the intended physical GPU index")
            })?
            .parse::<usize>()?;
        let mut ec = crate::EngineConfig::default();
        ec.device.dev = Some(format!("Vulkan{device}"));
        ec.sampling.temp = 0.;
        ec.sampling.ignore_eos = true;
        let model = Arc::new(SeamModel::load_with(Path::new(&path), None, Arc::new(ec))?);
        let prompt = model.encode("The next integer after one is")?;
        let expected = model.generate_vulkan_ids(&prompt, 1, |_| {})?;
        let expected = *expected
            .first()
            .ok_or_else(|| anyhow!("reference generation returned no token"))?;

        let spec = StageSpec::new(0, 0..model.config().n_layer, model.config().n_layer)?;
        let mut stage = model.vulkan_pipeline_stage(device, spec, prompt.len() + 2)?;
        let mut actual = None;
        for position in 0..prompt.len() {
            let result = stage.execute(StageTask {
                session: SessionId(1),
                sequence: Sequence(position as u64),
                work: WorkKind::Prefill {
                    start: position,
                    tokens: Arc::from(&prompt[position..=position]),
                    sample: position + 1 == prompt.len(),
                },
                sampling: None,
                multimodal: None,
                token_history: prompt[..=position].to_vec().into(),
                input: None,
            })?;
            if let StagePayload::Token(token) = result.payload {
                actual = Some(token);
            }
        }
        assert_eq!(actual, Some(expected));
        assert_eq!(stage.spec().id, StageId(0));
        Ok(())
    }
}
