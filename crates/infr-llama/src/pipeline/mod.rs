//! Layer-split multi-GPU execution contracts.
//!
//! The pipeline has one coordinator and one long-lived worker per physical device. A request
//! thread submits work to the coordinator; it never owns a Vulkan queue or command pool. Decode
//! work is one token from one session. Prefill work is one ordered token chunk from one session.
//! Compatible Decode tasks are coalesced into independent rows (up to eight sessions).

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use anyhow::Result;

pub(crate) mod benchmark;
mod host_sampling;
mod placement;
pub(crate) mod prefill;
pub(crate) mod profile;
#[cfg(test)]
mod runtime_tests;
mod scheduler;
mod service;
mod session;
#[cfg(test)]
mod session_tests;
mod simulated;
mod stage;
mod transport;
mod wake_timer;
pub(crate) use placement::StageEstimate;
pub use placement::{PipelinePlacement, PlacementGoal};
pub(crate) use scheduler::decode_batch_rows;
pub use scheduler::{PipelineEvent, PipelineScheduler, SessionStatus};
pub use service::MoERuntime;
/// Source-compatible name for integrations; it is the same runtime for any device count.
pub type PipelineEngine = MoERuntime;

/// Optional host policy (grammar/tool constraints), using the same forward and delivery path.
pub trait HostTokenSelector: fmt::Debug + Send + Sync {
    fn select(&self, logits: Vec<f32>) -> Result<Option<u32>>;
}
pub use session::{PreparedSession, SessionPreparation};
#[doc(hidden)]
pub use simulated::SimulatedStage;
pub use stage::VulkanStageRunner;
pub(crate) use transport::DeviceStageTransport;
pub use transport::{HostActivation, HostActivationLease, HostActivationRing};

#[derive(Default)]
pub struct PipelineModuleBackends {
    pub embedding: Option<infr_vulkan::VulkanBackend>,
    pub vision: Option<infr_vulkan::VulkanBackend>,
}

/// Device queries and auxiliary clients are serviced by the same owner as model execution.
/// They never borrow another worker's queue or create a second LLM backend.
#[doc(hidden)]
pub enum RuntimeDeviceControl {
    BenchmarkPhase(bool),
    Snapshot,
    Embedding,
    Vision,
}

#[doc(hidden)]
pub struct RuntimeDeviceSnapshot {
    pub name: String,
    pub vram: infr_vulkan::VramInfo,
    pub footprint: crate::WeightFootprint,
    pub configuration: serde_json::Value,
    pub unified: Option<infr_vulkan::unified::UnifiedVramStats>,
}

#[doc(hidden)]
pub enum RuntimeDeviceReply {
    Acknowledged,
    Snapshot(Box<RuntimeDeviceSnapshot>),
    Module(Box<infr_vulkan::VulkanBackend>),
}

/// Stable identity of one conversation across every pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionId(pub u64);

/// Monotonic work number within one session. At most one decode step for a session may be in
/// flight, but the explicit number also protects later chunked-prefill scheduling from reordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sequence(pub u64);

/// Position of one stage in the physical pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StageId(pub usize);

/// The model-layer interval permanently owned by one device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageSpec {
    pub id: StageId,
    pub layers: Range<usize>,
    pub total_layers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageRole {
    Only,
    First,
    Middle,
    Last,
}

impl StageSpec {
    pub fn new(id: usize, layers: Range<usize>, total_layers: usize) -> Result<Self> {
        if total_layers == 0 {
            anyhow::bail!("a pipeline needs at least one model layer");
        }
        if layers.start >= layers.end || layers.end > total_layers {
            anyhow::bail!(
                "stage {id} owns invalid layer range {}..{} of {total_layers}",
                layers.start,
                layers.end
            );
        }
        Ok(Self {
            id: StageId(id),
            layers,
            total_layers,
        })
    }

    pub fn role(&self) -> StageRole {
        match (self.layers.start == 0, self.layers.end == self.total_layers) {
            (true, true) => StageRole::Only,
            (true, false) => StageRole::First,
            (false, true) => StageRole::Last,
            (false, false) => StageRole::Middle,
        }
    }
}

/// Validate the static, contiguous model partition used for the whole process lifetime.
pub fn validate_stage_specs(stages: &[StageSpec], total_layers: usize) -> Result<()> {
    if stages.is_empty() {
        anyhow::bail!("a pipeline needs at least one stage");
    }
    let mut next_layer = 0;
    for (index, stage) in stages.iter().enumerate() {
        StageSpec::new(stage.id.0, stage.layers.clone(), stage.total_layers)?;
        if stage.id.0 != index {
            anyhow::bail!(
                "stage IDs must be dense and ordered: index {index} has ID {}",
                stage.id.0
            );
        }
        if stage.total_layers != total_layers {
            anyhow::bail!(
                "stage {index} was planned for {} layers, pipeline has {total_layers}",
                stage.total_layers
            );
        }
        if stage.layers.start != next_layer {
            anyhow::bail!(
                "stage {index} starts at layer {}, expected {next_layer}",
                stage.layers.start
            );
        }
        next_layer = stage.layers.end;
    }
    if next_layer != total_layers {
        anyhow::bail!("pipeline ends at layer {next_layer}, model ends at {total_layers}");
    }
    Ok(())
}

/// Work that may be scheduled through the same physical pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkKind {
    /// Feed exactly one token at `position` and produce the next token at the last stage.
    Decode { position: usize, token: u32 },
    /// Feed a contiguous prompt chunk. Only the final prompt chunk requests a sampled token.
    Prefill {
        start: usize,
        tokens: Arc<[u32]>,
        sample: bool,
    },
}

impl WorkKind {
    pub fn start(&self) -> usize {
        match self {
            Self::Decode { position, .. } => *position,
            Self::Prefill { start, .. } => *start,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Decode { .. } => 1,
            Self::Prefill { tokens, .. } => tokens.len(),
        }
    }

    pub fn samples(&self) -> bool {
        match self {
            Self::Decode { .. } => true,
            Self::Prefill { sample, .. } => *sample,
        }
    }
}

/// Host-visible activation crossing a stage boundary.
///
/// Most architectures use only `residual`. Qwen3.8 carries an additional `hc_mult * hidden`
/// residual across every layer, so treating a boundary as just one hidden vector is incorrect.
/// Future architectures can add another explicitly-sized sideband without changing scheduling.
pub struct ActivationFrame {
    rows: usize,
    hidden: usize,
    storage: ActivationStorage,
}

enum ActivationStorage {
    Device {
        ticket: infr_vulkan::activation_link::ActivationTicket,
        wide_len: Option<usize>,
    },
    Owned {
        residual: Vec<f32>,
        wide_residual: Option<Vec<f32>>,
    },
    Host(HostActivation),
}

impl ActivationFrame {
    pub(crate) fn from_device(
        rows: usize,
        hidden: usize,
        wide_len: Option<usize>,
        ticket: infr_vulkan::activation_link::ActivationTicket,
    ) -> Result<Self> {
        let values = rows
            .checked_mul(hidden)
            .and_then(|n| n.checked_add(wide_len.unwrap_or(0)))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("device activation size overflow"))?;
        anyhow::ensure!(
            rows > 0 && hidden > 0 && ticket.len_bytes() == values && wide_len != Some(0),
            "invalid device activation geometry"
        );
        Ok(Self {
            rows,
            hidden,
            storage: ActivationStorage::Device { ticket, wide_len },
        })
    }

    pub(crate) fn device_ticket(&self) -> Option<&infr_vulkan::activation_link::ActivationTicket> {
        match &self.storage {
            ActivationStorage::Device { ticket, .. } => Some(ticket),
            _ => None,
        }
    }

    pub fn wide_len(&self) -> Option<usize> {
        match &self.storage {
            ActivationStorage::Device { wide_len, .. } => *wide_len,
            _ => self.wide_residual().map(<[f32]>::len),
        }
    }
    pub fn new(
        rows: usize,
        hidden: usize,
        residual: Vec<f32>,
        wide_residual: Option<Vec<f32>>,
    ) -> Result<Self> {
        if rows == 0 || hidden == 0 {
            anyhow::bail!("activation frame rows and hidden width must be positive");
        }
        let expected = rows
            .checked_mul(hidden)
            .ok_or_else(|| anyhow::anyhow!("activation frame shape overflows usize"))?;
        if residual.len() != expected {
            anyhow::bail!(
                "activation residual has {} values, expected {rows} x {hidden} = {expected}",
                residual.len()
            );
        }
        if wide_residual.as_ref().is_some_and(Vec::is_empty) {
            anyhow::bail!("wide residual must be absent or non-empty");
        }
        Ok(Self {
            rows,
            hidden,
            storage: ActivationStorage::Owned {
                residual,
                wide_residual,
            },
        })
    }

    pub fn from_host(host: HostActivation) -> Result<Self> {
        let rows = host.rows();
        let hidden = host.hidden();
        let expected = rows
            .checked_mul(hidden)
            .ok_or_else(|| anyhow::anyhow!("activation frame shape overflows usize"))?;
        if rows == 0 || hidden == 0 || host.residual().len() != expected {
            anyhow::bail!(
                "host activation residual has {} values, expected {rows} x {hidden} = {expected}",
                host.residual().len()
            );
        }
        Ok(Self {
            rows,
            hidden,
            storage: ActivationStorage::Host(host),
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn residual(&self) -> &[f32] {
        match &self.storage {
            ActivationStorage::Device { .. } => {
                panic!("device activation requires its receiving backend")
            }
            ActivationStorage::Owned { residual, .. } => residual,
            ActivationStorage::Host(host) => host.residual(),
        }
    }

    pub fn residual_mut(&mut self) -> &mut [f32] {
        match &mut self.storage {
            ActivationStorage::Device { .. } => {
                panic!("device activation requires its receiving backend")
            }
            ActivationStorage::Owned { residual, .. } => residual,
            ActivationStorage::Host(host) => host.residual_mut(),
        }
    }

    pub fn wide_residual(&self) -> Option<&[f32]> {
        match &self.storage {
            ActivationStorage::Device { .. } => {
                panic!("device activation requires its receiving backend")
            }
            ActivationStorage::Owned { wide_residual, .. } => wide_residual.as_deref(),
            ActivationStorage::Host(host) => host.wide_residual(),
        }
    }

    pub fn wide_residual_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.storage {
            ActivationStorage::Device { .. } => {
                panic!("device activation requires its receiving backend")
            }
            ActivationStorage::Owned { wide_residual, .. } => wide_residual.as_deref_mut(),
            ActivationStorage::Host(host) => host.wide_residual_mut(),
        }
    }

    pub fn into_parts(self) -> (Vec<f32>, Option<Vec<f32>>) {
        match self.storage {
            ActivationStorage::Device { .. } => {
                panic!("device activation requires its receiving backend")
            }
            ActivationStorage::Owned {
                residual,
                wide_residual,
            } => (residual, wide_residual),
            ActivationStorage::Host(host) => (
                host.residual().to_vec(),
                host.wide_residual().map(<[f32]>::to_vec),
            ),
        }
    }

    pub fn bytes(&self) -> usize {
        (self.rows * self.hidden + self.wide_len().unwrap_or(0)) * std::mem::size_of::<f32>()
    }

    pub fn host_slot(&self) -> Option<usize> {
        match &self.storage {
            ActivationStorage::Device { .. } => None,
            ActivationStorage::Owned { .. } => None,
            ActivationStorage::Host(host) => Some(host.slot_id()),
        }
    }
}

impl fmt::Debug for ActivationFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActivationFrame")
            .field("rows", &self.rows)
            .field("hidden", &self.hidden)
            .field("wide_len", &self.wide_len())
            .field("device_transfer", &self.device_ticket().is_some())
            .field("host_slot", &self.host_slot())
            .finish()
    }
}

impl PartialEq for ActivationFrame {
    fn eq(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (self.device_ticket(), other.device_ticket()) {
            return self.rows == other.rows
                && self.hidden == other.hidden
                && self.wide_len() == other.wide_len()
                && a.same_lease(b);
        }
        if self.device_ticket().is_some() || other.device_ticket().is_some() {
            return false;
        }
        self.rows == other.rows
            && self.hidden == other.hidden
            && self.residual() == other.residual()
            && self.wide_residual() == other.wide_residual()
    }
}

/// One immutable unit of model work as it moves through the stages.
#[derive(Debug)]
pub struct StageTask {
    pub session: SessionId,
    pub sequence: Sequence,
    pub work: WorkKind,
    /// Immutable request controls. They configure a slot once at its first prompt chunk.
    pub sampling: Option<Arc<crate::sampling::RequestSampling>>,
    pub multimodal: Option<Arc<crate::seam::MropePlan>>,
    /// Full token history is shared by `Arc`, not copied at each boundary. Qwen3.8's PLE worker
    /// needs it; ordinary stages ignore it.
    pub token_history: Arc<Vec<u32>>,
    /// `None` only at stage 0, where token IDs produce the initial activation.
    pub input: Option<ActivationFrame>,
}

impl StageTask {
    pub fn validate_for(&self, stage: &StageSpec) -> Result<()> {
        if self.work.rows() == 0 {
            anyhow::bail!("stage task cannot contain zero rows");
        }
        match (stage.role(), self.input.as_ref()) {
            (StageRole::First | StageRole::Only, None) => {}
            (StageRole::First | StageRole::Only, Some(_)) => {
                anyhow::bail!("first stage must derive its activation from token IDs")
            }
            (StageRole::Middle | StageRole::Last, Some(frame)) => {
                if frame.rows() != self.work.rows() {
                    anyhow::bail!(
                        "stage input has {} rows, work has {}",
                        frame.rows(),
                        self.work.rows()
                    );
                }
            }
            (StageRole::Middle | StageRole::Last, None) => {
                anyhow::bail!(
                    "stage {} needs an activation from its predecessor",
                    stage.id.0
                )
            }
        }
        let end = self
            .work
            .start()
            .checked_add(self.work.rows())
            .ok_or_else(|| anyhow::anyhow!("stage token range overflows usize"))?;
        if self.token_history.len() != end {
            anyhow::bail!(
                "session history has {} tokens but work ends at {}",
                self.token_history.len(),
                end
            );
        }
        match &self.work {
            WorkKind::Decode { position, token } if self.token_history[*position] != *token => {
                anyhow::bail!("decode token does not match session history");
            }
            WorkKind::Prefill { start, tokens, .. }
                if self.token_history[*start..end] != tokens[..] =>
            {
                anyhow::bail!("prefill tokens do not match session history");
            }
            _ => {}
        }
        Ok(())
    }
}

/// A non-final stage returns another activation; the final stage returns one sampled token.
#[derive(Debug, PartialEq)]
pub enum StagePayload {
    Activations(ActivationFrame),
    Token(u32),
    /// A headless prompt chunk completed at the final stage.
    Prefilled,
    /// A host sampling policy completed without another output token.
    Stopped,
}

#[derive(Debug, PartialEq)]
pub struct StageResult {
    pub session: SessionId,
    pub sequence: Sequence,
    pub stage: StageId,
    pub payload: StagePayload,
}

/// Long-lived execution endpoint owned by one physical device worker.
pub trait StageExecutor: Send + 'static {
    fn device_control(&mut self, _request: RuntimeDeviceControl) -> Result<RuntimeDeviceReply> {
        if matches!(_request, RuntimeDeviceControl::BenchmarkPhase(_)) {
            return Ok(RuntimeDeviceReply::Acknowledged);
        }
        anyhow::bail!("device endpoint does not expose the requested telemetry or auxiliary client")
    }
    /// Runs only after every active logical session has drained its device state.
    fn maintain_idle(&mut self) -> Result<()> {
        Ok(())
    }
    fn spec(&self) -> &StageSpec;
    fn supports_session_cache(&self) -> bool {
        false
    }
    /// Prepare a logical session on this worker. Publication waits for every shard.
    fn prepare_session(&mut self, _request: SessionPreparation) -> Result<PreparedSession> {
        Ok(PreparedSession::default())
    }
    /// Keep an idle completed frontier available without retaining per-forward IO.
    fn park_session(&mut self, session: SessionId) -> Result<()> {
        self.release_session(session)
    }
    /// Optional, bounded work on an idle successor before an expected Decode handoff.
    /// CPU/reference devices retain the zero-cost default.
    fn decode_wake_delay(&self) -> Option<std::time::Duration> {
        None
    }
    /// Optional remaining-time wake policy, measured independently for each batch row count.
    fn decode_wake_lead(&self) -> Option<std::time::Duration> {
        None
    }
    fn decode_wake(&mut self) -> Result<()> {
        Ok(())
    }
    fn execute(&mut self, task: StageTask) -> Result<StageResult>;
    /// Number of Prefill outputs that may be retained by this stage's successor.
    /// The scheduler reserves this capacity before executing a producer.
    fn prefill_output_capacity(&self) -> usize {
        1
    }
    /// Opt in only when one batch cannot block on its own retained output leases.
    fn max_batch_rows(&self) -> usize {
        1
    }
    /// Compatible one-token requests may share one layer-synchronous device forward.
    /// Reference backends retain their ordered fallback without imposing GPU policy.
    fn execute_batch(&mut self, tasks: Vec<StageTask>) -> Vec<Result<StageResult>> {
        tasks.into_iter().map(|task| self.execute(task)).collect()
    }
    fn release_session(&mut self, session: SessionId) -> Result<()>;
}

impl fmt::Display for StageSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stage{} layers {}..{} ({:?})",
            self.id.0,
            self.layers.start,
            self.layers.end,
            self.role()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_stage_partition_is_required() {
        let stages = vec![
            StageSpec::new(0, 0..3, 8).unwrap(),
            StageSpec::new(1, 3..6, 8).unwrap(),
            StageSpec::new(2, 6..8, 8).unwrap(),
        ];
        validate_stage_specs(&stages, 8).unwrap();
        assert_eq!(stages[0].role(), StageRole::First);
        assert_eq!(stages[1].role(), StageRole::Middle);
        assert_eq!(stages[2].role(), StageRole::Last);

        let gap = vec![
            StageSpec::new(0, 0..3, 8).unwrap(),
            StageSpec::new(1, 4..8, 8).unwrap(),
        ];
        assert!(validate_stage_specs(&gap, 8).is_err());
    }

    #[test]
    fn one_stage_has_both_edge_roles() {
        let only = StageSpec::new(0, 0..8, 8).unwrap();
        assert_eq!(only.role(), StageRole::Only);
        validate_stage_specs(&[only], 8).unwrap();
    }

    #[test]
    fn public_stage_fields_cannot_bypass_partition_validation() {
        let empty = StageSpec {
            id: StageId(0),
            layers: 0..0,
            total_layers: 1,
        };
        let rest = StageSpec::new(1, 0..1, 1).unwrap();
        assert!(validate_stage_specs(&[empty, rest], 1).is_err());
        let overrun = StageSpec {
            id: StageId(0),
            layers: 0..2,
            total_layers: 1,
        };
        assert!(validate_stage_specs(&[overrun], 1).is_err());
    }

    #[test]
    fn activation_frame_accounts_for_wide_residual() {
        let frame = ActivationFrame::new(2, 3, vec![0.0; 6], Some(vec![0.0; 24])).unwrap();
        assert_eq!(frame.rows(), 2);
        assert_eq!(frame.hidden(), 3);
        assert_eq!(frame.bytes(), 30 * 4);
        assert!(ActivationFrame::new(2, 3, vec![0.0; 5], None).is_err());
        assert!(ActivationFrame::new(1, 3, vec![0.0; 3], Some(Vec::new())).is_err());
    }

    #[test]
    fn stage_task_enforces_edge_input_ownership() {
        let history = Arc::new(vec![7]);
        let first = StageSpec::new(0, 0..2, 4).unwrap();
        let last = StageSpec::new(1, 2..4, 4).unwrap();
        let task = StageTask {
            session: SessionId(1),
            sequence: Sequence(0),
            work: WorkKind::Decode {
                position: 0,
                token: 7,
            },
            sampling: None,
            multimodal: None,
            token_history: history,
            input: None,
        };
        task.validate_for(&first).unwrap();
        assert!(task.validate_for(&last).is_err());
    }
}
