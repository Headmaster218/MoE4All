//! Optional host phase accounting; no clocks or counter updates when disabled.
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::Instant;

/// Read-only diagnostics for an already downloaded F32 output. A separate tracing target keeps
/// this scan out of ordinary profiling and inference; it does not download additional data.
pub(crate) fn trace_f32_download(buffer: u64, offset: usize, bytes: &[u8]) {
    if !tracing::enabled!(target: "infr_hexagon_logits", tracing::Level::DEBUG) {
        return;
    }
    let (first, second, nonfinite) = top_two_f32(bytes);
    tracing::debug!(target: "infr_hexagon_logits", buffer, offset, elements = bytes.len() / 4,
        ?first, ?second, nonfinite, "downloaded F32 candidates");
}

pub(crate) fn trace_argmax(token: u32, bytes: &[u8]) {
    let (first, second, nonfinite) = top_two_f32(bytes);
    let matches = first.is_some_and(|(id, _)| id == token as usize);
    tracing::debug!(target: "infr_hexagon_argmax", token, ?first, ?second, nonfinite, matches,
        "native reduction compared with its exact F32 input");
}

type ScoredIndex = Option<(usize, f32)>;
fn top_two_f32(bytes: &[u8]) -> (ScoredIndex, ScoredIndex, usize) {
    let mut first: Option<(usize, f32)> = None;
    let mut second: Option<(usize, f32)> = None;
    let mut nonfinite = 0;
    for (id, value) in bytes.chunks_exact(4).enumerate() {
        let score = f32::from_ne_bytes(value.try_into().unwrap());
        nonfinite += usize::from(!score.is_finite());
        if score.is_nan() {
            continue;
        }
        if first.is_none_or(|(_, best)| score > best) {
            second = first;
            first = Some((id, score));
        } else if second.is_none_or(|(_, best)| score > best) {
            second = Some((id, score));
        }
    }
    (first, second, nonfinite)
}

#[cfg(test)]
mod tests {
    #[test]
    fn output_candidates_keep_first_ties_and_report_nonfinite_values() {
        let values = [f32::NAN, 3., 3., -2., f32::NEG_INFINITY];
        assert_eq!(
            super::top_two_f32(bytemuck::cast_slice(&values)),
            (Some((1, 3.)), Some((2, 3.)), 2)
        );
        assert_eq!(super::top_two_f32(&[]), (None, None, 0));
    }
}

#[derive(Default)]
struct Counters {
    enabled: AtomicBool,
    compile_ns: AtomicU64,
    lower_ns: AtomicU64,
    retarget_ns: AtomicU64,
    compute_ns: AtomicU64,
    compiles: AtomicU64,
    lowerings: AtomicU64,
    retargets: AtomicU64,
    executions: AtomicU64,
    workspace_bytes: AtomicU64,
    prepared_plans: AtomicU64,
    prepared_serial_plans: AtomicU64,
    preparation_declines: AtomicU64,
}
#[derive(Clone, Default)]
pub struct NpuProfiler(Arc<Counters>);
#[derive(Clone, Debug, Default)]
pub struct NpuExecutionStats {
    pub compile_ns: u64,
    pub lower_ns: u64,
    pub retarget_ns: u64,
    pub compute_ns: u64,
    pub compiles: u64,
    pub lowerings: u64,
    pub retargets: u64,
    pub executions: u64,
    pub workspace_bytes: u64,
    pub prepared_plans: u64,
    pub prepared_serial_plans: u64,
    pub preparation_declines: u64,
}
pub(crate) enum Phase {
    Compile,
    Lower,
    Retarget,
    Compute,
}
pub(crate) struct Timer {
    profile: NpuProfiler,
    phase: Phase,
    start: Option<Instant>,
}
impl Drop for Timer {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            return;
        };
        let c = &self.profile.0;
        let (ns, count) = match self.phase {
            Phase::Compile => (&c.compile_ns, &c.compiles),
            Phase::Lower => (&c.lower_ns, &c.lowerings),
            Phase::Retarget => (&c.retarget_ns, &c.retargets),
            Phase::Compute => (&c.compute_ns, &c.executions),
        };
        ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        count.fetch_add(1, Ordering::Relaxed);
    }
}
impl NpuProfiler {
    pub fn enable(&self, enabled: bool) {
        self.0.enabled.store(enabled, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> NpuExecutionStats {
        let c = &self.0;
        let load = |v: &AtomicU64| v.load(Ordering::Relaxed);
        NpuExecutionStats {
            compile_ns: load(&c.compile_ns),
            lower_ns: load(&c.lower_ns),
            retarget_ns: load(&c.retarget_ns),
            compute_ns: load(&c.compute_ns),
            compiles: load(&c.compiles),
            lowerings: load(&c.lowerings),
            retargets: load(&c.retargets),
            executions: load(&c.executions),
            workspace_bytes: load(&c.workspace_bytes),
            prepared_plans: load(&c.prepared_plans),
            prepared_serial_plans: load(&c.prepared_serial_plans),
            preparation_declines: load(&c.preparation_declines),
        }
    }
    pub(crate) fn timer(&self, phase: Phase) -> Timer {
        Timer {
            profile: self.clone(),
            phase,
            start: self.0.enabled.load(Ordering::Relaxed).then(Instant::now),
        }
    }
    pub(crate) fn workspace(&self, bytes: usize) {
        if self.0.enabled.load(Ordering::Relaxed) {
            self.0
                .workspace_bytes
                .fetch_max(bytes as u64, Ordering::Relaxed);
        }
    }
    pub(crate) fn preparation(&self, qualified: bool, serial: bool) {
        if self.0.enabled.load(Ordering::Relaxed) {
            if qualified {
                self.0.prepared_plans.fetch_add(1, Ordering::Relaxed);
                if serial {
                    self.0.prepared_serial_plans.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                self.0.preparation_declines.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
