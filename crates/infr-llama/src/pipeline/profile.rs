//! Optional stage host envelopes. Timeline uses its bounded windows and filters;
//! `prof.stages` additionally prints summaries. Neither adds GPU waits.
use infr_core::timeline::{self, clock_ns, Context};
use std::io::Write;

struct Sample {
    kind: &'static str,
    first: usize,
    end: usize,
    position: usize,
    rows: usize,
    start: u64,
    previous: u64,
    context: Option<Context>,
    verbose: bool,
    phases: Vec<(&'static str, u64)>,
    sessions: Vec<u64>,
    reused: Option<bool>,
}

pub(crate) struct StageMeasure(Option<Sample>);

impl StageMeasure {
    #[inline]
    pub fn new(
        verbose: bool,
        kind: &'static str,
        first: usize,
        end: usize,
        position: usize,
        rows: usize,
    ) -> Self {
        let verbose = verbose && !infr_core::prof::suppressed();
        if !verbose && !timeline::host_enabled() {
            return Self(None);
        }
        let context = timeline::host_enabled().then(timeline::context).flatten();
        if !verbose && context.is_none() {
            return Self(None);
        }
        let start = clock_ns();
        Self(Some(Sample {
            kind,
            first,
            end,
            position,
            rows,
            start,
            previous: start,
            context,
            verbose,
            phases: Vec::new(),
            sessions: Vec::new(),
            reused: None,
        }))
    }
    pub fn mark(&mut self, name: &'static str) {
        if let Some(s) = &mut self.0 {
            let now = clock_ns();
            if s.verbose {
                s.phases.push((name, now.saturating_sub(s.previous)));
            }
            if let Some(context) = s.context {
                timeline::record_cpu_miss(name, context, s.previous, now);
            }
            s.previous = now;
        }
    }
    pub fn sessions(&mut self, ids: impl Iterator<Item = u64>) {
        if let Some(s) = self.0.as_mut().filter(|s| s.verbose) {
            s.sessions.extend(ids);
        }
    }
    pub fn reused(&mut self, reused: bool) {
        if let Some(s) = &mut self.0 {
            s.reused = Some(reused);
        }
    }
}

impl Drop for StageMeasure {
    fn drop(&mut self) {
        if let Some(s) = self.0.as_mut().filter(|s| s.kind == "stage_worker") {
            s.previous = clock_ns();
        } else {
            self.mark("stage_tail");
        }
        let Some(s) = &self.0 else {
            return;
        };
        let end = s.previous;
        if let Some(context) = s.context {
            timeline::record_cpu_miss(s.kind, context, s.start, end);
        }
        if !s.verbose {
            return;
        }
        let phases = s
            .phases
            .iter()
            .copied()
            .collect::<std::collections::BTreeMap<_, _>>();
        let json = serde_json::json!({"kind":s.kind,"first_layer":s.first,"end_layer":s.end,"position":s.position,"rows":s.rows,
            "start_ns":s.start,"end_ns":end,"total_ns":end.saturating_sub(s.start),"phases_ns":phases,"sessions":s.sessions,"reused_plan":s.reused});
        // Nonfatal diagnostics: a closed stderr must not fail an inference request.
        let _ = writeln!(std::io::stderr().lock(), "[prof:pipeline] {json}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disabled_measurement_has_no_storage_or_iterator_work() {
        let mut measure = StageMeasure::new(false, "test", 0, 1, 0, 1);
        assert!(measure.0.is_none());
        measure.sessions(std::iter::from_fn(|| -> Option<u64> {
            panic!("disabled collector consumed input")
        }));
        measure.mark("not_recorded");
        measure.reused(true);
        assert!(measure.0.is_none());
    }
}
