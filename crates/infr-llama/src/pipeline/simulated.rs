use std::collections::HashMap;

use anyhow::{anyhow, Result};

use super::{
    ActivationFrame, HostActivationRing, Sequence, SessionId, StageExecutor, StagePayload,
    StageResult, StageRole, StageSpec, StageTask,
};

struct SimulatedSession {
    next_sequence: Sequence,
    next_position: usize,
    layer_state: Vec<u64>,
}

/// Deterministic, stateful stage used to validate pipeline mechanics on one machine before real
/// multi-GPU hardware is present. It models per-layer recurrent ownership and the optional Qwen
/// wide residual, but deliberately does not pretend to be a model kernel or performance proxy.
#[doc(hidden)]
pub struct SimulatedStage {
    spec: StageSpec,
    hidden: usize,
    wide_mult: usize,
    outbound: Option<HostActivationRing>,
    sessions: HashMap<SessionId, SimulatedSession>,
}

impl SimulatedStage {
    pub fn new(
        spec: StageSpec,
        hidden: usize,
        wide_mult: usize,
        outbound: Option<HostActivationRing>,
    ) -> Result<Self> {
        if hidden == 0 {
            return Err(anyhow!("simulated stage hidden width must be positive"));
        }
        if outbound.is_some() && matches!(spec.role(), StageRole::Last | StageRole::Only) {
            return Err(anyhow!("final simulated stage has no outbound boundary"));
        }
        Ok(Self {
            spec,
            hidden,
            wide_mult,
            outbound,
            sessions: HashMap::new(),
        })
    }

    fn output_frame(&self, input: Option<&ActivationFrame>, token: u32) -> Result<ActivationFrame> {
        let wide_values = self.wide_mult * self.hidden;
        let mut frame = if let Some(ring) = &self.outbound {
            ActivationFrame::from_host(ring.acquire_frame(1, self.hidden, wide_values)?)?
        } else {
            ActivationFrame::new(
                1,
                self.hidden,
                vec![0.0; self.hidden],
                (wide_values != 0).then(|| vec![0.0; wide_values]),
            )?
        };
        if let Some(input) = input {
            if input.rows() != 1 || input.hidden() != self.hidden {
                return Err(anyhow!(
                    "simulated stage input is {}x{}, expected 1x{}",
                    input.rows(),
                    input.hidden(),
                    self.hidden
                ));
            }
            frame.residual_mut().copy_from_slice(input.residual());
            match (frame.wide_residual_mut(), input.wide_residual()) {
                (Some(dst), Some(src)) if dst.len() == src.len() => dst.copy_from_slice(src),
                (None, None) => {}
                _ => return Err(anyhow!("simulated stage wide residual shape mismatch")),
            }
        } else {
            for (index, value) in frame.residual_mut().iter_mut().enumerate() {
                *value = ((token as usize + index * 7) % 97) as f32 / 97.0;
            }
            let residual = frame.residual().to_vec();
            if let Some(wide) = frame.wide_residual_mut() {
                for stream in 0..self.wide_mult {
                    for index in 0..self.hidden {
                        wide[stream * self.hidden + index] =
                            residual[index] + stream as f32 * 0.0625;
                    }
                }
            }
        }
        Ok(frame)
    }

    fn apply_layer(
        frame: &mut ActivationFrame,
        hidden: usize,
        wide_mult: usize,
        layer: usize,
        state: &mut u64,
        token: u32,
        position: usize,
    ) {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(u64::from(token))
            .wrapping_add((position as u64) << 17)
            .wrapping_add(layer as u64 + 1);
        let delta = ((*state >> 40) as u32 & 0xffff) as f32 / 65_536.0 * 0.01
            + (layer + 1) as f32 * 0.000_01;
        for (index, value) in frame.residual_mut().iter_mut().enumerate() {
            *value = *value * 1.000_1 + delta * (index + 1) as f32;
        }
        if wide_mult != 0 {
            let wide = frame
                .wide_residual_mut()
                .expect("validated simulated wide residual");
            for (index, value) in wide.iter_mut().enumerate() {
                *value = *value * 0.999_9 + delta * ((index % hidden) + 1) as f32;
            }
            let stream = layer % wide_mult;
            for index in 0..hidden {
                let sideband = frame
                    .wide_residual()
                    .expect("validated simulated wide residual")[stream * hidden + index];
                frame.residual_mut()[index] += sideband * 0.000_5;
            }
        }
    }

    fn output_token(frame: &ActivationFrame) -> u32 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in frame
            .residual()
            .iter()
            .chain(frame.wide_residual().into_iter().flatten())
        {
            hash ^= u64::from(value.to_bits());
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (hash % 32_000) as u32 + 1
    }
}

impl StageExecutor for SimulatedStage {
    fn prefill_output_capacity(&self) -> usize {
        self.outbound.as_ref().map_or(1, HostActivationRing::slots)
    }

    fn spec(&self) -> &StageSpec {
        &self.spec
    }

    fn execute(&mut self, task: StageTask) -> Result<StageResult> {
        task.validate_for(&self.spec)?;
        let position = task.work.start();
        let rows = task.work.rows();
        let first = matches!(self.spec.role(), StageRole::First | StageRole::Only);
        if first && task.input.is_some() {
            return Err(anyhow!("simulated first stage received an activation"));
        }
        if let Some(frame) = &task.input {
            let wide = (self.wide_mult > 0).then_some(rows * self.wide_mult * self.hidden);
            if frame.hidden() != self.hidden || frame.wide_residual().map(<[f32]>::len) != wide {
                return Err(anyhow!(
                    "simulated stage is missing its wide residual or hidden shape"
                ));
            }
        }

        let owned_layers = self.spec.layers.len();
        let mut session = self
            .sessions
            .remove(&task.session)
            .unwrap_or_else(|| SimulatedSession {
                next_sequence: Sequence(0),
                next_position: 0,
                layer_state: vec![0; owned_layers],
            });
        if session.next_sequence != task.sequence || session.next_position != position {
            self.sessions.insert(task.session, session);
            return Err(anyhow!(
                "simulated stage {} session {} order mismatch",
                self.spec.id.0,
                task.session.0
            ));
        }
        let mut residual = Vec::with_capacity(rows * self.hidden);
        let mut wide =
            (self.wide_mult > 0).then(|| Vec::with_capacity(rows * self.wide_mult * self.hidden));
        let mut last_token = 0;
        for row in 0..rows {
            let token = task.token_history[position + row];
            let input = task.input.as_ref().map(|frame| {
                ActivationFrame::new(
                    1,
                    self.hidden,
                    frame.residual()[row * self.hidden..(row + 1) * self.hidden].to_vec(),
                    frame.wide_residual().map(|values| {
                        let width = self.wide_mult * self.hidden;
                        values[row * width..(row + 1) * width].to_vec()
                    }),
                )
                .unwrap()
            });
            let mut frame = self.output_frame(input.as_ref(), token)?;
            for (local, layer) in self.spec.layers.clone().enumerate() {
                Self::apply_layer(
                    &mut frame,
                    self.hidden,
                    self.wide_mult,
                    layer,
                    &mut session.layer_state[local],
                    token,
                    position + row,
                );
            }
            residual.extend_from_slice(frame.residual());
            if let Some(dst) = &mut wide {
                dst.extend_from_slice(frame.wide_residual().unwrap());
            }
            last_token = Self::output_token(&frame);
        }
        session.next_sequence = Sequence(
            task.sequence
                .0
                .checked_add(1)
                .ok_or_else(|| anyhow!("simulated sequence overflow"))?,
        );
        session.next_position = position
            .checked_add(rows)
            .ok_or_else(|| anyhow!("simulated position overflow"))?;

        self.sessions.insert(task.session, session);
        let payload = if matches!(self.spec.role(), StageRole::Last | StageRole::Only) {
            if task.work.samples() {
                StagePayload::Token(last_token)
            } else {
                StagePayload::Prefilled
            }
        } else {
            let frame = ActivationFrame::new(rows, self.hidden, residual, wide)?;
            StagePayload::Activations(if let Some(ring) = &self.outbound {
                ActivationFrame::from_host(ring.copy_frame(&frame)?)?
            } else {
                frame
            })
        };
        Ok(StageResult {
            session: task.session,
            sequence: task.sequence,
            stage: self.spec.id,
            payload,
        })
    }

    fn release_session(&mut self, session: SessionId) -> Result<()> {
        self.sessions.remove(&session);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{PipelineScheduler, SessionStatus, WorkKind};

    fn run(
        partitions: &[std::ops::Range<usize>],
        wide_mult: usize,
        sessions: &[(u64, Vec<u32>)],
    ) -> (HashMap<u64, Vec<u32>>, Vec<HostActivationRing>) {
        run_chunked(partitions, wide_mult, sessions, 1)
    }

    fn run_chunked(
        partitions: &[std::ops::Range<usize>],
        wide_mult: usize,
        sessions: &[(u64, Vec<u32>)],
        chunk: usize,
    ) -> (HashMap<u64, Vec<u32>>, Vec<HostActivationRing>) {
        let total_layers = partitions.last().unwrap().end;
        let hidden = 8;
        let mut rings = Vec::new();
        let executors = partitions
            .iter()
            .enumerate()
            .map(|(stage, layers)| {
                let outbound = (stage + 1 < partitions.len()).then(|| {
                    let ring =
                        HostActivationRing::new(2, chunk * hidden * (1 + wide_mult)).unwrap();
                    rings.push(ring.clone());
                    ring
                });
                Box::new(
                    SimulatedStage::new(
                        StageSpec::new(stage, layers.clone(), total_layers).unwrap(),
                        hidden,
                        wide_mult,
                        outbound,
                    )
                    .unwrap(),
                ) as Box<dyn StageExecutor>
            })
            .collect();
        let mut scheduler = PipelineScheduler::with_limits(executors, 1, 8, chunk).unwrap();
        for (session, prompt) in sessions {
            scheduler
                .admit(SessionId(*session), prompt.clone(), 4, Vec::new())
                .unwrap();
        }
        scheduler.run_until_idle().unwrap();
        let outputs = sessions
            .iter()
            .map(|(session, _)| {
                assert_eq!(
                    scheduler.status(SessionId(*session)),
                    Some(&SessionStatus::Finished)
                );
                (
                    *session,
                    scheduler.generated(SessionId(*session)).unwrap().to_vec(),
                )
            })
            .collect();
        (outputs, rings)
    }

    #[test]
    fn four_stage_wide_pipeline_matches_one_stage() {
        let sessions = vec![(1, vec![2, 3, 5]), (2, vec![7, 11, 13])];
        let (reference, _) = run(std::slice::from_ref(&(0..8)), 4, &sessions);
        let (split, rings) = run(&[0..2, 2..4, 4..6, 6..8], 4, &sessions);
        assert_eq!(split, reference);
        assert!(rings
            .iter()
            .all(|ring| ring.available_slots() == ring.slots()));
    }

    #[test]
    fn ordinary_residual_pipeline_matches_one_stage() {
        let sessions = vec![(3, vec![17, 19])];
        let (reference, _) = run(std::slice::from_ref(&(0..6)), 0, &sessions);
        let (split, _) = run(&[0..1, 1..4, 4..6], 0, &sessions);
        assert_eq!(split, reference);
    }

    #[test]
    fn chunked_prefill_matches_token_steps_with_uneven_stages_and_contexts() {
        let sessions = vec![
            (1, vec![2, 3, 5]),
            (2, vec![7, 11, 13, 17, 19, 23, 29]),
            (3, vec![31]),
            (4, (0..37).collect()),
        ];
        for wide in [0, 4] {
            let (reference, _) = run(std::slice::from_ref(&(0..8)), wide, &sessions);
            for chunk in [1, 2, 4, 16, 64] {
                let (split, rings) = run_chunked(&[0..1, 1..5, 5..8], wide, &sessions, chunk);
                assert_eq!(split, reference, "wide={wide}, chunk={chunk}");
                assert!(rings
                    .iter()
                    .all(|ring| ring.available_slots() == ring.slots()));
            }
        }
    }

    #[test]
    fn identical_sessions_do_not_share_recurrent_state() {
        let sessions = vec![(10, vec![23, 29]), (11, vec![23, 29])];
        let (outputs, _) = run(&[0..2, 2..5], 4, &sessions);
        assert_eq!(outputs[&10], outputs[&11]);
    }

    #[test]
    fn drop_releases_queued_activation_leases_before_joining_workers() {
        let (done, wait) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let ring = HostActivationRing::new(1, 8).unwrap();
            let stages: Vec<Box<dyn StageExecutor>> = vec![
                Box::new(
                    SimulatedStage::new(
                        StageSpec::new(0, 0..1, 2).unwrap(),
                        8,
                        0,
                        Some(ring.clone()),
                    )
                    .unwrap(),
                ),
                Box::new(
                    SimulatedStage::new(StageSpec::new(1, 1..2, 2).unwrap(), 8, 0, None).unwrap(),
                ),
            ];
            let mut scheduler = PipelineScheduler::with_limits(stages, 4, 8, 1).unwrap();
            for id in 0..8 {
                scheduler.admit(SessionId(id), vec![7], 4, vec![]).unwrap();
            }
            assert!(scheduler.step().unwrap());
            drop(scheduler);
            assert_eq!(ring.available_slots(), 1);
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn a_middle_wide_stage_rejects_an_incomplete_boundary() {
        let spec = StageSpec::new(1, 1..2, 3).unwrap();
        let mut stage = SimulatedStage::new(spec, 4, 4, None).unwrap();
        let error = stage
            .execute(StageTask {
                session: SessionId(1),
                sequence: Sequence(0),
                work: WorkKind::Decode {
                    position: 0,
                    token: 7,
                },
                sampling: None,
                multimodal: None,
                token_history: std::sync::Arc::new(vec![7]),
                input: Some(ActivationFrame::new(1, 4, vec![0.0; 4], None).unwrap()),
            })
            .unwrap_err();
        assert!(error.to_string().contains("wide residual"));
    }
}
