//! State-shard protocol tests: no GPU is required to verify global prefix agreement.
use super::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Observations {
    rows: Vec<usize>,
    starts: Vec<(usize, SessionId, usize)>,
    resets: usize,
    releases: usize,
}

struct CacheStage {
    row_cap: Option<usize>,
    spec: StageSpec,
    states: HashMap<SessionId, Vec<u32>>,
    observations: Arc<Mutex<Observations>>,
    disagree_once: bool,
    fail_prepare: bool,
}

impl StageExecutor for CacheStage {
    fn spec(&self) -> &StageSpec {
        &self.spec
    }
    fn supports_session_cache(&self) -> bool {
        true
    }
    fn prepare_session(&mut self, request: SessionPreparation) -> anyhow::Result<PreparedSession> {
        if self.fail_prepare {
            anyhow::bail!("injected preparation failure");
        }
        let mut state = self
            .states
            .remove(&request.session)
            .or_else(|| request.recycle.and_then(|id| self.states.remove(&id)))
            .unwrap_or_default();
        if request.copy_source {
            state = self.states.get(&request.source.unwrap()).unwrap().clone();
        }
        if request.reset || request.source.is_none() {
            state.clear();
        }
        if request.synthetic {
            state = request.prompt[..request.prompt.len() - 1].to_vec();
        }
        if request.reset {
            self.observations.lock().unwrap().resets += 1;
        }
        let mut prefix = state
            .iter()
            .zip(request.prompt.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(request.prompt.len() - 1);
        if self.disagree_once && prefix > 0 {
            self.disagree_once = false;
            prefix = 0;
        }
        state.truncate(prefix);
        self.states.insert(request.session, state);
        Ok(PreparedSession {
            prefill_rows: self
                .row_cap
                .map(|cap| cap.min(request.prefill_rows.unwrap_or(cap))),
            cached_tokens: prefix,
            checkpoint_boundaries: request
                .checkpoint_boundaries
                .into_iter()
                .flatten()
                .collect(),
        })
    }
    fn execute(&mut self, task: StageTask) -> anyhow::Result<StageResult> {
        self.observations
            .lock()
            .unwrap()
            .rows
            .push(task.work.rows());
        task.validate_for(&self.spec)?;
        let state = self.states.get_mut(&task.session).unwrap();
        anyhow::ensure!(
            state.len() == task.work.start(),
            "shard resumed at the wrong frontier"
        );
        anyhow::ensure!(
            task.token_history.starts_with(state),
            "shard prefix changed"
        );
        self.observations
            .lock()
            .unwrap()
            .starts
            .push((self.spec.id.0, task.session, state.len()));
        *state = task.token_history.as_ref().clone();
        let payload = if matches!(self.spec.role(), StageRole::Only | StageRole::Last) {
            if task.work.samples() {
                StagePayload::Token(2)
            } else {
                StagePayload::Prefilled
            }
        } else {
            StagePayload::Activations(ActivationFrame::new(
                task.work.rows(),
                1,
                vec![0.; task.work.rows()],
                None,
            )?)
        };
        Ok(StageResult {
            stage: self.spec.id,
            session: task.session,
            sequence: task.sequence,
            payload,
        })
    }
    fn park_session(&mut self, _: SessionId) -> anyhow::Result<()> {
        Ok(())
    }
    fn release_session(&mut self, session: SessionId) -> anyhow::Result<()> {
        self.states.remove(&session);
        self.observations.lock().unwrap().releases += 1;
        Ok(())
    }
}

fn scheduler(
    devices: usize,
    slots: usize,
    disagree: bool,
    fail: bool,
) -> anyhow::Result<(PipelineScheduler, Arc<Mutex<Observations>>)> {
    let observations = Arc::new(Mutex::new(Observations::default()));
    let executors = (0..devices)
        .map(|stage| {
            Box::new(CacheStage {
                row_cap: None,
                spec: StageSpec::new(stage, stage..stage + 1, devices).unwrap(),
                states: HashMap::new(),
                observations: observations.clone(),
                disagree_once: disagree && stage == devices - 1,
                fail_prepare: fail && stage == devices - 1,
            }) as Box<dyn StageExecutor>
        })
        .collect();
    Ok((
        PipelineScheduler::with_limits(executors, 1, slots, 7)?,
        observations,
    ))
}

#[test]
fn idle_frontier_is_seeded_once_per_device_for_one_to_eight_lanes() -> anyhow::Result<()> {
    for devices in [1, 2, 4, 8] {
        for slots in [1, 2, 4, 8] {
            let (mut scheduler, observations) = scheduler(devices, slots, false, false)?;
            let base = vec![1; 32];
            scheduler.admit(SessionId(0), base.clone(), 1, vec![])?;
            scheduler.run_until_idle()?;
            scheduler.remove_session(SessionId(0))?;
            scheduler.drain_events().for_each(drop);
            for lane in 0..slots {
                let mut prompt = base.clone();
                prompt.extend([100 + lane as u32, 4]);
                scheduler.admit(SessionId(10 + lane as u64), prompt, 3, vec![])?;
            }
            scheduler.run_until_idle()?;
            let cached = scheduler
                .drain_events()
                .filter(|event| matches!(event, PipelineEvent::Cached { tokens: 32, .. }))
                .count();
            assert_eq!(cached, slots, "N={devices}, lanes={slots}");
            for lane in 0..slots {
                assert_eq!(
                    scheduler.generated(SessionId(10 + lane as u64)),
                    Some([2, 2, 2].as_slice())
                );
                for stage in 0..devices {
                    assert_eq!(
                        observations
                            .lock()
                            .unwrap()
                            .starts
                            .iter()
                            .find(|(s, id, _)| *s == stage && *id == SessionId(10 + lane as u64))
                            .unwrap()
                            .2,
                        32
                    );
                }
                scheduler.remove_session(SessionId(10 + lane as u64))?;
            }
        }
    }
    Ok(())
}

#[test]
fn mismatched_shards_reset_together_before_any_forward() -> anyhow::Result<()> {
    let (mut scheduler, observations) = scheduler(2, 1, true, false)?;
    scheduler.admit(SessionId(0), vec![1; 32], 1, vec![])?;
    scheduler.run_until_idle()?;
    scheduler.remove_session(SessionId(0))?;
    scheduler.admit(SessionId(1), vec![1; 34], 1, vec![])?;
    scheduler.run_until_idle()?;
    let observed = observations.lock().unwrap();
    assert_eq!(observed.resets, 2);
    assert_eq!(
        observed
            .starts
            .iter()
            .filter(|(_, id, start)| *id == SessionId(1) && *start == 0)
            .count(),
        2
    );
    Ok(())
}

#[test]
fn failed_preparation_drains_all_shards_without_running_a_forward() -> anyhow::Result<()> {
    let (mut scheduler, observations) = scheduler(2, 1, false, true)?;
    scheduler.admit(SessionId(0), vec![1; 32], 1, vec![])?;
    scheduler.run_until_idle()?;
    assert!(matches!(
        scheduler.status(SessionId(0)),
        Some(SessionStatus::Failed(_))
    ));
    scheduler.remove_session(SessionId(0))?;
    let observed = observations.lock().unwrap();
    assert!(observed.starts.is_empty());
    assert_eq!(observed.releases, 2);
    Ok(())
}

#[test]
fn delivery_ack_gates_only_its_session_and_rejects_stale_ack() -> anyhow::Result<()> {
    for devices in [1, 2, 4] {
        let (mut scheduler, _) = scheduler(devices, 2, false, false)?;
        scheduler.require_delivery_ack();
        scheduler.admit(SessionId(1), vec![1; 20], 3, vec![])?;
        scheduler.admit(SessionId(2), vec![3; 20], 1, vec![])?;
        scheduler.run_until_idle()?;
        assert_eq!(scheduler.generated(SessionId(1)).unwrap().len(), 1);
        assert_eq!(
            scheduler.status(SessionId(2)),
            Some(&SessionStatus::Finished)
        );
        assert!(scheduler.acknowledge(SessionId(1), 99, true).is_err());
        scheduler.acknowledge(SessionId(1), 1, true)?;
        scheduler.run_until_idle()?;
        assert_eq!(scheduler.generated(SessionId(1)).unwrap().len(), 2);
        scheduler.acknowledge(SessionId(1), 2, false)?;
        scheduler.run_until_idle()?;
        assert_eq!(
            scheduler.status(SessionId(1)),
            Some(&SessionStatus::Cancelled)
        );
        scheduler.remove_session(SessionId(1))?;
        scheduler.remove_session(SessionId(2))?;
    }
    Ok(())
}

#[test]
fn pure_prefill_keeps_an_unfed_frontier_without_sampling_or_decode() -> anyhow::Result<()> {
    for devices in [1, 2] {
        let (mut scheduler, _) = scheduler(devices, 2, false, false)?;
        scheduler.admit_prefill(SessionId(0), vec![1; 32], [Some(31), None])?;
        scheduler.run_until_idle()?;
        let stats = scheduler.statistics(SessionId(0)).unwrap();
        assert_eq!(stats.n_gen, 0);
        assert_eq!(stats.n_prompt, 31);
        assert_eq!(stats.decode_secs, 0.);
        assert!(scheduler
            .drain_events()
            .all(|event| !matches!(event, PipelineEvent::Token { .. })));
        scheduler.remove_session(SessionId(0))?;
        scheduler.admit(SessionId(1), vec![1; 34], 2, vec![])?;
        scheduler.run_until_idle()?;
        assert_eq!(scheduler.statistics(SessionId(1)).unwrap().n_cached, 31);
        scheduler.remove_session(SessionId(1))?;
        scheduler.clear_benchmark_sessions()?;
        scheduler.admit_prefill(SessionId(2), vec![1], [None; 2])?;
        scheduler.run_until_idle()?;
        assert_eq!(
            scheduler.status(SessionId(2)),
            Some(&SessionStatus::Finished)
        );
        assert_eq!(scheduler.statistics(SessionId(2)).unwrap().n_prompt, 0);
    }
    Ok(())
}

#[test]
fn prefill_rows_negotiate_before_execution_when_device_admission_differs() -> anyhow::Result<()> {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let stages = [7, 3]
        .into_iter()
        .enumerate()
        .map(|(stage, cap)| {
            Box::new(CacheStage {
                row_cap: Some(cap),
                spec: StageSpec::new(stage, stage..stage + 1, 2).unwrap(),
                states: HashMap::new(),
                observations: observed.clone(),
                disagree_once: false,
                fail_prepare: false,
            }) as Box<dyn StageExecutor>
        })
        .collect();
    let mut scheduler = PipelineScheduler::with_limits(stages, 1, 1, 7)?;
    scheduler.admit(SessionId(0), vec![1; 32], 1, vec![])?;
    scheduler.run_until_idle()?;
    assert_eq!(scheduler.prefill_rows(), 3);
    assert!(observed.lock().unwrap().rows.iter().all(|&rows| rows <= 3));
    assert_eq!(
        scheduler.status(SessionId(0)),
        Some(&SessionStatus::Finished)
    );
    Ok(())
}

#[test]
fn synthetic_depth_is_prepared_without_a_forward_on_every_shard() -> anyhow::Result<()> {
    let (mut scheduler, observed) = scheduler(2, 1, false, false)?;
    scheduler.admit_synthetic(SessionId(0), vec![1; 129])?;
    scheduler.run_until_idle()?;
    assert!(observed.lock().unwrap().starts.is_empty());
    assert_eq!(scheduler.statistics(SessionId(0)).unwrap().n_cached, 128);
    scheduler.remove_session(SessionId(0))?;
    scheduler.admit(SessionId(1), vec![1; 130], 2, vec![])?;
    scheduler.run_until_idle()?;
    assert_eq!(scheduler.statistics(SessionId(1)).unwrap().n_cached, 128);
    Ok(())
}
