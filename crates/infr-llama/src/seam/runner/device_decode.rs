//! Borrowed-state adapter retained for dense and deferred speculative compatibility callers.
//! Ordinary MoE frontends use MoERuntime directly; this adapter calls the same stage forward
//! without creating a second backend executor or copying the borrowed KV state.

use super::*;

struct CohortIo<'a> {
    io: Option<StageIo>,
    mrope: Vec<StageSession>,
    request: Option<&'a crate::sampling::RequestCtx>,
}

impl Drop for CohortIo<'_> {
    fn drop(&mut self) {
        // This also covers callback panics. The current forward has already drained and its
        // iteration gate has unwound before this cohort owner is destroyed.
        let _gate = self.request.and_then(|request| request.gate_pass());
        drop(self.io.take());
        drop(std::mem::take(&mut self.mrope));
    }
}

fn ordinary_frontiers(
    cfg: &Config,
    ec: &EngineConfig,
    capture_hidden: bool,
    positions: impl Iterator<Item = usize>,
    prompts: &[Vec<u32>],
    prompt_ends: &[usize],
) -> bool {
    if capture_hidden || ec.spec.mtp || !cfg.supports_parallel_token_rows() {
        return false;
    }
    let positions = positions.collect::<Vec<_>>();
    !positions.is_empty()
        && positions.len() <= infr_core::backend::MAX_DECODE_ROWS
        && positions.len() == prompts.len()
        && prompt_ends.len() == prompts.len()
        && positions
            .iter()
            .zip(prompts)
            .zip(prompt_ends)
            .all(|((&position, prompt), &end)| {
                position.checked_add(1) == Some(prompt.len()) && end > 0 && end <= prompt.len()
            })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_generate(
    be: &dyn Backend,
    bind: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    max_steps: usize,
    primary: &mut Option<SeamKv>,
    max_ctx: usize,
    parallel: &mut ParallelDecodeRequest<'_, '_>,
    req: Option<&crate::sampling::RequestCtx>,
) -> Option<AResult<Vec<u32>>> {
    let state = primary.as_ref()?;
    if be.name() != "vulkan"
        || !ordinary_frontiers(
            cfg,
            ec,
            parallel.hidden.is_some(),
            std::iter::once(state.cached.len())
                .chain(parallel.peers.iter().map(|p| p.cached.len())),
            parallel.prompts,
            parallel.prompt_ends,
        )
    {
        return None;
    }
    Some(generate(
        be, bind, g, cfg, ec, embd, ple, max_steps, primary, max_ctx, parallel, req,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    be: &dyn Backend,
    bind: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    max_steps: usize,
    primary: &mut Option<SeamKv>,
    max_ctx: usize,
    parallel: &mut ParallelDecodeRequest<'_, '_>,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<Vec<u32>> {
    let lanes = parallel.prompts.len();
    for (lane, (state, prompt)) in std::iter::once(primary.as_ref().unwrap())
        .chain(parallel.peers.iter())
        .zip(parallel.prompts)
        .enumerate()
    {
        anyhow::ensure!(
            state.cached.len().checked_add(1) == Some(prompt.len())
                && prompt.starts_with(&state.cached)
                && state
                    .cached
                    .len()
                    .checked_add(max_steps)
                    .is_some_and(|end| end <= state.max_ctx),
            "device Decode lane {lane} must extend its exact prefix within capacity"
        );
        validate_token_ids(prompt, cfg.vocab)?;
    }
    let mut curs = parallel.prompts.to_vec();
    let mut generated = vec![Vec::new(); lanes];
    let mut decode_secs = vec![0.; lanes];
    // Execution IO is cohort-local. KV and sampler ownership stay with the original slots.
    let mut cohort = CohortIo {
        io: None,
        mrope: (0..lanes).map(|_| StageSession::new(ec)).collect(),
        request: req,
    };
    if parallel.mrope_plans.iter().any(Option::is_some) {
        let _gate = req.and_then(|r| r.gate_pass());
        for (cache, plan) in cohort.mrope.iter_mut().zip(parallel.mrope_plans) {
            cache.prepare_mrope_table(be, *plan, max_ctx)?;
        }
    }
    let mut guards = parallel
        .reasoning_guards
        .iter()
        .copied()
        .map(Some)
        .collect::<Vec<_>>();
    let result = (|| -> AResult<()> {
        for _step in 0..max_steps {
            if parallel_decode_should_stop(req, false, parallel.yield_requested) {
                break;
            }
            let started = std::time::Instant::now();
            let _gate = req.and_then(|r| r.gate_pass());
            if parallel_decode_should_stop(req, false, parallel.yield_requested) {
                break;
            }
            let positions = std::iter::once(primary.as_ref().unwrap().cached.len())
                .chain(parallel.peers.iter().map(|p| p.cached.len()))
                .collect::<Vec<_>>();
            let _timeline = infr_core::timeline::begin_step(&positions);
            let mut output = None;
            let mut peer_outputs = Vec::with_capacity(lanes - 1);
            {
                let (sampler, samplers) = parallel.samplers.split_first_mut().unwrap();
                let (guard, peer_guards) = guards.split_first_mut().unwrap();
                let mut peers = parallel
                    .peers
                    .iter_mut()
                    .zip(&curs[1..])
                    .zip(samplers)
                    .zip(peer_guards)
                    .enumerate()
                    .map(
                        |(lane, (((state, history), sampler), reasoning))| DevicePeer {
                            state,
                            history,
                            input: None,
                            sampler,
                            host_selector: None,
                            reasoning,
                            multimodal: parallel.mrope_plans[lane + 1],
                            mrope_cache: cohort.mrope[lane + 1].mrope_cache.clone(),
                        },
                    )
                    .collect::<Vec<_>>();
                let mut forward = StageForward {
                    prefill_compute_limit: 1,
                    decode: true,
                    prefill_reserve: None,
                    first: 0,
                    end: cfg.n_layer,
                    start: positions[0],
                    rows: 1,
                    sample: true,
                    input: None,
                    outbound: None,
                    io: &mut cohort.io,
                    sampler,
                    host_selector: None,
                    reasoning: guard,
                    output: &mut output,
                    peers: &mut peers,
                    peer_outputs: &mut peer_outputs,
                    mrope_cache: cohort.mrope[0].mrope_cache.as_ref(),
                    transfer: None,
                };
                execute_device_forward(
                    be,
                    bind,
                    None,
                    g,
                    cfg,
                    ec,
                    embd,
                    ple,
                    &curs[0],
                    primary,
                    max_ctx,
                    parallel.mrope_plans[0],
                    &mut forward,
                )?;
            }
            let mut next = Vec::with_capacity(lanes);
            for output in output.into_iter().chain(peer_outputs) {
                match output {
                    StagePayload::Token(token) => next.push(token),
                    _ => {
                        anyhow::bail!("whole-model Decode produced an activation or Prefill result")
                    }
                }
            }
            anyhow::ensure!(next.len() == lanes, "device Decode output row mismatch");
            // The same rolling recurrent checkpoints are used by prefix recovery and last-message
            // edits. Take them after the exact frontier write, before ACK can change the cohort.
            for (lane, state) in std::iter::once(primary.as_mut().unwrap())
                .chain(parallel.peers.iter_mut())
                .enumerate()
            {
                for (index, boundary) in parallel.checkpoint_boundaries[lane].iter().enumerate() {
                    if *boundary == Some(positions[lane] + 1) {
                        if let Some(checkpoint) = state.turn_recurrent_ckpts[index].as_mut() {
                            checkpoint.snapshot_all(
                                be,
                                &state.kbufs,
                                &state.vbufs,
                                state.ple_state_buf.as_deref(),
                            )?;
                        }
                    }
                }
            }
            let seconds = started.elapsed().as_secs_f64();
            for seconds_total in &mut decode_secs {
                *seconds_total += seconds;
            }
            for (target, guard) in parallel.reasoning_guards.iter_mut().zip(&guards) {
                *target = guard.unwrap_or_default();
            }
            let stop = deliver_parallel_token_step(
                cfg,
                ec.sampling.ignore_eos,
                0,
                &next,
                &mut generated,
                &mut curs,
                parallel.reasoning_guards,
                &mut parallel.on_token,
                req,
                parallel.yield_requested,
            );
            for (guard, value) in guards.iter_mut().zip(parallel.reasoning_guards.iter()) {
                *guard = Some(*value);
            }
            if stop {
                break;
            }
        }
        Ok(())
    })();
    // Recorded plans can own device commands. Retire under the same execution gate on success,
    // cancellation and ordinary error; borrowed KV/samplers are never moved into this adapter.
    drop(cohort);
    for (target, guard) in parallel.reasoning_guards.iter_mut().zip(guards) {
        *target = guard.unwrap_or_default();
    }
    result?;
    parallel
        .peer_outputs
        .extend(generated.iter().skip(1).cloned());
    parallel.prompt_secs.extend(vec![0.; lanes]);
    parallel.decode_secs.extend(decode_secs);
    Ok(generated.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_boundary_requires_one_committed_input_per_lane() {
        let cfg = Config {
            qwen35: true,
            ..Default::default()
        };
        let ec = EngineConfig::default();
        for lanes in [1, 2, 4, 8] {
            let prompts = (0..lanes).map(|i| vec![1; 8 + i]).collect::<Vec<_>>();
            let ends = prompts.iter().map(Vec::len).collect::<Vec<_>>();
            let positions = ends.iter().map(|n| n - 1).collect::<Vec<_>>();
            assert!(ordinary_frontiers(
                &cfg,
                &ec,
                false,
                positions.iter().copied(),
                &prompts,
                &ends
            ));
            assert!(!ordinary_frontiers(
                &cfg,
                &ec,
                true,
                positions.iter().copied(),
                &prompts,
                &ends
            ));
            let mut wrong = positions.clone();
            wrong[lanes - 1] -= 1;
            assert!(!ordinary_frontiers(
                &cfg,
                &ec,
                false,
                wrong.into_iter(),
                &prompts,
                &ends
            ));
        }
    }
}
