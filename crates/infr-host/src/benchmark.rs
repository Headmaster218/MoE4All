//! Shared fixed-token sampling and KV prompt preparation.
use anyhow::Context;
use std::io::Write;
use std::sync::Arc;
#[derive(Debug, serde::Serialize)]
pub struct SuiteRate {
    pub tokens: usize,
    pub seconds: f64,
    pub tokens_per_second: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct SuiteDecodeRep {
    pub sections: [SuiteRate; 3],
    pub overall: SuiteRate,
    pub lane_tokens_per_second: [Vec<f64>; 3],
    #[serde(skip)]
    pub start_tokens: Vec<usize>,
    #[serde(skip)]
    pub end_tokens: Vec<usize>,
}

#[derive(Debug, serde::Serialize)]
pub struct SuiteDecodeCase {
    pub parallel: usize,
    pub repetitions: Vec<SuiteDecodeRep>,
    pub section_mean_tokens_per_second: [f64; 3],
    pub overall_tokens_per_second: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct SuiteFailure {
    pub stage: &'static str,
    pub parallel: Option<usize>,
    pub repetition: Option<usize>,
    pub error: String,
}

#[derive(Debug, serde::Serialize)]
pub struct SuitePrefill {
    pub requested_context_tokens: usize,
    pub actual_prompt_tokens: usize,
    pub evaluated_tokens: usize,
    pub seconds: f64,
    pub tokens_per_second: f64,
    pub setup_slots: usize,
    pub setup_seconds: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct SuiteContextResult {
    pub requested_context_tokens: usize,
    pub actual_prompt_tokens: Vec<usize>,
    pub decode_measurement_start_tokens: Vec<usize>,
    pub decode_measurement_end_tokens: Vec<usize>,
    pub prefill: Option<SuitePrefill>,
    pub decode: Vec<SuiteDecodeCase>,
    pub failures: Vec<SuiteFailure>,
}

pub fn make_suite_prompts_from_corpus(
    model: &infr_llama::SeamModel,
    target: usize,
    lanes: usize,
    corpus: &str,
    request_label: &str,
) -> anyhow::Result<(Vec<String>, Vec<usize>)> {
    let reserve = 48usize.min(target.saturating_sub(1));
    let common_target = target.saturating_sub(reserve).max(1);
    let mut source = corpus.repeat(common_target.div_ceil(32).max(2));
    let mut ids = model.encode(&source)?;
    while ids.len() < common_target {
        source.push_str(corpus);
        ids = model.encode(&source)?;
    }
    ids.truncate(common_target);
    let stable_prefix = model.decode(&ids)?;
    let mut prompts = Vec::with_capacity(lanes);
    let mut lengths = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let mut prompt = format!(
            "{stable_prefix}\n{request_label} lane {} has an independent final request. Analyze the code and continue with a deterministic technical answer.",
            lane + 1
        );
        let mut len = model.encode(&prompt)?.len();
        while len < target {
            prompt.push_str(" evidence");
            len = model.encode(&prompt)?.len();
        }
        prompts.push(prompt);
        lengths.push(len);
    }
    Ok((prompts, lengths))
}

pub fn make_suite_prompts(
    model: &infr_llama::SeamModel,
    target: usize,
    lanes: usize,
) -> anyhow::Result<(Vec<String>, Vec<usize>)> {
    const CORPUS: &str = "A benchmark should preserve exact evidence, compare the same workload, and explain every performance result with enough context to reproduce it. The following code review checks memory ownership, scheduling, cache reuse, numerical correctness, and stable error handling. ";
    make_suite_prompts_from_corpus(model, target, lanes, CORPUS, "Benchmark")
}

pub fn make_suite_shared_prompts(
    model: &infr_llama::SeamModel,
    target: usize,
    lanes: usize,
) -> anyhow::Result<(String, Vec<String>, Vec<usize>)> {
    const QUESTIONS: [&str; 4] = [
        "Design a crash-safe storage engine with a write-ahead log, concurrent readers, compaction and recovery. Compare alternative designs, explain invariants, give pseudocode, and work through failure cases in detail.",
        "Review a distributed job scheduler with retries, leases, cancellation and idempotency. Derive a state machine, identify race conditions, propose tests, and explain a robust implementation in detail.",
        "Design an incremental parser and dependency graph for a large codebase. Discuss invalidation, parallel updates, memory ownership and cyclic dependencies, with algorithms and worked examples.",
        "Analyze a bounded GPU memory allocator serving concurrent inference requests. Explain fragmentation, resource lifetimes, admission control, fairness and failure recovery, with detailed algorithms and tests.",
    ];
    anyhow::ensure!(
        (1..=QUESTIONS.len()).contains(&lanes),
        "invalid benchmark lane count"
    );
    let (mut backgrounds, _) = make_suite_prompts(model, target, 1)?;
    let background = backgrounds.remove(0);
    let prompts = QUESTIONS[..lanes]
        .iter()
        .map(|question| format!("{background}\n\nQuestion: {question}\nAnswer:"))
        .collect::<Vec<_>>();
    let lengths = prompts
        .iter()
        .map(|prompt| model.encode(prompt).map(|ids| ids.len()))
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok((background, prompts, lengths))
}

pub fn make_suite_warmup_prompt(
    model: &infr_llama::SeamModel,
    target: usize,
) -> anyhow::Result<(Vec<String>, Vec<usize>)> {
    const WARMUP_CORPUS: &str = "A separate warmup workload surveys storage engines, network protocols, parser invariants, transactional recovery, and numerical algorithms. It intentionally differs from the scored benchmark while exercising the same runtime shape and memory paths. ";
    make_suite_prompts_from_corpus(model, target, 1, WARMUP_CORPUS, "Warmup")
}

pub struct TokenDecodeSampler {
    warmup_tokens: usize,
    section_tokens: [usize; 3],
    last_tokens: Vec<usize>,
    boundaries: Vec<[Option<std::time::Duration>; 4]>,
}

impl TokenDecodeSampler {
    pub fn new(lanes: usize, warmup_tokens: usize, tokens: usize) -> Self {
        let first = tokens / 3;
        Self {
            warmup_tokens,
            section_tokens: [first, first, tokens - 2 * first],
            last_tokens: vec![0; lanes],
            boundaries: vec![[None; 4]; lanes],
        }
    }

    pub fn target(&self) -> usize {
        self.warmup_tokens + self.section_tokens.iter().sum::<usize>()
    }

    pub fn observe(&mut self, lane: usize, tokens: u64, elapsed: std::time::Duration) {
        let tokens = usize::try_from(tokens).unwrap_or(usize::MAX);
        let previous = self.last_tokens[lane];
        if tokens <= previous {
            return;
        }
        self.last_tokens[lane] = tokens;
        let mut threshold = self.warmup_tokens;
        for boundary in 0..4 {
            if boundary > 0 {
                threshold += self.section_tokens[boundary - 1];
            }
            if self.boundaries[lane][boundary].is_none() && tokens >= threshold {
                self.boundaries[lane][boundary] = Some(if threshold == 0 {
                    std::time::Duration::ZERO
                } else {
                    elapsed
                });
            }
        }
    }

    pub fn lane_finished(&self, lane: usize) -> bool {
        self.last_tokens[lane] >= self.target()
    }

    pub fn summarize(&self) -> anyhow::Result<SuiteDecodeRep> {
        anyhow::ensure!(!self.boundaries.is_empty(), "Decode benchmark has no lanes");
        let mut starts = Vec::with_capacity(self.boundaries.len());
        let mut ends = [0.0f64; 3];
        let mut lane_rates: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
        for (lane, boundaries) in self.boundaries.iter().enumerate() {
            anyhow::ensure!(
                self.lane_finished(lane),
                "Decode lane {} generated fewer than {} tokens",
                lane + 1,
                self.target()
            );
            let start = boundaries[0]
                .context("Decode warmup boundary missing")?
                .as_secs_f64();
            starts.push(start);
            let mut previous = start;
            for section in 0..3 {
                let end = boundaries[section + 1]
                    .context("Decode section boundary missing")?
                    .as_secs_f64();
                anyhow::ensure!(
                    end > previous,
                    "Decode lane {} section boundaries are not strictly increasing",
                    lane + 1
                );
                lane_rates[section].push(self.section_tokens[section] as f64 / (end - previous));
                ends[section] = ends[section].max(end);
                previous = end;
            }
        }
        // Start at the EARLIEST measured lane, not the last warmup completion: otherwise
        // tokens already generated by a faster lane are counted without their elapsed time.
        let start = starts.into_iter().fold(f64::INFINITY, f64::min);
        let mut previous = start;
        let sections = std::array::from_fn(|section| {
            let seconds = ends[section] - previous;
            previous = ends[section];
            let tokens = self.section_tokens[section] * self.boundaries.len();
            SuiteRate {
                tokens,
                seconds,
                tokens_per_second: tokens as f64 / seconds,
            }
        });
        let overall_tokens = self.section_tokens.iter().sum::<usize>() * self.boundaries.len();
        let overall_seconds = ends[2] - start;
        Ok(SuiteDecodeRep {
            sections,
            overall: SuiteRate {
                tokens: overall_tokens,
                seconds: overall_seconds,
                tokens_per_second: overall_tokens as f64 / overall_seconds,
            },
            lane_tokens_per_second: lane_rates,
            start_tokens: vec![self.warmup_tokens; self.boundaries.len()],
            end_tokens: vec![self.target(); self.boundaries.len()],
        })
    }
}

pub fn run_token_decode_rep_with_cancel(
    warmup_tokens: usize,
    tokens: usize,
    case_parallel: usize,
    external_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    run: impl Fn(
            usize,
            Arc<std::sync::atomic::AtomicBool>,
            infr_core::GenerationProgressCallback,
        ) -> anyhow::Result<()>
        + Sync,
) -> anyhow::Result<SuiteDecodeRep> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Barrier, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    anyhow::ensure!(
        case_parallel > 0 && tokens >= 3 && warmup_tokens.checked_add(tokens).is_some(),
        "invalid fixed-token Decode shape"
    );
    let sampler = Arc::new(Mutex::new(TokenDecodeSampler::new(
        case_parallel,
        warmup_tokens,
        tokens,
    )));
    let stop = Arc::new(AtomicBool::new(false));
    let started = Arc::new(OnceLock::<Instant>::new());
    let ready = Arc::new(Barrier::new(case_parallel + 1));
    let go = Arc::new(Barrier::new(case_parallel + 1));
    let (tx, rx) = mpsc::channel();

    let outcome = std::thread::scope(|scope| -> anyhow::Result<()> {
        for lane in 0..case_parallel {
            let tx = tx.clone();
            let ready = Arc::clone(&ready);
            let go = Arc::clone(&go);
            let sampler = Arc::clone(&sampler);
            let started = Arc::clone(&started);
            let stop = Arc::clone(&stop);
            let run = &run;
            scope.spawn(move || {
                let callback: infr_core::GenerationProgressCallback = Arc::new(move |snapshot| {
                    if snapshot.phase == infr_core::GenerationPhase::Decode {
                        if let Some(clock) = started.get() {
                            sampler.lock().expect("benchmark sampler poisoned").observe(
                                lane,
                                snapshot.completion_tokens,
                                clock.elapsed(),
                            );
                        }
                    }
                });
                ready.wait();
                go.wait();
                let result = run(lane, stop, callback).map_err(|error| error.to_string());
                let _ = tx.send((lane, result));
            });
        }
        drop(tx);
        ready.wait();
        started
            .set(Instant::now())
            .map_err(|_| anyhow::anyhow!("Decode clock already initialized"))?;
        go.wait();
        let clock = *started.get().context("Decode clock not initialized")?;
        let mut received = 0;
        let mut failure = None;
        let mut last_print = Instant::now();
        while received < case_parallel {
            if external_cancel
                .as_ref()
                .is_some_and(|cancel| cancel.load(Ordering::Acquire))
            {
                stop.store(true, Ordering::Release);
                failure.get_or_insert_with(|| "Benchmark cancelled".to_string());
            }
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok((lane, result)) => {
                    received += 1;
                    if let Err(error) = result {
                        failure.get_or_insert(error);
                        stop.store(true, Ordering::Relaxed);
                    } else if !sampler
                        .lock()
                        .expect("benchmark sampler poisoned")
                        .lane_finished(lane)
                    {
                        failure.get_or_insert_with(|| {
                            format!(
                                "Decode lane {} ended before the requested token count",
                                lane + 1
                            )
                        });
                        stop.store(true, Ordering::Relaxed);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    failure.get_or_insert_with(|| "Decode workers disconnected".to_string());
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
            }
            if last_print.elapsed() >= Duration::from_secs(1) {
                let (warmup_done, measured, first_start) = {
                    let state = sampler.lock().expect("benchmark sampler poisoned");
                    let warmup_done = state
                        .last_tokens
                        .iter()
                        .map(|&n| n.min(warmup_tokens))
                        .sum::<usize>();
                    let measured = state
                        .last_tokens
                        .iter()
                        .map(|&n| n.saturating_sub(warmup_tokens).min(tokens))
                        .sum::<usize>();
                    let first_start = state.boundaries.iter().filter_map(|row| row[0]).min();
                    (warmup_done, measured, first_start)
                };
                if warmup_done < warmup_tokens * case_parallel {
                    // print-ok: user-requested benchmark warmup progress, outside the sampler lock.
                    eprint!(
                        "\rDecode x{case_parallel} warmup: {warmup_done}/{} tokens",
                        warmup_tokens * case_parallel
                    );
                } else {
                    let seconds = first_start
                        .map(|start| clock.elapsed().saturating_sub(start).as_secs_f64())
                        .unwrap_or(0.0);
                    if seconds < 0.5 || measured < 64 * case_parallel {
                        // print-ok: user-requested benchmark progress before a stable speed is available.
                        eprint!(
                            "\rDecode x{case_parallel}: {measured}/{} tokens, measuring...",
                            tokens * case_parallel
                        );
                    } else {
                        // print-ok: user-requested benchmark speed, outside the sampler lock, once per second.
                        eprint!(
                            "\rDecode x{case_parallel}: {measured}/{} tokens, {:.1} tok/s",
                            tokens * case_parallel,
                            measured as f64 / seconds
                        );
                    }
                }
                let _ = std::io::stderr().flush();
                last_print = Instant::now();
            }
        }
        if let Some(error) = failure {
            anyhow::bail!("{error}");
        }
        Ok(())
    });
    // print-ok: terminate the progress line before the stable result.
    eprintln!();
    outcome?;
    let guard = sampler.lock().expect("benchmark sampler poisoned");
    guard.summarize()
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    #[test]
    fn one_failed_case_does_not_cancel_following_cases() {
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(run_token_decode_rep_with_cancel(
            0,
            3,
            1,
            Some(cancel.clone()),
            |_, _, _| anyhow::bail!("fixture failure")
        )
        .is_err());
        assert!(!cancel.load(Ordering::Acquire));
        let result =
            run_token_decode_rep_with_cancel(0, 3, 1, Some(cancel.clone()), |_, stop, callback| {
                for tokens in 1..=3 {
                    assert!(!stop.load(Ordering::Acquire));
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    callback(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Decode,
                        prompt_tokens: 128,
                        cached_prompt_tokens: 127,
                        prefill_tokens: 1,
                        completion_tokens: tokens,
                        context_tokens: 128 + tokens,
                        context_limit: 512,
                    });
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(result.overall.tokens, 3);
        assert!(!cancel.load(Ordering::Acquire));
    }
    #[test]
    fn explicit_cancel_reaches_the_running_worker() {
        let cancel = Arc::new(AtomicBool::new(false));
        let observed = AtomicBool::new(false);
        assert!(
            run_token_decode_rep_with_cancel(0, 3, 1, Some(cancel.clone()), |_, stop, _| {
                cancel.store(true, Ordering::Release);
                for _ in 0..1000 {
                    if stop.load(Ordering::Acquire) {
                        observed.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                anyhow::bail!("cancelled")
            })
            .is_err()
        );
        assert!(observed.load(Ordering::Acquire));
    }
}
