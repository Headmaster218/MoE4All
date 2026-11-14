//! Isolated paired completion modes. No per-dispatch application trace or model loading.
use super::*;
use infr_core::{Backend, BufferUsage};

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.
}

#[test]
#[ignore = "requires Vulkan0; paired GPU submission experiment"]
fn completion_fence_submission_abba() -> Result<()> {
    // Clock configuration uses process-wide OnceLocks. Isolate it from other tests, including
    // invocations that deliberately run every ignored hardware qualification in one harness.
    if std::env::var_os("MOE4ALL_COMPLETION_PROBE_CHILD").is_none() {
        let output =
            std::process::Command::new(std::env::current_exe().map_err(|e| be(e.to_string()))?)
                .args([
                    "--exact",
                    "recorder::completion_tests::completion_fence_submission_abba",
                    "--ignored",
                    "--nocapture",
                ])
                .env("MOE4ALL_COMPLETION_PROBE_CHILD", "1")
                .output()
                .map_err(|e| be(e.to_string()))?;
        println!("{}", String::from_utf8_lossy(&output.stdout));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    // Enable the clock extension, but never open a trace step: ordinary span/dispatch capture
    // stays inactive. Only our two bookends and one out-of-loop clock calibration are used.
    let cfg = infr_core::config::ProfCfg {
        timeline_path: Some(std::env::temp_dir().join("completion-probe.json")),
        timeline_gpu_only: true,
        ..Default::default()
    };
    infr_core::timeline::configure(&cfg).map_err(crate::be)?;
    let be = crate::VulkanBackend::new_on(0)?;
    let dev = &be.shared.device;
    let clock =
        be.shared.timeline_clock.as_ref().and_then(|clock| {
            clock.snapshot(be.shared.submit_timestamp_period_ns, be.device_index())
        });
    let query = unsafe {
        dev.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )
    }
    .map_err(|e| crate::be(format!("completion test query: {e}")))?;
    for rows in [1usize, 2, 4, 8] {
        let n = (1 << 18) * rows;
        let x = be.alloc(n * 4, BufferUsage::Activations)?;
        let u = be.alloc(n * 4, BufferUsage::Activations)?;
        let out = be.alloc(n * 4, BufferUsage::Readback)?;
        be.upload(x.as_ref(), bytemuck::cast_slice(&vec![0.125f32; n]))?;
        be.upload(u.as_ref(), bytemuck::cast_slice(&vec![0.25f32; n]))?;
        let rec = be.recorder_persistent()?;
        rec.timestamp_bookend(query, true);
        for _ in 0..4 {
            rec.silu_mul(x.as_ref(), u.as_ref(), out.as_ref(), n, None);
        }
        rec.timestamp_bookend(query, false);
        let tape = rec.finish_record()?;
        for _ in 0..4 {
            tape.replay_completion(false)?;
            tape.replay_completion(true)?;
        }
        let mut elapsed = [Vec::new(), Vec::new()];
        let mut delay = [Vec::new(), Vec::new()];
        for iteration in 0..24 {
            let fence = [false, true, true, false][iteration % 4];
            let arm = usize::from(fence);
            let start = std::time::Instant::now();
            tape.replay_completion(fence)?;
            elapsed[arm].push(start.elapsed().as_secs_f64() * 1e6);
            let submit = REPLAY_SUBMIT_RETURN.with(|value| value.get());
            let mut ticks = [0u64; 2];
            unsafe {
                dev.get_query_pool_results(
                    query,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| crate::be(format!("completion test ticks: {e}")))?;
            if let Some(clock) = clock {
                let gpu_start = clock.host_ns as f64
                    + (ticks[0] as f64 - clock.device_tick as f64) * clock.period_ns as f64;
                delay[arm].push((gpu_start - submit as f64) / 1000.);
            }
        }
        let mut actual = vec![0f32; n];
        be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut actual))?;
        let expected = 0.125 / (1. + (-0.125f32).exp()) * 0.25;
        assert!(actual
            .iter()
            .all(|v| v.is_finite() && (*v - expected).abs() < 1e-6));
        println!("COMPLETION_ABBA rows={rows} queue_idle_us={} fence_us={} queue_idle_start_delay_us={:?} fence_start_delay_us={:?} two_gpu_timestamps_only=true",
            median(&elapsed[0]),median(&elapsed[1]),
            (!delay[0].is_empty()).then(||median(&delay[0])),(!delay[1].is_empty()).then(||median(&delay[1])));
    }
    unsafe { dev.destroy_query_pool(query, None) };
    Ok(())
}

#[test]
#[ignore = "serial Vulkan0 controlled duty-cycle probe; no driver/power settings are changed"]
fn decode_duty_cycle_gpu_probe() -> Result<()> {
    decode_duty_cycle_probe(false)
}

#[test]
#[ignore = "serial Vulkan0 predictive wake probe; no driver or timer settings are changed"]
fn decode_predictive_wake_gpu_probe() -> Result<()> {
    decode_duty_cycle_probe(true)
}

fn decode_duty_cycle_probe(predictive: bool) -> Result<()> {
    let be_ = crate::VulkanBackend::new_on(0)?;
    let (input_width, output_width) = (4096usize, 8192usize);
    let bytes = input_width * output_width / 256 * 144;
    let mut packed = vec![0u8; bytes];
    for (i, b) in packed.chunks_exact_mut(144).enumerate() {
        b[0..2].copy_from_slice(&0x2800u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x2400u16.to_le_bytes());
        b[4..16].fill(0x21);
        for (j, v) in b[16..].iter_mut().enumerate() {
            *v = ((i * 7 + j * 13) % 256) as u8;
        }
    }
    let weights = (0..8)
        .map(|_| {
            let w = be_.alloc(bytes, BufferUsage::Weights)?;
            be_.upload(w.as_ref(), &packed)?;
            Ok(w)
        })
        .collect::<Result<Vec<_>>>()?;
    let x = be_.alloc(input_width * 4, BufferUsage::Activations)?;
    let y = be_.alloc(output_width * 4, BufferUsage::Activations)?;
    be_.upload(
        x.as_ref(),
        bytemuck::cast_slice(&vec![0.125f32; input_width]),
    )?;
    let device = &be_.shared.device;
    let pool = unsafe {
        device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )
    }
    .map_err(|e| crate::be(e.to_string()))?;
    let r = be_.recorder_persistent()?;
    r.timestamp_bookend(pool, true);
    for _ in 0..8 {
        for w in &weights {
            r.linear_native(
                infr_core::DType::Q4K,
                w.as_ref(),
                0,
                x.as_ref(),
                y.as_ref(),
                1,
                input_width,
                output_width,
            );
        }
    }
    r.timestamp_bookend(pool, false);
    let tape = r.finish_record()?;
    if predictive {
        let cell = be_.alloc(4, BufferUsage::Activations)?;
        be_.upload(cell.as_ref(), bytemuck::bytes_of(&1f32))?;
        let mut pulses = Vec::new();
        for dispatches in [1usize, 16, 128, 256, 320, 384, 512] {
            let r = be_.recorder_persistent()?;
            for _ in 0..dispatches {
                r.scale(cell.as_ref(), 1., 1);
            }
            pulses.push((dispatches, r.finish_record()?));
        }
        // Keep the main tape's idle window constant. Busy waiting here is only a test clock:
        // unlike Windows Sleep, it can place a sub-ms pulse without changing global timers.
        let wait_until = |deadline: std::time::Instant| {
            while std::time::Instant::now() < deadline {
                std::hint::spin_loop();
            }
        };
        for round in 0..4 {
            let mut cases = vec![(None, 0u64)];
            for pulse in 0..pulses.len() {
                for lead in [0, 250, 500, 1000, 2000, 4000, 6000] {
                    cases.push((Some(pulse), lead));
                }
            }
            if round % 2 == 1 {
                cases.reverse();
            }
            for (pulse, lead) in cases {
                let mut gpu = Vec::new();
                let mut wake = Vec::new();
                let mut late = Vec::new();
                for _ in 0..4 {
                    tape.replay()?;
                    let deadline =
                        std::time::Instant::now() + std::time::Duration::from_micros(6000);
                    if let Some(index) = pulse {
                        wait_until(deadline - std::time::Duration::from_micros(lead));
                        let start = std::time::Instant::now();
                        pulses[index].1.replay()?;
                        wake.push(start.elapsed().as_secs_f64() * 1e6);
                    }
                    wait_until(deadline);
                    late.push(deadline.elapsed().as_secs_f64() * 1e6);
                    tape.replay()?;
                    let mut ticks = [0u64; 2];
                    unsafe {
                        device.get_query_pool_results(
                            pool,
                            0,
                            &mut ticks,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        )
                    }
                    .map_err(|e| crate::be(e.to_string()))?;
                    gpu.push(
                        (ticks[1] - ticks[0]) as f64 * be_.shared.submit_timestamp_period_ns as f64
                            / 1000.,
                    );
                }
                println!("PREDICTIVE_WAKE round={round} dispatches={} lead_us={lead} gpu_us={} wake_host_us={} late_us={}",
                    pulse.map_or(0, |index| pulses[index].0), median(&gpu),
                    if wake.is_empty() { 0. } else { median(&wake) }, median(&late));
            }
        }
        let mut actual = [0f32];
        be_.download(cell.as_ref(), bytemuck::cast_slice_mut(&mut actual))?;
        assert_eq!(actual, [1.]);
        unsafe { device.destroy_query_pool(pool, None) };
        return Ok(());
    }
    let mut samples = [Vec::new(), Vec::new()];
    for arm in [0, 1, 1, 0, 0, 1, 1, 0] {
        for _ in 0..12 {
            if arm == 0 {
                std::thread::sleep(std::time::Duration::from_millis(6));
            } else {
                for _ in 0..3 {
                    tape.replay()?;
                }
            }
            tape.replay()?;
            let mut ticks = [0u64; 2];
            unsafe {
                device.get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| crate::be(e.to_string()))?;
            samples[arm].push(
                (ticks[1] - ticks[0]) as f64 * be_.shared.submit_timestamp_period_ns as f64 / 1000.,
            );
        }
    }
    println!(
        "DUTY_CYCLE same_tape=true working_weights_mib={} idle6ms_gpu_us={} continuous_gpu_us={}",
        bytes * 8 / (1 << 20),
        median(&samples[0]),
        median(&samples[1])
    );
    unsafe { device.destroy_query_pool(pool, None) };
    Ok(())
}

#[test]
#[ignore = "Vulkan0 isolated wake power/cadence probe, serial hardware qualification only"]
fn decode_wake_idle_power_probe() -> Result<()> {
    let get = |name: &str, default: u64| {
        std::env::var(name)
            .map(|v| v.parse::<u64>().unwrap())
            .unwrap_or(default)
    };
    let dispatches = get("MOE4ALL_WAKE_DISPATCHES", 320) as usize;
    let interval = std::time::Duration::from_micros(get("MOE4ALL_WAKE_INTERVAL_US", 8000));
    assert!(!interval.is_zero());
    let device = get("MOE4ALL_WAKE_DEVICE", 0) as usize;
    let be = crate::VulkanBackend::new_on(device)?;
    let mut pulse = crate::DecodeWake::new(&be, dispatches)?;
    println!("WAKE_POWER off_before");
    std::thread::sleep(std::time::Duration::from_secs(8));
    println!(
        "WAKE_POWER on dispatches={dispatches} interval_us={}",
        interval.as_micros()
    );
    let begin = std::time::Instant::now();
    let mut next = begin;
    let mut previous = None;
    let mut cadence = Vec::new();
    while begin.elapsed() < std::time::Duration::from_secs(10) {
        let start = std::time::Instant::now();
        if let Some(previous) = previous {
            cadence.push(start.duration_since(previous).as_secs_f64() * 1e6);
        }
        previous = Some(start);
        pulse.run(&be)?;
        next += interval;
        if next > std::time::Instant::now() {
            std::thread::sleep(next.saturating_duration_since(std::time::Instant::now()));
        } else {
            next = std::time::Instant::now();
        }
    }
    println!(
        "WAKE_POWER off_after mean_interval_us={} median_interval_us={}",
        cadence.iter().sum::<f64>() / cadence.len().max(1) as f64,
        median(&cadence)
    );
    std::thread::sleep(std::time::Duration::from_secs(8));
    Ok(())
}
