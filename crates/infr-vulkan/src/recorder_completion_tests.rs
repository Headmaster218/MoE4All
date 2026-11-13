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
