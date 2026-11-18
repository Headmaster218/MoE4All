//! Bounded, startup-only measurements for heterogeneous layer placement. No device names or
//! vendor-specific FLOP tables: measure the actual F16 Linear and upload/download paths.
use crate::{be, VulkanBackend};
use ash::vk;
use infr_core::{Backend, Bindings, BufferUsage, DType, Graph, Op, Result, TensorDesc};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct PlacementProbe {
    pub available_bytes: u64,
    pub f16_flops_per_second: f64,
    pub host_to_device_bytes_per_second: f64,
    pub device_to_host_bytes_per_second: f64,
    /// Verified imported-RAM read bandwidth using the ordinary bounded-CU copy shader.
    pub gpu_copy_bytes_per_second: Option<f64>,
    /// Startup upper bound; runtime imports may still decline and use CPU assistance.
    pub gpu_source_capacity_bytes: u64,
    /// Two measured small submission/completion edges, excluding bulk PCIe traffic.
    pub cpu_assist_fixed_seconds: f64,
}

fn median(mut samples: [f64; 3]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[1]
}

struct CopyQuery<'a>(&'a ash::Device, vk::QueryPool);

impl Drop for CopyQuery<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_query_pool(self.1, None) }
    }
}

impl CopyQuery<'_> {
    fn seconds(&self, bits: u32, period_ns: f32) -> Result<f64> {
        let mut ticks = [0u64; 2];
        unsafe {
            self.0.get_query_pool_results(
                self.1,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| be(format!("placement copy timestamp readback: {e}")))?;
        let delta = ticks[1].wrapping_sub(ticks[0]);
        let delta = if bits < 64 {
            delta & ((1u64 << bits) - 1)
        } else {
            delta
        };
        Ok((delta as f64 * period_ns as f64 * 1e-9).max(1e-9))
    }
}

impl VulkanBackend {
    fn placement_gpu_copy(&self, bytes: usize) -> Result<(Option<f64>, u64)> {
        if !self.cfg().kernels.vulkan.decode_gpu_resident
            || self.cfg().kernels.vulkan.decode_gpu_resident_copy == Some(false)
            || !self.cfg().kernels.vulkan.decode_gpu_resident_hit_first
            || !self
                .cfg()
                .kernels
                .vulkan
                .decode_gpu_resident_immutable_predicates
            || self
                .cfg()
                .kernels
                .vulkan
                .decode_gpu_resident_indirect_predicates
            || self.cfg().kernels.vulkan.cpu_miss_threads != 0
            || self.cfg().paging.expert_prefetch
            || self.cfg().spec.mtp
            || !self.shared.caps.buffer_device_address
            || self.shared.conditional_rendering.is_none()
            || self.shared.max_compute_workgroup_invocations < 256
            || self.shared.max_compute_workgroup_size_x < 256
        {
            return Ok((None, 0));
        }
        let source = infr_core::hostpager::AlignedHostBuffer::new(bytes)?;
        let expected = vec![0xa5u8; bytes];
        // This source is private to the bounded startup probe and retained through every replay.
        unsafe { source.copy_from_slice(0, &expected) };
        let transfer_plan = self.build_session_transfer_plan(vec![(source.clone(), bytes)]);
        let slice = unsafe { std::slice::from_raw_parts(source.as_ptr(), bytes) };
        let Some((imported, src_address)) = transfer_plan.imported_device_source(slice) else {
            return Ok((None, 0));
        };
        // Ordinary activation buffers deliberately omit BDA; this shader needs a BDA target.
        let dst = self.alloc(bytes, BufferUsage::KvCache)?;
        let dst_address = dst
            .device_addr()
            .ok_or_else(|| be("placement copy needs BDA"))?;
        let journal = self.alloc(
            crate::recorder::RESIDENT_JOURNAL_BYTES,
            BufferUsage::Staging,
        )?;
        let mut words = vec![0u32; crate::recorder::RESIDENT_JOURNAL_WORDS];
        words[crate::recorder::RESIDENT_JOURNAL_JOB_COUNT_WORD] = 1;
        words[crate::recorder::RESIDENT_JOURNAL_STATUS_WORD] = 4;
        self.upload(journal.as_ref(), bytemuck::cast_slice(&words))?;
        let mut jobs = vec![0u32; infr_core::backend::MAX_DECODE_ROWS * 16 * 3 * 8];
        jobs[..5].copy_from_slice(&[
            src_address as u32,
            (src_address >> 32) as u32,
            dst_address as u32,
            (dst_address >> 32) as u32,
            bytes as u32,
        ]);
        let job_buffer = self.alloc(jobs.len() * 4, BufferUsage::Staging)?;
        self.upload(job_buffer.as_ref(), bytemuck::cast_slice(&jobs))?;
        let query = if self.shared.submit_timestamp_valid_bits > 0 {
            Some(CopyQuery(
                &self.shared.device,
                unsafe {
                    self.shared.device.create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(2),
                        None,
                    )
                }
                .map_err(|e| be(format!("placement copy timestamp pool: {e}")))?,
            ))
        } else {
            None
        };
        let command = self.recorder_persistent()?;
        if let Some(query) = &query {
            command.timestamp_bookend(query.1, true);
        }
        command.placement_copy_payload(journal.as_ref(), job_buffer.as_ref());
        if let Some(query) = &query {
            command.timestamp_bookend(query.1, false);
        }
        let command = command.finish_record()?;
        command.replay()?;
        let mut times = [0.; 3];
        for time in &mut times {
            let started = Instant::now();
            command.replay()?;
            // The production owner records this inline: do not charge a host submit/fence to
            // every GPU-serviced miss. Host completion latency is measured separately below.
            *time = match &query {
                Some(query) => query.seconds(
                    self.shared.submit_timestamp_valid_bits,
                    self.shared.submit_timestamp_period_ns,
                )?,
                None => started.elapsed().as_secs_f64().max(1e-9),
            };
        }
        let mut actual = vec![0u8; bytes];
        self.download(dst.as_ref(), &mut actual)?;
        if actual != expected {
            return Err(be("placement GPU self-copy failed byte verification"));
        }
        let props = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        let capacity = props.memory_heaps[..props.memory_heap_count as usize]
            .iter()
            .filter(|heap| !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max()
            .unwrap_or(0)
            .min(
                self.shared
                    .host_dma_import_limit
                    .map_or(u64::MAX, |n| n as u64),
            );
        drop(command);
        drop(imported);
        Ok((Some(bytes as f64 / median(times)), capacity))
    }

    fn placement_matrix_seconds(
        &self,
        plan: &dyn infr_core::Plan,
        bindings: &Bindings<'_>,
    ) -> Result<f64> {
        let bits = self.shared.submit_timestamp_valid_bits;
        if bits == 0 {
            let start = Instant::now();
            self.execute(plan, bindings)?;
            tracing::debug!("placement probe uses host timing: queue has no timestamps");
            return Ok(start.elapsed().as_secs_f64().max(1e-9));
        }
        struct Query<'a>(&'a ash::Device, vk::QueryPool);
        impl Drop for Query<'_> {
            fn drop(&mut self) {
                unsafe { self.0.destroy_query_pool(self.1, None) }
            }
        }
        let device = &self.shared.device;
        let query = Query(
            device,
            unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
            }
            .map_err(|e| be(format!("placement timestamp pool: {e}")))?,
        );
        let prefix = self.recorder_persistent()?;
        prefix.timestamp_bookend(query.1, true);
        let prefix = prefix.finish_record()?;
        let suffix = self.recorder_persistent()?;
        suffix.timestamp_bookend(query.1, false);
        let suffix = suffix.finish_record()?;
        crate::execution_edges::run(
            &self.shared,
            Some(prefix.edge_command()),
            Some(suffix.edge_command()),
            || self.execute(plan, bindings),
        )?;
        let mut ticks = [0u64; 2];
        unsafe {
            device.get_query_pool_results(
                query.1,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| be(format!("placement timestamp readback: {e}")))?;
        let delta = ticks[1].wrapping_sub(ticks[0]);
        let delta = if bits < 64 {
            delta & ((1u64 << bits) - 1)
        } else {
            delta
        };
        Ok((delta as f64 * self.shared.submit_timestamp_period_ns as f64 * 1e-9).max(1e-9))
    }
    /// Call before model weights load on the runtime-owned startup backend. Temporary probe
    /// allocations retire before return; the device context is retained for model execution.
    /// The available figure follows the same configured guard as real allocations.
    pub fn probe_pipeline_placement(&self) -> Result<PlacementProbe> {
        self.probe_pipeline_placement_impl(false)
    }

    /// Expert-source qualification for MoE placement, including ordinary automatic cuts.
    pub fn probe_pipeline_placement_experts(&self) -> Result<PlacementProbe> {
        self.probe_pipeline_placement_impl(true)
    }

    fn probe_pipeline_placement_impl(&self, expert_transport: bool) -> Result<PlacementProbe> {
        let available_bytes = self.alloc_room();
        if available_bytes < 32 * 1024 * 1024 {
            return Err(be("automatic layer placement needs 32 MiB of probe room"));
        }
        // A tiny matrix mostly measures launch/clock-ramp behaviour. Use a large
        // GEMM when room permits, retaining the bounded shape on small budgets.
        let (m, k, n) = if available_bytes >= 256 * 1024 * 1024 && self.shared.caps.f16_coopmat() {
            (1024usize, 4096usize, 4096usize)
        } else if available_bytes >= 128 * 1024 * 1024 {
            (1024usize, 2048usize, 2048usize)
        } else {
            (256usize, 512usize, 512usize)
        };
        // Own the temporary weight reservation alongside its actual geometry. Roll back after
        // all views/recordings drop, including errors; never discard the caller's workspace.
        let _weight_batch = self.begin_weight_allocation_batch(&[n * k * 2])?;
        let mut graph = Graph::new();
        let x = graph.input(TensorDesc::new(vec![m * k], DType::F32));
        let w = graph.weight(TensorDesc::new(vec![n * k], DType::F16));
        let y = graph.output(TensorDesc::new(vec![m * n], DType::F32));
        graph.push(Op::Linear {
            x,
            weight: w,
            dst: y,
            m: m as u32,
            in_f: k as u32,
            out_f: n as u32,
            w_off: 0,
        });
        let xb = self.alloc(m * k * 4, BufferUsage::Activations)?;
        let wb = self.alloc(n * k * 2, BufferUsage::Weights)?;
        // Time device-local matrix output. A host-visible readback target would fold PCIe
        // writes into the supposed compute rate; verification downloads happen after timing.
        let yb = self.alloc(m * n * 4, BufferUsage::Activations)?;
        self.upload(xb.as_ref(), bytemuck::cast_slice(&vec![0.03125f32; m * k]))?;
        self.upload(
            wb.as_ref(),
            bytemuck::cast_slice(&vec![half::f16::from_f32(0.015625).to_bits(); n * k]),
        )?;
        let mut bindings = Bindings::new();
        bindings.bind(x, xb.as_ref());
        bindings.bind(w, wb.as_ref());
        bindings.bind(y, yb.as_ref());
        let plan = self.compile(&graph)?;
        // Keep several GEMMs back-to-back on the GPU. Re-entering execute for
        // every small sample leaves clock-ramp-sensitive CPU gaps in the probe.
        // The direct recorder is the same F16 GEMM used by the ordinary lowering.
        let query = if self.shared.caps.f16_coopmat() && self.shared.submit_timestamp_valid_bits > 0
        {
            Some(CopyQuery(&self.shared.device, unsafe {
                self.shared
                    .device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(2),
                        None,
                    )
                    .map_err(|e| be(format!("F16 placement timestamp pool: {e}")))?
            }))
        } else {
            None
        };
        let tape = if self.shared.caps.f16_coopmat() {
            let rec = self.recorder_persistent()?;
            if let Some(q) = &query {
                rec.timestamp_bookend(q.1, true);
            }
            for _ in 0..8 {
                rec.matmul_proj(xb.as_ref(), wb.as_ref(), yb.as_ref(), m, k, n);
            }
            if let Some(q) = &query {
                rec.timestamp_bookend(q.1, false);
            }
            Some(rec.finish_record()?)
        } else {
            None
        };
        let repeats = if tape.is_some() { 8 } else { 1 };
        let run = || -> Result<f64> {
            if let Some(tape) = &tape {
                let clock = Instant::now();
                tape.replay()?;
                query.as_ref().map_or_else(
                    || Ok(clock.elapsed().as_secs_f64()),
                    |q| {
                        q.seconds(
                            self.shared.submit_timestamp_valid_bits,
                            self.shared.submit_timestamp_period_ns,
                        )
                    },
                )
            } else {
                self.placement_matrix_seconds(plan.as_ref(), &bindings)
            }
        };
        // First-use lowering/pipeline creation is not GPU warmup. Complete it
        // separately, then run the same sizeable workload repeatedly.
        run()?;
        for _ in 0..4 {
            run()?;
        }
        let mut seconds = [0.; 12];
        for sample in &mut seconds {
            *sample = run()?;
        }
        let mut tail = seconds[6..].to_vec();
        tail.sort_by(f64::total_cmp);
        let operations = 2.0 * m as f64 * n as f64 * k as f64 * repeats as f64;
        let f16_flops_per_second = operations / ((tail[2] + tail[3]) * 0.5);
        tracing::info!(m, k, n, repeats,
            sample_gflops = ?seconds.map(|s| operations / s / 1e9),
            tail_gflops = f16_flops_per_second / 1e9,
            "continuous F16 placement probe; first-use excluded, last six samples used");
        #[cfg(test)]
        println!(
            "F16_CONTINUOUS m={m} k={k} n={n} repeats={repeats} samples_gflops={:?} tail_gflops={}",
            seconds.map(|s| operations / s / 1e9),
            f16_flops_per_second / 1e9
        );
        let mut check = vec![0f32; m * n];
        self.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut check))?;
        let expected = k as f32 * 0.03125 * 0.015625;
        if check
            .iter()
            .any(|value| !value.is_finite() || (*value - expected).abs() > 0.01)
        {
            return Err(be("F16 placement probe produced an invalid matrix result"));
        }
        let bytes = (available_bytes / 16).min(16 * 1024 * 1024) as usize;
        let transfer = self.alloc(bytes, BufferUsage::Activations)?;
        let host = self.alloc(bytes, BufferUsage::HostWeights)?;
        let source = vec![0x5au8; bytes];
        let mut output = vec![0u8; bytes];
        self.upload(host.as_ref(), &source)?;
        let up = self.recorder_persistent()?;
        up.copy(host.as_ref(), 0, transfer.as_ref(), 0, bytes);
        let up = up.finish_record()?;
        let down = self.recorder_persistent()?;
        down.copy(transfer.as_ref(), 0, host.as_ref(), 0, bytes);
        let down = down.finish_record()?;
        up.replay()?;
        down.replay()?;
        let mut upload = [0.; 3];
        let mut download = [0.; 3];
        for (u, d) in upload.iter_mut().zip(&mut download) {
            let started = Instant::now();
            up.replay()?;
            *u = started.elapsed().as_secs_f64().max(1e-9);
            let started = Instant::now();
            down.replay()?;
            *d = started.elapsed().as_secs_f64().max(1e-9);
        }
        self.download(transfer.as_ref(), &mut output)?;
        if output != source {
            return Err(be("placement upload probe failed byte verification"));
        }
        // Clear the host destination first: a skipped/no-op copy must not pass by observing
        // the original source bytes. All verification is outside the timed samples.
        output.fill(0);
        self.upload(host.as_ref(), &output)?;
        down.replay()?;
        self.download(host.as_ref(), &mut output)?;
        if output != source {
            return Err(be("placement transfer probe failed byte verification"));
        }
        let upload_bandwidth = bytes as f64 / median(upload);
        if !expert_transport {
            return Ok(PlacementProbe {
                available_bytes,
                f16_flops_per_second,
                host_to_device_bytes_per_second: upload_bandwidth,
                device_to_host_bytes_per_second: bytes as f64 / median(download),
                gpu_copy_bytes_per_second: None,
                gpu_source_capacity_bytes: 0,
                cpu_assist_fixed_seconds: 0.,
            });
        }
        let small = self.recorder_persistent()?;
        small.copy(host.as_ref(), 0, transfer.as_ref(), 0, 4);
        let small = small.finish_record()?;
        small.replay()?;
        let mut small_times = [0.; 3];
        for time in &mut small_times {
            let started = Instant::now();
            small.replay()?;
            *time = started.elapsed().as_secs_f64();
        }
        let cpu_assist_fixed_seconds = 2. * median(small_times);
        let (gpu_copy_bytes_per_second, gpu_source_capacity_bytes) =
            self.placement_gpu_copy(bytes.min(1024 * 1024))?;
        // Repeated small imported reads can be cached on some devices. Planning must never
        // assume that cold expert misses exceed the independently measured bulk PCIe rate.
        Ok(PlacementProbe {
            available_bytes,
            f16_flops_per_second,
            host_to_device_bytes_per_second: upload_bandwidth,
            device_to_host_bytes_per_second: bytes as f64 / median(download),
            gpu_copy_bytes_per_second: gpu_copy_bytes_per_second.map(|b| b.min(upload_bandwidth)),
            gpu_source_capacity_bytes,
            cpu_assist_fixed_seconds,
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "explicit idle GPU; repeated large F16 matrix with numerical checks"]
    fn placement_large_matrix_continuous() {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
        let backend = crate::VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        for repeat in 0..2 {
            let profile = backend.probe_pipeline_placement().unwrap();
            println!("F16_PROFILE repeat={repeat} profile={profile:?}");
        }
    }
    #[test]
    #[ignore = "requires Vulkan0; startup matrix and transfer probe"]
    fn placement_measurements_are_finite_and_verified() {
        let backend = crate::VulkanBackend::new_on(0).unwrap();
        use infr_core::{Backend, BufferUsage};
        let sentinel = backend.alloc(64, BufferUsage::Weights).unwrap();
        backend.upload(sentinel.as_ref(), &[17u8; 64]).unwrap();
        let before = backend.resident_weight_allocation_stats();
        let profile = backend.probe_pipeline_placement_experts().unwrap();
        assert_eq!(backend.resident_weight_allocation_stats(), before);
        // Refitting a context must not retain another probe weight slab or invalidate old data.
        backend.probe_pipeline_placement().unwrap();
        assert_eq!(backend.resident_weight_allocation_stats(), before);
        let mut bytes = [0u8; 64];
        backend.download(sentinel.as_ref(), &mut bytes).unwrap();
        assert_eq!(bytes, [17; 64]);
        assert!(profile.available_bytes > 0);
        assert!([
            profile.f16_flops_per_second,
            profile.host_to_device_bytes_per_second,
            profile.device_to_host_bytes_per_second
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.));
        println!("PLACEMENT_PROBE {profile:?}");
    }
}
