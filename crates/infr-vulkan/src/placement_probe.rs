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
}

fn median(mut samples: [f64; 3]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[1]
}

impl VulkanBackend {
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
    /// Call before model weights load, on a temporary backend that is dropped afterwards.
    /// The available figure follows the same configured guard as real allocations.
    pub fn probe_pipeline_placement(&self) -> Result<PlacementProbe> {
        let available_bytes = self.alloc_room();
        if available_bytes < 32 * 1024 * 1024 {
            return Err(be("automatic layer placement needs 32 MiB of probe room"));
        }
        let (m, k, n) = (256usize, 512usize, 512usize);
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
        let warmup = Instant::now();
        for _ in 0..64 {
            self.execute(plan.as_ref(), &bindings)?;
            if warmup.elapsed().as_millis() >= 25 {
                break;
            }
        }
        let mut seconds = [0.; 3];
        for sample in &mut seconds {
            *sample = self.placement_matrix_seconds(plan.as_ref(), &bindings)?;
        }
        let f16_flops_per_second = (2 * m * n * k) as f64 / median(seconds);
        let mut check = vec![0f32; m * n];
        self.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut check))?;
        if check
            .iter()
            .any(|value| !value.is_finite() || (*value - 0.25).abs() > 0.01)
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
        Ok(PlacementProbe {
            available_bytes,
            f16_flops_per_second,
            host_to_device_bytes_per_second: bytes as f64 / median(upload),
            device_to_host_bytes_per_second: bytes as f64 / median(download),
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires Vulkan0; startup matrix and transfer probe"]
    fn placement_measurements_are_finite_and_verified() {
        let backend = crate::VulkanBackend::new_on(0).unwrap();
        let profile = backend.probe_pipeline_placement().unwrap();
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
