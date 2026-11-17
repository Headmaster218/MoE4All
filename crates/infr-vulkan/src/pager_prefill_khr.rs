//! GPU-generated KHR copy arguments. Queue/feature checks happen once at device setup.
use super::*;
use crate::unified::UnifiedVramClass;
use std::sync::Arc;
pub(crate) struct PrefillKhrCopy {
    args: Arc<dyn Buffer>,
    dummy: Arc<dyn Buffer>,
    parts: u32,
    capacity: u32,
}
impl PrefillKhrCopy {
    pub(crate) fn new(
        be_: &VulkanBackend,
        directory: &[u32],
        experts: usize,
    ) -> Result<Option<Self>> {
        if !be_.shared.shader_int64
            || !be_.shared.indirect_copy.as_ref().is_some_and(|d| {
                d.synchronization2
                    && d.supported_queues
                        .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
        {
            return Ok(None);
        }
        let parts = directory
            .chunks_exact(4)
            .map(|v| v[1])
            .max()
            .unwrap_or(1)
            .max(1);
        let Some(capacity) = parts
            .checked_mul(experts as u32)
            .and_then(|v| v.checked_mul(3))
        else {
            return Ok(None);
        };
        // Bound metadata, not model support: heavily fragmented imports retain the CU copier.
        if capacity > 65536 {
            return Ok(None);
        }
        let args =
            Arc::from(be_.alloc_unified(capacity as usize * 24, UnifiedVramClass::LlmRuntime)?);
        let dummy: Arc<dyn Buffer> = Arc::from(
            be_.alloc_unified((capacity as usize + 4) * 4, UnifiedVramClass::LlmRuntime)?,
        );
        be_.upload(dummy.as_ref(), &vec![0u8; (capacity as usize + 4) * 4])?;
        Ok(Some(Self {
            args,
            dummy,
            parts,
            capacity,
        }))
    }
    pub(crate) fn record(
        &self,
        r: &Recorder<'_>,
        work: &dyn Buffer,
        jobs: &dyn Buffer,
        directory: &dyn Buffer,
        spans: &dyn Buffer,
    ) {
        self.join(r); // retire earlier indirect readers before reusing the argument array
        let device = r.be.shared.indirect_copy.as_ref().expect("KHR capability");
        assert!(device.synchronization2);
        let k = r.kernel(
            "moe_prefill_khr_jobs",
            crate::gemm::prefill_khr_jobs_spv(),
            5,
            24,
        );
        let src = self.dummy.device_addr().unwrap();
        let dst = src + 16;
        let pc = [
            self.parts,
            self.capacity,
            src as u32,
            (src >> 32) as u32,
            dst as u32,
            (dst >> 32) as u32,
        ];
        r.dispatch(
            k,
            &[
                Recorder::vkb(work),
                Recorder::vkb(jobs),
                Recorder::vkb(directory),
                Recorder::vkb(spans),
                Recorder::vkb(self.args.as_ref()),
            ],
            1,
            bytemuck::cast_slice(&pc),
            self.capacity.div_ceil(256),
        );
        let copy = crate::indirect_copy::COPY_INDIRECT_STAGE_KHR | vk::PipelineStageFlags2::COPY;
        let memory = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(copy)
            .dst_access_mask(
                vk::AccessFlags2::INDIRECT_COMMAND_READ
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            );
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier2(
                r.cmd,
                &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&memory)),
            );
            device.record(
                r.cmd,
                self.args.device_addr().unwrap(),
                self.capacity,
                24,
                self.capacity as u64 * 24,
            );
        }
    }
    pub(crate) fn join(&self, r: &Recorder<'_>) {
        let memory = vk::MemoryBarrier2::default()
            .src_stage_mask(
                crate::indirect_copy::COPY_INDIRECT_STAGE_KHR | vk::PipelineStageFlags2::COPY,
            )
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier2(
                r.cmd,
                &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&memory)),
            );
        }
    }
}
