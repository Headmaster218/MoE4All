//! Optional GPU-only Prefill waves. A complete expert is the unit of readiness;
//! all its token assignments retain the existing MMQ/activation/Down kernels.
use super::*;

pub(crate) const FLAGS: usize = 32;
pub(crate) const MAX_WAVES: usize = 16;

#[derive(Clone, Copy)]
pub(crate) struct Policy {
    pub min_experts: u32,
    pub tail_experts: u32,
    pub waves: usize,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            min_experts: 4,
            tail_experts: 8,
            waves: 8,
        }
    }
}

pub(crate) struct State {
    pub buffer: Arc<dyn Buffer>,
    pub policy: Policy,
}
impl State {
    pub(crate) fn new(be: &VulkanBackend, policy: Policy) -> Result<Arc<Self>> {
        if policy.min_experts == 0 || policy.waves == 0 || policy.waves > MAX_WAVES {
            return Err(crate::be("invalid Prefill stream policy"));
        }
        let buffer: Arc<dyn Buffer> = Arc::from(
            be.alloc_unified((64 + 512) * 4, crate::unified::UnifiedVramClass::LlmRuntime)?,
        );
        if buffer.device_addr().is_none() {
            return Err(crate::be("Prefill stream state requires BDA"));
        }
        Ok(Arc::new(Self { buffer, policy }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        self: &Arc<Self>,
        r: &Recorder<'_>,
        recording: Arc<crate::native_sdma::Recording>,
        entry: crate::native_sdma::Entry,
        jobs: &dyn Buffer,
        work: &dyn Buffer,
        directory: &dyn Buffer,
        spans: &dyn Buffer,
        bases: [u32; 3],
        experts: usize,
    ) -> Layer {
        // The small state is reused by consecutive layers. Retire conditional
        // readers as well as compute before resetting the preceding layer's flags.
        r.resident_stage_handoff_barrier();
        r.attach_native_recording(recording.clone());
        entry.prepare_progress(
            r,
            jobs,
            work,
            directory,
            spans,
            self.buffer.as_ref(),
            bases,
            experts,
            self.policy.waves,
        );
        // Prearm may select CU before Vulkan starts. The same recorded wave plan
        // then sees all weights ready after the normal independent-scope join.
        let k = r.kernel(
            "native_sdma_prefill_fallback",
            crate::gemm::native_sdma_prefill_fallback_spv(),
            4,
            8,
        );
        r.dispatch(
            k,
            &[
                Recorder::vkb(work),
                Recorder::vkb(jobs),
                Recorder::vkb(directory),
                Recorder::vkb(spans),
            ],
            0,
            bytemuck::bytes_of(&entry.flag()),
            {
                let requested = r.be.cfg().kernels.vulkan.decode_gpu_resident_copy_groups;
                if requested == 0 {
                    8
                } else {
                    requested.clamp(1, 8) as u32
                }
            },
        );
        Layer {
            state: self.clone(),
            recording,
            entry,
        }
    }
}

pub(crate) struct Layer {
    pub state: Arc<State>,
    pub recording: Arc<crate::native_sdma::Recording>,
    pub entry: crate::native_sdma::Entry,
}
impl Layer {
    pub(crate) fn collect(
        &self,
        r: &Recorder<'_>,
        work: &dyn Buffer,
        args: Option<&dyn Buffer>,
        wave: usize,
    ) {
        let p = self.state.policy;
        r.arena_stream_barrier();
        let k = r.kernel(
            "prefill_stream_collect",
            crate::gemm::prefill_stream_collect_spv(),
            0,
            64,
        );
        let pair = |a: u32, b: u32| u64::from(a) | (u64::from(b) << 32);
        let pc = [
            self.entry.control(),
            self.entry.flag(),
            self.state.buffer.device_addr().unwrap(),
            self.entry.timeout(&self.recording),
            work.device_addr().unwrap(),
            args.map(|b| {
                b.device_addr()
                    .expect("stream arguments were BDA-certified")
            })
            .unwrap_or(0),
            pair(wave as u32, p.min_experts),
            pair(p.tail_experts, p.waves as u32),
        ];
        r.dispatch(k, &[], 0, bytemuck::cast_slice(&pc), 1);
        r.arena_stream_barrier();
        if let Some(args) = args {
            let buffer = Recorder::vk_of(args);
            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer.buffer)
                .offset(buffer.sub_offset as u64)
                .size(args.len_bytes() as u64);
            unsafe {
                r.be.shared.device.cmd_pipeline_barrier(
                    r.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
            }
        }
    }
}

impl Recorder<'_> {
    pub(crate) fn prefill_progress_payload(
        &self,
        gpu: &crate::pager::PrefillGpu,
        bases: [u32; 3],
        experts: usize,
    ) -> Option<Layer> {
        let state = gpu.stream.as_ref()?;
        if self.conditional_active.get()
            || !gpu.native_sdma
            || !gpu.banks_mapped(bases, experts)
            || !self.native_copy_supported(&gpu.owner)
        {
            return None;
        }
        let recording = self.native_recording.borrow().as_ref()?.clone();
        let entry = recording.add_progress(512 * 3)?;
        self.native_entries.borrow_mut().insert((1, 0), entry);
        Some(state.prepare(
            self,
            recording,
            entry,
            gpu.jobs.as_ref(),
            gpu.work.as_ref(),
            gpu.directory.as_ref(),
            gpu.spans.as_ref(),
            bases,
            experts,
        ))
    }
}
