//! Bulk Prefill uses the same GPU-owned linked residency map as ordinary Decode.
use super::gpu_copy::GpuCopySources;
use super::*;

pub(crate) struct PrefillGpuInput {
    input: GpuCopySources,
    seed: gpu_owner::OwnedSeed,
    owner: Option<Arc<GpuCopyBuffers>>,
    directory: Vec<u32>,
    spans: Vec<u32>,
    keepalive: Vec<Arc<dyn Buffer>>,
}
pub(crate) struct PrefillGpu {
    pub(crate) native_sdma: bool,
    pub(crate) stream: Option<Arc<crate::recorder::prefill_stream::State>>,
    pub(crate) continuation: Option<PrefillContinuation>,
    pub(crate) khr: Option<super::PrefillKhrCopy>,
    pub(crate) owner: Arc<GpuCopyBuffers>,
    pub(crate) directory: Arc<dyn Buffer>,
    pub(crate) spans: Arc<dyn Buffer>,
    pub(crate) work: Arc<dyn Buffer>,
    pub(crate) jobs: Arc<dyn Buffer>,
    pub(crate) log: Arc<dyn Buffer>,
    pub(crate) source_directory: Vec<u32>,
    _keepalive: Vec<Arc<dyn Buffer>>,
}
pub(crate) struct PrefillContinuation {
    pub(crate) control: Arc<dyn Buffer>,
    pub(crate) flags: Arc<dyn Buffer>,
    pub(crate) notices: Arc<dyn Buffer>,
}
impl MoePagerSession {
    pub(crate) fn prefill_gpu_capacity(&self) -> bool {
        // Bulk admission below uses fixed immutable source spans and retires victims in place.
        // Exclusive bounded RAM requires the linked RAM lookup and ordered return protocol;
        // never silently use this ordinary owner shader for that layout.
        if self.ram_vram_exclusive {
            return false;
        }
        let mut needs = BTreeMap::<(u32, usize), usize>::new();
        for (_, pool, s) in self.sources.values() {
            if s.stride_bytes == 0 {
                return false;
            }
            let experts = s.bank_bytes / s.stride_bytes;
            if !s.stride_bytes.is_multiple_of(16)
                || s.stride_bytes > u32::MAX as usize
                || experts == 0
                || experts > 512
                || s.host_chunk.is_none()
                || self.pools[*pool].host.is_some()
            {
                return false;
            }
            *needs.entry((s.layer_base, *pool)).or_default() += experts;
        }
        !needs.is_empty()
            && needs
                .iter()
                .all(|(&(_, p), &n)| self.pools[p].pager.enabled_slots() >= n)
    }
    pub(crate) fn prefill_gpu_input(&self) -> Result<Option<PrefillGpuInput>> {
        if !self.prefill_gpu_capacity() || !gpu_owner::linked_requested() {
            return Ok(None);
        }
        let Some(input) = self.gpu_copy_sources()? else {
            return Ok(None);
        };
        let seed = gpu_owner::seed(self, 0)?;
        let mut directory = vec![0u32; self.role_stride * 3 * 4];
        let mut spans = Vec::new();
        let mut keep = HashMap::new();
        for (_, pool, s) in self.sources.values() {
            for e in 0..s.bank_bytes / s.stride_bytes {
                let block = s.block_base as usize + e;
                let bytes = self.host_store[s.host_chunk.unwrap()]
                    .range(s.host_offset + e * s.stride_bytes, s.stride_bytes)
                    .ok_or_else(|| be("Prefill registered source missing"))?;
                let first = spans.len() / 4;
                let mut logical = 0usize;
                if let Some(ranges) = self.transfer_plan.imported_ranges(bytes) {
                    for range in ranges {
                        let address = range
                            .buffer
                            .device_addr()
                            .and_then(|a| a.checked_add(range.offset as u64))
                            .ok_or_else(|| be("Prefill imported source BDA missing"))?;
                        if range
                            .offset
                            .checked_add(range.len)
                            .is_none_or(|end| end > range.buffer.len_bytes())
                            || range.len == 0
                            || range.len > u32::MAX as usize
                            || logical
                                .checked_add(range.len)
                                .is_none_or(|end| end > s.stride_bytes)
                            || address.checked_add(range.len as u64).is_none()
                        {
                            return Err(be("Prefill imported span bounds"));
                        }
                        if (address | range.len as u64 | logical as u64) & 15 != 0 {
                            return Err(be("Prefill imported span alignment"));
                        }
                        spans.extend([
                            address as u32,
                            (address >> 32) as u32,
                            range.len as u32,
                            logical as u32,
                        ]);
                        logical += range.len;
                        keep.entry(Arc::as_ptr(&range.buffer) as *const () as usize)
                            .or_insert(range.buffer);
                    }
                    if logical != s.stride_bytes {
                        return Err(be("Prefill imported span coverage"));
                    }
                }
                directory[block * 4..block * 4 + 4].copy_from_slice(&[
                    first as u32,
                    (spans.len() / 4 - first) as u32,
                    s.stride_bytes as u32,
                    *pool as u32,
                ]);
            }
        }
        if spans.is_empty() {
            spans.resize(4, 0);
        }
        Ok(Some(PrefillGpuInput {
            input,
            seed,
            owner: self.gpu_decode_owner.clone(),
            directory,
            spans,
            keepalive: keep.into_values().collect(),
        }))
    }
}
impl PrefillGpu {
    /// Work and job tables are read by the CPU recovery service and by native SDMA's GPU
    /// packet producer. Mixed arenas must choose a coherent BDA shard explicitly; an ordinary
    /// Runtime allocation can otherwise fall back to a Readback buffer without a device address.
    pub(crate) fn metadata(
        be_: &VulkanBackend,
        bytes: usize,
        native_candidate: bool,
    ) -> Result<Arc<dyn Buffer>> {
        if native_candidate {
            if let Ok(buffer) = be_.alloc_unified_mapped_metadata(bytes) {
                return Ok(Arc::from(buffer));
            }
        }
        Ok(Arc::from(be_.alloc(bytes, BufferUsage::Readback)?))
    }

    pub(crate) fn new(be_: &VulkanBackend, input: PrefillGpuInput) -> Result<Option<Self>> {
        let owner = match input.owner {
            Some(v) => v,
            None => {
                let Some(v) = GpuCopyBuffers::new_owned(
                    be_,
                    input.input,
                    crate::recorder::RESIDENT_MAX_LAYERS,
                    input.seed,
                )?
                else {
                    return Ok(None);
                };
                v
            }
        };
        if !owner.linked_owner() {
            return Ok(None);
        }
        let alloc = |bytes| {
            be_.alloc_unified(bytes, UnifiedVramClass::LlmRuntime)
                .map(Arc::<dyn Buffer>::from)
        };
        let directory = alloc(input.directory.len() * 4)?;
        let spans = alloc(input.spans.len() * 4)?;
        let mixed = input
            .directory
            .chunks_exact(4)
            .any(|s| s[2] != 0 && s[1] == 0);
        let native_candidate = be_.cfg().paging.prefill_gpu_copy_mode
            == infr_core::config::PrefillCopyMode::Auto
            && owner.native_sdma.is_some()
            && !mixed
            && crate::native_sdma::span_certificate(&input.directory, &input.spans);
        let work = Self::metadata(be_, 32 * 4, native_candidate)?;
        let jobs = Self::metadata(be_, 512 * 3 * 32, native_candidate)?;
        let log = Arc::<dyn Buffer>::from(be_.alloc(
            crate::recorder::RESIDENT_MAX_LAYERS * 64,
            BufferUsage::Readback,
        )?);
        if ![&work, &jobs, &log]
            .iter()
            .map(|b| gpu_copy::coherent_metadata_mapping(b.as_ref()))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .all(|v| v)
        {
            return Ok(None);
        }
        let staging = gpu_copy::new_metadata_staging(
            be_,
            &[directory.as_ref(), spans.as_ref(), log.as_ref()],
        )?;
        gpu_copy::upload_metadata_batch(
            be_,
            staging.as_ref(),
            &[
                (directory.as_ref(), bytemuck::cast_slice(&input.directory)),
                (spans.as_ref(), bytemuck::cast_slice(&input.spans)),
                (log.as_ref(), &vec![0u8; log.len_bytes()]),
            ],
        )?;
        let native_sdma = native_candidate
            && [&work, &jobs, &directory, &spans]
                .iter()
                .all(|buffer| buffer.device_addr().is_some());
        tracing::debug!(native_sdma, mixed, "Hit-first Prefill transport admitted");
        let continuation = if mixed && be_.shared.conditional_rendering.is_some() {
            let control = Arc::<dyn Buffer>::from(be_.alloc(16, BufferUsage::Readback)?);
            let flags = alloc(crate::recorder::RESIDENT_MAX_LAYERS * 4)?;
            be_.upload(control.as_ref(), bytemuck::cast_slice(&[1u32, 0, 0, 0]))?;
            let notices = Arc::<dyn Buffer>::from(be_.alloc(
                crate::recorder::RESIDENT_MAX_LAYERS * 16,
                BufferUsage::Readback,
            )?);
            be_.upload(notices.as_ref(), &vec![0u8; notices.len_bytes()])?;
            if gpu_copy::coherent_metadata_mapping(control.as_ref())?
                && gpu_copy::coherent_metadata_mapping(notices.as_ref())?
            {
                Some(PrefillContinuation {
                    control,
                    flags,
                    notices,
                })
            } else {
                None
            }
        } else {
            None
        };
        let khr = if mixed {
            None
        } else {
            super::PrefillKhrCopy::new(be_, &input.directory, 512)?
        };
        let stream = if native_sdma
            && !mixed
            && be_.shared.conditional_rendering.is_some()
            && be_.cfg().paging.prefill_hit_first_stream
            && be_.cfg().paging.prefill_hit_first_full
            && be_.cfg().paging.prefill_upload_async
        {
            match crate::recorder::prefill_stream::State::new(be_, Default::default()) {
                Ok(state) => Some(state),
                Err(error) => {
                    tracing::debug!(%error, "Prefill waves unavailable; retaining whole-miss schedule");
                    None
                }
            }
        } else {
            None
        };
        Ok(Some(Self {
            stream,
            native_sdma,
            khr,
            continuation,
            owner,
            directory,
            spans,
            work,
            jobs,
            log,
            source_directory: input.directory,
            _keepalive: input.keepalive,
        }))
    }
    pub(crate) fn banks_mapped(&self, bases: [u32; 3], experts: usize) -> bool {
        bases.iter().all(|&base| {
            (0..experts).all(|e| {
                self.source_directory
                    .get((base as usize + e) * 4 + 1)
                    .is_some_and(|&n| n != 0)
            })
        })
    }
    pub(crate) fn read_words(&self, buffer: &dyn Buffer, n: usize) -> Result<Vec<u32>> {
        let vk = as_vk_buf(buffer)?;
        if n.checked_mul(4).is_none_or(|v| v > buffer.len_bytes()) {
            return Err(be("Prefill notice read exceeds buffer"));
        }
        let ptr = vk
            .mapped_ptr()
            .ok_or_else(|| be("Prefill notice is not mapped"))?;
        Ok((0..n)
            .map(|i| unsafe { ptr.add(i * 4).cast::<u32>().read_volatile() })
            .collect())
    }
    pub(crate) fn cpu_upload_plan(
        &self,
        session: &MoePagerSession,
        header: &[u32],
    ) -> Result<gpu_owner::OwnedUploadPlan> {
        if header.len() < 16 || header[0] != 1 || header[1] > 1536 {
            return Err(be("Invalid Prefill GPU notice"));
        }
        let words = self.read_words(self.jobs.as_ref(), header[1] as usize * 8)?;
        let mut cpu = Vec::new();
        for job in words.chunks_exact(8) {
            let block = job[5] as usize;
            if self.source_directory.get(block * 4 + 1) == Some(&0) {
                cpu.extend_from_slice(job);
            }
        }
        if cpu.len() / 8 != header[2] as usize {
            return Err(be("Prefill CPU notice job count mismatch"));
        }
        let generation = u64::from(header[10]) | (u64::from(header[11]) << 32);
        self.owner.plan_owned_upload_jobs(session, generation, &cpu)
    }
    pub(crate) fn validate_completed(&self, layers: usize) -> Result<()> {
        let words = self.read_words(self.log.as_ref(), layers * 16)?;
        for (i, row) in words.chunks_exact(16).enumerate() {
            if row[0] != 2 {
                return Err(be(format!(
                    "GPU Prefill residency failed at ordinal {i}: status {}",
                    row[0]
                )));
            }
            tracing::debug!(
                ordinal = i,
                selected_experts = row[1],
                hit_experts = row[2],
                miss_experts = row[3],
                assignments = row[4],
                hit_assignments = row[5],
                miss_assignments = row[6],
                copy_jobs = row[7],
                gpu_bytes = u64::from(row[8]) | (u64::from(row[9]) << 32),
                cpu_bytes = u64::from(row[10]) | (u64::from(row[11]) << 32),
                "Prefill actual routed residency and transfer"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "pager_prefill_gpu_tests.rs"]
mod tests;
