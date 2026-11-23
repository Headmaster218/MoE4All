//! Persistent session over an explicitly selected compute backend. The ordinary
//! model graph, tokenization, state handling and sampling remain shared.
use super::*;
use infr_core::{Backend, BufferUsage};

pub struct BackendSession {
    backend: Box<dyn Backend>,
    state: Option<crate::seam::SeamKv>,
    max_ctx: usize,
}
impl BackendSession {
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn device_name(&self) -> &str {
        self.backend.name()
    }
    pub fn reset(&mut self) {
        if let Some(state) = self.state.as_mut() {
            state.reset();
        }
    }
    pub fn expert_source_stats(&self) -> Option<infr_core::routed_experts::ExpertStoreStats> {
        self.backend.expert_source_stats()
    }
}
impl SeamModel {
    pub fn backend_session(
        &self,
        backend: Box<dyn Backend>,
        max_ctx: usize,
    ) -> Result<BackendSession> {
        anyhow::ensure!(max_ctx > 1, "backend context must exceed one token");
        if self.cfg.moe.is_some() && backend.accepts_expert_sources() {
            use infr_core::{
                blockio::{BlockExtent, FileBlockIo},
                routed_experts::{ExpertSource, ExpertStore},
            };
            let mut sources = Vec::new();
            let mut fixed = 0u64;
            let mut largest_layer = std::collections::HashMap::<String, u64>::new();
            for tensor in self.gguf.tensors() {
                if ExpertSource::is_routed(&tensor.name) {
                    anyhow::ensure!(
                        tensor.shape.len() == 3,
                        "routed expert tensor must have three dimensions: {}",
                        tensor.name
                    );
                    let layer = tensor.name.split('.').take(2).collect::<Vec<_>>().join(".");
                    *largest_layer.entry(layer).or_default() += tensor.nbytes as u64;
                    sources.push(ExpertSource {
                        name: tensor.name.clone(),
                        dtype: tensor.dtype,
                        input: tensor.shape[0],
                        output: tensor.shape[1],
                        experts: tensor.shape[2],
                        extents: vec![BlockExtent {
                            offset: tensor.offset,
                            len: tensor.nbytes,
                        }],
                    });
                } else {
                    fixed = fixed.saturating_add(tensor.nbytes as u64);
                }
            }
            let total = infr_core::hostmem::total_bytes();
            let payload = sources.iter().map(|s| s.bytes() as u64).sum::<u64>();
            // Fixed weights may coexist briefly as upload bytes + native layout.
            // One layer's selected experts has the same bounded overlap. KV is F16
            // on both native attention paths; recurrent-state space is also covered.
            let kv = self.cfg.n_layer as u64
                * max_ctx as u64
                * self.cfg.n_kv as u64
                * self.cfg.head_dim as u64
                * 4;
            let reserve = fixed.saturating_mul(2).saturating_add(kv).saturating_add(
                largest_layer
                    .values()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .saturating_mul(2),
            );
            let request = infr_core::hostmem::RamRequest::from_config(
                self.ecfg
                    .device
                    .ram_budget
                    .map(|s| s.resolve(total.unwrap_or(0))),
                self.ecfg.paging.dram.map(|s| s.resolve(total.unwrap_or(0))),
                self.ecfg.paging.dram_bypass,
            );
            // This is a separate host arena, not an imported alias of the device
            // arena. Charge native working storage above even on UMA; setting
            // the alias flag would incorrectly disable this bounded supply tier.
            let plan = infr_core::hostmem::streaming_arena_plan_for_snapshot(
                self.ecfg.device.auto_profile,
                request,
                infr_core::hostmem::available_bytes().map(|n| n.saturating_sub(reserve)),
                total,
                infr_core::hostmem::process_resident_bytes().map(|n| n.saturating_add(reserve)),
                false,
                payload,
            );
            let budget = match plan {
                infr_core::hostmem::ArenaPlan::Take(n) => n.min(payload),
                _ => 0,
            };
            let io = std::sync::Arc::new(FileBlockIo::open_shards(&self.gguf.shards())?);
            let store = ExpertStore::new(sources, io, budget)?;
            tracing::info!(
                payload_bytes = payload,
                cache_bytes = store.stats().cache_bytes,
                "common routed-expert source ready; bounded device uploads, no whole-bank materialization"
            );
            backend.set_expert_sources(store)?;
        }
        Ok(BackendSession {
            backend,
            state: None,
            max_ctx,
        })
    }
    pub fn generate_backend_session(
        &self,
        session: &mut BackendSession,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let tokens = self.encode(prompt)?;
        let mut acc = Vec::new();
        let mut printed = 0;
        let (_, stats) = self.generate_backend_ids(session, &tokens, max_new, req, |id| {
            stream_token(&self.tokenizer, &mut acc, &mut printed, id, &mut on_piece)
        })?;
        Ok(stats)
    }
    pub fn generate_backend_ids(
        &self,
        session: &mut BackendSession,
        tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_id: impl FnMut(u32),
    ) -> Result<(Vec<u32>, crate::GenStats)> {
        self.generate_backend_ids_mode(session, tokens, max_new, req, on_id, false)
    }
    pub fn benchmark_backend_ids(
        &self,
        session: &mut BackendSession,
        tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<u32>, crate::GenStats)> {
        self.generate_backend_ids_mode(session, tokens, max_new, req, |_| {}, true)
    }
    fn generate_backend_ids_mode(
        &self,
        session: &mut BackendSession,
        tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_id: impl FnMut(u32),
        benchmark: bool,
    ) -> Result<(Vec<u32>, crate::GenStats)> {
        let be = session.backend.as_ref();
        let bind = crate::seam::BindWeight::new(move |name, bytes, dtype, _numel| {
            if let Some(buffer) = be.bind_expert_source(name).map_err(|e| anyhow!("{e}"))? {
                anyhow::ensure!(
                    buffer.len_bytes() == bytes.len(),
                    "expert source extent changed: {name}"
                );
                bytes.release_source_pages();
                return Ok((buffer, dtype));
            }
            let buffer = be
                .alloc(bytes.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(buffer.as_ref(), &bytes.materialize())
                .map_err(|e| anyhow!("{e}"))?;
            bytes.release_source_pages();
            Ok((buffer, dtype))
        });
        let mut bench_config;
        let config = if benchmark {
            bench_config = (*self.ecfg).clone();
            bench_config.sampling.ignore_eos = true;
            &bench_config
        } else {
            self.ecfg.as_ref()
        };
        crate::seam::generate_dense_backend(
            be,
            &bind,
            &self.gguf,
            &self.cfg,
            config,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
            max_new,
            on_id,
            &mut session.state,
            session.max_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            req,
            None,
            None,
        )
    }
}
