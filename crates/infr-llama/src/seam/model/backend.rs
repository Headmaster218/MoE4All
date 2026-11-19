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
}
impl SeamModel {
    pub fn backend_session(
        &self,
        backend: Box<dyn Backend>,
        max_ctx: usize,
    ) -> Result<BackendSession> {
        anyhow::ensure!(max_ctx > 1, "backend context must exceed one token");
        anyhow::ensure!(
            self.cfg.moe.is_none(),
            "initial generic resident session requires a dense model"
        );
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
        let bind = crate::seam::BindWeight::new(move |_name, bytes, dtype, _numel| {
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
