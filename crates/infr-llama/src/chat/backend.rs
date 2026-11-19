use super::ChatModel;
use crate::seam::model::BackendSession;
use crate::{GenStats, SeamModel};
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// A fixed backend with its own persistent weights and state. No backend change
/// or CPU compute fallback is performed when a request is running.
#[derive(Clone)]
pub struct BackendDenseChat {
    model: Arc<SeamModel>,
    session: Arc<Mutex<BackendSession>>,
}
impl BackendDenseChat {
    pub fn new(
        model: SeamModel,
        backend: Box<dyn infr_core::Backend>,
        context: usize,
    ) -> Result<Self> {
        let session = model.backend_session(backend, context)?;
        Ok(Self {
            model: Arc::new(model),
            session: Arc::new(Mutex::new(session)),
        })
    }
    pub fn prepare(&mut self) -> Result<()> {
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("backend session lock poisoned"))?;
        self.model
            .generate_backend_session(&mut session, "Hello", 1, None, |_| {})?;
        session.reset();
        Ok(())
    }
    pub fn model(&self) -> &SeamModel {
        &self.model
    }
    pub fn max_ctx(&self) -> usize {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .max_ctx()
    }
    pub fn reset(&self) {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
    }
    pub fn benchmark(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<GenStats> {
        let tokens = self.model.encode(prompt)?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("backend session lock poisoned"))?;
        Ok(self
            .model
            .benchmark_backend_ids(&mut session, &tokens, max_new, req)?
            .1)
    }
}
impl ChatModel for BackendDenseChat {
    fn reset_kv(&mut self) {
        self.reset();
    }
    fn warmup(&mut self) -> Result<()> {
        self.prepare()
    }
    fn render_model(&self) -> &SeamModel {
        &self.model
    }
    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("backend session lock poisoned"))?;
        self.model
            .generate_backend_session(&mut session, prompt, max_new, req, on_piece)
    }
}
