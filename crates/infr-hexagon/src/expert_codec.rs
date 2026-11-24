//! Backend layout adapter for the common BlockIo/HostPager expert supply.
//! No cache, replacement policy, model forward or device fallback lives here.
use super::*;
use infr_core::routed_experts::{ExpertCodec, ExpertEncoding, ExpertSource};
pub(super) const TILED: ExpertEncoding = ExpertEncoding::Prepared("hexagon-b12549-tiled-v1");
pub(super) struct NativeCodec {
    pub shared: Arc<Shared>,
}
impl NativeCodec {
    fn packed_size(&self, source: &ExpertSource) -> usize {
        let Ok(dtype) = native_dtype(source.dtype) else {
            return 0;
        };
        let (block, bytes) = infr_core::decode_spec::block_layout(source.dtype);
        if source.input > i64::MAX as usize || source.output > i64::MAX as usize {
            return 0;
        }
        let shared = &self.shared;
        let Ok(_gate) = shared.gate.lock() else {
            return 0;
        };
        unsafe {
            let buft = (shared.api.ggml_backend_get_default_buffer_type)(shared.backend);
            shared.api.packed_expert(
                buft,
                dtype,
                [source.input as i64, source.output as i64],
                (block, bytes),
                &[],
                &mut [],
            )
        }
    }
}
impl ExpertCodec for NativeCodec {
    fn encoding(&self, source: &ExpertSource) -> ExpertEncoding {
        if self.packed_size(source) > 0 {
            TILED
        } else {
            ExpertEncoding::Canonical
        }
    }
    fn encoded_bytes(&self, source: &ExpertSource) -> usize {
        let size = self.packed_size(source);
        if size == 0 {
            source.expert_bytes()
        } else {
            size
        }
    }
    fn encode(&self, source: &ExpertSource, raw: &[u8], dst: &mut [u8]) -> Result<()> {
        let dtype = native_dtype(source.dtype)?;
        let (block, bytes) = infr_core::decode_spec::block_layout(source.dtype);
        // Pure host repacking does not use the device or its submission gate.
        // Keep it outside that gate so an I/O worker cannot block NPU compute.
        let buft =
            unsafe { (self.shared.api.ggml_backend_get_default_buffer_type)(self.shared.backend) };
        let size = unsafe {
            self.shared.api.packed_expert(
                buft,
                dtype,
                [source.input as i64, source.output as i64],
                (block, bytes),
                raw,
                dst,
            )
        };
        if size != dst.len() || size == 0 {
            return Err(fail("native expert host preparation failed"));
        }
        Ok(())
    }
}
impl PersistentHexagonBackend {
    pub(super) fn upload_expert(
        &self,
        buffer: &dyn Buffer,
        bytes: &[u8],
        encoding: ExpertEncoding,
    ) -> Result<()> {
        if encoding == ExpertEncoding::Canonical {
            return self.upload(buffer, bytes);
        }
        if encoding != TILED {
            return Err(fail("unsupported prepared expert encoding"));
        }
        let b = self.own(buffer)?;
        let shared = &self.inner.shared;
        let _gate = shared
            .gate
            .lock()
            .map_err(|_| fail("native expert upload poisoned"))?;
        self.healthy()?;
        let mut data = b
            .data
            .lock()
            .map_err(|_| fail("native expert buffer poisoned"))?;
        if let Some(n) = &data.native {
            unsafe {
                (shared.api.ggml_backend_synchronize)(shared.backend);
                let buft = (shared.api.ggml_backend_get_default_buffer_type)(shared.backend);
                if !shared.api.write_packed(buft, n.tensor, bytes) {
                    return Err(fail("prepared expert upload geometry mismatch"));
                }
            }
        } else {
            data.pending = bytes.to_vec();
            data.pending_tiled = true;
        }
        b.revision.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
