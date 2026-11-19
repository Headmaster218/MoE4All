//! Vision input support: mmproj GGUF parsing and image preprocessing for the
//! Qwen3-VL-style CLIP and DeepSeek41V towers (`general.architecture == "clip"`).
//!
//! Reference implementation: llama.cpp `tools/mtmd/clip.cpp` and `tools/mtmd/models/qwen3vl.cpp`.
//! Where this crate pins observable behavior (patch ordering, position-embedding interpolation),
//! the doc comment on the pinning item cites the reference.
//!
//! # Supported scope
//!
//! Vision support is NARROW and gated at every layer; anything outside this matrix fails with an
//! explicit error rather than silently degrading:
//!
//! * **Projector**: `qwen3vl_merger` or `deepseek41v`, using the same resource/execution owner.
//!   DeepSeek41V tower/span execution does not declare DeepSeek V4.1 language-model integration.
//! * **Deepstack**: `clip.is_deepstack_layers` must be ALL ZERO. Any nonzero entry bails at load
//!   because deepstack multi-layer feature injection into the trunk is not implemented.
//! * **Image inputs**: `data:` base64 URIs and bare base64 strings only
//!   ([`decode_image_input`]). Plain `http(s)://` URLs are NOT fetched — they bail with a clear
//!   error (a fetcher would add network and SSRF surface to the server).
//! * **Execution**: Vulkan only. The tower derives a client from the running LLM backend and
//!   admits native GGUF weights on demand. Weights are reused until the idle deadline (zero
//!   keeps them loaded); request-local plans and backend scratch have separate lifetimes.

mod config;
pub mod deepseek41;
mod engine;
mod heif;
mod preprocess;
mod residency;
mod resample;
mod weights;

#[cfg(test)]
mod reference;

pub use config::{ClipConfig, ProjectorKind};
pub use engine::{NativeVisionEngine, VisionEmbedding};
pub use preprocess::{
    decode_image_input, merge_major_pos, prepare_image_bytes, prepare_image_bytes_with_options,
    smart_resize, ImagePreprocessOptions, PreparedImage,
};
pub use weights::{BlockWeights, VisionWeights};
