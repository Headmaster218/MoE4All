//! Header-only model-contract inspection; does not load weights into a compute backend.
use anyhow::{Context, Result};
use infr_core::WeightSource;
use infr_llama::deepseek41::Layout;
use std::collections::BTreeMap;

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("usage: deepseek41_inspect <GGUF shard>")?;
    let gguf = infr_gguf::Gguf::open(std::path::Path::new(&path))?;
    let layout = Layout::from_metadata(gguf.metadata())?;
    let checked = layout.validate_tensors(&gguf)?;
    let mut expert_formats = BTreeMap::<String, usize>::new();
    for tensor in gguf
        .tensors()
        .iter()
        .filter(|t| t.name.contains("_exps.weight"))
    {
        *expert_formats
            .entry(format!("{:?}", tensor.dtype))
            .or_default() += 1;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "architecture": "deepseek41", "runnable_inference": false,
            "inspection": "tensor headers and metadata only; not a numerical check",
            "tensor_count": gguf.tensors().len(), "selected_role_shapes_checked": checked,
            "target_layers": layout.layers.len(), "source_local_cuts": layout.source_local_cuts(),
            "expert_formats": expert_formats,
            "engram": layout.engram.as_ref().map(|e| serde_json::json!({
                "layers": e.layers, "heads_per_layer": e.heads_per_layer(),
                "head_dim": e.head_dim, "required_rows": e.required_rows(), "token_map_entries": e.token_map.len()
            })),
            "roles": layout.layers.iter().map(|r| serde_json::json!({
                "layer": r.layer, "compression_ratio": r.ratio,
                "kv_source": r.kv_source, "index_source": r.index_source,
                "candidate_source": r.candidate_source
            })).collect::<Vec<_>>()
        }))?
    );
    Ok(())
}
