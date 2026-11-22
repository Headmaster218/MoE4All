//! DeepSeek V4.1's model-specific metadata and weight-role contract.
//!
//! This module does not own execution, paging, kernel selection or scheduling. The shared
//! model builder consumes these facts to construct its V4.1 mathematical operations and state.
//! Parsing a layout alone does not verify inference correctness on a given backend.
//! Names follow the upstream-format ISTA GGUF, not the older experimental PR layout.

use anyhow::{anyhow, ensure, Context, Result};
use infr_core::loader::{Metadata, TensorInfo};
use infr_core::WeightSource;
use std::collections::HashMap;

pub const ARCH: &str = "deepseek41";

pub mod engram;

/// Load model facts into the shared configuration. This does not register execution support.
pub(crate) fn config(g: &infr_gguf::Gguf) -> Result<crate::Config> {
    let md = g.metadata();
    let layout = Layout::from_metadata(md)?;
    layout.validate_tensors(g)?;
    let n_layer = layout.layers.len();
    let n_embd = layout.n_embd;
    let n_ff = layout.n_ff;
    let f = |name: &str| -> Result<f32> {
        md.get(&key(name))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .with_context(|| format!("missing {}", key(name)))
    };
    let norm = f("attention.layer_norm_rms_epsilon")?;
    ensure!(norm.is_finite() && norm > 0.0, "invalid V4.1 norm epsilon");
    let clamp = |name: &str| -> Result<Vec<f32>> {
        let value = md
            .get(&key(name))
            .with_context(|| format!("missing {}", key(name)))?;
        let values = if let Some(a) = value.as_arr() {
            a.iter()
                .take(n_layer)
                .map(|v| v.as_f64().map(|f| f as f32).context("invalid clamp value"))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![value.as_f64().context("invalid clamp value")? as f32; n_layer]
        };
        ensure!(
            values.len() == n_layer && values.iter().all(|v| v.is_finite() && *v >= 0.0),
            "invalid V4.1 clamp geometry"
        );
        Ok(values)
    };
    let vocab = g
        .tensors()
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .context("missing token embedding")?
        .shape
        .get(1)
        .copied()
        .context("invalid token embedding")?;
    let eos = md
        .u64("tokenizer.ggml.eos_token_id")
        .context("missing EOS token")? as u32;
    let n_head = positive(md, "attention.head_count")?;
    let hd = layout.head_dim;
    let rd = positive(md, "rope.dimension_count")?;
    let theta = f("rope.freq_base")?;
    let window = positive(md, "attention.sliding_window")?;
    let moe = crate::MoeConfig {
        n_expert: layout.n_expert,
        n_used: layout.n_used,
        n_ff_exp: n_ff,
        scale: f("expert_weights_scale")?,
        gating: infr_core::graph::MoeGating::SqrtSoftplus,
        norm_w: match md.get(&key("expert_weights_norm")) {
            Some(infr_core::MetaValue::Bool(v)) => *v,
            _ => return Err(anyhow!("missing or invalid expert_weights_norm")),
        },
        weight_before: false,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    };
    ensure!(
        integer(md, "expert_gating_func")? == 4,
        "V4.1 requires sqrt-softplus routing"
    );
    let shared = integer(md, "expert_shared_count")?;
    let eps = f("hyper_connection.epsilon")?;
    let c = crate::Config {
        n_layer,
        n_head,
        n_kv: 1,
        n_embd,
        n_ff,
        n_ff_layers: vec![n_ff; n_layer],
        n_layer_kv_from_start: n_layer,
        head_dim: hd,
        rope_dim: rd,
        rope_theta: theta,
        rms_eps: norm,
        norm_eps: norm,
        vocab,
        eos,
        eos_ids: vec![eos],
        head_dim_swa: hd,
        n_kv_swa: 1,
        rope_dim_swa: rd,
        swa_window: window,
        swa_rope_theta: theta,
        deepseek4: true,
        compress_ratios: layout.layers.iter().map(|r| r.ratio).collect(),
        swiglu_clamp_exp: clamp("swiglu_clamp_exp")?,
        swiglu_clamp_shexp: clamp("swiglu_clamp_shexp")?,
        o_group_count: positive(md, "attention.output_group_count")?,
        o_lora_rank: positive(md, "attention.output_lora_rank")?,
        compress_rope_theta: f("attention.compress_rope_freq_base")?,
        hc_mult: layout.hc_mult,
        hc_sinkhorn_iters: positive(md, "hyper_connection.sinkhorn_iterations")?,
        hc_eps: eps,
        q_lora_rank: layout.q_rank,
        indexer_n_head: layout.index_heads,
        indexer_head_size: layout.index_dim,
        indexer_top_k: layout.index_top_k,
        moe: Some(moe),
        shexp_ff: shared
            .checked_mul(n_ff)
            .context("shared expert width overflow")?,
        expert_gating_func: 4,
        n_ctx_train: positive(md, "context_length")?,
        rope_scaling_yarn: md.str(&key("rope.scaling.type")) == Some("yarn"),
        rope_scaling_factor: f("rope.scaling.factor")?,
        rope_scaling_orig_ctx: positive(md, "rope.scaling.original_context_length")?,
        rope_yarn_beta_fast: f("rope.scaling.yarn_beta_fast")?,
        rope_yarn_beta_slow: f("rope.scaling.yarn_beta_slow")?,
        rope_attn_factor: 1.0,
        deepseek41: Some(std::sync::Arc::new(layout)),
        ..Default::default()
    };
    ensure!(
        c.shexp_ff > 0 && rd <= hd && hd == 512,
        "unsupported V4.1 geometry"
    );
    Ok(c)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRole {
    pub layer: usize,
    pub ratio: usize,
    /// Shared compressed cache only. Every layer still owns its separate raw SWA ring.
    pub kv_source: Option<usize>,
    /// Source of this layer's reused top-k result. Its keys belong to `kv_source`.
    pub index_source: Option<usize>,
    /// A later index source consumes candidates published here.
    pub candidate_source: Option<usize>,
}

impl LayerRole {
    pub fn writes_compressed_kv(&self) -> bool {
        self.kv_source == Some(self.layer)
    }

    pub fn runs_indexer(&self) -> bool {
        self.index_source == Some(self.layer)
    }
}

#[derive(Clone, Debug)]
pub struct CandidateLayout {
    pub source: usize,
    pub top_blocks: usize,
    pub block_size: usize,
}

#[derive(Clone, Debug)]
pub struct EngramLayout {
    pub layers: Vec<usize>,
    pub max_ngram: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub pad_token: usize,
    pub token_map: Vec<i32>,
    pub multipliers: Vec<u64>,
    /// Global row offsets in the one fused lookup tensor, across all Engram layers.
    pub offsets: Vec<u64>,
    pub buckets: Vec<u64>,
}

impl EngramLayout {
    pub fn heads_per_layer(&self) -> usize {
        (self.max_ngram - 1) * self.heads_per_ngram
    }

    pub fn required_rows(&self) -> u64 {
        self.offsets.last().unwrap() + self.buckets.last().unwrap()
    }

    fn parse(md: &Metadata, n_layer: usize) -> Result<Option<Self>> {
        ensure!(
            md.get(&key("engram.layer_ids")).is_none(),
            "legacy Engram layout is unsupported; expected deepseek41.ple.layers"
        );
        let layer_key = "ple.layers";
        if md.get(&key(layer_key)).is_none() {
            ensure!(
                md.get(&key("engram.token_map")).is_none(),
                "Engram token map without deepseek41.ple.layers"
            );
            return Ok(None);
        }
        let layers = source_layers(md, layer_key, n_layer)?;
        if layers.is_empty() {
            return Ok(None);
        }
        let max_ngram = positive(md, "ple.ngram_size")?;
        ensure!(max_ngram >= 2, "deepseek41.ple.ngram_size must be >= 2");
        let heads_per_ngram = positive(md, "ple.heads_per_ngram")?;
        let head_dim = positive(md, "embedding_length_per_layer_input")?;
        let columns = product(max_ngram - 1, heads_per_ngram)?;
        let total_columns = product(layers.len(), columns)?;
        let multipliers = uint_array(md, "ple.layer_multipliers")?;
        let offsets = uint_array(md, "ple.head_offsets")?;
        let buckets = uint_array(md, "ple.head_vocab_sizes")?;
        ensure!(
            multipliers.len() == product(layers.len(), max_ngram)?,
            "deepseek41.ple.layer_multipliers must contain one row per Engram layer"
        );
        ensure!(
            offsets.len() == total_columns && buckets.len() == total_columns,
            "deepseek41 Engram head arrays have inconsistent lengths"
        );
        let map_key = key("engram.token_map");
        let token_map: Vec<i32> = md
            .get(&map_key)
            .and_then(|v| v.as_arr())
            .with_context(|| format!("missing or invalid {map_key}"))?
            .iter()
            .map(|v| {
                let value = match v {
                    infr_core::MetaValue::I64(x) => *x,
                    _ => i64::try_from(v.as_u64().context("invalid Engram token-map entry")?)?,
                };
                ensure!(value >= -1, "invalid Engram token-map entry {value}");
                Ok(i32::try_from(value)?)
            })
            .collect::<Result<_>>()?;
        let pad_token = integer(md, "engram.pad_token_id")?;
        ensure!(
            pad_token < token_map.len() && token_map[pad_token] >= 0,
            "deepseek41.engram.pad_token_id must map to a live token"
        );
        let max_token = token_map.iter().copied().max().unwrap_or(0) as u64;
        ensure!(
            multipliers.iter().all(|m| m % 2 == 1
                && max_token
                    .checked_mul(*m)
                    .is_some_and(|p| p <= i64::MAX as u64)),
            "deepseek41 Engram multipliers must be odd and safe for signed int64 products"
        );
        let mut end = 0;
        for (&offset, &bucket) in offsets.iter().zip(&buckets) {
            ensure!(
                bucket >= 2 && offset >= end,
                "invalid or overlapping Engram bucket range"
            );
            end = offset
                .checked_add(bucket)
                .context("Engram bucket range overflow")?;
            ensure!(end <= i32::MAX as u64, "Engram row ids exceed signed int32");
        }
        Ok(Some(Self {
            layers,
            max_ngram,
            heads_per_ngram,
            head_dim,
            pad_token,
            token_map,
            multipliers,
            offsets,
            buckets,
        }))
    }
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub head_dim: usize,
    pub index_dim: usize,
    pub index_heads: usize,
    pub q_rank: usize,
    pub hc_mult: usize,
    pub index_top_k: usize,
    pub layers: Vec<LayerRole>,
    pub candidate: Option<CandidateLayout>,
    pub engram: Option<EngramLayout>,
}

impl Layout {
    pub fn from_metadata(md: &Metadata) -> Result<Self> {
        ensure!(
            md.str("general.architecture") == Some(ARCH),
            "expected deepseek41 metadata"
        );
        let n_layer = positive(md, "block_count")?;
        let ratios = uint_array(md, "attention.compress_ratios")?;
        // The published file appends three draft ratios. They are not target-model layers.
        ensure!(
            ratios.len() >= n_layer,
            "deepseek41 compression-ratio array is too short"
        );
        let kv = source_layers(md, "attention.kv_source_layers", n_layer)?;
        let index = source_layers(md, "attention.indexer.source_layers", n_layer)?;
        let mut kv_source = None;
        let mut index_source = None;
        let mut layers = Vec::with_capacity(n_layer);
        for (layer, &ratio) in ratios.iter().take(n_layer).enumerate() {
            ensure!(
                ratio <= 2,
                "deepseek41 layer {layer}: unsupported compression ratio {ratio}"
            );
            if kv.binary_search(&layer).is_ok() {
                kv_source = Some(layer);
            }
            if index.binary_search(&layer).is_ok() {
                index_source = Some(layer);
            }
            if ratio == 0 {
                ensure!(
                    !kv.contains(&layer) && !index.contains(&layer),
                    "deepseek41 source layer {layer} has compression ratio zero"
                );
                layers.push(LayerRole {
                    layer,
                    ratio: 0,
                    kv_source: None,
                    index_source: None,
                    candidate_source: None,
                });
                continue;
            }
            let k =
                kv_source.with_context(|| format!("layer {layer} has no compressed KV source"))?;
            let i = index_source.with_context(|| format!("layer {layer} has no index source"))?;
            ensure!(
                i >= k && ratios[k] == ratio && ratios[i] == ratio,
                "deepseek41 layer {layer} has inconsistent KV/index sources or ratios"
            );
            layers.push(LayerRole {
                layer,
                ratio: ratio as usize,
                kv_source: Some(k),
                index_source: Some(i),
                candidate_source: None,
            });
        }
        let candidate_key = key("attention.indexer.candidate_source_layer");
        let candidate_source = match md.get(&candidate_key) {
            None | Some(infr_core::MetaValue::I64(-1)) => None,
            Some(v) => Some(usize::try_from(
                v.as_u64().context("invalid candidate source layer")?,
            )?),
        };
        let candidate = if let Some(source) = candidate_source {
            ensure!(
                source < n_layer && layers[source].runs_indexer(),
                "deepseek41 candidate source must be an index source"
            );
            let top_blocks = positive(md, "attention.indexer.candidate_top_k_blocks")?;
            let block_size = positive(md, "attention.indexer.candidate_block_size")?;
            for role in layers.iter_mut().skip(source + 1) {
                if role.ratio != 0 {
                    ensure!(
                        role.ratio == ratios[source] as usize,
                        "deepseek41 candidate consumers must share the source ratio"
                    );
                    role.candidate_source = Some(source);
                }
            }
            Some(CandidateLayout {
                source,
                top_blocks,
                block_size,
            })
        } else {
            None
        };
        let n_expert = positive(md, "expert_count")?;
        let n_used = positive(md, "expert_used_count")?;
        ensure!(n_used <= n_expert, "deepseek41 top-k exceeds expert count");
        Ok(Self {
            n_embd: positive(md, "embedding_length")?,
            n_ff: positive(md, "expert_feed_forward_length")?,
            n_expert,
            n_used,
            head_dim: positive(md, "attention.key_length")?,
            index_dim: positive(md, "attention.indexer.key_length")?,
            index_heads: positive(md, "attention.indexer.head_count")?,
            q_rank: positive(md, "attention.q_lora_rank")?,
            hc_mult: positive(md, "hyper_connection.count")?,
            index_top_k: positive(md, "attention.indexer.top_k")?,
            layers,
            candidate,
            engram: EngramLayout::parse(md, n_layer)?,
        })
    }

    /// Dependency-local cut candidates, not a device-placement policy. HC boundary state
    /// still has to be transported; capacity and cost remain the shared planner's job.
    pub fn source_local_cuts(&self) -> Vec<usize> {
        (1..self.layers.len())
            .filter(|&cut| {
                self.layers[cut..].iter().all(|role| {
                    [role.kv_source, role.index_source, role.candidate_source]
                        .into_iter()
                        .flatten()
                        .all(|source| source >= cut)
                })
            })
            .collect()
    }

    /// A stage owns every source it reads; never transport shared KV or candidate state
    /// just to permit an arbitrary layer cut.
    pub fn span_is_source_local(&self, span: &std::ops::Range<usize>) -> bool {
        span.start < span.end
            && span.end <= self.layers.len()
            && self.layers[span.clone()].iter().all(|role| {
                [role.kv_source, role.index_source, role.candidate_source]
                    .into_iter()
                    .flatten()
                    .all(|source| span.contains(&source))
            })
    }

    /// Check source-dependent and fused weight roles without reading weight payloads.
    /// This is intentionally not a numerical or complete runnable-model validation.
    pub fn validate_tensors(&self, source: &impl WeightSource) -> Result<usize> {
        let tensors: HashMap<&str, &TensorInfo> = source
            .tensors()
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor))
            .collect();
        let mut checked = 0;
        let mut shape = |name: String, expected: &[usize]| -> Result<()> {
            let tensor = tensors
                .get(name.as_str())
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                tensor.shape == expected,
                "{name}: shape {:?}, expected {expected:?}",
                tensor.shape
            );
            checked += 1;
            Ok(())
        };
        for role in &self.layers {
            let l = role.layer;
            for bank in ["gate", "up"] {
                shape(
                    format!("blk.{l}.ffn_{bank}_exps.weight"),
                    &[self.n_embd, self.n_ff, self.n_expert],
                )?;
            }
            shape(
                format!("blk.{l}.ffn_down_exps.weight"),
                &[self.n_ff, self.n_embd, self.n_expert],
            )?;
            // Raw KV belongs to every layer, including consumers of compressed KV.
            shape(
                format!("blk.{l}.attn_kv.weight"),
                &[self.n_embd, self.head_dim],
            )?;
            let compressor = format!("blk.{l}.attn_compressor_kv.weight");
            let index_key = format!("blk.{l}.indexer.attn_k.weight");
            let query = format!("blk.{l}.indexer.attn_q_b.weight");
            ensure!(
                tensors.contains_key(compressor.as_str()) == role.writes_compressed_kv(),
                "layer {l}: compressor tensor disagrees with KV ownership"
            );
            ensure!(
                tensors.contains_key(index_key.as_str()) == role.writes_compressed_kv(),
                "layer {l}: index-key tensor disagrees with KV ownership"
            );
            ensure!(
                tensors.contains_key(query.as_str()) == role.runs_indexer(),
                "layer {l}: index-query tensor disagrees with index ownership"
            );
            if role.writes_compressed_kv() {
                shape(compressor, &[self.n_embd, self.head_dim])?;
                shape(
                    format!("blk.{l}.attn_compressor_norm.weight"),
                    &[self.head_dim],
                )?;
                if role.ratio > 1 {
                    shape(
                        format!("blk.{l}.attn_compressor_gate.weight"),
                        &[self.n_embd, self.head_dim],
                    )?;
                }
                shape(index_key, &[self.head_dim, self.index_dim])?;
                shape(format!("blk.{l}.indexer.k_norm.weight"), &[self.index_dim])?;
            }
            if role.runs_indexer() {
                shape(
                    query,
                    &[self.q_rank, product(self.index_heads, self.index_dim)?],
                )?;
                shape(
                    format!("blk.{l}.indexer.proj.weight"),
                    &[self.n_embd, self.index_heads],
                )?;
            }
        }
        if let Some(engram) = &self.engram {
            let lookup = tensors
                .get("per_layer_token_embd.weight")
                .context("missing fused Engram table")?;
            ensure!(
                lookup.shape.len() == 2
                    && lookup.shape[0] == engram.head_dim
                    && lookup.shape[1] as u64 >= engram.required_rows(),
                "invalid fused Engram table shape"
            );
            let input = product(engram.heads_per_layer(), engram.head_dim)?;
            let output = product(
                self.n_embd,
                self.hc_mult.checked_add(1).context("HC width overflow")?,
            )?;
            for &l in &engram.layers {
                shape(format!("blk.{l}.engram_kv.weight"), &[input, output])?;
                shape(
                    format!("blk.{l}.engram_gate.weight"),
                    &[self.n_embd, self.hc_mult],
                )?;
            }
            checked += 1;
        }
        Ok(checked)
    }
}

fn key(suffix: &str) -> String {
    format!("{ARCH}.{suffix}")
}

fn integer(md: &Metadata, suffix: &str) -> Result<usize> {
    let key = key(suffix);
    usize::try_from(
        md.u64(&key)
            .with_context(|| format!("missing or invalid {key}"))?,
    )
    .with_context(|| format!("{key} exceeds addressable size"))
}

fn positive(md: &Metadata, suffix: &str) -> Result<usize> {
    let value = integer(md, suffix)?;
    ensure!(value > 0, "{} must be positive", key(suffix));
    Ok(value)
}

fn uint_array(md: &Metadata, suffix: &str) -> Result<Vec<u64>> {
    let key = key(suffix);
    md.get(&key)
        .and_then(|v| v.as_arr())
        .with_context(|| format!("missing or invalid {key}"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .with_context(|| format!("invalid entry in {key}"))
        })
        .collect()
}

fn source_layers(md: &Metadata, suffix: &str, n_layer: usize) -> Result<Vec<usize>> {
    let layers: Vec<usize> = uint_array(md, suffix)?
        .into_iter()
        .map(|v| usize::try_from(v).map_err(Into::into))
        .collect::<Result<_>>()?;
    ensure!(
        layers.iter().all(|&l| l < n_layer) && layers.windows(2).all(|w| w[0] < w[1]),
        "{} must be strictly increasing and inside the target layer range",
        key(suffix)
    );
    Ok(layers)
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow!("deepseek41 shape/metadata size overflow"))
}

#[cfg(test)]
#[path = "deepseek41/tests.rs"]
mod tests;
