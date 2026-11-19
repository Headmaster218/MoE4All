//! DeepSeek V4.1's model-specific metadata and weight-role contract.
//!
//! This module does not own execution, paging, kernel selection or scheduling. The shared
//! model builder will consume these facts when its V4.1 lowerings are implemented. Parsing
//! a layout deliberately does not add this architecture to the runnable-model registry.
//! Names follow the upstream-format ISTA GGUF, not the older experimental PR layout.

use anyhow::{anyhow, ensure, Context, Result};
use infr_core::loader::{Metadata, TensorInfo};
use infr_core::WeightSource;
use std::collections::HashMap;

pub const ARCH: &str = "deepseek41";

pub mod engram;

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
