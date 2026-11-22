use super::*;
use infr_core::MetaValue;

fn set(md: &mut Metadata, suffix: &str, value: u64) {
    md.kv.insert(key(suffix), MetaValue::U64(value));
}

fn array(md: &mut Metadata, suffix: &str, values: impl IntoIterator<Item = u64>) {
    md.kv.insert(
        key(suffix),
        MetaValue::Arr(values.into_iter().map(MetaValue::U64).collect()),
    );
}

fn metadata() -> Metadata {
    let mut md = Metadata::default();
    md.kv
        .insert("general.architecture".into(), MetaValue::Str(ARCH.into()));
    for (suffix, value) in [
        ("block_count", 40),
        ("embedding_length", 5120),
        ("expert_feed_forward_length", 2304),
        ("expert_count", 384),
        ("expert_used_count", 6),
        ("attention.key_length", 512),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.head_count", 32),
        ("attention.q_lora_rank", 1280),
        ("hyper_connection.count", 4),
        ("attention.indexer.top_k", 512),
        ("attention.indexer.candidate_source_layer", 20),
        ("attention.indexer.candidate_top_k_blocks", 2048),
        ("attention.indexer.candidate_block_size", 8),
    ] {
        set(&mut md, suffix, value);
    }
    array(
        &mut md,
        "attention.compress_ratios",
        (0..43).map(|l| match l {
            0..=1 | 40.. => 0,
            2..=19 => 2,
            _ => 1,
        }),
    );
    array(&mut md, "attention.kv_source_layers", [2, 8, 14, 20]);
    array(
        &mut md,
        "attention.indexer.source_layers",
        [2, 8, 14, 20, 24, 28, 32, 36],
    );
    md
}

fn engram_metadata() -> Metadata {
    let mut md = metadata();
    array(&mut md, "ple.layers", [1, 14]);
    set(&mut md, "ple.ngram_size", 4);
    set(&mut md, "ple.heads_per_ngram", 1);
    set(&mut md, "embedding_length_per_layer_input", 2);
    set(&mut md, "engram.pad_token_id", 2);
    array(&mut md, "engram.token_map", [0, 1, 2, 3]);
    array(
        &mut md,
        "ple.layer_multipliers",
        [1, 3, 5, 7, 9, 11, 13, 15],
    );
    array(&mut md, "ple.head_offsets", [0, 2, 5, 10, 17, 28]);
    array(&mut md, "ple.head_vocab_sizes", [2, 3, 5, 7, 11, 13]);
    md
}

#[test]
fn flash_sources_keep_raw_rings_and_ignore_draft_tail() {
    let layout = Layout::from_metadata(&metadata()).unwrap();
    assert_eq!(layout.layers.len(), 40);
    assert_eq!(
        layout
            .layers
            .iter()
            .filter(|l| l.writes_compressed_kv())
            .map(|l| l.layer)
            .collect::<Vec<_>>(),
        [2, 8, 14, 20]
    );
    assert_eq!(
        layout
            .layers
            .iter()
            .filter(|l| l.runs_indexer())
            .map(|l| l.layer)
            .collect::<Vec<_>>(),
        [2, 8, 14, 20, 24, 28, 32, 36]
    );
    assert_eq!(layout.layers[0].kv_source, None);
    assert_eq!(layout.layers[7].kv_source, Some(2));
    assert_eq!(layout.layers[25].kv_source, Some(20));
    assert_eq!(layout.layers[25].index_source, Some(24));
    assert_eq!(layout.layers[25].candidate_source, Some(20));
    assert!(!layout.layers[25].writes_compressed_kv());
    assert_eq!(layout.source_local_cuts(), [1, 2, 8, 14, 20]);
}

#[test]
fn source_lists_are_not_model_name_or_size_whitelists() {
    let mut md = metadata();
    set(&mut md, "block_count", 4);
    array(&mut md, "attention.compress_ratios", [0, 1, 1, 1]);
    array(&mut md, "attention.kv_source_layers", [1]);
    array(&mut md, "attention.indexer.source_layers", [1, 3]);
    md.kv.insert(
        key("attention.indexer.candidate_source_layer"),
        MetaValue::I64(-1),
    );
    let layout = Layout::from_metadata(&md).unwrap();
    assert!(layout.candidate.is_none());
    assert_eq!(layout.layers[3].kv_source, Some(1));
    assert_eq!(layout.layers[3].index_source, Some(3));
    assert_eq!(layout.source_local_cuts(), [1]);
}

#[test]
fn reject_invalid_sources_before_execution_or_allocation() {
    for sources in [
        vec![8, 2],
        vec![2, 2],
        vec![2, 40],
        vec![0, 2],
        vec![8, 14, 20],
    ] {
        let mut md = metadata();
        array(&mut md, "attention.kv_source_layers", sources);
        assert!(Layout::from_metadata(&md).is_err());
    }
    for indices in [vec![8, 14, 20], vec![2, 14, 8], vec![2, 8, 14, 21]] {
        let mut md = metadata();
        array(&mut md, "attention.indexer.source_layers", indices);
        assert!(Layout::from_metadata(&md).is_err());
    }
    let mut md = metadata();
    array(&mut md, "attention.compress_ratios", [0, 0, 2]);
    assert!(Layout::from_metadata(&md).is_err());
}

#[test]
fn reject_ratio_transition_without_a_new_matching_source() {
    let mut md = metadata();
    array(&mut md, "attention.kv_source_layers", [2, 8, 14]);
    assert!(Layout::from_metadata(&md)
        .unwrap_err()
        .to_string()
        .contains("inconsistent"));
    array(&mut md, "attention.kv_source_layers", [2, 8, 14, 20]);
    array(&mut md, "attention.compress_ratios", [4; 40]);
    assert!(Layout::from_metadata(&md).is_err());
}

#[test]
fn reject_candidate_bounds_empty_selection_and_non_index_sources() {
    for (suffix, value) in [
        ("attention.indexer.candidate_source_layer", 40),
        ("attention.indexer.candidate_source_layer", 21),
        ("attention.indexer.candidate_block_size", 0),
        ("attention.indexer.candidate_top_k_blocks", 0),
        ("expert_used_count", 385),
        ("attention.indexer.top_k", 0),
    ] {
        let mut md = metadata();
        set(&mut md, suffix, value);
        assert!(Layout::from_metadata(&md).is_err(), "{suffix}={value}");
    }
}

#[test]
fn engram_uses_modern_fused_layout_and_global_offsets() {
    let layout = Layout::from_metadata(&engram_metadata()).unwrap();
    let e = layout.engram.unwrap();
    assert_eq!(e.layers, [1, 14]);
    assert_eq!(e.heads_per_layer(), 3);
    assert_eq!(e.required_rows(), 41);
    assert_eq!(e.offsets[3], 10);
    assert_eq!(e.multipliers.len(), 8);
}

#[test]
fn reject_invalid_engram_hash_and_table_contracts() {
    for (suffix, values) in [
        ("ple.layers", vec![14, 1]),
        ("ple.layers", vec![1, 40]),
        ("ple.layer_multipliers", vec![1, 3]),
        ("ple.layer_multipliers", vec![0; 8]),
        ("ple.layer_multipliers", vec![i64::MAX as u64; 8]),
        ("ple.head_offsets", vec![0, 2, 4, 10, 17, 28]),
        ("ple.head_vocab_sizes", vec![2, 3, 5, 7, 11, 0]),
        ("ple.head_vocab_sizes", vec![u64::MAX; 6]),
    ] {
        let mut md = engram_metadata();
        array(&mut md, suffix, values);
        assert!(Layout::from_metadata(&md).is_err(), "{suffix}");
    }
    let mut md = engram_metadata();
    set(&mut md, "engram.pad_token_id", 4);
    assert!(Layout::from_metadata(&md).is_err());
}

#[test]
fn reject_legacy_engram_keys_instead_of_guessing() {
    let mut md = engram_metadata();
    let value = md.kv.remove(&key("ple.layer_multipliers")).unwrap();
    md.kv.insert(key("engram.multipliers"), value);
    assert!(Layout::from_metadata(&md)
        .unwrap_err()
        .to_string()
        .contains("ple.layer_multipliers"));
    let mut md = metadata();
    array(&mut md, "engram.layer_ids", [1, 14]);
    assert!(Layout::from_metadata(&md)
        .unwrap_err()
        .to_string()
        .contains("legacy Engram"));
}

#[test]
fn reject_bad_token_maps_and_overflow_before_planning() {
    let mut md = engram_metadata();
    md.kv.insert(
        key("engram.token_map"),
        MetaValue::Arr(vec![MetaValue::I64(-2); 4]),
    );
    assert!(Layout::from_metadata(&md).is_err());
    for (suffix, value) in [
        ("ple.ngram_size", 1),
        ("ple.heads_per_ngram", u64::MAX),
        ("block_count", u64::MAX),
    ] {
        let mut md = engram_metadata();
        set(&mut md, suffix, value);
        assert!(Layout::from_metadata(&md).is_err(), "{suffix}");
    }
    let mut md = engram_metadata();
    md.kv.remove(&key("ple.layers"));
    assert!(Layout::from_metadata(&md).is_err());
}

struct Headers<'a> {
    md: &'a Metadata,
    tensors: Vec<TensorInfo>,
}

impl WeightSource for Headers<'_> {
    fn metadata(&self) -> &Metadata {
        self.md
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn tensor_bytes(&self, _: &str) -> infr_core::Result<&[u8]> {
        panic!("a header contract must not read tensor payloads")
    }
    fn chat_template(&self) -> Option<&str> {
        None
    }
}

#[test]
#[ignore = "requires DSV41_TEST_MODEL pointing to the verified ISTA GGUF shard set; headers only, no GPU"]
fn actual_ista_header_contract() {
    let path = std::env::var_os("DSV41_TEST_MODEL").expect("DSV41_TEST_MODEL is required");
    let g = infr_gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let layout = Layout::from_metadata(g.metadata()).unwrap();
    let config = crate::Config::from_gguf(&g).unwrap();
    assert!(config.deepseek41.is_some());
    assert!(config.deepseek4 && !config.deepseek2);
    assert_eq!(
        (config.n_layer, config.n_embd, config.n_head),
        (40, 5120, 64)
    );
    assert_eq!(config.shexp_ff, 2304);
    assert_eq!(config.moe.unwrap().n_used, 6);
    let layouts: Vec<_> = (0..40)
        .map(|l| crate::seam::dsv4_layer_layout(&config, l, 4096))
        .collect();
    for (l, state) in layouts.iter().enumerate() {
        assert_eq!(state.raw_bytes, 128 * 528);
        if layout.layers[l].writes_compressed_kv() {
            assert!(state.comp_bytes > 0 && state.lid_bytes > 0);
        } else {
            assert_eq!(state.comp_bytes + state.lid_bytes, 0);
            assert_eq!(state.state_bytes, 4);
        }
    }
    assert_eq!(g.tensors().len(), 1043);
    assert_eq!(layout.layers.len(), 40);
    assert_eq!(layout.source_local_cuts(), [1, 2, 8, 14, 20]);
    for cut in 1..40 {
        let legal = layout.source_local_cuts().contains(&cut);
        assert_eq!(
            layout.span_is_source_local(&(0..cut)) && layout.span_is_source_local(&(cut..40)),
            legal,
            "cut {cut}"
        );
    }
    assert!(!layout.span_is_source_local(&(24..40))); // New indexer does not own compressed KV.
    let e = layout.engram.as_ref().unwrap();
    assert_eq!(e.layers, [1, 14]);
    assert_eq!(e.heads_per_layer(), 24);
    assert_eq!(e.token_map.len(), 129280);
    assert_eq!(e.token_map[129264], 99076); // Image exclusion comes from runtime spans, not this map.
    let checked = layout.validate_tensors(&g).unwrap();
    assert_eq!(checked, 200);
    let mut headers = Headers {
        md: g.metadata(),
        tensors: g.tensors().to_vec(),
    };
    assert_eq!(layout.validate_tensors(&headers).unwrap(), 200);
    // A compressed consumer still needs its own raw window; owner aliasing cannot hide this.
    let i = headers
        .tensors
        .iter()
        .position(|t| t.name == "blk.3.attn_kv.weight")
        .unwrap();
    let raw = headers.tensors.remove(i);
    assert!(layout
        .validate_tensors(&headers)
        .unwrap_err()
        .to_string()
        .contains("blk.3.attn_kv"));
    headers.tensors.insert(i, raw);
    // Source-only compressor weights must not accidentally be assigned to consumers.
    let mut compressor = headers
        .tensors
        .iter()
        .find(|t| t.name == "blk.2.attn_compressor_kv.weight")
        .unwrap()
        .clone();
    compressor.name = "blk.3.attn_compressor_kv.weight".into();
    headers.tensors.push(compressor);
    assert!(layout.validate_tensors(&headers).is_err());
    headers.tensors.pop();
    let table = headers
        .tensors
        .iter_mut()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .unwrap();
    table.shape[1] = 1;
    assert!(layout.validate_tensors(&headers).is_err());
}
