//! Opt-in CPU-only benchmark against immutable real GGUF lookup tables.
//! Run under the performance lease; first-touch is not a guaranteed cold SSD read.
use super::*;
use std::time::Instant;

fn row_ids(cfg: &Config, tokens: &[u32]) -> Vec<u64> {
    if let Some(layout) = cfg.deepseek41.as_ref().and_then(|l| l.engram.as_ref()) {
        let rows = crate::deepseek41::engram::History::default()
            .prepare(layout, tokens, None)
            .unwrap()
            .rows;
        rows[rows.len() - layout.layers.len() * layout.heads_per_layer()..]
            .iter()
            .map(|&row| row as u64)
            .collect()
    } else {
        let ctx = ple_context(tokens, cfg.ple_ngram_size, cfg.ple_eos).unwrap();
        ple_row_indices(
            &ctx,
            cfg.ple_ngram_size,
            cfg.ple_heads_per_ngram,
            &cfg.ple_layer_multipliers,
            &cfg.ple_head_offsets,
            &cfg.ple_head_vocab_sizes,
        )
    }
}

#[test]
#[ignore = "real model mmap I/O and latency benchmark; requires a performance lease"]
fn real_lookup_serial_parallel_abba() {
    let inputs: Vec<(String, String)> = serde_json::from_str(
        &std::env::var("INFR_LOOKUP_BENCH_MODELS").expect("JSON array of [name, GGUF path]"),
    )
    .unwrap();
    let mut output = Vec::new();
    for (name, path) in inputs {
        let g = Gguf::open(std::path::Path::new(&path)).unwrap();
        let cfg = Config::from_gguf(&g).unwrap();
        // Use the production constructor: this also checks that DeepSeek forwards the knob.
        let serial = PleWorker::new(&g, &cfg, false).unwrap().unwrap();
        let parallel = PleWorker::new(&g, &cfg, true).unwrap().unwrap();
        let info = g.tensors().iter().find(|t| t.name == TABLE_NAME).unwrap();
        let row_dim = info.shape[0];
        let row_bytes = info.nbytes / info.shape[1];
        let table = g.tensor_bytes_arc(TABLE_NAME).unwrap();
        let engram = cfg.deepseek41.as_ref().and_then(|l| l.engram.as_ref());
        let mut rng = 0x3c79_ac49_2ba7_b653u64;
        let mut jobs = Vec::new();
        // Disjoint deterministic contexts prevent always giving the second arm a hot first arm.
        for _ in 0..256 {
            let tokens = (0..8)
                .map(|_| loop {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let token = (rng % cfg.vocab as u64) as u32;
                    if token != cfg.eos && engram.is_none_or(|e| e.token_map[token as usize] >= 0) {
                        break token;
                    }
                })
                .collect::<Vec<_>>();
            jobs.push(row_ids(&cfg, &tokens));
        }
        let mut records = Vec::new();
        for (i, ids) in jobs.iter().enumerate() {
            let enabled = matches!((i / 4) % 4, 1 | 2); // four-job ABBA blocks
            let mut requests = ids
                .iter()
                .enumerate()
                .map(|(dst_row, &row)| RowRequest {
                    row: row as usize,
                    src_offset: row as usize * row_bytes,
                    dst_row,
                })
                .collect::<Vec<_>>();
            requests.sort_unstable_by_key(|r| r.src_offset);
            let mut groups = Vec::new();
            rebuild_row_groups(&requests, row_bytes, &mut groups);
            let residency = probe_source_residency(&table, row_bytes, &groups);
            let worker = if enabled { &parallel } else { &serial };
            let other = if enabled { &serial } else { &parallel };
            let start = Instant::now();
            let rows = worker.submit_rows(ids.clone(), 1).unwrap().wait().unwrap();
            let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(rows.len(), ids.len() * row_dim);
            assert_eq!(rows.gather_parallel, enabled);
            // Check the other arm after the timed first touch, retaining exact row ordering.
            let reference = other.submit_rows(ids.clone(), 1).unwrap().wait().unwrap();
            assert!(rows
                .as_slice()
                .iter()
                .zip(reference.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            records.push(serde_json::json!({
                "phase": "first_touch", "parallel": enabled, "us": elapsed_us,
                "source_pages": residency.map(|x| x.0),
                "resident_pages_before": residency.map(|x| x.1),
                "unique_rows": groups.len(), "source_bytes": groups.len() * row_bytes,
            }));
        }
        // Both arms repeatedly read the same already-resident small set: expose pool overhead.
        for i in 0..256 {
            let enabled = matches!(i % 4, 1 | 2);
            let worker = if enabled { &parallel } else { &serial };
            let ids = &jobs[i % 16];
            let start = Instant::now();
            let rows = worker.submit_rows(ids.clone(), 1).unwrap().wait().unwrap();
            let us = start.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(rows.as_slice());
            records.push(serde_json::json!({"phase": "warm", "parallel": enabled, "us": us}));
        }
        output.push(serde_json::json!({
            "name": name, "path": path, "row_dim": row_dim, "row_bytes": row_bytes,
            "dtype": format!("{:?}", info.dtype), "rows_per_token": jobs[0].len(),
            "payload_bytes_per_token": jobs[0].len() * row_bytes,
            "dequantized_bytes_per_token": jobs[0].len() * row_dim * 4,
            "records": records,
        }));
    }
    std::fs::write(
        std::env::var("INFR_LOOKUP_BENCH_OUTPUT").expect("evidence JSON path"),
        serde_json::to_vec_pretty(&output).unwrap(),
    )
    .unwrap();
}
