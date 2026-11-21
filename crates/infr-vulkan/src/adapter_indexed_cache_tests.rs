use super::*;
use infr_core::{DType, TensorDesc};

#[test]
fn packed_index_workspaces_are_reserved_before_gpu_owned_execution() {
    let mut g = Graph::new();
    let t = g.input(TensorDesc::new(vec![1], DType::U32));
    for (rows, keys, publish) in [(3, 1031, true), (1, 2048, false)] {
        g.push(Op::IndexedCacheSelect {
            q: t,
            k_cache: t,
            weights: t,
            positions: t,
            candidates: None,
            candidate_dst: publish.then_some(t),
            dst: t,
            rows,
            n_head: 32,
            kv_len: keys,
            cache_off: 0,
            ratio: 2,
            top_k: 512,
            candidate_block: 8,
            candidate_top_k: 2048,
            scale: 1.,
        });
    }
    let requests = indexed_cache_scratch_requests(&g).unwrap();
    assert_eq!(
        requests,
        vec![
            ("cache_index_scores", 12372),
            ("index_candidate_indices", 1548),
            ("index_candidate_scores", 1548)
        ]
    );
    // The packet gate uses token rows, not the packed query-head count.
    assert!(!command_prefix::supported_op_rows(&g.ops[0], 1));
    assert!(command_prefix::supported_op_rows(&g.ops[1], 1));
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn positioned_pool_cache_and_ring_reuse_one_graph_across_group_boundaries() {
    for replay in [false, true] {
        positioned_pool_cache_and_ring_case(replay);
    }
}

fn positioned_pool_cache_and_ring_case(replay: bool) {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    cfg.kernels.vulkan.no_replay = !replay;
    cfg.kernels.vulkan.gpu_pos = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let upload = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let mut g = Graph::new();
    g.retarget_single_decode = Some(0);
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let values = g.input(TensorDesc::new(vec![1, 512], DType::F32));
    let scores = g.input(TensorDesc::new(vec![1, 512], DType::F32));
    let zeros = g.weight(TensorDesc::new(vec![1024], DType::F32));
    let norm = g.weight(TensorDesc::new(vec![512], DType::F32));
    let state = g.input(TensorDesc::new(vec![2048], DType::U32));
    let pooled = g.output(TensorDesc::new(vec![1, 512], DType::F32));
    let cache = g.output(TensorDesc::new(vec![4 * 288 / 4], DType::U32));
    let raw = g.input(TensorDesc::new(vec![4], DType::U32));
    let ring = g.output(TensorDesc::new(vec![3 * 4], DType::U32));
    let group_position = g.internal(TensorDesc::new(vec![1], DType::I32));
    let rotated = g.output(TensorDesc::new(vec![1, 8, 64], DType::F32));
    let q = g.input(TensorDesc::new(vec![1, 64], DType::F16));
    let kv = g.input(TensorDesc::new(vec![8, 64], DType::F16));
    let attended = g.output(TensorDesc::new(vec![1, 64], DType::F32));
    g.push(Op::Dsv4Compress {
        rows: 1,
        positions: Some(pos),
        values,
        scores,
        ape: zeros,
        norm,
        freq_factors: None,
        state,
        dst: pooled,
        state_values_off: 0,
        state_scores_off: 4096,
        pos: 0,
        ratio: 2,
        dim: 512,
        rope_dim: 0,
        theta: 10000.,
        eps: 1e-6,
        overlap: false,
    });
    g.push(Op::PositionedCacheWrite {
        src: pooled,
        cache,
        positions: pos,
        input_rows: 1,
        ratio: 2,
        capacity: 4,
        cache_off: 0,
        format: Dsv4CacheFormat::Nvfp4Block16,
    });
    g.push(Op::CacheRingCopy {
        src: raw,
        cache: ring,
        positions: pos,
        rows: 1,
        row_bytes: 16,
        window: 3,
    });
    g.push(Op::PositionMap {
        positions: pos,
        dst: group_position,
        rows: 1,
        divisor: 2,
        stride: 2,
        offset: 0,
    });
    g.push(Op::Rope {
        x: values,
        positions: group_position,
        dst: rotated,
        rows: 1,
        n_head: 8,
        head_dim: 64,
        rope_dim: 64,
        theta: 10000.,
        freq_factors: None,
        x_stride: 0,
        neox: false,
        backward: false,
    });
    // A conventional attention consumer qualifies the graph for the shared replay tape.
    // Its zero keys/values are independent of the packed-cache assertions below.
    g.push(Op::Attention {
        q,
        k_cache: kv,
        v_cache: kv,
        dst: attended,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 64,
        scale: 0.125,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
    });
    assert_eq!(decode_positions::contract(&g).unwrap().positions, pos);
    // Physical coordinate changes must not change compressor/cache layout at odd/even cuts.
    for next in 1..8 {
        let next_graph = retarget_independent_graph(&g, &[next]).unwrap().unwrap();
        assert_eq!(next_graph.retarget_single_decode, Some(next as u32));
        assert_eq!(
            StaticScratchMetadata::analyze(&g).unwrap().layout,
            StaticScratchMetadata::analyze(&next_graph).unwrap().layout
        );
    }
    let pb = upload(&[0; 4]);
    let vb = upload(&vec![0; 512 * 4]);
    let sb = upload(&vec![0; 512 * 4]);
    let zb = upload(&vec![0; 1024 * 4]);
    let nb = upload(bytemuck::cast_slice(&vec![1f32; 512]));
    let st = upload(&vec![0; 8192]);
    let po = upload(&vec![0; 512 * 4]);
    let ca = upload(&vec![0xcc; 4 * 288]);
    let ra = upload(&[0; 16]);
    let ri = upload(&[0xcc; 48]);
    let ro = upload(&vec![0; 512 * 4]);
    let qb = upload(&[0; 64 * 2]);
    let kb = upload(&[0; 8 * 64 * 2]);
    let ab = upload(&[0; 64 * 4]);
    let mut b = Bindings::new();
    for (id, buf) in [
        (pos, &pb),
        (values, &vb),
        (scores, &sb),
        (zeros, &zb),
        (norm, &nb),
        (state, &st),
        (pooled, &po),
        (cache, &ca),
        (raw, &ra),
        (ring, &ri),
        (rotated, &ro),
        (q, &qb),
        (kv, &kb),
        (attended, &ab),
    ] {
        b.bind(id, buf.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    plan.prepare().unwrap();
    let value = |p: usize, d: usize| ((p * 23 + d * 7) % 97) as f64 / 31.0 - 1.5;
    let score = |p: usize, d: usize| ((p * 17 + d * 3) % 29) as f64 / 17.0 - 0.8;
    for p in 0..8usize {
        let v: Vec<f32> = (0..512).map(|d| value(p, d) as f32).collect();
        let s: Vec<f32> = (0..512).map(|d| score(p, d) as f32).collect();
        if !replay {
            be.upload(pb.as_ref(), bytemuck::cast_slice(&[p as u32]))
                .unwrap();
        }
        be.upload(vb.as_ref(), bytemuck::cast_slice(&v)).unwrap();
        be.upload(sb.as_ref(), bytemuck::cast_slice(&s)).unwrap();
        be.upload(
            ra.as_ref(),
            bytemuck::cast_slice(&[
                p as u32 * 100,
                p as u32 * 100 + 1,
                p as u32 * 100 + 2,
                p as u32 * 100 + 3,
            ]),
        )
        .unwrap();
        be.execute(plan.as_ref(), &b).unwrap();
        if replay {
            let plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(plan.eligible);
            assert!(plan.replay.lock().unwrap().as_ref().unwrap().self_advancing);
        }
        let mut rope_bytes = vec![0; 512 * 4];
        be.download(ro.as_ref(), &mut rope_bytes).unwrap();
        let rotated: &[f32] = bytemuck::cast_slice(&rope_bytes);
        for head in 0..8 {
            for pair in 0..32 {
                let angle = (p / 2 * 2) as f64 * 10000f64.powf(-2. * pair as f64 / 64.);
                let i = head * 64 + pair * 2;
                let expected = v[i] as f64 * angle.cos() - v[i + 1] as f64 * angle.sin();
                assert!(
                    (rotated[i] as f64 - expected).abs() < 3e-5,
                    "replay={replay}, position={p}, element={i}"
                );
            }
        }
        let mut bytes = vec![0; 4 * 288];
        be.download(ca.as_ref(), &mut bytes).unwrap();
        assert!(bytes[((p + 1) / 2) * 288..].iter().all(|&v| v == 0xcc));
        if p % 2 == 1 {
            let expected: Vec<f64> = (0..512)
                .map(|d| {
                    let a = (score(p - 1, d) as f32 as f64).exp();
                    let z = (score(p, d) as f32 as f64).exp();
                    (a * (value(p - 1, d) as f32 as f64) + z * (value(p, d) as f32 as f64))
                        / (a + z)
                })
                .collect();
            let inv = 1.0 / (expected.iter().map(|v| v * v).sum::<f64>() / 512. + 1e-6).sqrt();
            let mut bytes = vec![0; 512 * 4];
            be.download(po.as_ref(), &mut bytes).unwrap();
            for (&a, &e) in bytemuck::cast_slice::<u8, f32>(&bytes)
                .iter()
                .zip(&expected)
            {
                assert!((a as f64 - e * inv).abs() < 3e-6, "position={p}");
            }
        }
        let mut bytes = [0; 48];
        be.download(ri.as_ref(), &mut bytes).unwrap();
        let actual: &[u32] = bytemuck::cast_slice(&bytes);
        for recent in p.saturating_sub(2)..=p {
            for d in 0..4 {
                assert_eq!(actual[(recent % 3) * 4 + d], recent as u32 * 100 + d as u32);
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn gpu_produced_rope_positions_match_math_and_refresh_between_executions() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let upload = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (rows, heads, dim) = (3usize, 2usize, 64usize);
    let x: Vec<f32> = (0..rows * heads * dim)
        .map(|i| ((i * 13 % 53) as f32 - 26.) / 32.)
        .collect();
    let ff: Vec<f32> = (0..dim / 2).map(|i| 1. + i as f32 / 19.).collect();
    let xb = upload(bytemuck::cast_slice(&x));
    let fb = upload(bytemuck::cast_slice(&ff));
    let pb = upload(bytemuck::cast_slice(&[73u32]));
    let out = upload(&vec![0; x.len() * 4]);
    for neox in [false, true] {
        for backward in [false, true] {
            for factors in [false, true] {
                let mut g = Graph::new();
                let xi = g.input(TensorDesc::new(vec![rows, heads, dim], DType::F32));
                let p = g.input(TensorDesc::new(vec![1], DType::I32));
                let mapped = g.internal(TensorDesc::new(vec![rows], DType::I32));
                let fi = g.weight(TensorDesc::new(vec![dim / 2], DType::F32));
                let yi = g.output(TensorDesc::new(vec![rows, heads, dim], DType::F32));
                g.push(Op::PositionMap {
                    positions: p,
                    dst: mapped,
                    rows: rows as u32,
                    divisor: 2,
                    stride: 2,
                    offset: 0,
                });
                g.push(Op::Rope {
                    x: xi,
                    positions: mapped,
                    dst: yi,
                    rows: rows as u32,
                    n_head: heads as u32,
                    head_dim: dim as u32,
                    rope_dim: dim as u32,
                    theta: 10000.,
                    freq_factors: factors.then_some(fi),
                    x_stride: 0,
                    neox,
                    backward,
                });
                let plan = be.compile(&g).unwrap();
                plan.prepare().unwrap();
                let mut bindings = Bindings::new();
                bindings
                    .bind(xi, xb.as_ref())
                    .bind(p, pb.as_ref())
                    .bind(fi, fb.as_ref())
                    .bind(yi, out.as_ref());
                for start in [73u32, 97, 5] {
                    be.upload(pb.as_ref(), bytemuck::cast_slice(&[start]))
                        .unwrap();
                    be.execute(plan.as_ref(), &bindings).unwrap();
                    let mut bytes = vec![0; x.len() * 4];
                    be.download(out.as_ref(), &mut bytes).unwrap();
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    for row in 0..rows {
                        for head in 0..heads {
                            for pair in 0..dim / 2 {
                                let position = (start / 2 + row as u32) * 2;
                                let mut angle = position as f64
                                    * 10000.0f64.powf(-2. * pair as f64 / dim as f64);
                                if factors {
                                    angle /= ff[pair] as f64;
                                }
                                if backward {
                                    angle = -angle;
                                }
                                let (a, b) = if neox {
                                    (pair, pair + dim / 2)
                                } else {
                                    (pair * 2, pair * 2 + 1)
                                };
                                let base = (row * heads + head) * dim;
                                let u = x[base + a] as f64;
                                let v = x[base + b] as f64;
                                assert!(
                                    (got[base + a] as f64 - (u * angle.cos() - v * angle.sin()))
                                        .abs()
                                        < 3e-5
                                );
                                assert!(
                                    (got[base + b] as f64 - (u * angle.sin() + v * angle.cos()))
                                        .abs()
                                        < 3e-5
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn packed_index_scores_match_f64_with_causality_and_candidate_mask() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let upload = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (rows, heads, keys) = (3usize, 2usize, 48usize);
    let q: Vec<f32> = (0..rows * heads * 128)
        .map(|i| ((i * 31 % 101) as f32 - 50.) / 16.)
        .collect();
    let k: Vec<f32> = (0..keys * 128)
        .map(|i| ((i * 17 % 73) as f32 - 36.) / 16.)
        .collect();
    let weights = [0.25f32, -0.1, 0.2, 0.05, -0.15, 0.3];
    let qi = upload(bytemuck::cast_slice(&q));
    let ki = upload(bytemuck::cast_slice(&k));
    let qb = upload(&vec![0; rows * heads * 68]);
    let kb = upload(&vec![0; keys * 68]);
    let wb = upload(bytemuck::cast_slice(&weights));
    let pos = upload(bytemuck::cast_slice(&[73u32]));
    let mask: Vec<u32> = (0..rows * 6).map(|i| u32::from(i % 3 != 1)).collect();
    let cb = upload(bytemuck::cast_slice(&mask));
    let output = upload(&vec![0; rows * keys * 4]);
    let rec = be.recorder().unwrap();
    rec.block_cache_write(qi.as_ref(), qb.as_ref(), (rows * heads) as u32, 0, 0, 1);
    rec.block_cache_write(ki.as_ref(), kb.as_ref(), keys as u32, 0, 0, 1);
    rec.finish().unwrap();
    let mut qbytes = vec![0; rows * heads * 68];
    let mut kbytes = vec![0; keys * 68];
    be.download(qb.as_ref(), &mut qbytes).unwrap();
    be.download(kb.as_ref(), &mut kbytes).unwrap();
    let value = |bytes: &[u8], row: usize, d: usize| {
        let levels = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        let b = bytes[row * 68 + d / 2];
        let code = if d % 2 == 0 { b & 15 } else { b >> 4 };
        levels[(code & 7) as usize]
            * if code & 8 == 0 { 1.0 } else { -1.0 }
            * 2.0f64.powi(bytes[row * 68 + 64 + d / 32] as i32 - 127)
    };
    for masked in [false, true] {
        let rec = be.recorder().unwrap();
        rec.cache_index_scores(
            qb.as_ref(),
            kb.as_ref(),
            wb.as_ref(),
            pos.as_ref(),
            masked.then_some(cb.as_ref()),
            output.as_ref(),
            rows as u32,
            heads as u32,
            keys as u32,
            0,
            2,
            8,
            0.0625,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0; rows * keys * 4];
        be.download(output.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        for row in 0..rows {
            for key in 0..keys {
                if key >= (74 + row) / 2 || (masked && mask[row * 6 + key / 8] == 0) {
                    assert_eq!(got[row * keys + key], f32::NEG_INFINITY);
                    continue;
                }
                let want = (0..heads)
                    .map(|h| {
                        let dot = (0..128)
                            .map(|d| value(&qbytes, row * heads + h, d) * value(&kbytes, key, d))
                            .sum::<f64>();
                        dot.max(0.) * weights[row * heads + h] as f64 * 0.0625
                    })
                    .sum::<f64>();
                assert!(
                    (got[row * keys + key] as f64 - want).abs() < 3e-5,
                    "row={row} key={key}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn shared_radix_topk_handles_2048_masked_keys_and_ties() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (rows, keys, top) = (3usize, 2304usize, 2048usize);
    let values: Vec<f32> = (0..rows * keys)
        .map(|i| {
            let row = i / keys;
            let j = i % keys;
            if j >= keys - row * 400 {
                f32::NEG_INFINITY
            } else {
                ((j * 79 + row * 13) % 139) as f32 - 70.0
            }
        })
        .collect();
    let input = be
        .alloc(values.len() * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(input.as_ref(), bytemuck::cast_slice(&values))
        .unwrap();
    let out = be.alloc(rows * top * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.general_topk(
        input.as_ref(),
        out.as_ref(),
        rows as u32,
        keys as u32,
        top as u32,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0; rows * top * 4];
    be.download(out.as_ref(), &mut bytes).unwrap();
    let ids: &[u32] = bytemuck::cast_slice(&bytes);
    for row in 0..rows {
        let mut expected: Vec<usize> = (0..keys - row * 400).collect();
        expected.sort_by(|&a, &b| {
            values[row * keys + b]
                .total_cmp(&values[row * keys + a])
                .then(a.cmp(&b))
        });
        expected.truncate(top);
        expected.sort_unstable();
        let mut expected: Vec<u32> = expected.into_iter().map(|i| i as u32).collect();
        expected.resize(top, u32::MAX);
        assert_eq!(&ids[row * top..(row + 1) * top], expected);
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn index_candidates_pin_newest_block_and_position_map_stays_on_gpu() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let upload = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let positions = upload(bytemuck::cast_slice(&[73u32]));
    let scores: Vec<f32> = (0..3 * 48)
        .map(|i| {
            if i % 48 < (74 + i / 48) / 2 {
                (48 - i % 48) as f32
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let input = upload(bytemuck::cast_slice(&scores));
    let block_scores = upload(&vec![0; 3 * 6 * 4]);
    let ids = upload(&vec![0; 3 * 2 * 4]);
    let mask = upload(&vec![0; 3 * 6 * 4]);
    let mapped = upload(&[0u8; 12]);
    let rec = be.recorder().unwrap();
    rec.position_map(positions.as_ref(), mapped.as_ref(), 3, 2, 2, 0);
    rec.index_candidates(
        input.as_ref(),
        positions.as_ref(),
        block_scores.as_ref(),
        3,
        48,
        8,
        2,
        2,
        false,
    );
    rec.general_topk(block_scores.as_ref(), ids.as_ref(), 3, 6, 2);
    rec.index_candidates(
        ids.as_ref(),
        positions.as_ref(),
        mask.as_ref(),
        3,
        48,
        8,
        2,
        2,
        true,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0; 3 * 6 * 4];
    be.download(mask.as_ref(), &mut bytes).unwrap();
    let actual: &[u32] = bytemuck::cast_slice(&bytes);
    for row in actual.chunks_exact(6) {
        assert_eq!(row, &[1, 0, 0, 0, 1, 0]);
    }
    let mut bytes = [0u8; 12];
    be.download(mapped.as_ref(), &mut bytes).unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes), &[72, 74, 76]);
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn indexed_cache_attention_matches_f64_across_ring_and_chunk() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (rows, heads, dim, window, start, topk) =
        (4usize, 2usize, 512usize, 5usize, 6usize, 3usize);
    let upload = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let pattern = |row: usize, d: usize| ((row * 17 + d * 3) % 41) as f32 * 0.03125 - 0.625;
    let old: Vec<f32> = (0..window * dim)
        .map(|i| pattern(i / dim + 31, i % dim))
        .collect();
    let current: Vec<f32> = (0..rows * dim)
        .map(|i| pattern(i / dim + 7, i % dim))
        .collect();
    let compressed: Vec<f32> = (0..5 * dim)
        .map(|i| pattern(i / dim + 19, i % dim))
        .collect();
    let raw_input = upload(bytemuck::cast_slice(&old));
    let chunk_input = upload(bytemuck::cast_slice(&current));
    let comp_input = upload(bytemuck::cast_slice(&compressed));
    let raw = upload(&vec![0; window * 528]);
    let chunk = upload(&vec![0; rows * 528]);
    let comp = upload(&vec![0; 16 + 5 * 288]);
    let rec = be.recorder().unwrap();
    rec.block_cache_write(raw_input.as_ref(), raw.as_ref(), window as u32, 0, 0, 0);
    rec.block_cache_write(chunk_input.as_ref(), chunk.as_ref(), rows as u32, 0, 0, 0);
    rec.block_cache_write(comp_input.as_ref(), comp.as_ref(), 5, 0, 16, 2);
    rec.finish().unwrap();
    let mut raw_bytes = vec![0; window * 528];
    let mut chunk_bytes = vec![0; rows * 528];
    let mut comp_bytes = vec![0; 16 + 5 * 288];
    be.download(raw.as_ref(), &mut raw_bytes).unwrap();
    be.download(chunk.as_ref(), &mut chunk_bytes).unwrap();
    be.download(comp.as_ref(), &mut comp_bytes).unwrap();
    let e4 = |code: u8| -> f64 {
        let e = (code & 127) >> 3;
        let m = code & 7;
        let v = if e == 0 {
            m as f64 / 512.0
        } else {
            (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7)
        };
        if code & 128 != 0 {
            -v
        } else {
            v
        }
    };
    let raw_value = |bytes: &[u8], row: usize, d: usize| {
        e4(bytes[row * 528 + d]) * 2f64.powi(bytes[row * 528 + 512 + d / 32] as i32 - 127)
    };
    let comp_value = |row: usize, d: usize| {
        let base = 16 + row * 288;
        let packed = comp_bytes[base + d / 2];
        let code = if d % 2 == 0 { packed & 15 } else { packed >> 4 };
        let value = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
        value * if code & 8 != 0 { -1.0 } else { 1.0 } * e4(comp_bytes[base + 256 + d / 16])
    };
    let q: Vec<half::f16> = (0..rows * heads * dim)
        .map(|i| half::f16::from_f32(pattern(i / dim, i % dim) * 0.25))
        .collect();
    let qbits: Vec<u16> = q.iter().map(|v| v.to_bits()).collect();
    let qb = upload(bytemuck::cast_slice(&qbits));
    let sinks = [0.25f32, -0.5];
    let sb = upload(bytemuck::cast_slice(&sinks));
    let pb = upload(bytemuck::cast_slice(&[start as u32]));
    // Invalid/future entries must not leak a noncausal row or access an invalid cache address.
    let ids = [0i32, 2, -1, 1, 2, 3, 0, 3, 99, 2, 3, 4];
    let ib = upload(bytemuck::cast_slice(&ids));
    let out = upload(&vec![0; rows * heads * dim * 4]);
    let partials = upload(&vec![0; rows * heads * 8 * 514 * 4]);
    for (ordered, split, group) in [false, true].into_iter().flat_map(|ordered| {
        [
            (ordered, false, false),
            (ordered, true, false),
            (ordered, true, true),
        ]
    }) {
        let rec = be.recorder().unwrap();
        rec.indexed_cache_attention(
            qb.as_ref(),
            raw.as_ref(),
            comp.as_ref(),
            ib.as_ref(),
            chunk.as_ref(),
            sb.as_ref(),
            pb.as_ref(),
            out.as_ref(),
            rows as u32,
            heads as u32,
            window as u32,
            topk as u32,
            2,
            16,
            1.0 / (dim as f32).sqrt(),
            ordered,
            split.then_some((partials.as_ref(), group)),
        );
        rec.finish().unwrap();
        let mut bytes = vec![0; rows * heads * dim * 4];
        be.download(out.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        for row in 0..rows {
            for head in 0..heads {
                let visible = start + row + 1;
                let mut keys = Vec::<Vec<f64>>::new();
                for position in visible - window..visible {
                    keys.push(
                        (0..dim)
                            .map(|d| {
                                if position >= start {
                                    raw_value(&chunk_bytes, position - start, d)
                                } else {
                                    raw_value(&raw_bytes, position % window, d)
                                }
                            })
                            .collect(),
                    );
                }
                for slot in 0..topk.min(visible / 2) {
                    let index = if ordered {
                        slot as i32
                    } else {
                        ids[row * topk + slot]
                    };
                    if index >= 0 && (index as usize) < visible / 2 {
                        keys.push((0..dim).map(|d| comp_value(index as usize, d)).collect());
                    }
                }
                let qb = (row * heads + head) * dim;
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|key| {
                        key.iter()
                            .enumerate()
                            .map(|(d, &k)| q[qb + d].to_f64() * k)
                            .sum::<f64>()
                            * (1.0 / (dim as f32).sqrt()) as f64
                    })
                    .collect();
                let max = scores.iter().copied().fold(sinks[head] as f64, f64::max);
                let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let den = weights.iter().sum::<f64>() + (sinks[head] as f64 - max).exp();
                for d in 0..dim {
                    let want = keys
                        .iter()
                        .zip(&weights)
                        .map(|(k, w)| k[d] * w)
                        .sum::<f64>()
                        / den;
                    assert!(
                        (got[qb + d] as f64 - want).abs() < 2e-5,
                        "ordered={ordered} row={row} head={head} d={d}: {} != {want}",
                        got[qb + d]
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires selected Vulkan GPU; optional probe requires performance lease"]
fn indexed_cache_split_attention_real_decode_shapes() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let upload = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (heads, dim, window, top) = (64u32, 512u32, 128u32, 512u32);
    let values: Vec<f32> = (0..1024 * dim)
        .map(|i| (i as f32 * 0.017).sin() * 0.4)
        .collect();
    let input = upload(bytemuck::cast_slice(&values));
    let raw = upload(&vec![0; window as usize * 528]);
    let chunk = upload(&vec![0; 528]);
    let comp = upload(&vec![0; 1024 * 288]);
    let rec = be.recorder().unwrap();
    rec.block_cache_write(input.as_ref(), raw.as_ref(), window, 0, 0, 0);
    rec.block_cache_write(input.as_ref(), chunk.as_ref(), 1, 0, 0, 0);
    rec.block_cache_write(input.as_ref(), comp.as_ref(), 1024, 0, 0, 2);
    rec.finish().unwrap();
    let queries: Vec<u16> = (0..heads * dim)
        .map(|i| half::f16::from_f32((i as f32 * 0.019).cos() * 0.25).to_bits())
        .collect();
    let q = upload(bytemuck::cast_slice(&queries));
    let sink_values: Vec<f32> = (0..heads).map(|i| (i as f32 - 31.0) * 0.2).collect();
    let sinks = upload(bytemuck::cast_slice(&sink_values));
    let ids: Vec<u32> = (0..top)
        .map(|i| {
            if i % 17 == 0 {
                u32::MAX
            } else {
                (i * 37) % top
            }
        })
        .collect();
    let ids = upload(bytemuck::cast_slice(&ids));
    let pos = upload(&[0; 4]);
    let output = upload(&vec![0; (heads * dim * 4) as usize]);
    let partials = upload(&vec![0; (heads * 8 * 514 * 4) as usize]);
    for (start, ratio, ordered) in [(0u32, 4u32, false), (1433, 4, false), (8191, 128, true)] {
        be.upload(pos.as_ref(), bytemuck::bytes_of(&start)).unwrap();
        let mut reference = Vec::<f32>::new();
        for variant in 0..3 {
            let record = |rec: &Recorder<'_>| {
                rec.indexed_cache_attention(
                    q.as_ref(),
                    raw.as_ref(),
                    comp.as_ref(),
                    ids.as_ref(),
                    chunk.as_ref(),
                    sinks.as_ref(),
                    pos.as_ref(),
                    output.as_ref(),
                    1,
                    heads,
                    window,
                    top,
                    ratio,
                    0,
                    1. / (dim as f32).sqrt(),
                    ordered,
                    (variant != 0).then_some((partials.as_ref(), variant == 2)),
                );
            };
            let rec = be.recorder().unwrap();
            record(&rec);
            rec.finish().unwrap();
            let mut bytes = vec![0; (heads * dim * 4) as usize];
            be.download(output.as_ref(), &mut bytes).unwrap();
            let values: &[f32] = bytemuck::cast_slice(&bytes);
            if variant == 0 {
                reference = values.to_vec();
            } else {
                for (&a, &b) in values.iter().zip(&reference) {
                    assert!(
                        a.is_finite() && (a - b).abs() < 2e-5,
                        "start={start} ratio={ratio} variant={variant}: {a} != {b}"
                    );
                }
            }
            if std::env::var("MOE4ALL_COMPUTE_PROBE").as_deref() == Ok("1") {
                let mut samples = Vec::new();
                for _ in 0..5 {
                    let rec = be.recorder().unwrap();
                    for _ in 0..32 {
                        record(&rec);
                    }
                    let begin = std::time::Instant::now();
                    rec.finish().unwrap();
                    samples.push(begin.elapsed().as_secs_f64() * 1e6 / 32.);
                }
                println!("COMPUTE_PROBE indexed attention pos={start} ratio={ratio} ordered={ordered} variant={variant} us={samples:?}");
            }
        }
    }
}
