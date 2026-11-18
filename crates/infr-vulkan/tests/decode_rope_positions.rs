//! A compressed image changes logical RoPE positions without changing physical KV rows.
//! Compare real replay kernels with a fresh static forward and check the cache write addresses.
use infr_core::{
    backend::{Backend, Bindings, BufferUsage},
    config::Config,
    graph::{AttnMask, Graph, Op},
    DType, TensorDesc,
};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

fn exercise(
    interleaved: bool,
    standalone: bool,
    q8: bool,
    gpu_pos: bool,
    offset: i32,
    wrong_offset: bool,
) {
    let mut cfg = Config::default();
    cfg.device.dev = std::env::var("INFR_DEV").ok();
    cfg.kernels.vulkan.gpu_pos = gpu_pos;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (nh, hd, cap, start, logical) = (2usize, 64usize, 1024usize, 900u32, (900 - offset) as u32);
    let row = nh * hd;
    let dt = if q8 { DType::Q8_0 } else { DType::F16 };
    let cache_bytes = if q8 {
        (cap * row / 32 * 34).next_multiple_of(4)
    } else {
        cap * row * 2
    };
    let mut g = Graph::new();
    g.decode_kv_position_offset = if wrong_offset { 0 } else { offset };
    let qx = g.input(TensorDesc::new(
        vec![row * if interleaved { 2 } else { 1 }],
        DType::F32,
    ));
    let kx = g.input(TensorDesc::new(vec![row], DType::F32));
    let v = g.input(TensorDesc::new(vec![row], DType::F32));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let weight = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let q = g.internal(TensorDesc::new(vec![row], DType::F16));
    let k = g.internal(TensorDesc::new(vec![row], DType::F16));
    let kc = g.input(TensorDesc::new(vec![cap, row], dt));
    let vc = g.input(TensorDesc::new(vec![cap, row], dt));
    let out = g.output(TensorDesc::new(vec![row], DType::F32));
    let qcheck = g.output(TensorDesc::new(vec![row], DType::F16));
    for (x, dst, stride) in [
        (qx, q, if interleaved { (row * 2) as u32 } else { 0 }),
        (kx, k, 0),
    ] {
        if standalone {
            g.push(Op::Rope {
                x,
                positions: pos,
                dst,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 10000.,
                freq_factors: None,
                x_stride: 0,
                neox: false,
                backward: false,
            });
        } else {
            g.push(Op::QkNormRope {
                x,
                weight,
                positions: pos,
                dst,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 10000.,
                eps: 1e-6,
                freq_factors: None,
                x_stride: stride,
            });
        }
    }
    g.push(Op::WriteKv {
        src: k,
        cache: kc,
        rows: 1,
        row_stride: row as u32,
        pos: start,
    });
    g.push(Op::WriteKv {
        src: v,
        cache: vc,
        rows: 1,
        row_stride: row as u32,
        pos: start,
    });
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst: out,
        rows: 1,
        kv_len: start + 1,
        n_head: nh as u32,
        n_kv: nh as u32,
        head_dim: hd as u32,
        scale: 0.,
        mask: AttnMask::Causal,
        pos: start,
        sinks: None,
    });
    g.push(Op::Copy {
        src: q,
        src_off: 0,
        dst: qcheck,
        dst_off: 0,
        n: row as u32,
    });
    let alloc = |n, u| be.alloc(n, u).unwrap();
    let qb = alloc(row * if interleaved { 8 } else { 4 }, BufferUsage::Staging);
    let kb = alloc(row * 4, BufferUsage::Staging);
    let vb = alloc(row * 4, BufferUsage::Staging);
    let pb = alloc(4, BufferUsage::Staging);
    let wb = alloc(hd * 4, BufferUsage::Weights);
    be.upload(wb.as_ref(), bytemuck::cast_slice(&vec![1f32; hd]))
        .unwrap();
    let rk = alloc(cache_bytes, BufferUsage::KvCache);
    let rv = alloc(cache_bytes, BufferUsage::KvCache);
    let sk = alloc(cache_bytes, BufferUsage::KvCache);
    let sv = alloc(cache_bytes, BufferUsage::KvCache);
    for b in [&rk, &rv, &sk, &sv] {
        be.upload(b.as_ref(), &vec![0u8; cache_bytes]).unwrap();
    }
    let ro = alloc(row * 4, BufferUsage::Readback);
    let so = alloc(row * 4, BufferUsage::Readback);
    let rq = alloc(row * 2, BufferUsage::Readback);
    let sq = alloc(row * 2, BufferUsage::Readback);
    let mut replay_bind = Bindings::new();
    let mut static_bind = Bindings::new();
    for b in [&mut replay_bind, &mut static_bind] {
        b.bind(qx, qb.as_ref())
            .bind(kx, kb.as_ref())
            .bind(v, vb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(weight, wb.as_ref());
    }
    replay_bind
        .bind(qcheck, rq.as_ref())
        .bind(kc, rk.as_ref())
        .bind(vc, rv.as_ref())
        .bind(out, ro.as_ref());
    static_bind
        .bind(qcheck, sq.as_ref())
        .bind(kc, sk.as_ref())
        .bind(vc, sv.as_ref())
        .bind(out, so.as_ref());
    let replay = be.compile(&g).unwrap();
    assert!(
        replay.dynamic_positions(),
        "test must use replay, not a static fallback"
    );
    for i in 0..7u32 {
        let data = |n: usize, salt: f32| {
            (0..n)
                .map(|j| ((j as f32 * 0.17 + i as f32 * 0.11 + salt).sin()) * 0.3)
                .collect::<Vec<_>>()
        };
        be.upload(
            qb.as_ref(),
            bytemuck::cast_slice(&data(row * if interleaved { 2 } else { 1 }, 0.7)),
        )
        .unwrap();
        be.upload(kb.as_ref(), bytemuck::cast_slice(&data(row, 1.3)))
            .unwrap();
        be.upload(vb.as_ref(), bytemuck::cast_slice(&data(row, 2.3)))
            .unwrap();
        be.upload(pb.as_ref(), bytemuck::cast_slice(&[logical + i]))
            .unwrap();
        let mut reference = g.clone();
        reference.no_decode_replay = true;
        for op in &mut reference.ops {
            match op {
                Op::WriteKv { pos, .. } => *pos = start + i,
                Op::Attention { pos, kv_len, .. } => {
                    *pos = start + i;
                    *kv_len = start + i + 1
                }
                _ => {}
            }
        }
        be.execute(be.compile(&reference).unwrap().as_ref(), &static_bind)
            .unwrap();
        if gpu_pos && i > 0 {
            be.upload(pb.as_ref(), bytemuck::cast_slice(&[12345u32]))
                .unwrap();
        }
        let result = be.execute(replay.as_ref(), &replay_bind);
        if wrong_offset {
            let error = result.expect_err("missing image offset must fail before replay");
            assert!(error.to_string().contains("position contract mismatch"));
            for cache in [&rk, &rv] {
                let mut bytes = vec![0u8; cache_bytes];
                be.download(cache.as_ref(), &mut bytes).unwrap();
                assert!(
                    bytes.iter().all(|&byte| byte == 0),
                    "invalid replay wrote KV"
                );
            }
            return;
        }
        result.unwrap();
        let mut actual = vec![0f32; row];
        let mut expected = vec![0f32; row];
        be.download(ro.as_ref(), bytemuck::cast_slice_mut(&mut actual))
            .unwrap();
        be.download(so.as_ref(), bytemuck::cast_slice_mut(&mut expected))
            .unwrap();
        let error = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 0.005, "step {i}: attention error {error}");
        let mut aq = vec![0u8; row * 2];
        let mut eq = vec![0u8; row * 2];
        be.download(rq.as_ref(), &mut aq).unwrap();
        be.download(sq.as_ref(), &mut eq).unwrap();
        assert_eq!(
            aq, eq,
            "step {i}: Q must use the logical position, including interleaved heads"
        );
    }
    let mut actual = vec![0u8; cache_bytes];
    let mut expected = vec![0u8; cache_bytes];
    be.download(rk.as_ref(), &mut actual).unwrap();
    be.download(sk.as_ref(), &mut expected).unwrap();
    assert_eq!(
        actual, expected,
        "K must rotate at logical positions and land at physical KV rows"
    );
    be.download(rv.as_ref(), &mut actual).unwrap();
    be.download(sv.as_ref(), &mut expected).unwrap();
    assert_eq!(actual, expected, "V writes must keep physical positions");
}

#[test]
#[ignore = "requires Vulkan"]
fn compressed_image_plain_replay_gpu_positions() {
    exercise(false, false, false, true, 816, false)
}
#[test]
#[ignore = "requires Vulkan"]
fn compressed_image_interleaved_replay_gpu_positions() {
    exercise(true, false, false, true, 816, false)
}
#[test]
#[ignore = "requires Vulkan"]
fn compressed_image_replay_cpu_position_fallback() {
    exercise(true, false, false, false, 816, false)
}
#[test]
#[ignore = "requires Vulkan"]
fn compressed_image_q8_replay_gpu_positions() {
    exercise(false, false, true, true, 816, false)
}
#[test]
#[ignore = "requires Vulkan"]
fn compressed_image_standalone_rope_replay() {
    exercise(false, true, false, true, 816, false)
}
#[test]
#[ignore = "requires Vulkan"]
fn text_only_replay_keeps_equal_positions() {
    exercise(true, false, false, true, 0, false)
}

#[test]
#[ignore = "requires Vulkan"]
fn missing_image_offset_fails_before_gpu_replay_writes_kv() {
    exercise(false, false, false, true, 816, true)
}

#[test]
#[ignore = "requires Vulkan"]
fn missing_image_offset_fails_before_host_position_replay_writes_kv() {
    exercise(false, false, false, false, 816, true)
}
