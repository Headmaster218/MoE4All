//! Compare non-coopmat prefill attention with its safe fallback at a real long-prompt shape.
use infr_core::{
    backend::{Backend, Bindings, BufferUsage},
    config::Config,
    graph::{AttnMask, Graph, Op},
    DType, TensorDesc,
};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

#[test]
#[ignore = "requires a Vulkan GPU with 256-thread workgroups and 32KiB shared memory"]
fn long_prefill_ncfa_and_fallback_match_cpu_samples() {
    let (rows, nh, nkv) = (3101usize, 15usize, 5usize);
    let hd = std::env::var("MOE4ALL_ATTN_HD")
        .ok()
        .map(|value| value.parse::<usize>().unwrap())
        .unwrap_or(64);
    assert!(hd > 0 && hd <= 128 && hd.is_multiple_of(4));
    let stress = std::env::var_os("MOE4ALL_ATTN_STRESS").is_some();
    let input = |n: usize, salt: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let mut x = (((i.wrapping_mul(37) + salt) % 1001) as f32 - 500.0) / 1000.0;
                if stress && salt != 29 {
                    x *= 4.0;
                }
                half::f16::from_f32(x).to_le_bytes()
            })
            .collect()
    };
    let q = input(rows * nh * hd, 7);
    let k = input(rows * nkv * hd, 13);
    let v = input(rows * nkv * hd, 29);
    let run = |ncfa: bool| -> Vec<f32> {
        let mut cfg = Config::default();
        cfg.device.dev = std::env::var("INFR_DEV").ok();
        cfg.kernels.vulkan.coopmat = false;
        cfg.kernels.vulkan.nc_fa = ncfa;
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        let mut g = Graph::new();
        let qi = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let ki = g.input(TensorDesc::new(vec![rows, nkv, hd], DType::F16));
        let vi = g.input(TensorDesc::new(vec![rows, nkv, hd], DType::F16));
        let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst: yi,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 0.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
        });
        let qb = be.alloc(q.len(), BufferUsage::Activations).unwrap();
        let kb = be.alloc(k.len(), BufferUsage::KvCache).unwrap();
        let vb = be.alloc(v.len(), BufferUsage::KvCache).unwrap();
        let out = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
        be.upload(qb.as_ref(), &q).unwrap();
        be.upload(kb.as_ref(), &k).unwrap();
        be.upload(vb.as_ref(), &v).unwrap();
        let plan = be.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(qi, qb.as_ref())
            .bind(ki, kb.as_ref())
            .bind(vi, vb.as_ref())
            .bind(yi, out.as_ref());
        be.execute(plan.as_ref(), &bind).unwrap();
        let mut result = vec![0f32; rows * nh * hd];
        be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut result))
            .unwrap();
        result
    };
    let fallback = run(false);
    let ncfa = run(true);
    let half_at = |bytes: &[u8], idx: usize| {
        half::f16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]).to_f32()
    };
    let mut overall_max = 0f32;
    for (&a, &b) in fallback.iter().zip(&ncfa) {
        assert!(a.is_finite() && b.is_finite());
        overall_max = overall_max.max((a - b).abs());
    }
    for r in [0usize, 63, 1023, 2048, 3100] {
        let h = 0usize;
        let kvh = h / (nh / nkv);
        let mut scores = Vec::with_capacity(r + 1);
        for j in 0..=r {
            let mut dot = 0f32;
            for d in 0..hd {
                dot += half_at(&q, (r * nh + h) * hd + d) * half_at(&k, (j * nkv + kvh) * hd + d);
            }
            scores.push(dot / (hd as f32).sqrt());
        }
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let norm: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
        let mut old_max = 0f32;
        let mut new_max = 0f32;
        for d in 0..hd {
            let mut want = 0f32;
            for (j, s) in scores.iter().enumerate() {
                want += (s - mx).exp() / norm * half_at(&v, (j * nkv + kvh) * hd + d);
            }
            let idx = (r * nh + h) * hd + d;
            old_max = old_max.max((fallback[idx] - want).abs());
            new_max = new_max.max((ncfa[idx] - want).abs());
        }
        eprintln!("row={r} fallback_abs={old_max:e} ncfa_abs={new_max:e}");
        assert!(old_max < 1e-3 && new_max < 1e-3);
    }
    eprintln!("full_output_max_abs={overall_max:e}");
    assert!(overall_max < 1e-3);
}

#[test]
#[ignore = "requires a Vulkan GPU with less than 47616 bytes of shared memory"]
fn hd512_falls_back_when_shared_memory_is_too_small() {
    let make_backend = |ncfa| {
        let mut cfg = Config::default();
        cfg.device.dev = std::env::var("INFR_DEV").ok();
        cfg.kernels.vulkan.coopmat = false;
        cfg.kernels.vulkan.nc_fa = ncfa;
        VulkanBackend::new_with(Arc::new(cfg)).unwrap()
    };
    let enabled = make_backend(true);
    if enabled.max_shared_memory_bytes() >= 47_616 {
        eprintln!("skip: device can run the HD512 tile");
        return;
    }
    let disabled = make_backend(false);
    let (rows, nh, nkv, hd) = (128usize, 4usize, 2usize, 512usize);
    let data = |n: usize, salt: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let x = (((i.wrapping_mul(31) + salt) % 257) as f32 - 128.0) / 256.0;
                half::f16::from_f32(x).to_le_bytes()
            })
            .collect()
    };
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
    let k = g.input(TensorDesc::new(vec![rows, nkv, hd], DType::F16));
    let v = g.input(TensorDesc::new(vec![rows, nkv, hd], DType::F16));
    let y = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: v,
        dst: y,
        rows: rows as u32,
        kv_len: rows as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 0.0,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
    });
    let bound = [
        (q, data(rows * nh * hd, 1)),
        (k, data(rows * nkv * hd, 2)),
        (v, data(rows * nkv * hd, 3)),
    ];
    let reference = infr_testkit::run_graph(&disabled, &g, &bound, y, rows * nh * hd);
    let actual = infr_testkit::run_graph(&enabled, &g, &bound, y, rows * nh * hd);
    assert!(reference.iter().all(|x| x.is_finite()));
    assert_eq!(reference, actual);
}

#[test]
#[ignore = "requires a Vulkan GPU with 256-thread workgroups and 32KiB shared memory"]
fn q8_prefill_matches_its_f16_dequantized_inputs() {
    let mut cfg = Config::default();
    cfg.device.dev = std::env::var("INFR_DEV").ok();
    cfg.kernels.vulkan.coopmat = false;
    cfg.kernels.vulkan.nc_fa = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (rows, nh, nkv, hd) = (3101usize, 4usize, 2usize, 64usize);
    let q: Vec<u8> = (0..rows * nh * hd)
        .flat_map(|i| half::f16::from_f32(((i * 13 % 251) as f32 - 125.0) / 256.0).to_le_bytes())
        .collect();
    let make_kv = |salt: usize| -> (Vec<u8>, Vec<u8>) {
        let cap = rows * nkv * hd;
        assert_eq!(cap % 64, 0);
        let mut q8 = vec![0u8; cap + cap / 32 * 2];
        let mut f16 = Vec::with_capacity(cap * 2);
        for block in 0..cap / 32 {
            let scale = half::f16::from_f32(0.002 + (block % 17) as f32 * 0.0002);
            q8[cap + block * 2..cap + block * 2 + 2].copy_from_slice(&scale.to_le_bytes());
            for j in 0..32 {
                let code = (((block * 13 + j * 17 + salt) % 255) as i32 - 127) as i8;
                q8[block * 32 + j] = code as u8;
                f16.extend_from_slice(
                    &half::f16::from_f32(scale.to_f32() * code as f32).to_le_bytes(),
                );
            }
        }
        (q8, f16)
    };
    let (kq, kf) = make_kv(3);
    let (vq, vf) = make_kv(11);
    let run = |dtype: DType, k: &[u8], v: &[u8]| -> Vec<f32> {
        let mut g = Graph::new();
        let qi = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let ki = g.input(TensorDesc::new(vec![rows, nkv, hd], dtype));
        let vi = g.input(TensorDesc::new(vec![rows, nkv, hd], dtype));
        let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst: yi,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 0.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
        });
        let qb = be.alloc(q.len(), BufferUsage::Activations).unwrap();
        let kb = be.alloc(k.len(), BufferUsage::KvCache).unwrap();
        let vb = be.alloc(v.len(), BufferUsage::KvCache).unwrap();
        let out = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
        be.upload(qb.as_ref(), &q).unwrap();
        be.upload(kb.as_ref(), k).unwrap();
        be.upload(vb.as_ref(), v).unwrap();
        let plan = be.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(qi, qb.as_ref())
            .bind(ki, kb.as_ref())
            .bind(vi, vb.as_ref())
            .bind(yi, out.as_ref());
        be.execute(plan.as_ref(), &bind).unwrap();
        let mut result = vec![0f32; rows * nh * hd];
        be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut result))
            .unwrap();
        result
    };
    let f16 = run(DType::F16, &kf, &vf);
    let q8 = run(DType::Q8_0, &kq, &vq);
    assert!(f16.iter().all(|x| x.is_finite()));
    assert_eq!(f16, q8);
}
