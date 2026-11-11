//! Compare the hd128 coupled-Q8 decode specialization with the generic split path.
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

fn run(
    fast: bool,
    len: usize,
    chunk: usize,
    capacity: usize,
    nh: usize,
    nkv: usize,
) -> (Vec<u8>, Vec<u8>, Vec<&'static str>) {
    let mut cfg = Config::default();
    cfg.device.dev = std::env::var("INFR_DEV").ok();
    cfg.kernels.vulkan.attn_decode = fast;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let hd = 128usize;
    assert!(capacity >= len);
    let cap = capacity * nkv * hd;
    let seed = std::env::var("MOE4ALL_Q8_INPUT_SEED")
        .ok()
        .map(|value| value.parse::<usize>().unwrap())
        .unwrap_or(0);
    let mix = |i: usize| {
        let mut x = (i as u32)
            .wrapping_add(seed as u32)
            .wrapping_mul(0x9e37_79b9);
        x ^= x >> 16;
        x = x.wrapping_mul(0x85eb_ca6b);
        x ^ (x >> 13)
    };
    let q: Vec<u8> = (0..nh * hd)
        .flat_map(|i| half::f16::from_f32(((mix(i) % 8001) as f32 - 4000.0) / 1000.0).to_le_bytes())
        .collect();
    let data = |salt: usize| {
        let mut out = vec![0u8; cap + cap / 32 * 2];
        for (i, b) in out[..cap].iter_mut().enumerate() {
            *b = mix(i.wrapping_add(salt)) as u8;
        }
        for (i, b) in out[cap..].chunks_exact_mut(2).enumerate() {
            b.copy_from_slice(
                &half::f16::from_f32(((mix(i.wrapping_add(salt)) % 10_000 + 1) as f32) / 100_000.0)
                    .to_le_bytes(),
            );
        }
        out
    };
    let qb = be.alloc(q.len(), BufferUsage::Activations).unwrap();
    be.upload(qb.as_ref(), &q).unwrap();
    let kb = be.alloc(cap + cap / 16, BufferUsage::KvCache).unwrap();
    let vb = be.alloc(cap + cap / 16, BufferUsage::KvCache).unwrap();
    be.upload(kb.as_ref(), &data(13)).unwrap();
    be.upload(vb.as_ref(), &data(29)).unwrap();
    let ka = kb.device_addr().unwrap();
    let va = vb.device_addr().unwrap();
    let n_chunks = capacity.div_ceil(chunk);
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let bytes = nh * hd * 4;
    let read = |b: &dyn Buffer| {
        let mut output = vec![0u8; bytes];
        be.download(b, &mut output).unwrap();
        output
    };
    let stat = be.alloc(bytes, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_kv_split_at(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        ka,
        va,
        stat.as_ref(),
        pm.as_ref(),
        pl.as_ref(),
        pacc.as_ref(),
        1,
        len - 1,
        len,
        nh,
        nkv,
        hd,
        chunk,
        n_chunks,
        0.0,
        0,
        None,
        true,
        true,
        cap,
        false,
        None,
    );
    rec.finish().unwrap();
    let stat = read(stat.as_ref());
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[(len - 1) as u32, len as u32]),
    )
    .unwrap();
    let args = be.alloc(16, BufferUsage::Activations).unwrap();
    let replay = be.alloc(bytes, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh, chunk, 512, 0);
    rec.attention_kv_split_dynac_at(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        ka,
        va,
        replay.as_ref(),
        pm.as_ref(),
        pl.as_ref(),
        pacc.as_ref(),
        params.as_ref(),
        args.as_ref(),
        nh,
        nkv,
        hd,
        chunk,
        n_chunks,
        0.0,
        0,
        true,
        false,
        cap,
    );
    rec.finish().unwrap();
    let replay = read(replay.as_ref());
    (stat, replay, be.built_kernel_names())
}

#[test]
#[ignore = "requires a Vulkan GPU with subgroup-size control"]
fn hd128_q8_static_and_replay_match_generic() {
    let compare = |old: &[u8], new: &[u8], label: &str| {
        let mut max = 0f32;
        let mut count = 0usize;
        for (a, b) in old.chunks_exact(4).zip(new.chunks_exact(4)) {
            let x = f32::from_ne_bytes(a.try_into().unwrap());
            let y = f32::from_ne_bytes(b.try_into().unwrap());
            assert!(x.is_finite() && y.is_finite());
            if a != b {
                count += 1;
            }
            max = max.max((x - y).abs());
        }
        assert_eq!(count, 0, "{label}: max_abs={max:e}");
        assert!(old
            .chunks_exact(4)
            .any(|v| f32::from_ne_bytes(v.try_into().unwrap()).abs() > 1e-6));
    };
    for (len, chunk) in [
        (19, 64),
        (33, 64),
        (64, 64),
        (65, 64),
        (127, 64),
        (255, 128),
        (257, 256),
        (513, 512),
        (1000, 256),
        (2048, 512),
        (32_768, 512),
    ] {
        let (old_static, old_replay, old_names) = run(false, len, chunk, len, 8, 2);
        let (new_static, new_replay, new_names) = run(true, len, chunk, len, 8, 2);
        assert!(old_names
            .iter()
            .all(|name| !name.starts_with("attn_decode_hd128_q8")));
        assert!(new_names.contains(&"attn_decode_hd128_q8"));
        assert!(new_names.contains(&"attn_decode_hd128_q8_dynac"));
        for (old, new, label) in [
            (&old_static, &new_static, "static"),
            (&old_replay, &new_replay, "replay"),
        ] {
            compare(old, new, &format!("{label} len={len} chunk={chunk}"));
        }
    }
    for len in [64, 128, 257] {
        let (old_static, old_replay, _) = run(false, len, 64, 8192, 16, 8);
        let (new_static, new_replay, names) = run(true, len, 64, 8192, 16, 8);
        assert!(names.contains(&"attn_decode_hd128_q8_dynac"));
        compare(&old_static, &new_static, &format!("Qwen static len={len}"));
        compare(&old_replay, &new_replay, &format!("Qwen replay len={len}"));
    }
}
