//! Real segmented storage, with the original table-based kernel as the numeric oracle.
use super::*;
use infr_core::backend::SegmentedKvSpec;
use infr_core::{DType, TensorDesc};

#[test]
#[ignore = "requires a Vulkan GPU"]
fn segment_prefix_matches_table_kernel_and_grows() -> Result<()> {
    let be_ = VulkanBackend::new_on(0)?;
    be_.init_unified_vram(32 << 20)?;
    let (hd, nkv, segment_rows) = (256usize, 2usize, 2048usize);
    let elements = segment_rows * nkv * hd;
    let spec = SegmentedKvSpec {
        logical_bytes: elements * 2 * 17 / 16,
        segment_bytes: elements * 17 / 16,
        segment_elements: elements,
        max_segments: 2,
    };
    let k = be_.alloc_segmented_kv(spec)?.unwrap();
    let v = be_.alloc_segmented_kv(spec)?.unwrap();
    be_.ensure_segmented_kv(k.as_ref(), 2)?;
    be_.ensure_segmented_kv(v.as_ref(), 2)?;
    for (side, cache) in [k.as_ref(), v.as_ref()].into_iter().enumerate() {
        for (segment, storage) in crate::as_segmented_kv(cache)
            .unwrap()
            .segments
            .lock()
            .unwrap()
            .iter()
            .enumerate()
        {
            let mut bytes = vec![0u8; spec.segment_bytes];
            for (i, byte) in bytes[..elements].iter_mut().enumerate() {
                *byte = ((i * 17 + segment * 37 + side * 11) % 63) as u8;
                *byte = (*byte as i8 - 31) as u8;
            }
            for scale in bytes[elements..].chunks_exact_mut(2) {
                scale.copy_from_slice(&half::f16::from_f32(0.015625).to_bits().to_ne_bytes());
            }
            be_.upload(storage, &bytes)?;
        }
    }
    for nh in [16usize, 32] {
        let q = be_.alloc(nh * hd * 2, BufferUsage::Activations)?;
        let query = (0..nh * hd)
            .map(|i| half::f16::from_f32((i % 37) as f32 * 0.03125 - 0.5).to_bits())
            .collect::<Vec<_>>();
        be_.upload(q.as_ref(), bytemuck::cast_slice(&query))?;
        for len in [1024usize, 2047, 2048, 2049, 4095] {
            let chunk =
                split_k_chunk_count_cap(len, infr_core::tier::adaptive_chunk(len, &ATTN_SPLIT));
            let chunks = len.div_ceil(chunk);
            let alloc = |n| be_.alloc(n * 4, BufferUsage::Activations);
            let (pm, pl, acc) = (
                alloc(nh * chunks)?,
                alloc(nh * chunks)?,
                alloc(nh * chunks * hd)?,
            );
            let reference = be_.alloc(nh * hd * 4, BufferUsage::Readback)?;
            let actual = be_.alloc(nh * hd * 4, BufferUsage::Readback)?;
            let scale = 1.0 / (hd as f32).sqrt();
            let rec = be_.recorder()?;
            let fast = rec
                .segmented_decode_fast_shape(false, 1, None, true, true, hd, nkv, nh, 0, chunk)
                && rec.gqa4_decode_enabled();
            let view = single_segment_decode_view(
                &rec,
                k.as_ref(),
                v.as_ref(),
                1,
                len,
                nh,
                nkv,
                hd,
                chunk,
                0,
                None,
                true,
                true,
            );
            assert_eq!(view.is_some(), fast && len <= segment_rows);
            let (kt, shift) = segmented_kv_view(k.as_ref()).unwrap();
            let (vt, _) = segmented_kv_view(v.as_ref()).unwrap();
            rec.attention_kv_split_segmented(
                q.as_ref(),
                kt,
                vt,
                reference.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                acc.as_ref(),
                1,
                len - 1,
                len,
                nh,
                nkv,
                hd,
                chunk,
                chunks,
                scale,
                0,
                true,
                true,
                shift,
            );
            rec.finish()?;
            let mut graph = Graph::new();
            let qid = graph.input(TensorDesc::new(vec![nh * hd], DType::F16));
            let kid = graph.input(TensorDesc::new(vec![elements * 2], DType::Q8_0));
            let vid = graph.input(TensorDesc::new(vec![elements * 2], DType::Q8_0));
            let dst = graph.output(TensorDesc::new(vec![nh * hd], DType::F32));
            graph.push(Op::Attention {
                q: qid,
                k_cache: kid,
                v_cache: vid,
                dst,
                rows: 1,
                kv_len: len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale,
                mask: AttnMask::Causal,
                pos: (len - 1) as u32,
                sinks: None,
            });
            let mut bindings = Bindings::new();
            bindings.bind(qid, q.as_ref());
            bindings.bind(kid, k.as_ref());
            bindings.bind(vid, v.as_ref());
            bindings.bind(dst, actual.as_ref());
            let plan = be_.compile(&graph)?;
            be_.execute(plan.as_ref(), &bindings)?;
            let mut expected = vec![0u32; nh * hd];
            let mut got = expected.clone();
            be_.download(reference.as_ref(), bytemuck::cast_slice_mut(&mut expected))?;
            be_.download(actual.as_ref(), bytemuck::cast_slice_mut(&mut got))?;
            assert_eq!(
                got,
                expected,
                "nh={nh} len={len} admitted={}",
                view.is_some()
            );
            assert!(got.iter().all(|bits| f32::from_bits(*bits).is_finite()));
            println!(
                "segment prefix nh={nh} len={len} admitted={} bit_exact=true",
                view.is_some()
            );
        }
    }
    be_.release_segmented_kv(k.as_ref())?;
    let rec = be_.recorder()?;
    assert!(single_segment_decode_view(
        &rec,
        k.as_ref(),
        v.as_ref(),
        1,
        1024,
        16,
        nkv,
        hd,
        64,
        0,
        None,
        true,
        true
    )
    .is_none());
    rec.discard()?;
    Ok(())
}
