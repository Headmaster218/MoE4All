//! Real segmented storage, with the original table-based kernel as the numeric oracle.
use super::*;
use infr_core::backend::SegmentedKvSpec;
use infr_core::{DType, TensorDesc};

#[test]
#[ignore = "requires a Vulkan GPU"]
fn segment_prefix_matches_table_kernel_and_grows() -> Result<()> {
    for gqa4 in [false, true] {
        let mut cfg = infr_core::config::Config::default();
        cfg.kernels.vulkan.q8_decode_gqa4 = gqa4;
        cfg.kernels.vulkan.q8_decode_chunk1024 = true;
        let be_ = VulkanBackend::new_on_with(0, Arc::new(cfg))?;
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
                crate::recorder::with_segmented_reference(true, || {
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
                });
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
                if len == 2049 {
                    for chunk in [300usize, 1024] {
                        let chunks = len.div_ceil(chunk);
                        for old in [true, false] {
                            let rec = be_.recorder()?;
                            crate::recorder::with_segmented_reference(old, || {
                                rec.attention_kv_split_segmented(
                                    q.as_ref(),
                                    kt,
                                    vt,
                                    if old {
                                        reference.as_ref()
                                    } else {
                                        actual.as_ref()
                                    },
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
                            });
                            rec.finish()?;
                        }
                        be_.download(reference.as_ref(), bytemuck::cast_slice_mut(&mut expected))?;
                        be_.download(actual.as_ref(), bytemuck::cast_slice_mut(&mut got))?;
                        assert_eq!(got, expected, "manual chunk={chunk}; nh={nh} gqa4={gqa4}");
                    }
                }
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
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan0; paired 30K/150K segmented KV experiment"]
fn segmented_chunk_hoist_parity_and_abba() -> Result<()> {
    use ash::vk;
    let be_ = VulkanBackend::new_on(0)?;
    be_.init_unified_vram(1536 << 20)?;
    let (hd, nkv, nh, segment_rows) = (256usize, 2usize, 16usize, 32768usize);
    let elements = segment_rows * nkv * hd;
    let spec = SegmentedKvSpec {
        logical_bytes: elements * 5 * 17 / 16,
        segment_bytes: elements * 17 / 16,
        segment_elements: elements,
        max_segments: 5,
    };
    let mut caches = Vec::new();
    // Five independent layers exceed the XTX's L2 even at 30K.
    for layer in 0..5 {
        let k = be_.alloc_segmented_kv(spec)?.unwrap();
        let v = be_.alloc_segmented_kv(spec)?.unwrap();
        for (side, cache) in [k.as_ref(), v.as_ref()].into_iter().enumerate() {
            be_.ensure_segmented_kv(cache, 5)?;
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
                    *byte =
                        (((i * 17 + segment * 37 + side * 11 + layer * 7) % 63) as i8 - 31) as u8;
                }
                for scale in bytes[elements..].chunks_exact_mut(2) {
                    scale.copy_from_slice(&half::f16::from_f32(0.015625).to_bits().to_ne_bytes());
                }
                be_.upload(storage, &bytes)?;
            }
        }
        caches.push((k, v));
    }
    let q = be_.alloc(nh * hd * 2, BufferUsage::Activations)?;
    let query = (0..nh * hd)
        .map(|i| half::f16::from_f32((i % 37) as f32 * 0.03125 - 0.5).to_bits())
        .collect::<Vec<_>>();
    be_.upload(q.as_ref(), bytemuck::cast_slice(&query))?;
    let dev = &be_.shared.device;
    let pool = unsafe {
        dev.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )
    }
    .map_err(|e| be(format!("segmented experiment query: {e}")))?;
    for len in [30720usize, 32767, 32768, 32769, 150528] {
        let chunk = 512usize;
        let chunks = len.div_ceil(chunk);
        let pm = be_.alloc(nh * chunks * 4, BufferUsage::Activations)?;
        let pl = be_.alloc(nh * chunks * 4, BufferUsage::Activations)?;
        let acc = be_.alloc(nh * chunks * hd * 4, BufferUsage::Activations)?;
        let outputs = (0..5)
            .map(|_| be_.alloc(nh * hd * 4, BufferUsage::Readback))
            .collect::<Result<Vec<_>>>()?;
        let record = |reference| {
            crate::recorder::with_segmented_reference(reference, || -> Result<_> {
                let rec = be_.recorder_persistent()?;
                rec.timestamp_bookend(pool, true);
                for _ in 0..3 {
                    for ((k, v), out) in caches.iter().zip(&outputs) {
                        let (kt, shift) = segmented_kv_view(k.as_ref()).unwrap();
                        let (vt, _) = segmented_kv_view(v.as_ref()).unwrap();
                        rec.attention_kv_split_segmented(
                            q.as_ref(),
                            kt,
                            vt,
                            out.as_ref(),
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
                            1. / (hd as f32).sqrt(),
                            0,
                            true,
                            true,
                            shift,
                        );
                    }
                }
                rec.timestamp_bookend(pool, false);
                rec.finish_record()
            })
        };
        let reference = record(true)?;
        let candidate = record(false)?;
        reference.replay()?;
        let mut expected = Vec::new();
        for out in &outputs {
            let mut values = vec![0u32; nh * hd];
            be_.download(out.as_ref(), bytemuck::cast_slice_mut(&mut values))?;
            expected.push(values);
        }
        candidate.replay()?;
        for (out, expected) in outputs.iter().zip(expected) {
            let mut actual = vec![0u32; nh * hd];
            be_.download(out.as_ref(), bytemuck::cast_slice_mut(&mut actual))?;
            assert_eq!(actual, expected, "segmented hoist len={len}");
        }
        let mut samples = [Vec::new(), Vec::new()];
        for arm in [0, 1, 1, 0, 0, 1, 1, 0] {
            if arm == 0 {
                reference.replay()?;
            } else {
                candidate.replay()?;
            }
            let mut ticks = [0u64; 2];
            unsafe {
                dev.get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| be(format!("segmented experiment ticks: {e}")))?;
            samples[arm].push(
                (ticks[1] - ticks[0]) as f64 * be_.shared.submit_timestamp_period_ns as f64
                    / 1000.
                    / 15.,
            );
        }
        for s in &mut samples {
            s.sort_by(f64::total_cmp);
        }
        println!("SEGMENT_HOIST len={len} old_us={} new_us={} bit_exact=true independent_layers=5 repeats=3",
            (samples[0][1]+samples[0][2])/2.,(samples[1][1]+samples[1][2])/2.);
    }
    unsafe { dev.destroy_query_pool(pool, None) };
    Ok(())
}

#[test]
#[ignore = "serial Vulkan0 generic segmented f32 reader qualification and ABBA"]
fn generic_segmented_hoist_parity_and_abba() -> Result<()> {
    use ash::vk;
    for (hd, nkv, rows, kq, vq, len) in [
        (128usize, 2usize, 1usize, false, false, 30720usize),
        (128, 2, 2, true, true, 32767),
        (128, 2, 2, true, true, 32768),
        (128, 2, 2, true, true, 32769),
        (256, 4, 4, true, false, 32769),
        (256, 4, 4, false, true, 32769),
        (512, 1, 8, true, true, 32769),
        (128, 2, 8, true, true, 32769),
        (256, 2, 8, true, true, 32769),
        (256, 2, 1, false, false, 32769),
        (128, 2, 1, false, false, 150528),
    ] {
        let be_ = VulkanBackend::new_on(0)?;
        be_.init_unified_vram(1536 << 20)?;
        let nh = nkv
            * if rows == 8 || hd == 256 && rows == 1 {
                8
            } else {
                4
            };
        let segment_rows = 32768usize;
        let elements = segment_rows * nkv * hd;
        let count = len.div_ceil(segment_rows);
        let mut caches = Vec::new();
        for layer in 0..3 {
            let mut sides = Vec::new();
            for (side, q8) in [kq, vq].into_iter().enumerate() {
                let bytes = if q8 { elements * 17 / 16 } else { elements * 2 };
                let spec = SegmentedKvSpec {
                    logical_bytes: bytes * count,
                    segment_bytes: bytes,
                    segment_elements: elements,
                    max_segments: count,
                };
                let cache = be_.alloc_segmented_kv(spec)?.unwrap();
                be_.ensure_segmented_kv(cache.as_ref(), count)?;
                for (seg, storage) in crate::as_segmented_kv(cache.as_ref())
                    .unwrap()
                    .segments
                    .lock()
                    .unwrap()
                    .iter()
                    .enumerate()
                {
                    let mut data = vec![0u8; bytes];
                    if q8 {
                        for (i, b) in data[..elements].iter_mut().enumerate() {
                            *b = (((i * 17 + seg * 37 + side * 11 + layer * 7) % 63) as i8 - 31)
                                as u8;
                        }
                        for s in data[elements..].chunks_exact_mut(2) {
                            s.copy_from_slice(
                                &half::f16::from_f32(0.015625).to_bits().to_ne_bytes(),
                            );
                        }
                    } else {
                        for (i, b) in data.chunks_exact_mut(2).enumerate() {
                            b.copy_from_slice(
                                &half::f16::from_f32(
                                    ((i * 17 + seg * 37 + side * 11 + layer * 7) % 63) as f32
                                        * 0.015625
                                        - 0.5,
                                )
                                .to_bits()
                                .to_ne_bytes(),
                            );
                        }
                    }
                    be_.upload(storage, &data)?;
                }
                sides.push(cache);
            }
            caches.push(sides);
        }
        let q = be_.alloc(rows * nh * hd * 2, BufferUsage::Activations)?;
        let host = (0..rows * nh * hd)
            .map(|i| half::f16::from_f32((i % 37) as f32 * 0.03125 - 0.5).to_bits())
            .collect::<Vec<_>>();
        be_.upload(q.as_ref(), bytemuck::cast_slice(&host))?;
        let dev = &be_.shared.device;
        let pool = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }
        .map_err(|e| be(format!("generic hoist pool: {e}")))?;
        let chunk = 512usize;
        let chunks = len.div_ceil(chunk);
        let pm = be_.alloc(rows * nh * chunks * 4, BufferUsage::Activations)?;
        let pl = be_.alloc(rows * nh * chunks * 4, BufferUsage::Activations)?;
        let acc = be_.alloc(rows * nh * chunks * hd * 4, BufferUsage::Activations)?;
        let outs = (0..3)
            .map(|_| be_.alloc(rows * nh * hd * 4, BufferUsage::Readback))
            .collect::<Result<Vec<_>>>()?;
        let record = |reference| {
            crate::recorder::with_segmented_reference(reference, || -> Result<_> {
                let rec = be_.recorder_persistent()?;
                rec.timestamp_bookend(pool, true);
                for _ in 0..3 {
                    for (sides, out) in caches.iter().zip(&outs) {
                        let (kt, shift) = segmented_kv_view(sides[0].as_ref()).unwrap();
                        let (vt, _) = segmented_kv_view(sides[1].as_ref()).unwrap();
                        rec.attention_kv_split_segmented(
                            q.as_ref(),
                            kt,
                            vt,
                            out.as_ref(),
                            pm.as_ref(),
                            pl.as_ref(),
                            acc.as_ref(),
                            rows,
                            len - rows,
                            len,
                            nh,
                            nkv,
                            hd,
                            chunk,
                            chunks,
                            1. / (hd as f32).sqrt(),
                            0,
                            kq,
                            vq,
                            shift,
                        );
                    }
                }
                rec.timestamp_bookend(pool, false);
                rec.finish_record()
            })
        };
        let reference = record(true)?;
        let candidate = record(false)?;
        reference.replay()?;
        let mut expected = Vec::new();
        for out in &outs {
            let mut v = vec![0u32; rows * nh * hd];
            be_.download(out.as_ref(), bytemuck::cast_slice_mut(&mut v))?;
            expected.push(v);
        }
        candidate.replay()?;
        for (out, expected) in outs.iter().zip(expected) {
            let mut v = vec![0u32; rows * nh * hd];
            be_.download(out.as_ref(), bytemuck::cast_slice_mut(&mut v))?;
            assert_eq!(v, expected, "hd={hd} rows={rows} kq={kq} vq={vq} len={len}");
        }
        let mut samples = [Vec::new(), Vec::new()];
        for arm in [0, 1, 1, 0, 0, 1, 1, 0] {
            if arm == 0 {
                reference.replay()?;
            } else {
                candidate.replay()?;
            }
            let mut ticks = [0u64; 2];
            unsafe {
                dev.get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| be(format!("generic ticks: {e}")))?;
            samples[arm].push(
                (ticks[1] - ticks[0]) as f64 * be_.shared.submit_timestamp_period_ns as f64 / 9000.,
            );
        }
        for s in &mut samples {
            s.sort_by(f64::total_cmp);
        }
        println!(
            "GENERIC_HOIST hd={hd} nkv={nkv} rows={rows} kq={kq} vq={vq} len={len} old_us={} new_us={} bit_exact=true",
            (samples[0][1] + samples[0][2]) / 2.,
            (samples[1][1] + samples[1][2]) / 2.
        );
        unsafe { dev.destroy_query_pool(pool, None) };
    }
    Ok(())
}
