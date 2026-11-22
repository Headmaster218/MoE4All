//! Binding-safe lowering of ordinary CopyStrided/Linear/CopyStrided groups.
//! This leaves the semantic graph and its CPU implementation unchanged.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct GroupedProjection {
    pub x: TensorId,
    pub weight: TensorId,
    pub dst: TensorId,
    pub input: u32,
    pub output: u32,
    pub groups: u32,
}

pub(super) fn at(graph: &Graph, start: usize) -> Option<GroupedProjection> {
    let Op::CopyStrided {
        src,
        src_off: 0,
        src_stride,
        rows: 1,
        n,
        ..
    } = *graph.ops.get(start)?
    else {
        return None;
    };
    if n == 0 || !src_stride.is_multiple_of(n) {
        return None;
    }
    let groups = src_stride / n;
    if !(2..=32).contains(&groups) || !n.is_multiple_of(256) {
        return None;
    }
    let Op::Linear { weight, out_f, .. } = *graph.ops.get(start + 1)? else {
        return None;
    };
    let Op::CopyStrided { dst, .. } = *graph.ops.get(start + 2)? else {
        return None;
    };
    let end = start.checked_add(groups as usize * 3)?;
    let following = graph.ops.get(end..)?;
    let weights = groups.checked_mul(n)?.checked_mul(out_f)?;
    if out_f == 0
        || graph.desc(weight).dtype != infr_core::DType::Q5K
        || graph.kind(weight) != TensorKind::Weight
        || graph.desc(weight).numel() < weights as usize
        || graph.desc(src).dtype != infr_core::DType::F32
        || graph.desc(dst).dtype != infr_core::DType::F32
        || graph.desc(src).numel() < groups.checked_mul(n)? as usize
        || graph.desc(dst).numel() < groups.checked_mul(out_f)? as usize
    {
        return None;
    }
    let mut temporaries = HashSet::new();
    for group in 0..groups {
        let i = start + group as usize * 3;
        let Op::CopyStrided {
            src: x,
            src_off,
            src_stride: xs,
            dst: a,
            dst_off: 0,
            dst_stride: ast,
            rows: 1,
            n: k,
        } = *graph.ops.get(i)?
        else {
            return None;
        };
        let Op::Linear {
            x: ax,
            weight: w,
            dst: b,
            m: 1,
            in_f,
            out_f: nf,
            w_off,
        } = *graph.ops.get(i + 1)?
        else {
            return None;
        };
        let Op::CopyStrided {
            src: bx,
            src_off: 0,
            src_stride: bst,
            dst: y,
            dst_off,
            dst_stride: ys,
            rows: 1,
            n: bn,
        } = *graph.ops.get(i + 2)?
        else {
            return None;
        };
        if x != src
            || xs != groups * n
            || src_off != group * n
            || ast != n
            || k != n
            || ax != a
            || w != weight
            || in_f != n
            || nf != out_f
            || w_off != group * n * out_f
            || bx != b
            || bst != out_f
            || y != dst
            || dst_off != group * out_f
            || ys != groups * out_f
            || bn != out_f
        {
            return None;
        }
        for temp in [a, b] {
            if graph.kind(temp) != TensorKind::Internal
                || graph.outputs.contains(&temp)
                || !temporaries.insert(temp)
                || temp == src
                || temp == dst
                || graph.desc(temp).dtype != infr_core::DType::F32
            {
                return None;
            }
            // A reused tensor handle may be written again by a later layer. Reject any
            // externally observable read before that next complete overwrite.
            for op in following {
                let (reads, writes) = op.io();
                if reads.contains(&temp) {
                    return None;
                }
                if writes.contains(&temp) {
                    if !op_fully_overwrites_internal(op, temp, graph) {
                        return None;
                    }
                    break;
                }
            }
        }
    }
    Some(GroupedProjection {
        x: src,
        weight,
        dst,
        input: n,
        output: out_f,
        groups,
    })
}

pub(super) fn candidate(
    be_: &VulkanBackend,
    pair: GroupedProjection,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
) -> Option<GroupedProjection> {
    if be_.dense_paged() || !be_.measured_decode_kernel_device() || !be_.can_run_subgroup32() {
        return None;
    }
    let dst = crate::as_vk_buf(resolve(scratch, bindings, pair.dst).ok()?).ok()?;
    for id in [pair.x, pair.weight] {
        let value = resolve(scratch, bindings, id).ok()?;
        if id == pair.weight && value.device_addr().is_none() {
            return None;
        }
        let value = crate::as_vk_buf(value).ok()?;
        if value.buffer == dst.buffer
            && value.sub_offset < dst.sub_offset.checked_add(dst.size)?
            && dst.sub_offset < value.sub_offset.checked_add(value.size)?
        {
            return None;
        }
    }
    Some(pair)
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::{DType, TensorDesc};

    fn graph(groups: u32, k: u32, n: u32) -> (Graph, [TensorId; 3]) {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![(groups * k) as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![(groups * k * n) as usize], DType::Q5K));
        let y = g.output(TensorDesc::new(vec![(groups * n) as usize], DType::F32));
        for group in 0..groups {
            let a = g.internal(TensorDesc::new(vec![k as usize], DType::F32));
            let b = g.internal(TensorDesc::new(vec![n as usize], DType::F32));
            g.push(Op::CopyStrided {
                src: x,
                src_off: group * k,
                src_stride: groups * k,
                dst: a,
                dst_off: 0,
                dst_stride: k,
                rows: 1,
                n: k,
            });
            g.push(Op::Linear {
                x: a,
                weight: w,
                dst: b,
                m: 1,
                in_f: k,
                out_f: n,
                w_off: group * k * n,
            });
            g.push(Op::CopyStrided {
                src: b,
                src_off: 0,
                src_stride: n,
                dst: y,
                dst_off: group * n,
                dst_stride: groups * n,
                rows: 1,
                n,
            });
        }
        (g, [x, w, y])
    }

    #[test]
    fn grouped_projection_rejects_observable_temporaries_and_malformed_groups() {
        let (g, _) = graph(3, 512, 257);
        assert_eq!(at(&g, 0).unwrap().groups, 3);
        let mut short = g.clone();
        short.ops.pop();
        assert!(at(&short, 0).is_none());
        let mut observed = g.clone();
        let Op::Linear { dst, .. } = g.ops[1] else {
            unreachable!()
        };
        observed.tensors[dst.0 as usize].kind = TensorKind::Output;
        assert!(at(&observed, 0).is_none());
        let mut escaped = g.clone();
        escaped.push(Op::Copy {
            src: dst,
            dst: g.outputs[0],
            src_off: 0,
            dst_off: 0,
            n: 257,
        });
        assert!(at(&escaped, 0).is_none());
        let mut wrong = g.clone();
        if let Op::Linear { w_off, .. } = &mut wrong.ops[4] {
            *w_off += 256;
        }
        assert!(at(&wrong, 0).is_none());
    }

    #[test]
    #[ignore = "requires selected Vulkan GPU; grouped lowering numerical parity"]
    fn grouped_q5_graph_matches_unfused_copies_and_linear() {
        for (groups, k, n) in [(3u32, 512u32, 257u32), (8, 4096, 1024)] {
            let (g, [x, w, y]) = graph(groups, k, n);
            let input: Vec<f32> = (0..groups * k)
                .map(|i| (i as f32 * 0.017).sin() * 0.2)
                .collect();
            let weights = infr_testkit::synth_weight(DType::Q5K, (groups * k * n) as usize, 993);
            let mut reference = Vec::<f32>::new();
            for fused in [false, true] {
                let mut cfg = infr_core::config::Config::default();
                cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
                cfg.kernels.vulkan.pipeline_cache_disk = false;
                cfg.kernels.vulkan.no_replay = true;
                let mut g = g.clone();
                if !fused {
                    // For one row the stride is unused. This equivalent graph deliberately
                    // does not match the packed-groups pattern, exercising the real fallback.
                    if let Op::CopyStrided { src_stride, .. } = &mut g.ops[0] {
                        *src_stride += 1;
                    }
                }
                let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
                let xb = be.alloc(input.len() * 4, BufferUsage::Activations).unwrap();
                be.upload(xb.as_ref(), bytemuck::cast_slice(&input))
                    .unwrap();
                let wb = be.upload_weight_bytes(&weights).unwrap();
                let yb = be
                    .alloc((groups * n) as usize * 4, BufferUsage::Readback)
                    .unwrap();
                let mut bindings = Bindings::new();
                bindings.bind(x, xb.as_ref());
                bindings.bind(w, wb.as_ref());
                bindings.bind(y, yb.as_ref());
                let plan = be.compile(&g).unwrap();
                for _ in 0..2 {
                    be.execute(plan.as_ref(), &bindings).unwrap();
                }
                let mut bytes = vec![0; (groups * n) as usize * 4];
                be.download(yb.as_ref(), &mut bytes).unwrap();
                let values: &[f32] = bytemuck::cast_slice(&bytes);
                let decoded = infr_testkit::dequant_oracle(DType::Q5K, &weights);
                let oracle: Vec<f32> = (0..groups as usize)
                    .flat_map(|group| {
                        infr_testkit::ref_linear(
                            &input[group * k as usize..(group + 1) * k as usize],
                            &decoded[group * (k * n) as usize..(group + 1) * (k * n) as usize],
                            1,
                            k as usize,
                            n as usize,
                        )
                    })
                    .collect();
                let error_sq: f64 = values
                    .iter()
                    .zip(&oracle)
                    .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                    .sum();
                let norm_sq: f64 = oracle.iter().map(|&a| (a as f64).powi(2)).sum();
                let relative_l2 = (error_sq / norm_sq.max(1e-30)).sqrt();
                assert!(
                    relative_l2 < 3e-6,
                    "Q5 group={groups} f64 relative L2 {relative_l2}"
                );
                println!("Q5 grouped={groups} fused={fused} f64_relative_l2={relative_l2:e}");
                if fused {
                    assert!(be.built_kernel_names().contains(&"native_q5k_grouped"));
                    assert_eq!(
                        values, &reference,
                        "grouping must preserve the tree reduction bitwise"
                    );
                    if std::env::var("MOE4ALL_COMPUTE_PROBE").as_deref() == Ok("1") {
                        for _ in 0..1 {
                            let rec = be.recorder().unwrap();
                            for _ in 0..32 {
                                rec.linear_q5_grouped(
                                    wb.as_ref(),
                                    xb.as_ref(),
                                    yb.as_ref(),
                                    k,
                                    n,
                                    groups,
                                );
                            }
                            let start = std::time::Instant::now();
                            rec.finish().unwrap();
                            println!(
                                "COMPUTE_PROBE Q5 grouped={groups} {k}x{n} tree us={}",
                                start.elapsed().as_secs_f64() * 1e6 / 32.
                            );
                        }
                    }
                } else {
                    reference = values.to_vec();
                }
                if std::env::var("MOE4ALL_COMPUTE_PROBE").as_deref() == Ok("1") {
                    let mut samples = Vec::new();
                    for _ in 0..5 {
                        let start = std::time::Instant::now();
                        for _ in 0..16 {
                            be.execute(plan.as_ref(), &bindings).unwrap();
                        }
                        samples.push(start.elapsed().as_secs_f64() * 1e6 / 16.);
                    }
                    println!("COMPUTE_PROBE Q5 grouped graph={groups} {k}x{n} fused={fused} us={samples:?}");
                }
            }
        }
    }
}
