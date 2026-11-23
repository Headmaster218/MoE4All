//! Lower the shared routed-FFN semantic op to native NPU operators. The host
//! services selected expert bytes and builds assignments; it never computes an
//! expert or substitutes a CPU backend. File supply lives in infr-core.
use super::*;
use infr_core::{graph::MoeGating, routed_experts::ExpertBuffer, TensorDesc};
use std::collections::BTreeMap;

pub(super) fn validate(op: &Op) -> Result<()> {
    let Op::MoeFfn {
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        scale,
        swiglu_clamp,
        expert_ids,
        exp_probs_b,
        n_expert_groups,
        ep_band,
        weight_before,
        act,
        ..
    } = *op
    else {
        return Err(fail("expected routed FFN"));
    };
    if ne == 0
        || n_ff_exp == 0
        || n_used == 0
        || n_used > n_expert
        || !scale.is_finite()
        || swiglu_clamp.is_some_and(|v| !v.is_finite() || v <= 0.)
    {
        return Err(fail("invalid routed FFN geometry"));
    }
    if swiglu_clamp.is_some() && (weight_before || act == Activation::Sigmoid) {
        return Err(fail(
            "routed SwiGLU clamp requires output weighting and a gated SiLU/GELU activation",
        ));
    }
    if n_expert_groups > 1 {
        return Err(fail("NPU group-limited expert routing is not implemented"));
    }
    if expert_ids.is_some() && exp_probs_b.is_some() {
        return Err(fail(
            "hash-selected experts cannot also use router selection bias",
        ));
    }
    if ep_band.is_some_and(|(base, count)| {
        count == 0 || base.checked_add(count).is_none_or(|end| end > n_expert)
    }) {
        return Err(fail("invalid expert-parallel band"));
    }
    Ok(())
}

impl PersistentHexagonBackend {
    /// Router matmul, gating, selection, gather and normalization all execute on
    /// the selected device. Only compact IDs/weights cross the control boundary.
    unsafe fn route_moe(
        &self,
        op: &Op,
        ir: &Graph,
        bindings: &Bindings,
    ) -> Result<Vec<(u32, f32)>> {
        let Op::MoeFfn {
            router_x,
            router,
            n_expert,
            n_used,
            ne,
            gating,
            expert_ids,
            exp_probs_b,
            norm_w,
            scale,
            ..
        } = *op
        else {
            unreachable!()
        };
        let _gate = self
            .inner
            .shared
            .gate
            .lock()
            .map_err(|_| fail("NPU route lock poisoned"))?;
        let rows = elements(ir, router_x)? / ne as usize;
        if rows == 0 || !elements(ir, router_x)?.is_multiple_of(ne as usize) {
            return Err(fail("invalid routed input rows"));
        }
        let a = &self.inner.shared.api;
        let capacity = 128;
        let c = nonnull(
            (a.ggml_init)(InitParams {
                mem_size: (a.ggml_tensor_overhead)() * capacity
                    + (a.ggml_graph_overhead_custom)(capacity, false),
                mem_buffer: null_mut(),
                no_alloc: true,
            }),
            "router context",
        )?;
        let _scratch = Allocation {
            api: a.clone(),
            context: c,
            buffer: null_mut(),
            bank: None,
            tensor: null_mut(),
            format: DType::F32,
            shape: Vec::new(),
            layout: StateLayout::Canonical,
        };
        let graph = nonnull(
            (a.ggml_new_graph_custom)(c, capacity, false),
            "router graph",
        )?;
        let mut held = Vec::new();
        let mut leaf = |id: TensorId, shape: &[i64]| -> Result<Handle> {
            let b = self.own(
                bindings
                    .get(id)
                    .ok_or_else(|| fail("unbound routed input"))?,
            )?;
            let allocation =
                self.materialize(b, ir.desc(id).dtype, shape, StateLayout::Canonical)?;
            let t = if allocation.shape == shape {
                allocation.tensor
            } else if shape.len() == 2 {
                (a.ggml_reshape_2d)(c, allocation.tensor, shape[0], shape[1])
            } else {
                (a.ggml_reshape_1d)(c, allocation.tensor, shape[0])
            };
            held.push(allocation);
            Ok(t)
        };
        let x = leaf(router_x, &[ne as i64, rows as i64])?;
        let w = leaf(router, &[ne as i64, n_expert as i64])?;
        if !ffi::m4a_npu_same_shape(x, ne as i64, rows as i64)
            || !ffi::m4a_npu_same_shape(w, ne as i64, n_expert as i64)
        {
            return Err(fail(
                "router matrix layout does not match the common FFN geometry",
            ));
        }
        let logits = (a.ggml_mul_mat)(c, w, x);
        let probs = match gating {
            MoeGating::Softmax => (a.ggml_soft_max)(c, logits),
            MoeGating::Sigmoid => (a.ggml_sigmoid)(c, logits),
            MoeGating::SqrtSoftplus => (a.ggml_sqrt)(c, (a.ggml_softplus)(c, logits)),
        };
        let ids = if let Some(id) = expert_ids {
            leaf(id, &[n_used as i64, rows as i64])?
        } else {
            let scores = if let Some(bias) = exp_probs_b {
                (a.ggml_add)(c, probs, leaf(bias, &[n_expert as i64])?)
            } else {
                probs
            };
            (a.ggml_cont)(c, (a.ggml_argsort_top_k)(c, scores, n_used as i32))
        };
        let p3 = (a.ggml_reshape_3d)(c, probs, 1, n_expert as i64, rows as i64);
        let selected = (a.ggml_get_rows)(c, p3, ids);
        let mut weights = (a.ggml_reshape_2d)(c, selected, n_used as i64, rows as i64);
        if norm_w {
            let sum = (a.ggml_clamp)(c, (a.ggml_sum_rows)(c, weights), 1e-20, f32::MAX);
            weights = (a.ggml_div)(c, weights, sum);
        }
        weights = (a.ggml_scale)(c, weights, scale);
        (a.ggml_set_output)(ids);
        (a.ggml_set_output)(weights);
        (a.ggml_build_forward_expand)(graph, ids);
        (a.ggml_build_forward_expand)(graph, weights);
        for i in 0..(a.ggml_graph_n_nodes)(graph) {
            let node = (a.ggml_graph_node)(graph, i);
            if !(a.ggml_backend_dev_supports_op)(self.inner.shared.device, node) {
                return Err(fail(format!(
                    "NPU router rejects node {i} ({}); no commands executed",
                    CStr::from_ptr((a.ggml_op_desc)(node)).to_string_lossy()
                )));
            }
        }
        let cached = self
            .workspace
            .cached
            .lock()
            .map_err(|_| fail("NPU workspace poisoned"))?
            .take();
        let handle = match cached {
            Some((_, h)) => h,
            None => nonnull(a.workspace(self.inner.shared.backend), "router workspace")?,
        };
        let workspace = NativeWorkspace {
            api: a.clone(),
            handle,
            pool: self.workspace.clone(),
        };
        if !a.allocate_graph(workspace.handle, graph) {
            return Err(fail(format!("router allocation: {}", ffi::native_error())));
        }
        let status = {
            let _timer = self.profile.timer(Phase::Compute);
            a.compute(self.inner.shared.backend, graph)
        };
        if status != 0 {
            self.inner.shared.failed.store(true, Ordering::Release);
            return Err(fail(format!(
                "NPU router failed ({status}): {}",
                ffi::native_error()
            )));
        }
        let count = rows * n_used as usize;
        let mut ix = vec![0u32; count];
        let mut weight = vec![0f32; count];
        (a.ggml_backend_tensor_get)(ids, ix.as_mut_ptr().cast(), 0, count * 4);
        (a.ggml_backend_tensor_get)(weights, weight.as_mut_ptr().cast(), 0, count * 4);
        if ix.iter().any(|e| *e >= n_expert) || weight.iter().any(|w| !w.is_finite()) {
            return Err(fail("NPU router returned invalid assignments"));
        }
        Ok(ix.into_iter().zip(weight).collect())
    }

    pub(super) fn execute_moe(&self, op: &Op, ir: &Graph, bindings: &Bindings) -> Result<()> {
        validate(op)?;
        let Op::MoeFfn {
            x,
            gate_exps,
            up_exps,
            down_exps,
            down_scale,
            dst,
            ne,
            n_expert,
            n_used,
            n_ff_exp,
            fused_gate_up,
            act,
            swiglu_clamp,
            ep_band,
            weight_before,
            ..
        } = *op
        else {
            unreachable!()
        };
        let routes = unsafe { self.route_moe(op, ir, bindings)? };
        let rows = routes.len() / n_used as usize;
        let (base, count) = ep_band.unwrap_or((0, n_expert));
        let mut groups = BTreeMap::<u32, Vec<(usize, usize, f32)>>::new();
        for (index, &(expert, w)) in routes.iter().enumerate() {
            if expert >= base && expert < base + count {
                groups.entry(expert).or_default().push((
                    index / n_used as usize,
                    index % n_used as usize,
                    w,
                ));
            }
        }
        let mut graph = Graph::new();
        let input = graph.input(TensorDesc::new(vec![rows, ne as usize], DType::F32));
        let output = graph.output(TensorDesc::new(vec![rows, ne as usize], DType::F32));
        let mut buffers = Vec::<(TensorId, Box<dyn Buffer>)>::new();
        let mut contributions = BTreeMap::<(usize, usize), (TensorId, usize, f32)>::new();
        let mut scales = vec![1f32; n_expert as usize];
        if let Some(id) = down_scale {
            let b = bindings
                .get(id)
                .ok_or_else(|| fail("missing expert down scales"))?;
            if ir.desc(id).dtype != DType::F32 || b.len_bytes() < scales.len() * 4 {
                return Err(fail("invalid expert scales"));
            }
            let mut data = vec![0u8; scales.len() * 4];
            self.download_range(b, 0, &mut data)?;
            for (dst, src) in scales.iter_mut().zip(data.chunks_exact(4)) {
                *dst = f32::from_ne_bytes(src.try_into().unwrap());
            }
        }
        for (expert, assignments) in groups {
            let m = assignments.len() as u32;
            let group_x =
                graph.internal(TensorDesc::new(vec![m as usize, ne as usize], DType::F32));
            for (j, &(row, _, weight)) in assignments.iter().enumerate() {
                if weight_before {
                    let tmp = graph.internal(TensorDesc::new(vec![ne as usize], DType::F32));
                    graph.push(Op::Copy {
                        src: input,
                        src_off: row as u32 * ne,
                        dst: tmp,
                        dst_off: 0,
                        n: ne,
                    });
                    graph.push(Op::Scale {
                        x: tmp,
                        dst: tmp,
                        s: weight,
                        n: ne,
                    });
                    graph.push(Op::Copy {
                        src: tmp,
                        src_off: 0,
                        dst: group_x,
                        dst_off: j as u32 * ne,
                        n: ne,
                    });
                } else {
                    graph.push(Op::Copy {
                        src: input,
                        src_off: row as u32 * ne,
                        dst: group_x,
                        dst_off: j as u32 * ne,
                        n: ne,
                    });
                }
            }
            let mut weight = |original: TensorId, cols: u32, out: u32| -> Result<TensorId> {
                let b = bindings
                    .get(original)
                    .ok_or_else(|| fail("unbound expert source"))?;
                let dtype = ir.desc(original).dtype;
                let bytes = storage(dtype, cols as usize * out as usize)?;
                let data = if let Some(source) = b.as_any().downcast_ref::<ExpertBuffer>() {
                    if source.owner != self.inner.shared.id
                        || source.source().input != cols as usize
                        || source.source().output != out as usize
                        || source.source().experts != count as usize
                    {
                        return Err(fail("expert source owner/geometry mismatch"));
                    }
                    source.read((expert - base) as usize)?
                } else {
                    let mut data = vec![0; bytes];
                    self.download_range(b, (expert - base) as usize * bytes, &mut data)?;
                    data
                };
                if data.len() != bytes {
                    return Err(fail("expert source byte size mismatch"));
                }
                let id = graph.weight(TensorDesc::new(vec![out as usize, cols as usize], dtype));
                let buffer = self.alloc(bytes, BufferUsage::Weights)?;
                self.upload(buffer.as_ref(), &data)?;
                buffers.push((id, buffer));
                Ok(id)
            };
            let gate_weight = weight(
                gate_exps,
                ne,
                if fused_gate_up {
                    2 * n_ff_exp
                } else {
                    n_ff_exp
                },
            )?;
            let up_weight = if fused_gate_up {
                None
            } else {
                Some(weight(up_exps, ne, n_ff_exp)?)
            };
            let down_weight = weight(down_exps, n_ff_exp, ne)?;
            let gate = graph.internal(TensorDesc::new(
                vec![
                    m as usize,
                    if fused_gate_up {
                        2 * n_ff_exp
                    } else {
                        n_ff_exp
                    } as usize,
                ],
                DType::F32,
            ));
            graph.push(Op::Linear {
                x: group_x,
                weight: gate_weight,
                dst: gate,
                m,
                in_f: ne,
                out_f: if fused_gate_up {
                    2 * n_ff_exp
                } else {
                    n_ff_exp
                },
                w_off: 0,
            });
            let activated = graph.internal(TensorDesc::new(
                vec![m as usize, n_ff_exp as usize],
                DType::F32,
            ));
            if let Some(up_weight) = up_weight {
                let up = graph.internal(TensorDesc::new(
                    vec![m as usize, n_ff_exp as usize],
                    DType::F32,
                ));
                graph.push(Op::Linear {
                    x: group_x,
                    weight: up_weight,
                    dst: up,
                    m,
                    in_f: ne,
                    out_f: n_ff_exp,
                    w_off: 0,
                });
                graph.push(Op::GatedAct {
                    gate,
                    up,
                    dst: activated,
                    rows: m,
                    nff: n_ff_exp,
                    act,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp,
                });
            } else {
                graph.push(Op::GatedActFused {
                    gu: gate,
                    dst: activated,
                    rows: m,
                    nff: n_ff_exp,
                    act,
                    swiglu_clamp,
                });
            }
            let down = graph.internal(TensorDesc::new(vec![m as usize, ne as usize], DType::F32));
            graph.push(Op::Linear {
                x: activated,
                weight: down_weight,
                dst: down,
                m,
                in_f: n_ff_exp,
                out_f: ne,
                w_off: 0,
            });
            for (j, &(row, slot, weight)) in assignments.iter().enumerate() {
                contributions.insert(
                    (row, slot),
                    (
                        down,
                        j,
                        scales[expert as usize] * if weight_before { 1. } else { weight },
                    ),
                );
            }
        }
        // Keep the original top-k accumulation order after grouping, including
        // EP partials. Grouping must not silently change numerical semantics.
        for row in 0..rows {
            let acc = graph.internal(TensorDesc::new(vec![ne as usize], DType::F32));
            let mut first = true;
            for slot in 0..n_used as usize {
                if let Some(&(down, j, w)) = contributions.get(&(row, slot)) {
                    let tmp = graph.internal(TensorDesc::new(vec![ne as usize], DType::F32));
                    graph.push(Op::Copy {
                        src: down,
                        src_off: j as u32 * ne,
                        dst: tmp,
                        dst_off: 0,
                        n: ne,
                    });
                    graph.push(Op::Scale {
                        x: tmp,
                        dst: tmp,
                        s: w,
                        n: ne,
                    });
                    if first {
                        graph.push(Op::Copy {
                            src: tmp,
                            src_off: 0,
                            dst: acc,
                            dst_off: 0,
                            n: ne,
                        });
                        first = false;
                    } else {
                        graph.push(Op::Add {
                            a: acc,
                            b: tmp,
                            dst: acc,
                            n: ne,
                        });
                    }
                }
            }
            if first {
                let b = self.alloc(ne as usize * 4, BufferUsage::Activations)?;
                self.upload(b.as_ref(), &vec![0; ne as usize * 4])?;
                let zero = graph.input(TensorDesc::new(vec![ne as usize], DType::F32));
                buffers.push((zero, b));
                graph.push(Op::Copy {
                    src: zero,
                    src_off: 0,
                    dst: acc,
                    dst_off: 0,
                    n: ne,
                });
            }
            graph.push(Op::Copy {
                src: acc,
                src_off: 0,
                dst: output,
                dst_off: row as u32 * ne,
                n: ne,
            });
        }
        let mut b = Bindings::default();
        b.bind(
            input,
            bindings
                .get(x)
                .ok_or_else(|| fail("missing routed input"))?,
        );
        b.bind(
            output,
            bindings
                .get(dst)
                .ok_or_else(|| fail("missing routed output"))?,
        );
        for (id, buffer) in &buffers {
            b.bind(*id, buffer.as_ref());
        }
        let plan = self.compile(&graph)?;
        self.execute(plan.as_ref(), &b)
    }
}
