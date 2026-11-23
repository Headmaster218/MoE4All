//! The mathematical FFN shared by dense layers, shared experts and routed experts.
//!
//! Recognition never rewrites the graph or assumes a kernel, quantization or device. A backend
//! may consume a supported region as a whole; otherwise the original operations remain valid.
//! Routing, expert readiness and paging deliberately remain outside this compute description.
use crate::{Activation, Graph, Op, TensorId, TensorKind};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Separate {
        gate: TensorId,
        up: TensorId,
        down: TensorId,
    },
    Combined {
        gate_up: TensorId,
        down: TensorId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compute {
    pub input: TensorId,
    pub output: TensorId,
    pub weights: Weights,
    pub rows: u32,
    pub input_width: u32,
    pub hidden_width: u32,
    pub output_width: u32,
    pub activation: Activation,
    /// Optional per-expert Down scale, applied to the projection before the routed reduction.
    pub down_scale: Option<TensorId>,
    /// One-sided gate clamp BEFORE activation, symmetric up clamp; see `Op::GatedAct`.
    pub swiglu_clamp: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dense,
    Routed {
        experts: u32,
        selected: u32,
        weight_before: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    /// Only the FFN math. A following residual remains a separately qualified epilogue.
    pub ops: Range<usize>,
    pub compute: Compute,
    pub kind: Kind,
    pub activation_op: Option<usize>,
}

fn matrix(graph: &Graph, id: TensorId, rows: u32, width: u32) -> bool {
    // Graph scratch can be sized for the widest layer; ops consume only this contiguous prefix.
    rows > 0 && width > 0 && graph.desc(id).numel() >= rows as usize * width as usize
}

// Reused scratch IDs are legal AFTER a new producer; reading the old intermediate elsewhere
// before that producer is not. An elementwise consumer may overwrite its private input.
fn private_consumer(graph: &Graph, id: TensorId, producer: usize, consumer: usize) -> bool {
    if graph.kind(id) != TensorKind::Internal {
        return false;
    }
    let mut seen = false;
    for (i, op) in graph.ops.iter().enumerate().skip(producer + 1) {
        let (reads, writes) = op.io_inline();
        if reads.contains(&id) {
            if i != consumer {
                return false;
            }
            seen = true;
        }
        if writes.contains(&id) {
            return seen && i >= consumer;
        }
    }
    seen
}

fn dense(graph: &Graph, start: usize) -> Option<Region> {
    let Op::Linear {
        x,
        weight,
        dst,
        m,
        in_f,
        out_f,
        w_off: 0,
    } = *graph.ops.get(start)?
    else {
        return None;
    };
    if !matrix(graph, x, m, in_f)
        || !matrix(graph, dst, m, out_f)
        || graph.desc(weight).numel() != in_f as usize * out_f as usize
    {
        return None;
    }
    let (weights, hidden, act, clamp, act_dst, activation_index) =
        match *graph.ops.get(start + 1)? {
            Op::Linear {
                x: ux,
                weight: uw,
                dst: ud,
                m: um,
                in_f: ui,
                out_f: uo,
                w_off: 0,
            } if ux == x && um == m && ui == in_f && uo == out_f && ud != dst => {
                let Op::GatedAct {
                    gate,
                    up,
                    dst: ad,
                    rows,
                    nff,
                    act,
                    swiglu_clamp,
                    up_off: 0,
                    up_stride,
                    gate_stride,
                    gate_block_width: 0,
                } = *graph.ops.get(start + 2)?
                else {
                    return None;
                };
                if gate != dst
                    || up != ud
                    || rows != m
                    || nff != out_f
                    || ![0, nff].contains(&up_stride)
                    || ![0, nff].contains(&gate_stride)
                    || !matrix(graph, ud, m, out_f)
                    || graph.desc(uw).numel() != in_f as usize * out_f as usize
                    || !private_consumer(graph, dst, start, start + 2)
                    || !private_consumer(graph, ud, start + 1, start + 2)
                {
                    return None;
                }
                ((weight, Some(uw)), nff, act, swiglu_clamp, ad, start + 2)
            }
            Op::GatedActFused {
                gu,
                dst: ad,
                rows,
                nff,
                act,
                swiglu_clamp,
            } if gu == dst
                && rows == m
                && nff.checked_mul(2) == Some(out_f)
                && private_consumer(graph, dst, start, start + 1) =>
            {
                ((weight, None), nff, act, swiglu_clamp, ad, start + 1)
            }
            _ => return None,
        };
    let down_index = activation_index + 1;
    let Op::Linear {
        x: dx,
        weight: dw,
        dst: output,
        m: dm,
        in_f: di,
        out_f: width,
        w_off: 0,
    } = *graph.ops.get(down_index)?
    else {
        return None;
    };
    if dx != act_dst
        || dm != m
        || di != hidden
        || !matrix(graph, act_dst, m, hidden)
        || !matrix(graph, output, m, width)
        || graph.desc(dw).numel() != hidden as usize * width as usize
        || !private_consumer(graph, act_dst, activation_index, down_index)
    {
        return None;
    }
    if clamp.is_some_and(|v| !v.is_finite() || v <= 0.)
        || (clamp.is_some() && matches!(act, Activation::Sigmoid))
    {
        return None;
    }
    let weights = match weights {
        (gate, Some(up)) => Weights::Separate { gate, up, down: dw },
        (gate_up, None) => Weights::Combined { gate_up, down: dw },
    };
    Some(Region {
        ops: start..down_index + 1,
        kind: Kind::Dense,
        activation_op: Some(activation_index),
        compute: Compute {
            input: x,
            output,
            weights,
            rows: m,
            input_width: in_f,
            hidden_width: hidden,
            output_width: width,
            activation: act,
            down_scale: None,
            swiglu_clamp: clamp,
        },
    })
}

/// Routed math without residency, address-provider or route-selection policy. O(1), also used
/// by device-specific executors when they prepare the common FFN geometry.
pub fn routed_compute(graph: &Graph, op: &Op) -> Option<Compute> {
    let Op::MoeFfn {
        x,
        gate_exps,
        up_exps,
        down_exps,
        fused_gate_up,
        dst,
        ne,
        n_ff_exp,
        n_expert,
        n_used,
        act,
        swiglu_clamp,
        down_scale,
        ..
    } = *op
    else {
        return None;
    };
    if ne == 0
        || n_ff_exp == 0
        || n_used == 0
        || n_used > n_expert
        || !graph.desc(x).numel().is_multiple_of(ne as usize)
    {
        return None;
    }
    let rows = u32::try_from(graph.desc(x).numel() / ne as usize).ok()?;
    if !matrix(graph, dst, rows, ne) {
        return None;
    }
    Some(Compute {
        input: x,
        output: dst,
        weights: if fused_gate_up {
            Weights::Combined {
                gate_up: gate_exps,
                down: down_exps,
            }
        } else {
            Weights::Separate {
                gate: gate_exps,
                up: up_exps,
                down: down_exps,
            }
        },
        rows,
        input_width: ne,
        hidden_width: n_ff_exp,
        output_width: ne,
        activation: act,
        down_scale,
        swiglu_clamp,
    })
}

/// Non-overlapping FFN regions. Unknown forms (bias, intermediate norm, extra consumers) keep
/// their exact existing implementation. Mixed gate/up/down dtypes remain separate weight facts.
pub fn regions(graph: &Graph) -> Vec<Region> {
    let mut result = Vec::new();
    let mut i = 0;
    while i < graph.ops.len() {
        let region = match graph.ops[i] {
            Op::MoeFfn {
                n_expert,
                n_used,
                weight_before,
                ..
            } => routed_compute(graph, &graph.ops[i]).map(|compute| Region {
                ops: i..i + 1,
                compute,
                kind: Kind::Routed {
                    experts: n_expert,
                    selected: n_used,
                    weight_before,
                },
                activation_op: None,
            }),
            _ => dense(graph, i),
        };
        if let Some(region) = region {
            i = region.ops.end;
            result.push(region);
        } else {
            i += 1;
        }
    }
    result
}

/// A preparation boundary only needs the first dense FFN, not a fresh whole-model region table.
pub fn first_dense_region(graph: &Graph) -> Option<Region> {
    (0..graph.ops.len()).find_map(|index| dense(graph, index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, TensorDesc};

    fn graph(combined: bool) -> Graph {
        let mut g = Graph::new();
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let x = g.input(f(512));
        let wg = g.weight(TensorDesc::new(
            vec![if combined { 262144 } else { 131072 }],
            DType::Q4K,
        ));
        let wu = g.weight(TensorDesc::new(vec![131072], DType::Q6K));
        let wd = g.weight(TensorDesc::new(vec![131072], DType::Q5K));
        let gate = g.internal(f(if combined { 2048 } else { 1024 }));
        let up = g.internal(f(1024));
        let a = g.internal(f(1024));
        let y = g.output(f(512));
        g.push(Op::Linear {
            x,
            weight: wg,
            dst: gate,
            m: 2,
            in_f: 256,
            out_f: if combined { 1024 } else { 512 },
            w_off: 0,
        });
        if combined {
            g.push(Op::GatedActFused {
                gu: gate,
                dst: a,
                rows: 2,
                nff: 512,
                act: Activation::Silu,
                swiglu_clamp: Some(5.),
            });
        } else {
            g.push(Op::Linear {
                x,
                weight: wu,
                dst: up,
                m: 2,
                in_f: 256,
                out_f: 512,
                w_off: 0,
            });
            g.push(Op::GatedAct {
                gate,
                up,
                dst: a,
                rows: 2,
                nff: 512,
                act: Activation::Gelu,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: Some(5.),
            });
        }
        g.push(Op::Linear {
            x: a,
            weight: wd,
            dst: y,
            m: 2,
            in_f: 512,
            out_f: 256,
            w_off: 0,
        });
        g
    }

    #[test]
    fn recognizes_combined_and_mixed_quant_without_changing_the_graph() {
        for combined in [false, true] {
            let g = graph(combined);
            let regions = regions(&g);
            assert_eq!(regions.len(), 1);
            let r = &regions[0];
            assert_eq!(r.ops, 0..g.ops.len());
            assert_eq!(r.compute.hidden_width, 512);
            assert_eq!(r.compute.swiglu_clamp, Some(5.));
            assert_eq!(
                matches!(r.compute.weights, Weights::Combined { .. }),
                combined
            );
        }
    }

    #[test]
    fn observable_intermediates_and_extra_readers_block_whole_region() {
        let mut g = graph(false);
        let Op::Linear { dst, .. } = g.ops[0] else {
            unreachable!()
        };
        let extra = g.output(g.desc(dst).clone());
        g.push(Op::Copy {
            src: dst,
            src_off: 0,
            dst: extra,
            dst_off: 0,
            n: 24,
        });
        assert!(regions(&g).is_empty());
        g.ops.pop();
        g.tensors[dst.0 as usize].kind = TensorKind::Output;
        assert!(regions(&g).is_empty());
    }

    #[test]
    fn scratch_reuse_after_a_new_producer_is_safe() {
        let mut g = graph(false);
        let producer = g.ops[0].clone();
        g.push(producer);
        assert_eq!(regions(&g).len(), 1);
    }

    #[test]
    fn wider_layer_scratch_and_in_place_activation_keep_the_same_math() {
        let mut g = graph(false);
        let big = g.internal(TensorDesc::new(vec![2048], DType::F32));
        if let Op::Linear { dst, .. } = &mut g.ops[0] {
            *dst = big;
        }
        let up = match g.ops[1] {
            Op::Linear { dst, .. } => dst,
            _ => unreachable!(),
        };
        if let Op::GatedAct { gate, dst, .. } = &mut g.ops[2] {
            *gate = big;
            *dst = up;
        }
        if let Op::Linear { x, .. } = &mut g.ops[3] {
            *x = up;
        }
        let r = regions(&g);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].compute.hidden_width, 512);
    }

    #[test]
    fn intermediate_norm_and_mismatched_geometry_keep_original_path() {
        let mut g = graph(false);
        let Op::GatedAct { dst, .. } = g.ops[2] else {
            unreachable!()
        };
        g.ops.insert(
            3,
            Op::Scale {
                x: dst,
                dst,
                s: 2.,
                n: 24,
            },
        );
        assert!(regions(&g).is_empty());
        g.ops.remove(3);
        if let Op::Linear { in_f, .. } = &mut g.ops[3] {
            *in_f = 4;
        }
        assert!(regions(&g).is_empty());
    }

    #[test]
    fn routed_descriptor_retains_down_scale_and_weight_placement() {
        let mut g = Graph::new();
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let x = g.input(f(4 * 256));
        let router = g.weight(f(256 * 8));
        let gate = g.weight(f(8 * 256 * 512));
        let up = g.weight(f(8 * 256 * 512));
        let down = g.weight(f(8 * 512 * 256));
        let scale = g.weight(f(8));
        let dst = g.output(f(4 * 256));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            down_scale: Some(scale),
            dst,
            ne: 256,
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 512,
            scale: 1.,
            act: Activation::Silu,
            gating: crate::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: true,
            fused_gate_up: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            expert_ids: None,
            swiglu_clamp: None,
        });
        let r = regions(&g);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].compute.rows, 4);
        assert_eq!(r[0].compute.down_scale, Some(scale));
        assert_eq!(
            r[0].kind,
            Kind::Routed {
                experts: 8,
                selected: 2,
                weight_before: true
            }
        );
        assert_eq!(r[0].compute.weights, Weights::Separate { gate, up, down });
    }
}
