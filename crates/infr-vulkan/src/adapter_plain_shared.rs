//! Plain clamped shared experts use the same early dense branch as gated shared experts.
use super::*;

#[cfg(test)]
pub(super) static ADMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn at(graph: &Graph, index: usize) -> Option<PagedMoeShared> {
    let Op::MoeFfn {
        x,
        gate_exps,
        up_exps,
        down_exps,
        dst: routed,
        ne,
        n_ff_exp,
        n_used,
        fused_gate_up: false,
        act: Activation::Silu,
        weight_before: false,
        down_scale: None,
        swiglu_clamp: routed_clamp,
        ..
    } = graph.ops.get(index)?
    else {
        return None;
    };
    if graph.mtp_verify
        || *ne == 0
        || *n_ff_exp == 0
        || *n_used >= 31
        || graph.desc(*x).numel() != *ne as usize
        || !ne.is_multiple_of(256)
        || !n_ff_exp.is_multiple_of(256)
        || [*gate_exps, *up_exps, *down_exps]
            .into_iter()
            .any(|id| native_idm_paged_kernel_name(graph.desc(id).dtype).is_none())
    {
        return None;
    }
    let [g, u, a, d, add] = graph.ops.get(index + 1..index + 6)? else {
        return None;
    };
    let Op::Linear {
        x: gx,
        weight: wg,
        dst: gb,
        m: 1,
        in_f: gk,
        out_f: gn,
        w_off: 0,
    } = g
    else {
        return None;
    };
    let Op::Linear {
        x: ux,
        weight: wu,
        dst: ub,
        m: 1,
        in_f: uk,
        out_f: un,
        w_off: 0,
    } = u
    else {
        return None;
    };
    let Op::GatedAct {
        gate: ag,
        up: au,
        dst: ab,
        rows: 1,
        nff,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: clamp,
    } = a
    else {
        return None;
    };
    let Op::Linear {
        x: dx,
        weight: wd,
        dst: db,
        m: 1,
        in_f: dk,
        out_f: dn,
        w_off: 0,
    } = d
    else {
        return None;
    };
    let Op::Add {
        a: ra,
        b: rb,
        dst,
        n,
    } = add
    else {
        return None;
    };
    if gx != x
        || ux != x
        || gk != ne
        || uk != ne
        || gn != n_ff_exp
        || un != n_ff_exp
        || ag != gb
        || au != ub
        || nff != n_ff_exp
        || dx != ab
        || dk != n_ff_exp
        || dn != ne
        || ra != routed
        || rb != db
        || n != ne
        || [*x, *gb, *ub, *ab, *db, *routed, *dst]
            .into_iter()
            .collect::<HashSet<_>>()
            .len()
            != 7
        || [clamp, routed_clamp]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite() || *v <= 0.0)
        || [
            (*wg, *ne as usize * *n_ff_exp as usize),
            (*wu, *ne as usize * *n_ff_exp as usize),
            (*wd, *ne as usize * *n_ff_exp as usize),
        ]
        .into_iter()
        .any(|(id, len)| {
            graph.kind(id) != TensorKind::Weight
                || graph.desc(id).dtype != infr_core::DType::Q5K
                || graph.desc(id).numel() != len
        })
        || [*x, *gb, *ub, *ab, *db, *routed, *dst]
            .into_iter()
            .any(|id| graph.desc(id).dtype != infr_core::DType::F32)
    {
        return None;
    }
    Some(PagedMoeShared {
        gate_inp: None,
        gate: None,
        wgate: *wg,
        wup: *wu,
        wdown: *wd,
        dst: *dst,
        dense: true,
        dtype: infr_core::DType::Q5K,
        clamp: *clamp,
        routed_clamp: *routed_clamp,
        tail_ops: 5,
        work: None,
    })
}
