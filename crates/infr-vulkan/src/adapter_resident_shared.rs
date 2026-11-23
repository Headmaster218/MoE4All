//! Resident and paged expert banks share the same small-row FFN computation.
//! Only the immutable address provider differs; no pager or host weight copy is created.
use super::*;

pub(super) fn eligible(
    be_: &VulkanBackend,
    graph: &Graph,
    index: usize,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
) -> bool {
    let Op::MoeFfn {
        x,
        ne,
        ep_band: None,
        gate_exps,
        up_exps,
        down_exps,
        n_expert,
        n_ff_exp,
        fused_gate_up,
        ..
    } = &graph.ops[index]
    else {
        return false;
    };
    graph.desc(*x).numel() / *ne as usize <= moe_small_m_threshold(be_)
        && [*gate_exps, *up_exps, *down_exps]
            .into_iter()
            .enumerate()
            .all(|(role, id)| {
                if native_idm_paged_kernel_name(graph.desc(id).dtype).is_none() {
                    return false;
                }
                resolve(scratch, bindings, id).is_ok_and(|b| {
                    if b.device_addr().is_none() {
                        return false;
                    }
                    if !preparing_commands() {
                        return true;
                    }
                    // A recording worker may borrow existing buffers, never allocate or upload.
                    // The first main-thread execution warms these immutable per-weight tables.
                    let Some(weight) = b.as_any().downcast_ref::<crate::VkBuffer>() else {
                        return false;
                    };
                    let stride = crate::recorder::expert_stride_bytes(
                        graph.desc(id).dtype,
                        *ne as usize
                            * *n_ff_exp as usize
                            * if *fused_gate_up && role < 2 { 2 } else { 1 },
                    ) as usize;
                    weight
                        .expert_addresses
                        .lock()
                        .unwrap()
                        .contains_key(&(*n_expert as usize, stride))
                })
            })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    be_: &VulkanBackend,
    graph: &Graph,
    op: &Op,
    shared: PagedMoeShared,
    rec: &Recorder<'_>,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
    pool: &mut ScratchPool,
) -> Result<()> {
    let Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        dst,
        fused_gate_up,
        act: activation,
        weight_before,
        down_scale,
        ..
    } = op
    else {
        unreachable!()
    };
    let (ne, nff, experts, used) = (
        *ne as usize,
        *n_ff_exp as usize,
        *n_expert as usize,
        *n_used as usize,
    );
    let rows = graph.desc(*x).numel() / ne;
    let dense = shared
        .dense
        .then(|| moe_compute::DenseShared::prepare(be_, graph, pool, shared, rows, ne, nff))
        .transpose()?;
    let slots = rows * (used + usize::from(!shared.dense));
    let row_reuse = moe_compute::row_reuse_enabled(be_, graph, op);
    let logits = pooled(pool, be_, "moe_paged_logits", rows * experts * 4)?;
    let ids = pooled_usage(
        pool,
        be_,
        "moe_paged_ids",
        rows * (used + 2) * 4,
        BufferUsage::Staging,
    )?;
    let wts = pooled(pool, be_, "moe_paged_wts", rows * used * 4)?;
    let gate = pooled(
        pool,
        be_,
        "moe_paged_g",
        slots * nff * 4 * if *fused_gate_up { 2 } else { 1 },
    )?;
    let up = pooled(pool, be_, "moe_paged_u", slots * nff * 4)?;
    let act = pooled(pool, be_, "moe_paged_a", slots * nff * 4)?;
    let down = pooled(pool, be_, "moe_paged_y", slots * ne * 4)?;
    let dummy = pooled(pool, be_, "moe_dummy", 4)?;
    let r = |id| resolve(scratch, bindings, id);
    record_moe_router_logits(
        be_,
        graph.desc(*router).dtype,
        r(*router)?,
        r(*router_x)?,
        pool[&logits].as_ref(),
        rows,
        ne,
        experts,
        rec,
    );
    moe_compute::Routing::from_op(op, rows, graph)?.record(
        rec,
        pool[&logits].as_ref(),
        pool[&ids].as_ref(),
        pool[&wts].as_ref(),
        r,
        pool[&dummy].as_ref(),
        None,
    )?;
    if let Some(dense) = &dense {
        dense.record(rec, pool, r, r(*x)?)?;
    } else {
        rec.linear_f32(
            r(shared.gate_inp.unwrap())?,
            r(*x)?,
            r(shared.gate.unwrap())?,
            rows,
            ne,
            1,
        );
    }
    let ffn = moe_compute::SmallFfn {
        ne,
        nff,
        rows,
        used,
        slots,
        act: *activation,
        weight_before: *weight_before,
        clamp: shared.routed_clamp,
    };
    let buffers = moe_compute::SmallBuffers {
        gate: pool[&gate].as_ref(),
        up: (!*fused_gate_up).then(|| pool[&up].as_ref()),
        activation: pool[&act].as_ref(),
        output: pool[&down].as_ref(),
    };
    let project = |role, input: &dyn Buffer, per_slot, output: &dyn Buffer, k, n| {
        let (bank, shared_weight) = match role {
            moe_compute::ProjectionRole::Gate => (*gate_exps, shared.wgate),
            moe_compute::ProjectionRole::Up => (*up_exps, shared.wup),
            moe_compute::ProjectionRole::Down => (*down_exps, shared.wdown),
        };
        let dtype = graph.desc(bank).dtype;
        let table = moe_compute::addresses(
            be_,
            r(bank)?,
            experts,
            crate::recorder::expert_stride_bytes(dtype, k * n) as usize,
        )?;
        moe_compute::projection(
            false,
            rec,
            dtype,
            0,
            0,
            table.as_ref(),
            pool[&ids].as_ref(),
            used,
            0,
            (!shared.dense).then(|| r(shared_weight)).transpose()?,
            input,
            per_slot,
            output,
            k,
            n,
            rows,
            u32::MAX,
            0,
            row_reuse,
        );
        Ok(())
    };
    ffn.inputs(buffers, r(*x)?, project)?;
    ffn.activate(
        rec,
        buffers,
        pool[&wts].as_ref(),
        moe_compute::ActivationRows::All,
    )?;
    ffn.down(buffers, project)?;
    moe_compute::accumulate(
        rec,
        pool[&down].as_ref(),
        pool[&wts].as_ref(),
        pool[&ids].as_ref(),
        down_scale.map(&r).transpose()?,
        (!shared.dense)
            .then(|| r(shared.gate.unwrap()))
            .transpose()?,
        r(if shared.dense { *dst } else { shared.dst })?,
        None,
        ne,
        used,
        rows,
        *weight_before,
    );
    if let Some(dense) = &dense {
        dense.finish(rec, pool, r, r(*dst)?)?;
    }
    Ok(())
}
