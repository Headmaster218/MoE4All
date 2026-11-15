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
        ..
    } = &graph.ops[index]
    else {
        return false;
    };
    graph.desc(*x).numel() / *ne as usize <= moe_small_m_threshold(be_)
        && [*gate_exps, *up_exps, *down_exps].into_iter().all(|id| {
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
                    *ne as usize * *n_ff_exp as usize,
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
        scale,
        gating,
        norm_w,
        exp_probs_b,
        n_expert_groups,
        n_expert_groups_used,
        expert_ids,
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
    let slots = rows * (used + 1);
    let logits = pooled(pool, be_, "moe_paged_logits", rows * experts * 4)?;
    let ids = pooled_usage(
        pool,
        be_,
        "moe_paged_ids",
        rows * (used + 2) * 4,
        BufferUsage::Staging,
    )?;
    let wts = pooled(pool, be_, "moe_paged_wts", rows * used * 4)?;
    let gate = pooled(pool, be_, "moe_paged_g", slots * nff * 4)?;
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
    let bias = exp_probs_b
        .map(&r)
        .transpose()?
        .unwrap_or(pool[&dummy].as_ref());
    let hash = expert_ids
        .map(&r)
        .transpose()?
        .unwrap_or(pool[&dummy].as_ref());
    let gating = match gating {
        infr_core::graph::MoeGating::Softmax => 0,
        infr_core::graph::MoeGating::Sigmoid => 1,
        infr_core::graph::MoeGating::SqrtSoftplus => 2,
    };
    rec.moe_topk(
        pool[&logits].as_ref(),
        pool[&ids].as_ref(),
        pool[&wts].as_ref(),
        bias,
        rows,
        experts,
        used,
        *scale,
        gating,
        *norm_w,
        exp_probs_b.is_some(),
        *n_expert_groups,
        *n_expert_groups_used,
        hash,
        expert_ids.is_some(),
    );
    rec.linear_f32(r(shared.gate_inp)?, r(*x)?, r(shared.gate)?, rows, ne, 1);
    let ffn = moe_compute::SmallFfn {
        ne,
        nff,
        rows,
        used,
        slots,
        act: Activation::Silu,
        weight_before: false,
        clamp: None,
    };
    let buffers = moe_compute::SmallBuffers {
        gate: pool[&gate].as_ref(),
        up: Some(pool[&up].as_ref()),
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
            crate::recorder::expert_stride_bytes(dtype, ne * nff) as usize,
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
            Some(r(shared_weight)?),
            input,
            per_slot,
            output,
            k,
            n,
            rows,
            u32::MAX,
            0,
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
        None,
        Some(r(shared.gate)?),
        r(shared.dst)?,
        ne,
        used,
        rows,
        false,
    );
    Ok(())
}
