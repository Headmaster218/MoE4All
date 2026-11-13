//! One expert-compute pipeline for immutable and pageable banks. Residency changes only
//! the address provider; routing, workspace geometry, quantization and activation are shared.
use super::*;

/// Shared activation semantics for the resident, leased, hit and miss projections. The
/// optional mask is only used when a scalar hit-first pass must preserve untouched miss slots.
#[allow(clippy::too_many_arguments)]
pub(super) fn activation(
    rec: &Recorder<'_>,
    kind: Activation,
    gate: &dyn Buffer,
    up: Option<&dyn Buffer>,
    output: &dyn Buffer,
    slots: usize,
    nff: usize,
    clamp: Option<f32>,
    mask: Option<u32>,
) -> Result<()> {
    match (up, kind) {
        (Some(up), Activation::Silu) => {
            if let Some(mask) = mask {
                rec.silu_mul_masked(gate, up, output, nff, mask, clamp)
            } else {
                rec.silu_mul(gate, up, output, slots * nff, clamp)
            }
        }
        (Some(up), Activation::Gelu) => {
            rec.gelu_mul_off(gate, up, 0, 0, nff, 0, nff, 0, output, slots * nff)
        }
        (Some(up), Activation::Sigmoid) => rec.mul_sigmoid(gate, up, output, slots * nff, 0, 0, 0),
        (None, Activation::Silu) => rec.silu_mul_fused(gate, output, slots, nff, clamp),
        (None, Activation::Gelu) => rec.gelu_mul_fused(gate, output, slots, nff, clamp),
        (None, Activation::Sigmoid) => return Err(be("fused Gate/Up with Sigmoid is unsupported")),
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum ExpertBank<'a> {
    /// Fixed bank: never a victim and never mirrored into the host expert store.
    Resident(&'a dyn Buffer),
    /// A frozen pager window. The caller owns its lease through GPU completion.
    Paged {
        arena: u64,
        stride: u32,
        tape: &'a dyn Buffer,
        window: usize,
    },
}

impl ExpertBank<'_> {
    #[allow(clippy::too_many_arguments)]
    fn mmq(
        &self,
        rec: &Recorder<'_>,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        da: &dyn Buffer,
        sa: Option<&dyn Buffer>,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        output: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        experts: usize,
        used: usize,
    ) {
        match *self {
            Self::Resident(bank) => rec.matmul_mmq_experts(
                dtype,
                stage,
                qa,
                da,
                sa,
                bank,
                0,
                k * n,
                counts,
                offsets,
                output,
                rows,
                k,
                n,
                experts,
                used,
            ),
            Self::Paged {
                arena,
                stride,
                tape,
                window,
            } => rec.matmul_mmq_experts_paged(
                dtype, stage, qa, da, sa, arena, stride, tape, window, counts, offsets, output,
                rows, k, n, experts, used,
            ),
        }
    }
}

pub(super) fn workspace(
    be_: &VulkanBackend,
    graph: &Graph,
    op: &Op,
    pool: &mut ScratchPool,
) -> Result<PagedMmqScratch> {
    let requests = paged_mmq_scratch_requests(be_, graph, op)
        .ok_or_else(|| be("MoE MMQ workspace requested for unsupported geometry"))?;
    let Op::MoeFfn { fused_gate_up, .. } = op else {
        unreachable!()
    };
    let mut keys = pooled_batch(pool, be_, &requests)?.into_iter();
    let mut next = || keys.next().expect("MoE MMQ requests match workspace");
    Ok(PagedMmqScratch {
        counts: next(),
        offsets: next(),
        fill: next(),
        bucket_rows: next(),
        bucket_wts: next(),
        inv_pos: next(),
        qa: next(),
        qda: next(),
        qsa: next(),
        ge: next(),
        ue: if *fused_gate_up { None } else { Some(next()) },
        ae: next(),
        dqa: next(),
        dda: next(),
        dsa: next(),
        ye: next(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_mmq(
    graph: &Graph,
    op: &Op,
    rec: &Recorder<'_>,
    pool: &ScratchPool,
    scratch: &PagedMmqScratch,
    banks: [ExpertBank<'_>; 3],
    input: &dyn Buffer,
    output: &dyn Buffer,
    ids: &dyn Buffer,
    weights: &dyn Buffer,
    down_scale: Option<&dyn Buffer>,
    n_expert: usize,
) -> Result<()> {
    let Op::MoeFfn {
        x,
        gate_exps,
        up_exps,
        down_exps,
        ne,
        n_used,
        n_ff_exp,
        fused_gate_up,
        act,
        weight_before,
        swiglu_clamp,
        ..
    } = op
    else {
        unreachable!()
    };
    let (ne, nff, n_used) = (*ne as usize, *n_ff_exp as usize, *n_used as usize);
    let rows = graph.desc(*x).numel() / ne;
    let n_slots = rows * n_used;
    let gu_width = if *fused_gate_up { 2 * nff } else { nff };
    let (gdt, udt, ddt) = (
        graph.desc(*gate_exps).dtype,
        graph.desc(*up_exps).dtype,
        graph.desc(*down_exps).dtype,
    );
    let n_pairs = n_slots;
    let counts = scratch.counts;
    let offsets = scratch.offsets;
    let fill = scratch.fill;
    let bucket_rows = scratch.bucket_rows;
    let bucket_wts = scratch.bucket_wts;
    let inv_pos = scratch.inv_pos;
    let qa = scratch.qa;
    let qda = scratch.qda;
    let qsa = scratch.qsa;
    let ge = scratch.ge;
    let ue = scratch.ue;
    let ae = scratch.ae;
    let dqa = scratch.dqa;
    let dda = scratch.dda;
    let dsa = scratch.dsa;
    let ye = scratch.ye;

    let xb = input;
    rec.zero(pool[&counts].as_ref(), n_expert);
    // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
    // clear overlaps the count/scan rather than riding the 1-lane serial scan.
    rec.zero(pool[&fill].as_ref(), n_expert);
    rec.moe_bucket_count(ids, pool[&counts].as_ref(), n_pairs);
    rec.moe_bucket_scan(pool[&counts].as_ref(), pool[&offsets].as_ref(), n_expert);
    let dsb = down_scale;
    rec.moe_bucket_scatter(
        ids,
        weights,
        pool[&offsets].as_ref(),
        pool[&fill].as_ref(),
        pool[&bucket_rows].as_ref(),
        pool[&bucket_wts].as_ref(),
        pool[&inv_pos].as_ref(),
        dsb,
        n_pairs,
        n_used,
    );
    rec.quant_q8_gather(
        xb,
        pool[&bucket_rows].as_ref(),
        pool[&qa].as_ref(),
        pool[&qda].as_ref(),
        pool[&qsa].as_ref(),
        n_pairs,
        ne,
    );
    banks[0].mmq(
        rec,
        gdt,
        "expert_gateup",
        pool[&qa].as_ref(),
        pool[&qda].as_ref(),
        infr_core::tensor::moe_mmq_needs_sact(gdt).then(|| pool[&qsa].as_ref()),
        pool[&counts].as_ref(),
        pool[&offsets].as_ref(),
        pool[&ge].as_ref(),
        rows,
        ne,
        gu_width,
        n_expert,
        n_used,
    );
    if let Some(ue) = &ue {
        rec.suppress_sync(true);
        banks[1].mmq(
            rec,
            udt,
            "expert_gateup",
            pool[&qa].as_ref(),
            pool[&qda].as_ref(),
            infr_core::tensor::moe_mmq_needs_sact(udt).then(|| pool[&qsa].as_ref()),
            pool[&counts].as_ref(),
            pool[&offsets].as_ref(),
            pool[ue].as_ref(),
            rows,
            ne,
            nff,
            n_expert,
            n_used,
        );
        rec.suppress_sync(false);
    }

    if *weight_before {
        rec.moe_weight_scale(
            pool[&ge].as_ref(),
            pool[&bucket_wts].as_ref(),
            n_pairs,
            gu_width,
        );
        if let Some(ue) = &ue {
            rec.moe_weight_scale(pool[ue].as_ref(), pool[&bucket_wts].as_ref(), n_pairs, nff);
        }
    }
    if *act == Activation::Silu && rec.can_silu_quant_q8(n_pairs, nff) {
        rec.silu_mul_quant_q8(
            pool[&ge].as_ref(),
            ue.as_ref().map(|id| pool[id].as_ref()),
            pool[&dqa].as_ref(),
            pool[&dda].as_ref(),
            pool[&dsa].as_ref(),
            n_pairs,
            nff,
            *swiglu_clamp,
        );
    } else {
        match &ue {
            // Split: gate and up are separate [n_pairs, nff] buffers.
            Some(ue) => rec.silu_mul(
                pool[&ge].as_ref(),
                pool[ue].as_ref(),
                pool[&ae].as_ref(),
                n_pairs * nff,
                *swiglu_clamp,
            ),
            // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second per
            // row) from the single wide GEMM above — the resident batched fused arm's shape.
            None => match act {
                Activation::Silu => rec.silu_mul_fused(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    n_pairs,
                    nff,
                    *swiglu_clamp,
                ),
                Activation::Gelu => rec.gelu_mul_fused(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    n_pairs,
                    nff,
                    *swiglu_clamp,
                ),
                Activation::Sigmoid => unreachable!("act_ok gate above excludes Sigmoid"),
            },
        }
        rec.quant_q8(
            pool[&ae].as_ref(),
            pool[&dqa].as_ref(),
            pool[&dda].as_ref(),
            pool[&dsa].as_ref(),
            n_pairs,
            nff,
        );
    }
    banks[2].mmq(
        rec,
        ddt,
        "expert_down",
        pool[&dqa].as_ref(),
        pool[&dda].as_ref(),
        infr_core::tensor::moe_mmq_needs_sact(ddt).then(|| pool[&dsa].as_ref()),
        pool[&counts].as_ref(),
        pool[&offsets].as_ref(),
        pool[&ye].as_ref(),
        rows,
        nff,
        ne,
        n_expert,
        n_used,
    );

    rec.moe_scatter_reduce(
        pool[&ye].as_ref(),
        pool[&bucket_wts].as_ref(),
        pool[&inv_pos].as_ref(),
        output,
        rows,
        ne,
        n_used,
        *weight_before,
    );

    Ok(())
}

pub(super) fn record_resident_mmq(
    be_: &VulkanBackend,
    graph: &Graph,
    op: &Op,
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
        down_scale,
        ne,
        n_expert,
        n_used,
        scale,
        gating,
        norm_w,
        exp_probs_b,
        n_expert_groups,
        n_expert_groups_used,
        expert_ids,
        ep_band,
        ..
    } = op
    else {
        unreachable!()
    };
    let (ne, experts, used) = (*ne as usize, *n_expert as usize, *n_used as usize);
    let rows = graph.desc(*x).numel() / ne;
    let workspace = workspace(be_, graph, op, pool)?;
    let logits = pooled(
        pool,
        be_,
        "moe_paged_logits",
        moe_router_logits_rows(
            rows,
            moe_router_gemm_applies(be_, graph.desc(*router).dtype, rows, ne, experts),
        ) * experts
            * 4,
    )?;
    let ids = pooled(pool, be_, "moe_paged_ids", rows * used * 4)?;
    let weights = pooled(pool, be_, "moe_paged_wts", rows * used * 4)?;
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
    let gating = match gating {
        infr_core::graph::MoeGating::Softmax => 0,
        infr_core::graph::MoeGating::Sigmoid => 1,
        infr_core::graph::MoeGating::SqrtSoftplus => 2,
    };
    rec.moe_topk(
        pool[&logits].as_ref(),
        pool[&ids].as_ref(),
        pool[&weights].as_ref(),
        exp_probs_b
            .map(&r)
            .transpose()?
            .unwrap_or(pool[&dummy].as_ref()),
        rows,
        experts,
        used,
        *scale,
        gating,
        *norm_w,
        exp_probs_b.is_some(),
        *n_expert_groups,
        *n_expert_groups_used,
        expert_ids
            .map(&r)
            .transpose()?
            .unwrap_or(pool[&dummy].as_ref()),
        expert_ids.is_some(),
    );
    let local_experts = if let Some((lo, hi)) = *ep_band {
        rec.moe_ep_band_remap(
            pool[&ids].as_ref(),
            pool[&weights].as_ref(),
            rows * used,
            lo,
            hi,
        );
        (hi - lo) as usize
    } else {
        experts
    };
    record_mmq(
        graph,
        op,
        rec,
        pool,
        &workspace,
        [
            ExpertBank::Resident(r(*gate_exps)?),
            ExpertBank::Resident(r(*up_exps)?),
            ExpertBank::Resident(r(*down_exps)?),
        ],
        r(*x)?,
        r(match op {
            Op::MoeFfn { dst, .. } => *dst,
            _ => unreachable!(),
        })?,
        pool[&ids].as_ref(),
        pool[&weights].as_ref(),
        down_scale.map(r).transpose()?,
        local_experts,
    )
}

/// The table belongs to the immutable weight buffer, not to a token/plan or a raw BDA cache.
/// Recording aliases share it; dropping the weight retires it with the existing recording epoch.
pub(super) fn addresses(
    be_: &VulkanBackend,
    bank: &dyn Buffer,
    experts: usize,
    stride: usize,
) -> Result<Arc<dyn Buffer>> {
    let weight = bank
        .as_any()
        .downcast_ref::<crate::VkBuffer>()
        .ok_or_else(|| be("resident expert bank is not Vulkan storage"))?;
    let base = bank
        .device_addr()
        .ok_or_else(|| be("resident expert bank has no device address"))?;
    if experts == 0
        || stride == 0
        || experts
            .checked_mul(stride)
            .is_none_or(|n| n > bank.len_bytes())
    {
        return Err(be("resident expert address table exceeds weight bank"));
    }
    let mut tables = weight.expert_addresses.lock().unwrap();
    if let Some(table) = tables.get(&(experts, stride)) {
        return Ok(Arc::clone(table));
    }
    let values = (0..experts)
        .map(|id| base + (id * stride) as u64)
        .collect::<Vec<_>>();
    // Only 8 bytes per expert, read-only and reused by every row count. Staging avoids
    // introducing a queue submit while another recorder is under construction.
    let table: Arc<dyn Buffer> = be_.alloc(values.len() * 8, BufferUsage::Staging)?.into();
    be_.upload(table.as_ref(), bytemuck::cast_slice(&values))?;
    tables.insert((experts, stride), Arc::clone(&table));
    Ok(table)
}
