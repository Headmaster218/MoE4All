//! One expert-compute pipeline for immutable and pageable banks. Residency changes only
//! the address provider; routing, workspace geometry, quantization and activation are shared.
use super::*;

/// Routing semantics are independent of expert residency and projection shape.
/// Deferred owner routing consumes the same params as the immediate TopK dispatch.
pub(super) struct Routing {
    pub params: crate::recorder::owned_topk::TopkParams,
    bias: Option<TensorId>,
    row_bias: bool,
    hash: Option<TensorId>,
}

impl Routing {
    pub fn from_op(op: &Op, rows: usize, graph: &Graph) -> Result<Self> {
        let Op::MoeFfn {
            n_expert,
            n_used,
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
            return Err(be("expert routing requires MoeFfn"));
        };
        if expert_ids.is_some() && (exp_probs_b.is_some() || *n_expert_groups > 1) {
            return Err(be("MoeFfn hash routing already supplies selection; bias/group selection is incompatible"));
        }
        Ok(Self {
            params: crate::recorder::owned_topk::TopkParams {
                rows,
                experts: *n_expert as usize,
                used: *n_used as usize,
                scale: *scale,
                gating: match gating {
                    infr_core::graph::MoeGating::Softmax => 0,
                    infr_core::graph::MoeGating::Sigmoid => 1,
                    infr_core::graph::MoeGating::SqrtSoftplus => 2,
                },
                norm_w: *norm_w,
                has_bias: exp_probs_b.is_some(),
                groups: *n_expert_groups,
                groups_used: *n_expert_groups_used,
                hash: expert_ids.is_some(),
            },
            bias: *exp_probs_b,
            row_bias: exp_probs_b.is_some_and(|id| {
                graph.desc(id).shape.len() == 2
                    && graph.desc(id).numel() == rows * *n_expert as usize
            }),
            hash: *expert_ids,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record<'a>(
        &self,
        rec: &Recorder<'_>,
        logits: &dyn Buffer,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        resolve: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        dummy: &dyn Buffer,
        tap: Option<(&dyn Buffer, &dyn Buffer)>,
    ) -> Result<()> {
        let p = self.params;
        let bias = match self.bias {
            Some(id) => resolve(id)?,
            None => dummy,
        };
        let hash = match self.hash {
            Some(id) => resolve(id)?,
            None => dummy,
        };
        rec.moe_topk_with_bias_layout(
            logits,
            ids,
            weights,
            bias,
            p.rows,
            p.experts,
            p.used,
            p.scale,
            p.gating,
            p.norm_w,
            p.has_bias,
            self.row_bias,
            p.groups,
            p.groups_used,
            hash,
            p.hash,
            tap,
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum ProjectionRole {
    Gate,
    Up,
    Down,
}

pub(super) fn row_reuse_enabled(be_: &VulkanBackend, graph: &Graph, op: &Op) -> bool {
    let Op::MoeFfn {
        gate_exps,
        up_exps,
        down_exps,
        ..
    } = op
    else {
        return false;
    };
    let Some(compute) = infr_core::ffn::routed_compute(graph, op) else {
        return false;
    };
    let rows = compute.rows as usize;
    be_.cfg().kernels.vulkan.gemv.id_grouped
        && !graph.mtp_verify
        && (2..=8).contains(&rows)
        && !paged_mmq_selected(graph, op, moe_small_m_threshold(be_), be_.caps().i8_dot)
        && [*gate_exps, *up_exps, *down_exps]
            .into_iter()
            .enumerate()
            .any(|(role, id)| {
                crate::recorder::expert_groups::selected_nr(graph.desc(id).dtype, rows, role == 2)
                    .is_some()
            })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reused_projection(
    rec: &Recorder<'_>,
    dtype: infr_core::DType,
    lut: &dyn Buffer,
    lut_base: usize,
    ids: &dyn Buffer,
    used: usize,
    input: &dyn Buffer,
    per_slot: bool,
    output: &dyn Buffer,
    k: usize,
    n: usize,
    rows: usize,
    mask: u32,
    mask_bank: u32,
) -> bool {
    let Some(nr) = crate::recorder::expert_groups::selected_nr(dtype, rows, per_slot) else {
        return false;
    };
    rec.linear_native_id_grouped(
        dtype, lut, lut_base, ids, used, input, per_slot, output, k, n, rows, mask, mask_bank, nr,
    )
}

/// Always-ready shared expert, scheduled with Hit but retaining the optimized dense Q8 math.
/// Private pooled temporaries cannot alias a graph scratch value that still belongs to routed FFN.
pub(super) enum DenseShared<'be> {
    Qualified(DenseSharedLegacy),
    General {
        work: shared_work::Prepared,
        backend: &'be VulkanBackend,
    },
}

impl<'be> DenseShared<'be> {
    pub fn requests(
        graph: &Graph,
        spec: PagedMoeShared,
        rows: usize,
        ne: usize,
        nff: usize,
    ) -> Vec<(&'static str, usize)> {
        match spec.work {
            Some(work) => work.requests(graph),
            None => DenseSharedLegacy::requests(rows, ne, nff, spec.dtype),
        }
    }

    pub fn prepare(
        be_: &'be VulkanBackend,
        graph: &Graph,
        pool: &mut ScratchPool,
        spec: PagedMoeShared,
        rows: usize,
        ne: usize,
        nff: usize,
    ) -> Result<Self> {
        match spec.work {
            Some(work) => Ok(Self::General {
                work: shared_work::Prepared::new(be_, graph, work, pool)?,
                backend: be_,
            }),
            None => Ok(Self::Qualified(DenseSharedLegacy::prepare(
                be_, pool, spec, rows, ne, nff,
            )?)),
        }
    }

    pub fn record<'a>(
        &self,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        r: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        input: &dyn Buffer,
    ) -> Result<()> {
        match self {
            Self::Qualified(work) => work.record(rec, pool, r, input),
            Self::General { work, backend } => work.record(backend, rec, pool, r),
        }
    }

    pub fn finish<'a>(
        &self,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        r: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        routed: &dyn Buffer,
    ) -> Result<()> {
        match self {
            Self::Qualified(work) => work.finish(rec, pool, r, routed),
            Self::General { work, backend } => work.finish(backend, rec, pool, r, routed),
        }
    }
}

pub(super) struct DenseSharedLegacy {
    spec: PagedMoeShared,
    gu: ScratchKey,
    up: Option<ScratchKey>,
    activation: ScratchKey,
    output: ScratchKey,
    rows: usize,
    ne: usize,
    nff: usize,
}

impl DenseSharedLegacy {
    pub fn requests(
        rows: usize,
        ne: usize,
        nff: usize,
        dtype: infr_core::DType,
    ) -> Vec<(&'static str, usize)> {
        let mut requests = vec![
            ("moe_shared_dense_gu", rows * 2 * nff * 4),
            ("moe_shared_dense_a", rows * nff * 4),
            ("moe_shared_dense_y", rows * ne * 4),
        ];
        if dtype != infr_core::DType::Q8_0 {
            requests.push(("moe_shared_dense_u", rows * nff * 4));
        }
        requests
    }

    pub fn prepare(
        be_: &VulkanBackend,
        pool: &mut ScratchPool,
        spec: PagedMoeShared,
        rows: usize,
        ne: usize,
        nff: usize,
    ) -> Result<Self> {
        Ok(Self {
            spec,
            gu: pooled(pool, be_, "moe_shared_dense_gu", rows * 2 * nff * 4)?,
            up: (spec.dtype != infr_core::DType::Q8_0)
                .then(|| pooled(pool, be_, "moe_shared_dense_u", rows * nff * 4))
                .transpose()?,
            activation: pooled(pool, be_, "moe_shared_dense_a", rows * nff * 4)?,
            output: pooled(pool, be_, "moe_shared_dense_y", rows * ne * 4)?,
            rows,
            ne,
            nff,
        })
    }

    pub fn record<'a>(
        &self,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        r: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        input: &dyn Buffer,
    ) -> Result<()> {
        let _phase = infr_core::timeline::device_enabled()
            .then(|| infr_core::timeline::device_phase_scope("expert_shared_hit_FFN"));
        #[cfg(test)]
        if self.spec.gate.is_none() {
            plain_shared::ADMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let (Some(gate_inp), Some(gate)) = (self.spec.gate_inp, self.spec.gate) {
            rec.linear_f32(r(gate_inp)?, input, r(gate)?, self.rows, self.ne, 1);
        }
        if let Some(up) = self.up {
            rec.linear_native(
                self.spec.dtype,
                r(self.spec.wgate)?,
                0,
                input,
                pool[&self.gu].as_ref(),
                self.rows,
                self.ne,
                self.nff,
            );
            rec.linear_native(
                self.spec.dtype,
                r(self.spec.wup)?,
                0,
                input,
                pool[&up].as_ref(),
                self.rows,
                self.ne,
                self.nff,
            );
            rec.silu_mul(
                pool[&self.gu].as_ref(),
                pool[&up].as_ref(),
                pool[&self.activation].as_ref(),
                self.rows * self.nff,
                self.spec.clamp,
            );
        } else {
            rec.linear_q8_pair_mrow(
                r(self.spec.wgate)?,
                r(self.spec.wup)?,
                input,
                pool[&self.gu].as_ref(),
                self.rows,
                self.ne,
                self.nff,
            );
            rec.silu_mul_fused(
                pool[&self.gu].as_ref(),
                pool[&self.activation].as_ref(),
                self.rows,
                self.nff,
                self.spec.clamp,
            );
        }
        if self.spec.dtype != infr_core::DType::Q8_0 && self.rows == 1 {
            rec.linear_native(
                self.spec.dtype,
                r(self.spec.wdown)?,
                0,
                pool[&self.activation].as_ref(),
                pool[&self.output].as_ref(),
                self.rows,
                self.nff,
                self.ne,
            );
        } else {
            rec.linear_native_mrow(
                self.spec.dtype,
                r(self.spec.wdown)?,
                0,
                pool[&self.activation].as_ref(),
                pool[&self.output].as_ref(),
                self.rows,
                self.nff,
                self.ne,
            );
        }
        Ok(())
    }

    pub fn finish<'a>(
        &self,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        r: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        routed: &dyn Buffer,
    ) -> Result<()> {
        if let Some(gate) = self.spec.gate {
            rec.moe_shared_expert_add(
                routed,
                pool[&self.output].as_ref(),
                r(gate)?,
                r(self.spec.dst)?,
                self.rows,
                self.ne,
            );
        } else {
            rec.add(
                routed,
                pool[&self.output].as_ref(),
                r(self.spec.dst)?,
                self.rows * self.ne,
            );
        }
        Ok(())
    }
}

/// The common Small-M FFN math. Providers supply only projection addresses/dispatches;
/// copy, miss joins and conditional scopes stay at their actual dependency boundaries.
#[derive(Clone, Copy)]
pub(super) struct SmallFfn {
    pub ne: usize,
    pub nff: usize,
    pub rows: usize,
    pub used: usize,
    pub slots: usize,
    pub act: Activation,
    pub weight_before: bool,
    pub clamp: Option<f32>,
}

#[derive(Clone, Copy)]
pub(super) struct SmallBuffers<'a> {
    pub gate: &'a dyn Buffer,
    pub up: Option<&'a dyn Buffer>,
    pub activation: &'a dyn Buffer,
    pub output: &'a dyn Buffer,
}

#[derive(Clone, Copy)]
pub(super) enum ActivationRows<'a> {
    All,
    Scalar(u32),
    Selected {
        ids: &'a dyn Buffer,
        physical_used: usize,
        misses: bool,
    },
}

/// Split the sampled FFN completion interval without changing dispatches or dependencies.
/// The outer phase still identifies Native issue/control work outside the math calls.
fn small_ffn_trace_phase(part: usize) -> Option<infr_core::timeline::DevicePhaseGuard> {
    if !infr_core::timeline::device_enabled() {
        return None;
    }
    let labels = match infr_core::timeline::device_phase()? {
        "resident_hit_FFN" => ["expert_hit_gu", "expert_hit_activation", "expert_hit_down"],
        "resident_full_hit_FFN" => [
            "expert_full_gu",
            "expert_full_activation",
            "expert_full_down",
        ],
        "resident_gpu_copy_miss_FFN" | "resident_miss_resume_FFN" => [
            "expert_miss_gu",
            "expert_miss_activation",
            "expert_miss_down",
        ],
        _ => return None,
    };
    Some(infr_core::timeline::device_phase_scope(labels[part]))
}

impl SmallFfn {
    pub fn inputs(
        self,
        b: SmallBuffers<'_>,
        input: &dyn Buffer,
        mut project: impl FnMut(
            ProjectionRole,
            &dyn Buffer,
            bool,
            &dyn Buffer,
            usize,
            usize,
        ) -> Result<()>,
    ) -> Result<()> {
        let _trace = small_ffn_trace_phase(0);
        project(
            ProjectionRole::Gate,
            input,
            false,
            b.gate,
            self.ne,
            if b.up.is_none() {
                2 * self.nff
            } else {
                self.nff
            },
        )?;
        if let Some(up) = b.up {
            project(ProjectionRole::Up, input, false, up, self.ne, self.nff)?;
        }
        Ok(())
    }

    pub fn activate(
        self,
        rec: &Recorder<'_>,
        b: SmallBuffers<'_>,
        weights: &dyn Buffer,
        selection: ActivationRows<'_>,
    ) -> Result<()> {
        let _trace = small_ffn_trace_phase(1);
        if self.weight_before {
            rec.moe_weight_scale(
                b.gate,
                weights,
                self.rows * self.used,
                if b.up.is_none() {
                    2 * self.nff
                } else {
                    self.nff
                },
            );
            if let Some(up) = b.up {
                rec.moe_weight_scale(up, weights, self.rows * self.used, self.nff);
            }
        }
        if let ActivationRows::Selected {
            ids,
            physical_used,
            misses,
        } = selection
        {
            if !matches!(self.act, Activation::Silu) || b.up.is_none() {
                return Err(be("row-selected expert activation requires split SwiGLU"));
            }
            rec.gpu_resident_silu_bank_clamped(
                b.gate,
                b.up.unwrap(),
                ids,
                b.activation,
                [
                    self.rows as u32,
                    self.used as u32,
                    physical_used as u32,
                    self.nff as u32,
                ],
                misses,
                self.clamp,
            );
            Ok(())
        } else {
            activation(
                rec,
                self.act,
                b.gate,
                b.up,
                b.activation,
                self.slots,
                self.nff,
                self.clamp,
                match selection {
                    ActivationRows::Scalar(mask) => Some(mask),
                    _ => None,
                },
            )
        }
    }

    pub fn down(
        self,
        b: SmallBuffers<'_>,
        mut project: impl FnMut(
            ProjectionRole,
            &dyn Buffer,
            bool,
            &dyn Buffer,
            usize,
            usize,
        ) -> Result<()>,
    ) -> Result<()> {
        let _trace = small_ffn_trace_phase(2);
        project(
            ProjectionRole::Down,
            b.activation,
            true,
            b.output,
            self.nff,
            self.ne,
        )
    }
}

/// Eligibility is a compute/shape property shared by immutable and leased address providers.
pub(super) fn fused_swiglu_enabled(
    be_: &VulkanBackend,
    graph: &Graph,
    op: &Op,
    shared: bool,
) -> bool {
    let Op::MoeFfn {
        x,
        gate_exps,
        up_exps,
        ne,
        n_ff_exp,
        fused_gate_up,
        weight_before,
        swiglu_clamp,
        act,
        ..
    } = op
    else {
        return false;
    };
    be_.can_run_subgroup32()
        && graph.desc(*x).numel() / (*ne as usize) == 1
        && !shared
        && !*fused_gate_up
        && !*weight_before
        && swiglu_clamp.is_none()
        && matches!(act, Activation::Silu)
        && graph.desc(*gate_exps).dtype == infr_core::DType::Iq2Xs
        && graph.desc(*up_exps).dtype == infr_core::DType::Iq2Xs
        && *ne == 2560
        && *n_ff_exp == 640
}

/// Shared weighted reduction. CPU-result injection is an extra contribution, not another FFN.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate(
    rec: &Recorder<'_>,
    projected: &dyn Buffer,
    weights: &dyn Buffer,
    ids: &dyn Buffer,
    down_scale: Option<&dyn Buffer>,
    shared_gate: Option<&dyn Buffer>,
    output: &dyn Buffer,
    ne: usize,
    used: usize,
    rows: usize,
    prescaled: bool,
) {
    if let Some(gate) = shared_gate {
        rec.moe_accumulate_shared(projected, weights, gate, output, ne, used, rows);
    } else {
        rec.zero(output, rows * ne);
        if let Some(scale) = down_scale {
            rec.moe_accumulate_scaled(projected, weights, ids, scale, output, ne, used, rows);
        } else {
            rec.moe_accumulate(projected, weights, output, ne, used, rows, prescaled);
        }
    }
}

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
        tile_experts: usize,
        indirect: Option<(&dyn Buffer, u32, u32, bool)>,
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
            } => rec.matmul_mmq_experts_partition(
                dtype,
                stage,
                qa,
                da,
                sa,
                arena,
                stride,
                tape,
                window,
                counts,
                offsets,
                output,
                rows,
                k,
                n,
                experts,
                used,
                tile_experts,
                indirect,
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
    let has_activation = requests.iter().any(|(tag, _)| *tag == "moe_pgb_ae");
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
        ae: has_activation.then(&mut next),
        dqa: next(),
        dda: next(),
        dsa: next(),
        ye: next(),
        hit_first: be_
            .cfg()
            .paging
            .prefill_hit_first
            .then(|| std::array::from_fn(|_| next())),
    })
}

#[derive(Clone, Copy)]
pub(super) enum MmqPart {
    All,
    GpuRoute,
    GpuReduce,
    GpuArgs,
    GpuHits,
    GpuMisses,
    GpuHitsGu,
    GpuMissesGu,
    GpuDown,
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
    record_mmq_part(
        graph,
        op,
        rec,
        pool,
        scratch,
        banks,
        input,
        output,
        ids,
        weights,
        down_scale,
        n_expert,
        MmqPart::All,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_mmq_part(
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
    part: MmqPart,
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

    if matches!(part, MmqPart::GpuReduce) {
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
        return Ok(());
    }
    let xb = input;
    if !matches!(
        part,
        MmqPart::GpuArgs
            | MmqPart::GpuHits
            | MmqPart::GpuMisses
            | MmqPart::GpuHitsGu
            | MmqPart::GpuMissesGu
            | MmqPart::GpuDown
    ) {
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
    }
    if matches!(part, MmqPart::GpuRoute) {
        return Ok(());
    }
    let hf = scratch
        .hit_first
        .map(|keys| keys.map(|key| pool[&key].as_ref()));
    let (phase_experts, phase_counts, phase_offsets, phase_banks) = match part {
        MmqPart::GpuRoute | MmqPart::GpuReduce => unreachable!(),
        MmqPart::GpuArgs
        | MmqPart::GpuHits
        | MmqPart::GpuMisses
        | MmqPart::GpuHitsGu
        | MmqPart::GpuMissesGu => {
            let hf = hf.expect("GPU Prefill partition scratch");
            let miss = matches!(part, MmqPart::GpuMisses | MmqPart::GpuMissesGu);
            let offset = if miss { 2 } else { 0 };
            let banks = std::array::from_fn(|role| ExpertBank::Paged {
                arena: 0,
                stride: 0,
                tape: hf[5],
                window: role * n_expert + if miss { 3 * n_expert } else { 0 },
            });
            (n_expert, hf[offset], hf[offset + 1], banks)
        }
        MmqPart::All | MmqPart::GpuDown => (
            n_expert,
            pool[&counts].as_ref(),
            pool[&offsets].as_ref(),
            banks,
        ),
    };
    let gpu = matches!(
        part,
        MmqPart::GpuArgs
            | MmqPart::GpuHits
            | MmqPart::GpuMisses
            | MmqPart::GpuHitsGu
            | MmqPart::GpuMissesGu
    );
    let prepare_only = matches!(part, MmqPart::GpuArgs);
    let gpu_phase = u32::from(matches!(part, MmqPart::GpuMisses | MmqPart::GpuMissesGu));
    if !matches!(part, MmqPart::GpuDown) {
        phase_banks[0].mmq(
            rec,
            gdt,
            "expert_gateup",
            pool[&qa].as_ref(),
            pool[&qda].as_ref(),
            infr_core::tensor::moe_mmq_needs_sact(gdt).then(|| pool[&qsa].as_ref()),
            phase_counts,
            phase_offsets,
            pool[&ge].as_ref(),
            rows,
            ne,
            gu_width,
            phase_experts,
            n_used,
            n_expert,
            gpu.then(|| (hf.unwrap()[6], gpu_phase, 0, prepare_only)),
        );
        if let Some(ue) = &ue {
            if !prepare_only {
                rec.suppress_sync(true);
            }
            phase_banks[1].mmq(
                rec,
                udt,
                "expert_gateup",
                pool[&qa].as_ref(),
                pool[&qda].as_ref(),
                infr_core::tensor::moe_mmq_needs_sact(udt).then(|| pool[&qsa].as_ref()),
                phase_counts,
                phase_offsets,
                pool[ue].as_ref(),
                rows,
                ne,
                nff,
                phase_experts,
                n_used,
                n_expert,
                gpu.then(|| (hf.unwrap()[6], gpu_phase, 1, prepare_only)),
            );
            rec.suppress_sync(false);
        }
    }
    if matches!(part, MmqPart::GpuHitsGu | MmqPart::GpuMissesGu) {
        return Ok(());
    }
    if !prepare_only {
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
            if matches!(part, MmqPart::All | MmqPart::GpuDown) {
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
                rec.silu_mul_quant_q8_partition(
                    pool[&ge].as_ref(),
                    ue.as_ref().map(|id| pool[id].as_ref()),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    hf.unwrap()[4],
                    hf.unwrap()[6],
                    n_pairs,
                    nff,
                    *swiglu_clamp,
                    u32::from(matches!(part, MmqPart::GpuMisses)),
                    gpu,
                );
            }
        } else {
            let ae = ae.expect("unfused activation workspace follows the kernel selector");
            activation(
                rec,
                *act,
                pool[&ge].as_ref(),
                ue.map(|key| pool[&key].as_ref()),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                *swiglu_clamp,
                None,
            )?;
            rec.quant_q8(
                pool[&ae].as_ref(),
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                pool[&dsa].as_ref(),
                n_pairs,
                nff,
            );
        }
    }
    phase_banks[2].mmq(
        rec,
        ddt,
        "expert_down",
        pool[&dqa].as_ref(),
        pool[&dda].as_ref(),
        infr_core::tensor::moe_mmq_needs_sact(ddt).then(|| pool[&dsa].as_ref()),
        phase_counts,
        phase_offsets,
        pool[&ye].as_ref(),
        rows,
        nff,
        ne,
        phase_experts,
        n_used,
        n_expert,
        gpu.then(|| (hf.unwrap()[6], gpu_phase, 2, prepare_only)),
    );

    if matches!(part, MmqPart::GpuArgs | MmqPart::GpuHits) {
        return Ok(());
    }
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
    Routing::from_op(op, rows, graph)?.record(
        rec,
        pool[&logits].as_ref(),
        pool[&ids].as_ref(),
        pool[&weights].as_ref(),
        r,
        pool[&dummy].as_ref(),
        None,
    )?;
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

pub(super) fn addresses_ready(bank: &dyn Buffer, experts: usize, stride: usize) -> bool {
    if !preparing_commands() {
        return true;
    }
    bank.as_any()
        .downcast_ref::<crate::VkBuffer>()
        .is_some_and(|weight| {
            weight
                .expert_addresses
                .lock()
                .unwrap()
                .contains_key(&(experts, stride))
        })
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

/// Common expert projection: address tables may describe fixed banks or mutable slots.
#[allow(clippy::too_many_arguments)]
pub(super) fn projection(
    causal_verify: bool,
    rec: &Recorder<'_>,
    dtype: infr_core::DType,
    arena_addr: u64,
    slot_bytes: u32,
    lut: &dyn Buffer,
    ids: &dyn Buffer,
    n_used: usize,
    lut_base: usize,
    shared: Option<&dyn Buffer>,
    x: &dyn Buffer,
    x_per_slot: bool,
    y: &dyn Buffer,
    in_f: usize,
    out_f: usize,
    rows: usize,
    active_mask: u32,
    row_mask_bank: u32,
    row_reuse: bool,
) {
    if shared.is_none()
        && row_reuse
        && reused_projection(
            rec,
            dtype,
            lut,
            lut_base,
            ids,
            n_used,
            x,
            x_per_slot,
            y,
            in_f,
            out_f,
            rows,
            active_mask,
            row_mask_bank,
        )
    {
        return;
    }
    if let Some(shared) = shared {
        rec.linear_native_id_multi_paged_shared_for_verify(
            dtype,
            arena_addr,
            slot_bytes,
            lut,
            ids,
            n_used,
            lut_base,
            shared,
            x,
            x_per_slot,
            y,
            in_f,
            out_f,
            rows,
            active_mask,
            row_mask_bank,
            causal_verify,
        );
    } else {
        rec.linear_native_id_multi_paged(
            dtype,
            arena_addr,
            slot_bytes,
            lut,
            ids,
            n_used,
            lut_base,
            x,
            x_per_slot,
            y,
            in_f,
            out_f,
            rows,
            active_mask,
            row_mask_bank,
        );
    }
}
