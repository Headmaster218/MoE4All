//! Schedule an independent shared FFN with hits; lower its math through ordinary operators.
//! This is the general path. Qualified shared-slot / paired-Q8 paths remain preferred.
use super::*;

const TAGS: [&str; 8] = [
    "moe_side_0",
    "moe_side_1",
    "moe_side_2",
    "moe_side_3",
    "moe_side_4",
    "moe_side_5",
    "moe_side_6",
    "moe_side_7",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Branch {
    first: usize,
    end: usize,
    merge: usize,
    routed_norm: Option<usize>,
    routed: TensorId,
    private: [Option<TensorId>; 8],
}

fn linear(op: &Op) -> Option<(TensorId, TensorId, TensorId, u32, u32, u32)> {
    let Op::Linear {
        x,
        weight,
        dst,
        m,
        in_f,
        out_f,
        w_off: 0,
    } = *op
    else {
        return None;
    };
    Some((x, weight, dst, m, in_f, out_f))
}

pub(super) fn decode_rows(graph: &Graph, x: TensorId, ne: usize) -> bool {
    let rows = graph.desc(x).numel() / ne;
    rows == 1
        || (graph.independent_rows
            && graph.sequence_spans.len() == rows
            && graph.sequence_spans.iter().all(|span| span.rows == 1))
}

/// Recognize dataflow, never a model name, quantization whitelist or shared/routed width equality.
pub(super) fn at(graph: &Graph, index: usize) -> Option<PagedMoeShared> {
    let Op::MoeFfn {
        x,
        dst: routed,
        ne,
        act: _,
        swiglu_clamp,
        ep_band: None,
        ..
    } = graph.ops.get(index)?
    else {
        return None;
    };
    let rows = graph.desc(*x).numel().checked_div(*ne as usize)?;
    if swiglu_clamp.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    let decode = decode_rows(graph, *x, *ne as usize);
    if !decode || rows == 0 || graph.desc(*x).numel() != rows * *ne as usize {
        return None;
    }
    let first = index + 1;
    let mut cursor = first;
    let mut scalar = None;
    let mut gate_inp = None;
    let candidate = linear(graph.ops.get(cursor)?)?;
    if candidate.5 == 1 && candidate.3 as usize == rows && candidate.4 == *ne {
        gate_inp = Some(candidate.1);
        scalar = Some(candidate.2);
        cursor += 1;
    }
    let (input, wg, gb, m, k, width) = linear(graph.ops.get(cursor)?)?;
    if m as usize != rows
        || k != *ne
        || width == 0
        || graph.desc(input).numel() != rows * k as usize
    {
        return None;
    }
    cursor += 1;
    let (wu, activation, nff) = match graph.ops.get(cursor)? {
        Op::GatedActFused {
            gu,
            dst,
            rows: ar,
            nff,
            ..
        } if *gu == gb && *ar == m && width == 2 * *nff => {
            cursor += 1;
            (wg, *dst, *nff)
        }
        op => {
            let (ux, wu, ub, um, uk, un) = linear(op)?;
            if ux != input || um != m || uk != k || un != width {
                return None;
            }
            cursor += 1;
            let Op::GatedAct {
                gate,
                up,
                dst,
                rows: ar,
                nff,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                ..
            } = graph.ops.get(cursor)?
            else {
                return None;
            };
            if *gate != gb || *up != ub || *ar != m || *nff != width {
                return None;
            }
            cursor += 1;
            (wu, *dst, width)
        }
    };
    let (dx, wd, output, dm, dk, dn) = linear(graph.ops.get(cursor)?)?;
    if dx != activation || dm != m || dk != nff || dn != *ne {
        return None;
    }
    cursor += 1;
    if let Some(Op::RmsNorm {
        x,
        dst,
        rows: nr,
        dim,
        ..
    }) = graph.ops.get(cursor)
    {
        if *x == output && *dst == output && *nr == m && *dim == *ne {
            cursor += 1
        }
    }
    let end = cursor;
    let routed_norm = match graph.ops.get(cursor) {
        Some(Op::RmsNorm {
            x,
            dst,
            rows: nr,
            dim,
            ..
        }) if x == routed && dst == routed && *nr == m && *dim == *ne => {
            cursor += 1;
            Some(cursor - 1)
        }
        _ => None,
    };
    let dst = match graph.ops.get(cursor)? {
        Op::Add { a, b, dst, n }
            if scalar.is_none()
                && ((*a == *routed && *b == output) || (*b == *routed && *a == output))
                && *n as usize == rows * *ne as usize =>
        {
            *dst
        }
        Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows: mr,
            n,
        } if *moe == *routed
            && *shexp == output
            && Some(*gate) == scalar
            && *mr == m
            && *n == *ne =>
        {
            *dst
        }
        _ => return None,
    };
    let mut private = [None; 8];
    let mut count = 0;
    for op in &graph.ops[first..end] {
        if let Op::GatedAct {
            swiglu_clamp: Some(c),
            ..
        }
        | Op::GatedActFused {
            swiglu_clamp: Some(c),
            ..
        } = op
        {
            if !c.is_finite() || *c <= 0.0 {
                return None;
            }
        }
        for id in op.io_inline().1 {
            if id == *routed
                || id == *x
                || id == input
                || graph.kind(id) != TensorKind::Internal
                || graph.desc(id).dtype != infr_core::DType::F32
            {
                return None;
            }
            if !private.contains(&Some(id)) {
                if count == private.len() {
                    return None;
                }
                private[count] = Some(id);
                count += 1;
            }
        }
    }
    // Every external read must already exist before this routed FFN, never its result.
    for op in &graph.ops[first..end] {
        if op.io_inline().0.contains(routed) {
            return None;
        }
    }
    if private.contains(&Some(dst)) {
        return None;
    }
    if graph.kind(wg) != TensorKind::Weight
        || graph.kind(wu) != TensorKind::Weight
        || graph.kind(wd) != TensorKind::Weight
    {
        return None;
    }
    Some(PagedMoeShared {
        gate_inp,
        gate: scalar,
        wgate: wg,
        wup: wu,
        wdown: wd,
        dst,
        dense: true,
        dtype: graph.desc(wg).dtype,
        clamp: None,
        routed_clamp: *swiglu_clamp,
        tail_ops: cursor - index,
        work: Some(Branch {
            first,
            end,
            merge: cursor,
            routed_norm,
            routed: *routed,
            private,
        }),
    })
}

pub(super) fn tail_source(graph: &Graph, end: usize) -> Option<usize> {
    (end.saturating_sub(10)..end)
        .rev()
        .find(|&i| matches!(graph.ops[i], Op::MoeFfn { .. }))
}

impl Branch {
    pub fn requests(self, graph: &Graph) -> Vec<(&'static str, usize)> {
        self.private
            .into_iter()
            .enumerate()
            .filter_map(|(i, id)| id.map(|id| (TAGS[i], graph.desc(id).numel() * 4)))
            .collect()
    }
}

pub(super) struct Prepared {
    branch: Branch,
    graph: Graph,
    keys: [Option<ScratchKey>; 8],
    ids: Vec<TensorId>,
    tags: Vec<&'static str>,
}

impl Prepared {
    pub fn new(
        be_: &VulkanBackend,
        graph: &Graph,
        branch: Branch,
        pool: &mut ScratchPool,
    ) -> Result<Self> {
        let mut keys = [None; 8];
        for (i, id) in branch.private.iter().enumerate() {
            if let Some(id) = id {
                keys[i] = Some(pooled(pool, be_, TAGS[i], graph.desc(*id).numel() * 4)?);
            }
        }
        // Only the few branch operators/tensor descriptions are retained; weights remain borrowed.
        let mut local = Graph::new();
        local.mtp_verify = graph.mtp_verify;
        local.independent_rows = graph.independent_rows;
        // Original IDs remain in the stored ops, remapped densely by record_op below.
        local.ops = graph.ops[branch.first..=branch.merge].to_vec();
        let mut ids: Vec<_> = local
            .ops
            .iter()
            .flat_map(|op| {
                let io = op.io_inline();
                io.0.into_iter().chain(io.1)
            })
            .collect();
        ids.sort_by_key(|id| id.0);
        ids.dedup();
        // Retain descriptions keyed by original handle, without cloning model ops or weights.
        local.tensors = ids
            .iter()
            .map(|id| graph.tensors[id.0 as usize].clone())
            .collect();
        let mut planning = local.clone();
        for op in &mut planning.ops {
            remap(op, &ids)?;
        }
        let mut requests = paged_phase_scratch_requests(be_, &planning)?;
        // Ordinary row-1 / short-row MMV can select activation quantization.
        // Reserve its tiny shape-dependent workspace without duplicating the
        // kernel policy or allocating after Hit/transfer recording has started.
        let mut extra = HashMap::new();
        for op in &planning.ops {
            if let Op::Linear { m, in_f, .. } = op {
                let (m, k) = (*m as usize, *in_f as usize);
                if k.is_multiple_of(32) {
                    let tags = if m == 1 {
                        ["mmv_qa", "mmv_dact", "mmv_sact"]
                    } else {
                        ["mmvr_qa", "mmvr_dact", "mmvr_sact"]
                    };
                    for (tag, bytes) in
                        tags.into_iter()
                            .zip([m * k, m * (k / 32) * 2, m * (k / 32) * 2])
                    {
                        record_scratch_max(&mut extra, tag, bytes);
                    }
                }
            }
        }
        requests.extend(extra);
        pooled_batch(pool, be_, &requests)?;
        let tags = requests.iter().map(|&(tag, _)| tag).collect();
        Ok(Self {
            branch,
            graph: local,
            keys,
            ids,
            tags,
        })
    }

    pub fn record<'a>(
        &self,
        be_: &VulkanBackend,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        r: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
    ) -> Result<()> {
        let _phase = infr_core::timeline::device_enabled()
            .then(|| infr_core::timeline::device_phase_scope("expert_shared_hit_FFN"));
        #[cfg(test)]
        ADMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut aliases = pool.scoped_recording_aliases(&self.tags)?;
        let mut memo = None;
        for index in self.branch.first..self.branch.end {
            self.record_op(be_, rec, pool, &mut aliases, &mut memo, &r, index, None)?;
        }
        Ok(())
    }

    pub fn finish<'a>(
        &self,
        be_: &VulkanBackend,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        r: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        routed: &dyn Buffer,
    ) -> Result<()> {
        let mut aliases = pool.scoped_recording_aliases(&self.tags)?;
        let mut memo = None;
        if let Some(index) = self.branch.routed_norm {
            self.record_op(
                be_,
                rec,
                pool,
                &mut aliases,
                &mut memo,
                &r,
                index,
                Some(routed),
            )?;
        }
        self.record_op(
            be_,
            rec,
            pool,
            &mut aliases,
            &mut memo,
            &r,
            self.branch.merge,
            Some(routed),
        )
    }

    fn record_op<'a>(
        &self,
        be_: &VulkanBackend,
        rec: &Recorder<'_>,
        pool: &ScratchPool,
        local_pool: &mut ScratchPool,
        memo: &mut Option<(TensorId, usize, usize)>,
        r: &impl Fn(TensorId) -> Result<&'a dyn Buffer>,
        index: usize,
        routed: Option<&dyn Buffer>,
    ) -> Result<()> {
        let op = &self.graph.ops[index - self.branch.first];
        let io = op.io_inline();
        let mut ids: Vec<_> = io.0.into_iter().chain(io.1).collect();
        ids.sort_by_key(|id| id.0);
        ids.dedup();
        let mut graph = Graph::new();
        graph.mtp_verify = self.graph.mtp_verify;
        graph.independent_rows = self.graph.independent_rows;
        let mut bindings = Bindings::new();
        for (i, id) in ids.iter().enumerate() {
            let position = self.ids.binary_search_by_key(&id.0, |x| x.0).unwrap();
            graph.tensors.push(self.graph.tensors[position].clone());
            let buffer = if *id == self.branch.routed && routed.is_some() {
                routed.unwrap()
            } else if let Some(slot) = self.branch.private.iter().position(|x| *x == Some(*id)) {
                pool[&self.keys[slot].unwrap()].as_ref()
            } else {
                r(*id)?
            };
            bindings.bind(TensorId(i as u32), buffer);
        }
        let mut op = op.clone();
        remap(&mut op, &ids)?;
        let scratch: Vec<Option<Box<dyn Buffer>>> = (0..ids.len()).map(|_| None).collect();
        let mut temporary = Vec::new();
        // Preserve the ordinary adjacent-linear Q8 activation memo, but key it by
        // original graph identity so densely remapped nodes can never collide.
        let mut local_memo = memo.take().and_then(|(id, rows, width)| {
            ids.binary_search_by_key(&id.0, |x| x.0)
                .ok()
                .map(|i| (TensorId(i as u32), rows, width))
        });
        lower_op(
            be_,
            &graph,
            0,
            &op,
            rec,
            &scratch,
            &bindings,
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &RopeMode::Static(&HashMap::new()),
            &mut temporary,
            &mut Vec::new(),
            local_pool,
            &mut local_memo,
            None,
            None,
            None,
        )?;
        *memo = local_memo.map(|(id, rows, width)| (ids[id.0 as usize], rows, width));
        for buffer in temporary {
            rec.retain_buffer(Arc::from(buffer));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) static ADMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn remap(op: &mut Op, ids: &[TensorId]) -> Result<()> {
    let map = |id: &mut TensorId| {
        *id = TensorId(ids.binary_search_by_key(&id.0, |x| x.0).unwrap() as u32);
    };
    match op {
        Op::Linear { x, weight, dst, .. } => {
            map(x);
            map(weight);
            map(dst);
        }
        Op::GatedAct { gate, up, dst, .. } => {
            map(gate);
            map(up);
            map(dst);
        }
        Op::GatedActFused { gu, dst, .. } => {
            map(gu);
            map(dst);
        }
        Op::RmsNorm { x, weight, dst, .. } => {
            map(x);
            map(weight);
            map(dst);
        }
        Op::Add { a, b, dst, .. } => {
            map(a);
            map(b);
            map(dst);
        }
        Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            ..
        } => {
            map(moe);
            map(shexp);
            map(gate);
            map(dst);
        }
        _ => return Err(be("unsupported operator in shared scheduling branch")),
    }
    Ok(())
}
