//! Device-local activation handoff between compute tiles. Copies are graph operations, not
//! host transfers or additional submissions. One bounded block is reused in place by every span.
use anyhow::{ensure, Result};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use std::ops::Range;

pub(super) struct Block {
    pub rows: usize,
    pub hidden: Box<dyn Buffer>,
    pub wide: Option<Box<dyn Buffer>>,
    width: usize,
    wide_width: usize,
}

pub(super) type Handles = (TensorId, Option<TensorId>);

pub(super) fn plan(
    c: &crate::Config,
    ec: &crate::EngineConfig,
    layers: Range<usize>,
    rows: usize,
    tile_limit: usize,
    all_resident: bool,
) -> Result<Vec<crate::pipeline::prefill::Step>> {
    let pinned =
        super::expert_placement::ResidentLayers::parse(&ec.paging.resident_layers, c.n_layer)?;
    let tile = ec.device.resident_prefill_ubatch.min(tile_limit);
    Ok(crate::pipeline::prefill::steps(layers, rows, |layer| {
        if tile > 1
            && c.n_embd_per_layer == 0
            && (all_resident || pinned.contains(layer) || !c.is_moe_layer(layer))
        {
            tile
        } else {
            rows
        }
    }))
}

pub(super) fn needs_block(
    steps: &[crate::pipeline::prefill::Step],
    layers: Range<usize>,
    total: usize,
) -> bool {
    steps.len() > 1
        && (layers.start > 0 || layers.end < total || steps.iter().any(|s| s.layers != layers))
}

pub(super) fn block_bytes(c: &crate::Config, rows: usize) -> u64 {
    let streams = if c.qwen4exp || c.deepseek4 {
        1 + c.hc_mult
    } else {
        1
    };
    (rows as u64)
        .saturating_mul(c.n_embd as u64)
        .saturating_mul(streams as u64)
        .saturating_mul(4)
}

/// The same block is priced before freezing the arena and at live Prefill admission.
pub(super) fn required_bytes(
    c: &crate::Config,
    ec: &crate::EngineConfig,
    layers: Range<usize>,
    rows: usize,
    compute: usize,
    all_resident: bool,
) -> Result<u64> {
    if rows <= 1 || ec.device.resident_prefill_ubatch <= 1 || c.moe.is_none() {
        return Ok(0);
    }
    let steps = plan(c, ec, layers.clone(), rows, compute, all_resident)?;
    Ok(if needs_block(&steps, layers, c.n_layer) {
        block_bytes(c, rows)
    } else {
        0
    })
}

impl Block {
    pub fn new(be: &dyn Backend, rows: usize, width: usize, wide_width: usize) -> Result<Self> {
        let bytes = |width: usize| {
            rows.checked_mul(width)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("Prefill accumulation size overflow"))
        };
        ensure!(
            rows.checked_mul(width.max(wide_width))
                .is_some_and(|n| n <= u32::MAX as usize),
            "Prefill accumulation exceeds graph addressing range"
        );
        Ok(Self {
            rows,
            width,
            wide_width,
            hidden: be.alloc(bytes(width)?, BufferUsage::Activations)?,
            wide: (wide_width > 0)
                .then(|| {
                    be.alloc(bytes(wide_width)?, BufferUsage::Activations)
                        .map_err(anyhow::Error::from)
                })
                .transpose()?,
        })
    }

    pub fn upload(&self, be: &dyn Backend, input: &crate::pipeline::ActivationFrame) -> Result<()> {
        ensure!(
            input.device_ticket().is_none()
                && input.rows() == self.rows
                && input.hidden() == self.width,
            "invalid Prefill block input"
        );
        ensure!(
            input.wide_len().unwrap_or(0) == self.rows * self.wide_width,
            "invalid Prefill block HC input"
        );
        be.upload(self.hidden.as_ref(), bytemuck::cast_slice(input.residual()))?;
        if let Some(wide) = &self.wide {
            be.upload(
                wide.as_ref(),
                bytemuck::cast_slice(input.wide_residual().unwrap()),
            )?;
        }
        Ok(())
    }

    pub fn attach(
        &self,
        graph: &mut Graph,
        hidden: TensorId,
        wide: Option<TensorId>,
        rows: Range<usize>,
        read: bool,
        write: bool,
    ) -> Handles {
        assert!(rows.start < rows.end && rows.end <= self.rows);
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        let mut view = |local, width| {
            let whole = graph.input(TensorDesc::new(vec![self.rows * width], DType::F32));
            let offset = u32::try_from(rows.start * width).expect("validated block extent");
            let n = u32::try_from(rows.len() * width).expect("validated block extent");
            if read {
                prefix.push(Op::Copy {
                    src: whole,
                    src_off: offset,
                    dst: local,
                    dst_off: 0,
                    n,
                });
            }
            if write {
                suffix.push(Op::Copy {
                    src: local,
                    src_off: 0,
                    dst: whole,
                    dst_off: offset,
                    n,
                });
            }
            whole
        };
        let handles = (
            view(hidden, self.width),
            wide.map(|id| view(id, self.wide_width)),
        );
        for hint in &mut graph.moe_prefetch_hints {
            hint.source_op += prefix.len();
        }
        prefix.append(&mut graph.ops);
        prefix.extend(suffix);
        graph.ops = prefix;
        handles
    }

    pub fn bind<'a>(&'a self, bindings: &mut Bindings<'a>, handles: Handles) {
        bindings.bind(handles.0, self.hidden.as_ref());
        if let Some(id) = handles.1 {
            bindings.bind(id, self.wide.as_ref().unwrap().as_ref());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_block_envelope_covers_live_tails_without_charging_unneeded_blocks() -> Result<()> {
        let c = crate::Config {
            n_layer: 4,
            n_embd: 2560,
            hc_mult: 4,
            qwen4exp: true,
            moe: Some(crate::MoeConfig {
                n_expert: 16,
                n_used: 2,
                n_ff_exp: 128,
                scale: 1.,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            }),
            ..Default::default()
        };
        let mut ec = crate::EngineConfig::default();
        ec.device.resident_prefill_ubatch = 256;
        ec.paging.resident_layers = "0,3".into();
        let cold = required_bytes(&c, &ec, 0..4, 4096, 4096, false)?;
        assert_eq!(cold, block_bytes(&c, 4096));
        for rows in [1, 256, 257, 317, 513, 4096] {
            assert!(required_bytes(&c, &ec, 0..4, rows, 4096, false)? <= cold);
        }
        assert_eq!(required_bytes(&c, &ec, 0..4, 4096, 256, true)?, 0);
        assert_eq!(required_bytes(&c, &ec, 0..2, 4096, 256, true)?, cold);
        ec.paging.resident_layers.clear();
        assert_eq!(required_bytes(&c, &ec, 0..4, 4096, 4096, false)?, 0);
        ec.device.resident_prefill_ubatch = 0;
        assert_eq!(required_bytes(&c, &ec, 0..2, 4096, 4096, true)?, 0);
        Ok(())
    }

    #[test]
    fn mixed_compute_blocks_preserve_every_row_and_hc_without_host_handoffs() -> Result<()> {
        let be = infr_cpu::CpuBackend::new();
        for rows in [2, 257, 513] {
            let block = Block::new(&be, rows, 4, 16)?;
            let input = crate::pipeline::ActivationFrame::new(
                rows,
                4,
                (0..rows * 4).map(|n| n as f32 / 8.).collect(),
                Some((0..rows * 16).map(|n| n as f32 / 16.).collect()),
            )?;
            block.upload(&be, &input)?;
            for step in
                crate::pipeline::prefill::steps(0..4, rows, |l| if l == 2 { rows } else { 256 })
            {
                let n = step.rows.len();
                let mut graph = Graph::new();
                let h = graph.input(TensorDesc::new(vec![n * 4], DType::F32));
                let w = graph.input(TensorDesc::new(vec![n * 16], DType::F32));
                let scale = 2f32.powi(step.layers.len() as i32);
                graph.push(Op::Scale {
                    x: h,
                    dst: h,
                    s: scale,
                    n: (n * 4) as u32,
                });
                graph.push(Op::Scale {
                    x: w,
                    dst: w,
                    s: scale,
                    n: (n * 16) as u32,
                });
                let handles = block.attach(&mut graph, h, Some(w), step.rows, true, true);
                let hb = be.alloc(n * 16, BufferUsage::Activations)?;
                let wb = be.alloc(n * 64, BufferUsage::Activations)?;
                let mut bindings = Bindings::new();
                bindings.bind(h, hb.as_ref()).bind(w, wb.as_ref());
                block.bind(&mut bindings, handles);
                be.execute(be.compile(&graph)?.as_ref(), &bindings)?;
            }
            let mut values = vec![0f32; rows * 4];
            be.download(block.hidden.as_ref(), bytemuck::cast_slice_mut(&mut values))?;
            assert_eq!(
                values,
                input.residual().iter().map(|x| x * 16.).collect::<Vec<_>>()
            );
            values.resize(rows * 16, 0.);
            be.download(
                block.wide.as_ref().unwrap().as_ref(),
                bytemuck::cast_slice_mut(&mut values),
            )?;
            assert_eq!(
                values,
                input
                    .wide_residual()
                    .unwrap()
                    .iter()
                    .map(|x| x * 16.)
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn accumulation_is_bounded_and_only_required_for_real_boundaries() {
        let c = crate::Config {
            n_embd: 2560,
            hc_mult: 4,
            qwen4exp: true,
            ..Default::default()
        };
        assert_eq!(block_bytes(&c, 4096), 200 * 1024 * 1024);
        let local = crate::pipeline::prefill::steps(0..48, 4096, |_| 256);
        assert!(!needs_block(&local, 0..48, 48));
        let card = crate::pipeline::prefill::steps(0..13, 4096, |_| 256);
        assert!(needs_block(&card, 0..13, 48));
        let mixed =
            crate::pipeline::prefill::steps(0..48, 4096, |l| if l < 13 { 256 } else { 4096 });
        assert!(needs_block(&mixed, 0..48, 48));
        assert!(!needs_block(
            &crate::pipeline::prefill::steps(0..48, 128, |_| 256),
            0..48,
            48
        ));
    }
}
