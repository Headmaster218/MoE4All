//! Prepared, fixed-placement compute segments. CPU mediation here only transfers bytes;
//! it never selects another compute backend after execution has started.
use std::sync::Arc;

use crate::{
    Backend, Bindings, Buffer, BufferUsage, Error, Graph, Plan, Result, TensorId, TensorKind,
};

/// Backend instance identity is separate from physical hardware and shared RAM identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub backend: String,
    pub instance: String,
    pub physical: String,
    pub memory_domain: String,
}

pub struct ExecutionDevice {
    pub identity: DeviceIdentity,
    pub backend: Arc<dyn Backend>,
}

pub struct SegmentSpec {
    pub device: usize,
    pub graph: Graph,
}

#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    pub producer: usize,
    pub output: TensorId,
    pub consumer: usize,
    pub input: TensorId,
}

struct Segment {
    device: usize,
    graph: Graph,
    plan: Box<dyn Plan>,
    buffers: Vec<Option<Arc<dyn Buffer>>>,
    initialized: Vec<bool>,
}

struct Transfer {
    edge: Boundary,
    staging: Vec<u8>,
}

/// Synchronous completion is the first implementation of the boundary contract. Each
/// backend's execute/download/upload must finish using the borrowed resources before return.
/// `&mut self` serializes repeated use of one device and of its prepared transfer storage.
/// Backend buffers remain local: no foreign concrete buffer is ever passed to a backend.
pub struct FixedRuntime {
    devices: Vec<ExecutionDevice>,
    segments: Vec<Segment>,
    transfers: Vec<Transfer>,
    boundaries: Vec<Boundary>,
    poisoned: bool,
    completed: bool,
}

fn tensor_bytes(graph: &Graph, id: TensorId) -> Result<usize> {
    let desc = &graph
        .tensors
        .get(id.0 as usize)
        .ok_or_else(|| Error::backend("invalid boundary tensor"))?
        .desc;
    let elements = desc
        .shape
        .iter()
        .try_fold(1usize, |n, &d| if d == 0 { None } else { n.checked_mul(d) })
        .ok_or_else(|| Error::backend("empty or overflowing tensor shape"))?;
    let (block, bytes) = crate::decode_spec::block_layout(desc.dtype);
    if desc.dtype == crate::DType::I2S {
        return Err(Error::backend(
            "fixed runtime requires an explicitly lowered I2S weight",
        ));
    }
    if !elements.is_multiple_of(block)
        || !desc.shape.last().is_some_and(|n| n.is_multiple_of(block))
    {
        return Err(Error::backend("tensor row is not block aligned"));
    }
    (elements / block)
        .checked_mul(bytes)
        .ok_or_else(|| Error::backend("tensor storage size overflow"))
}

impl FixedRuntime {
    pub fn prepare(
        devices: Vec<ExecutionDevice>,
        specs: Vec<SegmentSpec>,
        boundaries: Vec<Boundary>,
    ) -> Result<Self> {
        if devices.is_empty() || specs.is_empty() {
            return Err(Error::backend(
                "fixed runtime requires devices and segments",
            ));
        }
        for (i, d) in devices.iter().enumerate() {
            if [
                &d.identity.backend,
                &d.identity.instance,
                &d.identity.physical,
                &d.identity.memory_domain,
            ]
            .iter()
            .any(|s| s.is_empty())
            {
                return Err(Error::backend("device identity fields must be nonempty"));
            }
            if devices[..i].iter().any(|other| {
                other.identity.physical == d.identity.physical
                    || Arc::ptr_eq(&other.backend, &d.backend)
            }) {
                return Err(Error::backend(
                    "physical device registered twice; reuse its device index across segments",
                ));
            }
        }
        if specs.iter().any(|s| s.device >= devices.len()) {
            return Err(Error::backend(
                "segment references an unknown execution device",
            ));
        }
        // Validate all boundaries before allocating or compiling anything.
        for (i, edge) in boundaries.iter().enumerate() {
            if edge.producer >= edge.consumer || edge.consumer >= specs.len() {
                return Err(Error::backend(
                    "boundary must point forward to an existing segment",
                ));
            }
            let src = &specs[edge.producer].graph;
            let dst = &specs[edge.consumer].graph;
            if !src.outputs.contains(&edge.output)
                || !dst.inputs.contains(&edge.input)
                || src
                    .tensors
                    .get(edge.output.0 as usize)
                    .is_none_or(|t| t.kind != TensorKind::Output)
                || dst
                    .tensors
                    .get(edge.input.0 as usize)
                    .is_none_or(|t| t.kind != TensorKind::Input)
                || src.tensors.get(edge.output.0 as usize).map(|t| &t.desc)
                    != dst.tensors.get(edge.input.0 as usize).map(|t| &t.desc)
            {
                return Err(Error::backend(
                    "boundary requires matching output/input type, shape and dense layout",
                ));
            }
            if boundaries[..i]
                .iter()
                .any(|e| e.consumer == edge.consumer && e.input == edge.input)
            {
                return Err(Error::backend("boundary input has multiple producers"));
            }
            tensor_bytes(src, edge.output)?;
        }
        let mut segments: Vec<Segment> = Vec::with_capacity(specs.len());
        for (index, spec) in specs.into_iter().enumerate() {
            let backend = &devices[spec.device].backend;
            let plan = backend.compile(&spec.graph)?;
            let mut buffers = Vec::with_capacity(spec.graph.tensors.len());
            for (i, decl) in spec.graph.tensors.iter().enumerate() {
                let id = TensorId(i as u32);
                if decl.kind == TensorKind::Input
                    && !spec.graph.ops.iter().any(|op| op.io().1.contains(&id))
                {
                    if let Some(edge) = boundaries
                        .iter()
                        .find(|e| e.consumer == index && e.input == id)
                    {
                        let producer = &segments[edge.producer];
                        if producer.device == spec.device {
                            buffers.push(producer.buffers[edge.output.0 as usize].clone());
                            continue;
                        }
                    }
                }
                buffers.push(if decl.kind == TensorKind::Internal {
                    None
                } else {
                    let usage = match decl.kind {
                        TensorKind::Weight => BufferUsage::Weights,
                        _ => BufferUsage::Activations,
                    };
                    Some(Arc::from(backend.alloc(
                        tensor_bytes(&spec.graph, TensorId(i as u32))?,
                        usage,
                    )?))
                });
            }
            let initialized = vec![false; spec.graph.tensors.len()];
            segments.push(Segment {
                device: spec.device,
                graph: spec.graph,
                plan,
                buffers,
                initialized,
            });
        }
        let transfers = boundaries
            .iter()
            .copied()
            .filter(|edge| {
                !Arc::ptr_eq(
                    segments[edge.producer].buffers[edge.output.0 as usize]
                        .as_ref()
                        .unwrap(),
                    segments[edge.consumer].buffers[edge.input.0 as usize]
                        .as_ref()
                        .unwrap(),
                )
            })
            .map(|edge| {
                let bytes = tensor_bytes(&segments[edge.producer].graph, edge.output)?;
                let mut staging = Vec::new();
                staging
                    .try_reserve_exact(bytes)
                    .map_err(|e| Error::backend(format!("boundary allocation: {e}")))?;
                staging.resize(bytes, 0);
                Ok(Transfer { edge, staging })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            devices,
            segments,
            transfers,
            boundaries,
            poisoned: false,
            completed: false,
        })
    }

    fn buffer(&self, segment: usize, tensor: TensorId) -> Result<(&ExecutionDevice, &dyn Buffer)> {
        let s = self
            .segments
            .get(segment)
            .ok_or_else(|| Error::backend("unknown segment"))?;
        let b = s
            .buffers
            .get(tensor.0 as usize)
            .and_then(Option::as_deref)
            .ok_or_else(|| Error::backend("tensor is not an external binding"))?;
        Ok((&self.devices[s.device], b))
    }

    pub fn upload(&mut self, segment: usize, tensor: TensorId, bytes: &[u8]) -> Result<()> {
        if self.poisoned {
            return Err(Error::backend("failed runtime must be recreated"));
        }
        let s = self
            .segments
            .get(segment)
            .ok_or_else(|| Error::backend("unknown segment"))?;
        if !s.graph.inputs.contains(&tensor) && !s.graph.weights.contains(&tensor) {
            return Err(Error::backend("upload requires an input or weight"));
        }
        let (device, buffer) = self.buffer(segment, tensor)?;
        if bytes.len() != buffer.len_bytes() {
            return Err(Error::backend("upload size mismatch"));
        }
        device.backend.upload(buffer, bytes)?;
        self.segments[segment].initialized[tensor.0 as usize] = true;
        self.completed = false;
        Ok(())
    }

    pub fn download(&self, segment: usize, tensor: TensorId, bytes: &mut [u8]) -> Result<()> {
        if self.poisoned || !self.completed {
            return Err(Error::backend(
                "runtime has no completed publishable output",
            ));
        }
        let (device, buffer) = self.buffer(segment, tensor)?;
        if bytes.len() != buffer.len_bytes() {
            return Err(Error::backend("download size mismatch"));
        }
        device.backend.download(buffer, bytes)
    }

    pub fn execute(&mut self) -> Result<()> {
        self.execute_until(|| false)
    }

    /// Cancellation never destroys submitted resources early. A backend call drains first;
    /// after partial execution the runtime is poisoned rather than replaying state updates.
    pub fn execute_until(&mut self, mut cancelled: impl FnMut() -> bool) -> Result<()> {
        if self.poisoned {
            return Err(Error::backend(
                "failed runtime must be recreated; no runtime backend fallback",
            ));
        }
        if cancelled() {
            return Err(Error::Aborted);
        }
        for (index, s) in self.segments.iter().enumerate() {
            for id in s.graph.inputs.iter().chain(&s.graph.weights) {
                let supplied = s.initialized.get(id.0 as usize).copied().unwrap_or(false);
                let transferred = self
                    .boundaries
                    .iter()
                    .any(|t| t.consumer == index && t.input == *id);
                if !supplied && !transferred {
                    return Err(Error::backend(format!(
                        "segment {index} input/weight {} was not initialized",
                        id.0
                    )));
                }
            }
        }
        self.poisoned = true;
        self.completed = false;
        for (index, segment) in self.segments.iter().enumerate() {
            if cancelled() {
                return Err(Error::Aborted);
            }
            for transfer in self
                .transfers
                .iter_mut()
                .filter(|t| t.edge.consumer == index)
            {
                let producer = &self.segments[transfer.edge.producer];
                let src = producer.buffers[transfer.edge.output.0 as usize]
                    .as_deref()
                    .unwrap();
                let dst = segment.buffers[transfer.edge.input.0 as usize]
                    .as_deref()
                    .unwrap();
                self.devices[producer.device]
                    .backend
                    .download(src, &mut transfer.staging)?;
                self.devices[segment.device]
                    .backend
                    .upload(dst, &transfer.staging)?;
            }
            let mut bindings = Bindings::new();
            for (i, buffer) in segment.buffers.iter().enumerate() {
                if let Some(buffer) = buffer {
                    bindings.bind(TensorId(i as u32), buffer.as_ref());
                }
            }
            self.devices[segment.device]
                .backend
                .execute(segment.plan.as_ref(), &bindings)?;
            self.devices[segment.device].backend.sync()?;
            if cancelled() {
                return Err(Error::Aborted);
            }
        }
        self.poisoned = false;
        self.completed = true;
        Ok(())
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }
    pub fn memory_domain_count(&self) -> usize {
        self.devices
            .iter()
            .enumerate()
            .filter(|(i, d)| {
                !self.devices[..*i]
                    .iter()
                    .any(|p| p.identity.memory_domain == d.identity.memory_domain)
            })
            .count()
    }
    pub fn staging_bytes(&self) -> usize {
        self.transfers.iter().map(|t| t.staging.len()).sum()
    }
}
