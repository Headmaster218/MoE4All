//! Native Hexagon execution via the upstream FastRPC/HVX/HMX kernel runtime.
//! No QNN conversion, CPU compute fallback, or runtime device reassignment.
//! Dense and routed FFN semantics share the engine model/session infrastructure.
//! Unsupported semantics fail explicitly, without runtime device reassignment.
mod ffi;
mod native_cache;
mod persistent;
mod profile;
pub use persistent::PersistentHexagonBackend;
pub use profile::{NpuExecutionStats, NpuProfiler};

use ffi::{Api, Handle, InitParams};
use infr_core::{
    Activation, Backend, Bindings, Buffer, BufferUsage, Capabilities, DType, Error, Graph, Op,
    Plan, Result, TensorId, TensorKind,
};
use std::{
    any::Any,
    ffi::CStr,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

static IDS: AtomicU64 = AtomicU64::new(1);
static OPEN_GATE: Mutex<()> = Mutex::new(());
fn device_gate(device: Handle) -> Arc<Mutex<()>> {
    type Gates = std::collections::HashMap<usize, Arc<Mutex<()>>>;
    static GATES: OnceLock<Mutex<Gates>> = OnceLock::new();
    GATES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(device as usize)
        .or_default()
        .clone()
}
fn fail(msg: impl std::fmt::Display) -> Error {
    Error::backend(msg)
}
fn nonnull(h: Handle, what: &str) -> Result<Handle> {
    if h.is_null() {
        Err(fail(format!(
            "Hexagon: {what} failed: {}",
            ffi::native_error()
        )))
    } else {
        Ok(h)
    }
}

struct Shared {
    api: Arc<Api>,
    backend: Handle,
    device: Handle,
    gate: Arc<Mutex<()>>,
    failed: AtomicBool,
    id: u64,
}
// The runtime handles never escape; all calls and plan destruction use the same execution gate.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Drop for Shared {
    fn drop(&mut self) {
        let _gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            (self.api.ggml_backend_synchronize)(self.backend);
            (self.api.ggml_backend_free)(self.backend);
        }
    }
}

pub struct HexagonBackend {
    shared: Arc<Shared>,
    name: String,
    pub runtime_commit: String,
}
struct Storage {
    bytes: Vec<u8>,
    revision: u64,
}
struct HexagonBuffer {
    owner: u64,
    id: u64,
    len: usize,
    data: Mutex<Storage>,
}
impl Buffer for HexagonBuffer {
    fn len_bytes(&self) -> usize {
        self.len
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct NativePlan {
    api: Arc<Api>,
    context: Handle,
    graph: Handle,
    allocation: Handle,
    weight_context: Handle,
    weight_allocation: Handle,
    tensors: Vec<Handle>,
    uploaded: Vec<Option<(u64, u64)>>,
}
unsafe impl Send for NativePlan {}
impl NativePlan {
    fn release(&mut self) {
        unsafe {
            if !self.allocation.is_null() {
                (self.api.ggml_backend_buffer_free)(self.allocation);
                self.allocation = std::ptr::null_mut();
            }
            if !self.weight_allocation.is_null() {
                (self.api.ggml_backend_buffer_free)(self.weight_allocation);
                self.weight_allocation = std::ptr::null_mut();
            }
            if !self.context.is_null() {
                (self.api.ggml_free)(self.context);
                self.context = std::ptr::null_mut();
            }
            if !self.weight_context.is_null() {
                (self.api.ggml_free)(self.weight_context);
                self.weight_context = std::ptr::null_mut();
            }
        }
    }
}
impl Drop for NativePlan {
    fn drop(&mut self) {
        self.release();
    }
}
struct HexagonPlan {
    owner: Arc<Shared>,
    graph: Graph,
    native: Mutex<NativePlan>,
}
impl Plan for HexagonPlan {
    fn as_any(&self) -> &dyn Any {
        self
    }
}
impl Drop for HexagonPlan {
    fn drop(&mut self) {
        let _gate = self.owner.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.native
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .release();
    }
}

impl HexagonBackend {
    /// Metadata discovery does not create a DSP session or vote for performance.
    pub fn discover(directory: &Path) -> Result<(Vec<String>, String)> {
        Self::check_rpc()?;
        let _registry = OPEN_GATE
            .lock()
            .map_err(|_| fail("Hexagon discovery lock poisoned"))?;
        let base = directory.join(if cfg!(windows) {
            "ggml-base.dll"
        } else {
            "libggml-base.so"
        });
        let plugin = directory.join(if cfg!(windows) {
            "ggml-hexagon.dll"
        } else {
            "libggml-hexagon.so"
        });
        let api = unsafe { Api::shared(&base, &plugin)? };
        unsafe {
            let reg = nonnull(api.registration(), "Hexagon registry")?;
            let count = (api.ggml_backend_reg_dev_count)(reg);
            let mut devices = Vec::new();
            for index in 0..count {
                let device = nonnull((api.ggml_backend_reg_dev_get)(reg, index), "Hexagon device")?;
                let name = CStr::from_ptr((api.ggml_backend_dev_name)(device))
                    .to_string_lossy()
                    .into_owned();
                if !name.starts_with("HTP") {
                    return Err(fail("registry is not a Hexagon provider"));
                }
                devices.push(name);
            }
            Ok((
                devices,
                CStr::from_ptr((api.ggml_commit)())
                    .to_string_lossy()
                    .into_owned(),
            ))
        }
    }
    fn check_rpc() -> Result<()> {
        #[cfg(target_os = "android")]
        {
            // Fail before loading the HTP plugin's static initializers. Vendor
            // libraries are hidden by Android's App linker namespace unless the
            // OEM exposes them and the manifest requests access.
            static RPC: OnceLock<std::result::Result<libloading::Library, String>> =
                OnceLock::new();
            if let Err(error) = RPC.get_or_init(|| unsafe {
                libloading::Library::new("libcdsprpc.so").map_err(|e| e.to_string())
            }) {
                return Err(fail(format!("FastRPC libcdsprpc.so is unavailable to this App: {error}. Check the OEM native-library exposure and firmware; no compute fallback was attempted")));
            }
        }
        Ok(())
    }
    /// Only the explicit Hexagon plugin is loaded. GGML's scheduler and load-all APIs
    /// are deliberately not used, so an unavailable NPU cannot silently become CPU.
    pub fn open(directory: &Path, device_index: usize) -> Result<Self> {
        Self::check_rpc()?;
        Self::open_plugin(
            directory,
            device_index,
            if cfg!(windows) {
                "ggml-hexagon.dll"
            } else {
                "libggml-hexagon.so"
            },
            "HTP",
        )
    }
    fn open_plugin(
        directory: &Path,
        device_index: usize,
        library: &str,
        expected_prefix: &str,
    ) -> Result<Self> {
        let _registry = OPEN_GATE
            .lock()
            .map_err(|_| fail("Hexagon discovery lock poisoned"))?;
        let core = directory.join(if cfg!(windows) {
            "ggml-base.dll"
        } else {
            "libggml-base.so"
        });
        let plugin = directory.join(library);
        let api = unsafe { Api::shared(&core, &plugin)? };
        let (device, backend, name, runtime_commit, gate) = unsafe {
            let reg = nonnull(
                api.registration(),
                "load native Hexagon plugin (check CDSP/FastRPC firmware and library paths)",
            )?;
            let count = (api.ggml_backend_reg_dev_count)(reg);
            if device_index >= count {
                return Err(fail(format!(
                    "Hexagon device {device_index} unavailable ({count} discovered)"
                )));
            }
            let device = nonnull(
                (api.ggml_backend_reg_dev_get)(reg, device_index),
                "discover device",
            )?;
            let name = CStr::from_ptr((api.ggml_backend_dev_name)(device))
                .to_string_lossy()
                .into_owned();
            if !name.starts_with(expected_prefix) {
                return Err(fail("plugin did not expose a Hexagon HTP device"));
            }
            let gate = device_gate(device);
            let _execution = gate
                .lock()
                .map_err(|_| fail("native device execution lock poisoned"))?;
            let backend = nonnull(
                api.device_init(device, std::ptr::null()),
                "open NPU session",
            )?;
            let commit = CStr::from_ptr((api.ggml_commit)())
                .to_string_lossy()
                .into_owned();
            (device, backend, name, commit, gate.clone())
        };
        Ok(Self {
            name,
            runtime_commit,
            shared: Arc::new(Shared {
                api,
                backend,
                device,
                gate,
                failed: AtomicBool::new(false),
                id: IDS.fetch_add(1, Ordering::Relaxed),
            }),
        })
    }
    fn own<'a>(&self, b: &'a dyn Buffer) -> Result<&'a HexagonBuffer> {
        b.as_any()
            .downcast_ref::<HexagonBuffer>()
            .filter(|b| b.owner == self.shared.id)
            .ok_or_else(|| fail("foreign buffer passed to Hexagon"))
    }
    pub fn plan_native_bytes(&self, plan: &dyn Plan) -> Result<usize> {
        let p = plan
            .as_any()
            .downcast_ref::<HexagonPlan>()
            .filter(|p| p.owner.id == self.shared.id)
            .ok_or_else(|| fail("foreign Hexagon plan"))?;
        let p = p
            .native
            .lock()
            .map_err(|_| fail("Hexagon plan lock poisoned"))?;
        Ok(unsafe {
            (p.api.ggml_backend_buffer_get_size)(p.allocation)
                + if p.weight_allocation.is_null() {
                    0
                } else {
                    (p.api.ggml_backend_buffer_get_size)(p.weight_allocation)
                }
        })
    }
}

fn dtype(d: DType) -> Result<i32> {
    Ok(match d {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::Q4_0 => 2,
        DType::Q4_1 => 3,
        DType::Q5_0 => 6,
        DType::Q5_1 => 7,
        DType::Q8_0 => 8,
        DType::Q2K => 10,
        DType::Q3K => 11,
        DType::Q4K => 12,
        DType::Q5K => 13,
        DType::Q6K => 14,
        _ => {
            return Err(fail(format!(
                "Hexagon initial adapter does not support {d:?}"
            )))
        }
    })
}

impl Backend for HexagonBackend {
    fn name(&self) -> &str {
        &self.name
    }
    fn sync(&self) -> Result<()> {
        let _gate = self
            .shared
            .gate
            .lock()
            .map_err(|_| fail("Hexagon execution lock poisoned"))?;
        unsafe {
            (self.shared.api.ggml_backend_synchronize)(self.shared.backend);
        }
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(fail("NPU session failed"));
        }
        Ok(())
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: self.name.clone(),
            integrated: true,
            ..Default::default()
        }
    }
    fn alloc(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).map_err(fail)?;
        data.resize(bytes, 0);
        Ok(Box::new(HexagonBuffer {
            owner: self.shared.id,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            len: bytes,
            data: Mutex::new(Storage {
                bytes: data,
                revision: 0,
            }),
        }))
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let b = self.own(dst)?;
        let mut d = b
            .data
            .lock()
            .map_err(|_| fail("Hexagon buffer lock poisoned"))?;
        if src.len() > d.bytes.len() {
            return Err(fail("Hexagon upload exceeds allocation"));
        }
        d.bytes[..src.len()].copy_from_slice(src);
        d.revision = d
            .revision
            .checked_add(1)
            .ok_or_else(|| fail("Hexagon revision exhausted"))?;
        Ok(())
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        let b = self.own(src)?;
        let d = b
            .data
            .lock()
            .map_err(|_| fail("Hexagon buffer lock poisoned"))?;
        if dst.len() > d.bytes.len() {
            return Err(fail("Hexagon download exceeds allocation"));
        }
        dst.copy_from_slice(&d.bytes[..dst.len()]);
        Ok(())
    }
    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        if graph.ops.is_empty()
            || graph.ops.len() > 128
            || graph.tensors.len() > 1024
            || graph.outputs.is_empty()
            || !graph.in_place_inputs().is_empty()
        {
            return Err(fail(
                "Hexagon initial adapter requires a bounded stateless graph with outputs",
            ));
        }
        // Validate semantics/shape on the host before invoking assertion-based native constructors.
        validate(graph)?;
        let _gate = self
            .shared
            .gate
            .lock()
            .map_err(|_| fail("Hexagon execution lock poisoned"))?;
        let a = &self.shared.api;
        unsafe {
            let size = (a.ggml_graph_overhead_custom)(4096, false)
                + (a.ggml_tensor_overhead)() * (graph.tensors.len() + graph.ops.len() * 5 + 16);
            let context = nonnull(
                (a.ggml_init)(InitParams {
                    mem_size: size,
                    mem_buffer: std::ptr::null_mut(),
                    no_alloc: true,
                }),
                "graph context",
            )?;
            let mut p = NativePlan {
                api: a.clone(),
                context,
                graph: std::ptr::null_mut(),
                allocation: std::ptr::null_mut(),
                weight_context: std::ptr::null_mut(),
                weight_allocation: std::ptr::null_mut(),
                tensors: vec![std::ptr::null_mut(); graph.tensors.len()],
                uploaded: vec![None; graph.tensors.len()],
            };
            p.weight_context = nonnull(
                (a.ggml_init)(InitParams {
                    mem_size: size,
                    mem_buffer: std::ptr::null_mut(),
                    no_alloc: true,
                }),
                "weight context",
            )?;
            for (i, decl) in graph.tensors.iter().enumerate() {
                if matches!(decl.kind, TensorKind::Input | TensorKind::Weight) {
                    let dims: Vec<i64> = decl.desc.shape.iter().rev().map(|&d| d as i64).collect();
                    p.tensors[i] = nonnull(
                        (a.ggml_new_tensor)(
                            if decl.kind == TensorKind::Weight {
                                p.weight_context
                            } else {
                                context
                            },
                            dtype(decl.desc.dtype)?,
                            dims.len() as i32,
                            dims.as_ptr(),
                        ),
                        "input tensor",
                    )?;
                }
            }
            for op in &graph.ops {
                let get = |id: TensorId| p.tensors[id.0 as usize];
                let (dst, result) = match *op {
                    Op::Linear { x, weight, dst, .. } => {
                        (dst, (a.ggml_mul_mat)(context, get(weight), get(x)))
                    }
                    Op::RmsNorm {
                        x,
                        weight,
                        dst,
                        eps,
                        ..
                    } => {
                        let norm = nonnull((a.ggml_rms_norm)(context, get(x), eps), "RMSNorm")?;
                        (dst, (a.ggml_mul)(context, norm, get(weight)))
                    }
                    Op::GatedAct { gate, up, dst, .. } => {
                        let silu = nonnull((a.ggml_silu)(context, get(gate)), "SiLU")?;
                        (dst, (a.ggml_mul)(context, silu, get(up)))
                    }
                    Op::Add { a: x, b, dst, .. } => (dst, (a.ggml_add)(context, get(x), get(b))),
                    _ => unreachable!(),
                };
                p.tensors[dst.0 as usize] = nonnull(result, "operator lowering")?;
            }
            p.graph = nonnull(
                (a.ggml_new_graph_custom)(context, 4096, false),
                "native graph",
            )?;
            for id in &graph.outputs {
                (a.ggml_build_forward_expand)(p.graph, p.tensors[id.0 as usize]);
            }
            for i in 0..(a.ggml_graph_n_nodes)(p.graph) {
                if !(a.ggml_backend_dev_supports_op)(
                    self.shared.device,
                    (a.ggml_graph_node)(p.graph, i),
                ) {
                    return Err(fail(format!("{} does not support lowered node {i}; fixed placement rejected before execution", self.name)));
                }
            }
            p.allocation = nonnull(
                a.alloc_context(context, self.shared.backend),
                "persistent RPCMem graph allocation",
            )?;
            if !graph.weights.is_empty() {
                p.weight_allocation = nonnull(
                    a.alloc_context(p.weight_context, self.shared.backend),
                    "persistent RPCMem weight allocation",
                )?;
                // The native Hexagon buffer upload uses this flag to pack GGUF blocks
                // into its tiled weight layout. Activations must never share that flag.
                (a.ggml_backend_buffer_set_usage)(p.weight_allocation, 1);
            }
            Ok(Box::new(HexagonPlan {
                owner: self.shared.clone(),
                graph: graph.clone(),
                native: Mutex::new(p),
            }))
        }
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let p = plan
            .as_any()
            .downcast_ref::<HexagonPlan>()
            .filter(|p| p.owner.id == self.shared.id)
            .ok_or_else(|| fail("foreign Hexagon plan"))?;
        let _gate = self
            .shared
            .gate
            .lock()
            .map_err(|_| fail("Hexagon execution lock poisoned"))?;
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(fail("NPU session failed; recreate it (no CPU fallback)"));
        }
        let mut native = p
            .native
            .lock()
            .map_err(|_| fail("Hexagon plan lock poisoned"))?;
        // Check every external binding before any native submission or tensor upload.
        for id in p
            .graph
            .inputs
            .iter()
            .chain(&p.graph.weights)
            .chain(&p.graph.outputs)
        {
            let b = self.own(
                bindings
                    .get(*id)
                    .ok_or_else(|| fail("missing Hexagon binding"))?,
            )?;
            if b.len != unsafe { (native.api.ggml_nbytes)(native.tensors[id.0 as usize]) } {
                return Err(fail("Hexagon binding size mismatch"));
            }
        }
        for id in p.graph.inputs.iter().chain(&p.graph.weights) {
            let b = self.own(bindings.get(*id).unwrap())?;
            let data = b
                .data
                .lock()
                .map_err(|_| fail("Hexagon buffer lock poisoned"))?;
            let revision = (b.id, data.revision);
            if native.uploaded[id.0 as usize] != Some(revision) {
                unsafe {
                    (native.api.ggml_backend_tensor_set)(
                        native.tensors[id.0 as usize],
                        data.bytes.as_ptr().cast(),
                        0,
                        data.bytes.len(),
                    );
                }
                native.uploaded[id.0 as usize] = Some(revision);
            }
        }
        let status = unsafe { native.api.compute(self.shared.backend, native.graph) };
        unsafe {
            (native.api.ggml_backend_synchronize)(self.shared.backend);
        }
        if status != 0 {
            self.shared.failed.store(true, Ordering::Release);
            return Err(fail(format!(
                "NPU compute failed, status {status}; no output published"
            )));
        }
        for id in &p.graph.outputs {
            let b = self.own(bindings.get(*id).unwrap())?;
            let mut data = b
                .data
                .lock()
                .map_err(|_| fail("Hexagon buffer lock poisoned"))?;
            unsafe {
                (native.api.ggml_backend_tensor_get)(
                    native.tensors[id.0 as usize],
                    data.bytes.as_mut_ptr().cast(),
                    0,
                    data.bytes.len(),
                );
            }
            data.revision = data
                .revision
                .checked_add(1)
                .ok_or_else(|| fail("Hexagon revision exhausted"))?;
        }
        Ok(())
    }
}

fn validate(g: &Graph) -> Result<()> {
    for (ids, kind) in [
        (&g.inputs, TensorKind::Input),
        (&g.weights, TensorKind::Weight),
        (&g.outputs, TensorKind::Output),
    ] {
        if ids
            .iter()
            .any(|id| g.tensors.get(id.0 as usize).is_none_or(|d| d.kind != kind))
        {
            return Err(fail("invalid Hexagon external tensor declaration"));
        }
    }
    let mut ready = vec![false; g.tensors.len()];
    for (i, d) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        if (d.kind == TensorKind::Input && !g.inputs.contains(&id))
            || (d.kind == TensorKind::Weight && !g.weights.contains(&id))
            || (d.kind == TensorKind::Output && !g.outputs.contains(&id))
        {
            return Err(fail("unlisted Hexagon external tensor"));
        }
        dtype(d.desc.dtype)?;
        if d.desc.shape.is_empty()
            || d.desc.shape.len() > 2
            || d.desc
                .shape
                .iter()
                .any(|&n| n == 0 || n > i32::MAX as usize)
        {
            return Err(fail("Hexagon tensor rank/shape unsupported"));
        }
        let count = d
            .desc
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| fail("tensor size overflow"))?;
        let (block, bytes) = infr_core::decode_spec::block_layout(d.desc.dtype);
        if !d.desc.shape.last().unwrap().is_multiple_of(block)
            || (count / block).checked_mul(bytes).is_none()
        {
            return Err(fail("invalid quantized tensor geometry"));
        }
        ready[i] = matches!(d.kind, TensorKind::Input | TensorKind::Weight);
    }
    for op in &g.ops {
        let (reads, writes) = op.io();
        if reads
            .iter()
            .any(|id| !ready.get(id.0 as usize).copied().unwrap_or(false))
        {
            return Err(fail("Hexagon tensor used before definition"));
        }
        if writes
            .iter()
            .any(|id| ready.get(id.0 as usize).copied().unwrap_or(true))
        {
            return Err(fail(
                "Hexagon initial adapter requires single-assignment outputs",
            ));
        }
        let shape = |id: TensorId, s: &[usize], dt: Option<DType>| -> bool {
            g.tensors
                .get(id.0 as usize)
                .is_some_and(|d| d.desc.shape == s && dt.is_none_or(|t| d.desc.dtype == t))
        };
        let valid = match *op {
            Op::Linear {
                x,
                weight,
                dst,
                m,
                in_f,
                out_f,
                w_off: 0,
            } => {
                shape(x, &[m as usize, in_f as usize], Some(DType::F32))
                    && shape(weight, &[out_f as usize, in_f as usize], None)
                    && shape(dst, &[m as usize, out_f as usize], Some(DType::F32))
            }
            Op::RmsNorm {
                x,
                weight,
                dst,
                rows,
                dim,
                eps,
            } => {
                eps.is_finite()
                    && eps > 0.
                    && shape(x, &[rows as usize, dim as usize], Some(DType::F32))
                    && shape(weight, &[dim as usize], Some(DType::F32))
                    && shape(dst, &[rows as usize, dim as usize], Some(DType::F32))
            }
            Op::GatedAct {
                gate,
                up,
                dst,
                rows,
                nff,
                act: Activation::Silu,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: None,
            } => [gate, up, dst]
                .iter()
                .all(|&id| shape(id, &[rows as usize, nff as usize], Some(DType::F32))),
            Op::Add { a, b, dst, n } => {
                g.desc(a) == g.desc(b)
                    && g.desc(a) == g.desc(dst)
                    && g.desc(a).dtype == DType::F32
                    && g.desc(a).numel() == n as usize
            }
            _ => false,
        };
        if !valid {
            return Err(fail(format!(
                "Hexagon unsupported op geometry or semantics: {}",
                op.kind()
            )));
        }
        for id in writes {
            ready[id.0 as usize] = true;
        }
    }
    if g.outputs
        .iter()
        .any(|id| !ready.get(id.0 as usize).copied().unwrap_or(false))
    {
        return Err(fail("undefined Hexagon graph output"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn linear(dtype: DType) -> Graph {
        let mut g = Graph::new();
        let x = g.input(infr_core::TensorDesc::new(vec![1, 256], DType::F32));
        let w = g.weight(infr_core::TensorDesc::new(vec![128, 256], dtype));
        let dst = g.output(infr_core::TensorDesc::new(vec![1, 128], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: 1,
            in_f: 256,
            out_f: 128,
            w_off: 0,
        });
        g
    }
    #[test]
    fn quantized_weights_use_block_geometry_without_float_expansion() {
        for d in [
            DType::F16,
            DType::Q4_0,
            DType::Q8_0,
            DType::Q2K,
            DType::Q3K,
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
        ] {
            validate(&linear(d)).unwrap();
        }
    }
    #[test]
    fn unsupported_dtype_or_semantics_rejected_before_native_calls() {
        assert!(validate(&linear(DType::Iq3S)).is_err());
        let mut g = linear(DType::F16);
        if let Op::Linear { w_off, .. } = &mut g.ops[0] {
            *w_off = 1;
        }
        assert!(validate(&g).is_err());
    }
    #[test]
    fn malformed_io_and_quantized_rows_rejected() {
        let mut g = linear(DType::Q4K);
        g.tensors[1].desc.shape = vec![256, 128];
        assert!(validate(&g).is_err());
        let mut g = linear(DType::F16);
        g.inputs.clear();
        assert!(validate(&g).is_err());
        let mut g = linear(DType::F16);
        g.outputs[0] = TensorId(999);
        assert!(validate(&g).is_err());
    }

    /// Exercises the very same C ABI, lowering, allocation and upload revision cache
    /// against an explicitly selected upstream CPU plugin. This is NOT an NPU test.
    #[test]
    #[ignore = "requires the pinned external GGML CPU runtime in INFR_GGML_ABI_TEST_DIR"]
    fn native_cpu_c_abi_qualification() {
        let directory =
            std::env::var_os("INFR_GGML_ABI_TEST_DIR").expect("explicit test runtime path");
        let native =
            HexagonBackend::open_plugin(Path::new(&directory), 0, "ggml-cpu-x64.dll", "CPU")
                .unwrap();
        let cpu = infr_cpu::CpuBackend::new_with(Arc::new(infr_core::config::Config::default()));
        let mut g = Graph::new();
        let x = g.input(infr_core::TensorDesc::new(vec![2, 256], DType::F32));
        let weights: Vec<_> = (0..3)
            .map(|_| g.weight(infr_core::TensorDesc::new(vec![256, 256], DType::F16)))
            .collect();
        let gate = g.internal(infr_core::TensorDesc::new(vec![2, 256], DType::F32));
        let up = g.internal(infr_core::TensorDesc::new(vec![2, 256], DType::F32));
        let act = g.internal(infr_core::TensorDesc::new(vec![2, 256], DType::F32));
        let y = g.output(infr_core::TensorDesc::new(vec![2, 256], DType::F32));
        for (w, dst) in [(weights[0], gate), (weights[1], up)] {
            g.push(Op::Linear {
                x,
                weight: w,
                dst,
                m: 2,
                in_f: 256,
                out_f: 256,
                w_off: 0,
            });
        }
        g.push(Op::GatedAct {
            gate,
            up,
            dst: act,
            rows: 2,
            nff: 256,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: act,
            weight: weights[2],
            dst: y,
            m: 2,
            in_f: 256,
            out_f: 256,
            w_off: 0,
        });
        let prepare = |b: &dyn Backend| {
            let p = b.compile(&g).unwrap();
            let mut buffers = Vec::new();
            for id in g.inputs.iter().chain(&g.weights).chain(&g.outputs) {
                let d = g.desc(*id);
                let n = d.numel() * if d.dtype == DType::F16 { 2 } else { 4 };
                buffers.push((*id, b.alloc(n, BufferUsage::Activations).unwrap()));
            }
            (p, buffers)
        };
        let (np, nb) = prepare(&native);
        let (cp, cb) = prepare(&cpu);
        for iteration in 0..4 {
            let mut results = Vec::new();
            for (b, p, buffers) in [
                (&native as &dyn Backend, np.as_ref(), &nb),
                (&cpu as &dyn Backend, cp.as_ref(), &cb),
            ] {
                let input: Vec<f32> = (0..512)
                    .map(|i| ((i + iteration) % 31) as f32 / 31. - 0.5)
                    .collect();
                let data: Vec<u8> = (0..256 * 256)
                    .flat_map(|i| {
                        half::f16::from_f32(((i + iteration / 2) % 17) as f32 / 256. - 0.03)
                            .to_bits()
                            .to_le_bytes()
                    })
                    .collect();
                let mut bindings = Bindings::new();
                for (id, buf) in buffers {
                    if *id == x {
                        b.upload(buf.as_ref(), bytemuck::cast_slice(&input))
                            .unwrap();
                    } else if weights.contains(id) {
                        b.upload(buf.as_ref(), &data).unwrap();
                    }
                    bindings.bind(*id, buf.as_ref());
                }
                b.execute(p, &bindings).unwrap();
                let mut output = vec![0f32; 512];
                b.download(
                    bindings.get(y).unwrap(),
                    bytemuck::cast_slice_mut(&mut output),
                )
                .unwrap();
                results.push(output);
            }
            let max = results[0]
                .iter()
                .zip(&results[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(results[0].iter().all(|v| v.is_finite()));
            assert!(max < 0.002, "C ABI FFN max error {max}");
        }
        assert!(native.plan_native_bytes(np.as_ref()).unwrap() > 0);
    }
}
