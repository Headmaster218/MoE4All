//! Opaque-pointer bindings to the pinned GGML kernel runtime. No ggml_tensor layout
//! is copied into Rust. Optional pinned-runtime preparation is confined to the checked C++ shim.
use infr_core::{Error, Result};
use std::{
    ffi::{c_char, c_int, c_void},
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};
pub type Handle = *mut c_void;
pub type LogCallback = Option<unsafe extern "C" fn(c_int, *const c_char, Handle)>;
unsafe extern "C" fn native_log(level: c_int, message: *const c_char, _data: Handle) {
    if message.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        if level == 1 && !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let text = unsafe { std::ffi::CStr::from_ptr(message) }.to_string_lossy();
        let line = text.trim_end();
        match level {
            4 => tracing::error!(target:"infr_hexagon",message=%line),
            3 => tracing::warn!(target:"infr_hexagon",message=%line),
            1 => tracing::debug!(target:"infr_hexagon",message=%line),
            _ => tracing::info!(target:"infr_hexagon",message=%line),
        }
    });
}
unsafe extern "C" {
    fn m4a_npu_last_error() -> *const c_char;
    fn m4a_npu_call0(function: Handle) -> Handle;
    fn m4a_npu_device_init(function: Handle, device: Handle, params: *const c_char) -> Handle;
    fn m4a_npu_alloc_ctx(function: Handle, context: Handle, backend: Handle) -> Handle;
    fn m4a_npu_alloc_batch(
        function: Handle,
        buft: Handle,
        tensors: *mut Handle,
        count: c_int,
    ) -> Handle;
    fn m4a_npu_compute(function: Handle, backend: Handle, graph: Handle) -> c_int;
    fn m4a_npu_reinit_tensor(function: Handle, tensor: Handle, commit: *const c_char) -> c_int;
    fn m4a_npu_pack_expert(
        function: Handle,
        alloc_size: Handle,
        buft: Handle,
        commit: *const c_char,
        dtype: c_int,
        cols: i64,
        rows: i64,
        block: usize,
        block_bytes: usize,
        raw: *const u8,
        raw_bytes: usize,
        dst: *mut u8,
        dst_bytes: usize,
    ) -> usize;
    fn m4a_npu_write_packed(
        tensor: Handle,
        alloc_size: Handle,
        buft: Handle,
        commit: *const c_char,
        src: *const u8,
        bytes: usize,
    ) -> bool;
    fn m4a_npu_workspace_new(function: Handle, buffer_type: Handle) -> Handle;
    fn m4a_npu_workspace_alloc(function: Handle, workspace: Handle, graph: Handle) -> bool;
    #[cfg(test)]
    pub fn m4a_npu_matmul_input(value: Handle) -> Handle;
    pub fn m4a_npu_retarget_view(
        value: Handle,
        bytes: usize,
        offset: usize,
        axis: c_int,
        extent: i64,
    ) -> bool;
    pub fn m4a_npu_same_shape(value: Handle, x: i64, y: i64) -> bool;
    pub fn m4a_npu_graph_uid(
        value: Handle,
        size_fn: Handle,
        count_fn: Handle,
        nodes_fn: Handle,
        commit: *const c_char,
        expected: u64,
        next: u64,
    ) -> bool;
    pub fn m4a_npu_aliases_whole_tensor(value: Handle, destination: Handle) -> bool;
}
pub fn native_error() -> String {
    unsafe {
        std::ffi::CStr::from_ptr(m4a_npu_last_error())
            .to_string_lossy()
            .into_owned()
    }
}

impl Api {
    pub fn host_packing_enabled(&self) -> bool {
        self.pack_expert.is_some()
            && self
                .host_packing
                .is_some_and(|p| unsafe { *(p as *const c_int) != 0 })
    }
    pub unsafe fn packed_expert(
        &self,
        buft: Handle,
        dtype: c_int,
        shape: [i64; 2],
        layout: (usize, usize),
        raw: &[u8],
        dst: &mut [u8],
    ) -> usize {
        let Some(pack) = self.pack_expert else {
            return 0;
        };
        m4a_npu_pack_expert(
            pack as Handle,
            self.ggml_backend_buft_get_alloc_size as Handle,
            buft,
            (self.ggml_commit)(),
            dtype,
            shape[0],
            shape[1],
            layout.0,
            layout.1,
            raw.as_ptr(),
            raw.len(),
            dst.as_mut_ptr(),
            dst.len(),
        )
    }
    pub unsafe fn write_packed(&self, buft: Handle, tensor: Handle, bytes: &[u8]) -> bool {
        self.pack_expert.is_some()
            && m4a_npu_write_packed(
                tensor,
                self.ggml_backend_buft_get_alloc_size as Handle,
                buft,
                (self.ggml_commit)(),
                bytes.as_ptr(),
                bytes.len(),
            )
    }
    pub unsafe fn reinit_tensor(&self, tensor: Handle) -> c_int {
        m4a_npu_reinit_tensor(
            self.ggml_backend_buffer_init_tensor as Handle,
            tensor,
            (self.ggml_commit)(),
        )
    }
    pub unsafe fn graph_uid(&self, graph: Handle, expected: u64, next: u64) -> bool {
        m4a_npu_graph_uid(
            graph,
            self.ggml_graph_size as Handle,
            self.ggml_graph_n_nodes as Handle,
            self.ggml_graph_nodes as Handle,
            (self.ggml_commit)(),
            expected,
            next,
        )
    }
}
#[repr(C)]
pub struct InitParams {
    pub mem_size: usize,
    pub mem_buffer: Handle,
    pub no_alloc: bool,
}

macro_rules! api {
    ($($name:ident: ($($arg:ty),*) -> $ret:ty;)*) => {
        pub struct Api {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> $ret,)*
            pack_expert: Option<unsafe extern "C" fn(Handle,*const c_void,usize)>,
            host_packing: Option<usize>,
            _libraries: [libloading::Library; 2],
        }
        impl Api {
            pub unsafe fn registration(&self)->Handle {m4a_npu_call0(self.ggml_backend_init as Handle)}
            pub unsafe fn device_init(&self,device:Handle,params:*const c_char)->Handle {m4a_npu_device_init(self.ggml_backend_dev_init as Handle,device,params)}
            pub unsafe fn alloc_context(&self,context:Handle,backend:Handle)->Handle {m4a_npu_alloc_ctx(self.ggml_backend_alloc_ctx_tensors as Handle,context,backend)}
            pub unsafe fn alloc_batch(&self,buft:Handle,tensors:&mut [Handle])->Handle {m4a_npu_alloc_batch(self.ggml_backend_buft_alloc_buffer_n as Handle,buft,tensors.as_mut_ptr(),tensors.len() as c_int)}
            pub unsafe fn compute(&self,backend:Handle,graph:Handle)->c_int {m4a_npu_compute(self.ggml_backend_graph_compute as Handle,backend,graph)}
            pub unsafe fn compute_async(&self,backend:Handle,graph:Handle)->c_int {m4a_npu_compute(self.ggml_backend_graph_compute_async as Handle,backend,graph)}
            pub unsafe fn workspace(&self,backend:Handle)->Handle {m4a_npu_workspace_new(self.ggml_gallocr_new as Handle,(self.ggml_backend_get_default_buffer_type)(backend))}
            pub unsafe fn allocate_graph(&self,workspace:Handle,graph:Handle)->bool {
                // A new lowering may have the same node sizes but different
                // liveness. Replan offsets while reusing the device buffers.
                m4a_npu_workspace_alloc(self.ggml_gallocr_reserve as Handle,workspace,graph) &&
                m4a_npu_workspace_alloc(self.ggml_gallocr_alloc_graph as Handle,workspace,graph)
            }
            pub unsafe fn shared(base_path:&Path,plugin_path:&Path)->Result<Arc<Self>> {
                // Pin the base's C++ handler, but let the device plugin release
                // its registry, FastRPC sessions and power votes with its owner.
                static BASES:OnceLock<Mutex<std::collections::HashMap<std::path::PathBuf,libloading::Library>>>=OnceLock::new();
                let key=(base_path.canonicalize().map_err(Error::backend)?,plugin_path.canonicalize().map_err(Error::backend)?);
                let mut cache=BASES.get_or_init(Default::default).lock().map_err(|_|Error::backend("native runtime registry lock poisoned"))?;
                if let std::collections::hash_map::Entry::Vacant(entry)=cache.entry(key.0.clone()){
                    #[cfg(windows)]
                    let base:libloading::Library=libloading::os::windows::Library::load_with_flags(&key.0,0x100|0x1000).map_err(Error::backend)?.into();
                    #[cfg(not(windows))]
                    let base=libloading::Library::new(&key.0).map_err(Error::backend)?;
                    entry.insert(base);
                }
                drop(cache);
                let api=Arc::new(Self::load(&key.0,&key.1)?);(api.ggml_log_set)(Some(native_log),std::ptr::null_mut());Ok(api)
            }
            pub unsafe fn load(base_path: &Path, plugin_path: &Path) -> Result<Self> {
                #[cfg(windows)]
                let base: libloading::Library = libloading::os::windows::Library::load_with_flags(&base_path, 0x100 | 0x1000).map_err(Error::backend)?.into();
                #[cfg(not(windows))]
                let base = libloading::Library::new(&base_path).map_err(Error::backend)?;
                #[cfg(windows)]
                let library: libloading::Library = libloading::os::windows::Library::load_with_flags(plugin_path, 0x100 | 0x1000).map_err(Error::backend)?.into();
                #[cfg(not(windows))]
                let library = libloading::Library::new(plugin_path).map_err(Error::backend)?;
                let api=Self {
                    $($name: *library.get::<unsafe extern "C" fn($($arg),*) -> $ret>(if stringify!($name)=="ggml_backend_init" { b"ggml_backend_hexagon_reg\0" } else { concat!(stringify!($name), "\0").as_bytes() })
                        .or_else(|_| library.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!(stringify!($name), "\0").as_bytes()))
                        .or_else(|_| base.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!(stringify!($name), "\0").as_bytes()))
                        .map_err(|e| Error::backend(format!("missing runtime symbol {}: {e}", stringify!($name))))?,)*
                    pack_expert: library.get::<unsafe extern "C" fn(Handle,*const c_void,usize)>(b"_Z23htp_repack_tensor_tiledP11ggml_tensorPKvm\0").ok().map(|s|*s),
                    host_packing:library.get::<*const c_int>(b"opt_rt_repack\0").ok().map(|p|*p as usize),
                    _libraries: [library, base],
                };
                // The optional package pins b12549. Checked view retargeting
                // uses its public tensor layout in C++, never an assumed ABI
                // from an arbitrary newer/older shared library.
                let commit=std::ffi::CStr::from_ptr((api.ggml_commit)()).to_string_lossy();
                if commit != "8af68d486" {
                    return Err(Error::backend(format!("NPU runtime ABI requires b12549 (8af68d486), found {commit}")));
                }
                Ok(api)
            }
        }
    }
}

api! {
    ggml_commit: () -> *const c_char;
    ggml_log_set: (LogCallback, Handle) -> ();
    ggml_set_output: (Handle) -> ();
    ggml_backend_init: () -> Handle;
    ggml_backend_reg_dev_count: (Handle) -> usize;
    ggml_backend_reg_dev_get: (Handle, usize) -> Handle;
    ggml_backend_dev_name: (Handle) -> *const c_char;
    ggml_backend_dev_init: (Handle, *const c_char) -> Handle;
    ggml_backend_dev_supports_op: (Handle, Handle) -> bool;
    ggml_backend_free: (Handle) -> ();
    ggml_backend_graph_compute: (Handle, Handle) -> c_int;
    ggml_backend_graph_compute_async: (Handle, Handle) -> c_int;
    ggml_backend_get_default_buffer_type: (Handle) -> Handle;
    ggml_backend_buft_alloc_buffer_n: (Handle, *mut Handle, c_int) -> Handle;
    ggml_backend_buft_get_alloc_size: (Handle, Handle) -> usize;
    ggml_backend_buft_get_alignment: (Handle) -> usize;
    ggml_gallocr_new: (Handle) -> Handle;
    ggml_gallocr_free: (Handle) -> ();
    ggml_gallocr_alloc_graph: (Handle, Handle) -> bool;
    ggml_gallocr_reserve: (Handle, Handle) -> bool;
    ggml_gallocr_get_buffer_size: (Handle, c_int) -> usize;
    ggml_backend_synchronize: (Handle) -> ();
    ggml_backend_alloc_ctx_tensors: (Handle, Handle) -> Handle;
    ggml_backend_buffer_free: (Handle) -> ();
    ggml_backend_buffer_get_size: (Handle) -> usize;
    ggml_backend_buffer_set_usage: (Handle, c_int) -> ();
    ggml_backend_buffer_init_tensor: (Handle, Handle) -> c_int;
    ggml_backend_tensor_set: (Handle, *const c_void, usize, usize) -> ();
    ggml_backend_tensor_get: (Handle, *mut c_void, usize, usize) -> ();
    ggml_init: (InitParams) -> Handle;
    ggml_free: (Handle) -> ();
    ggml_tensor_overhead: () -> usize;
    ggml_graph_overhead_custom: (usize, bool) -> usize;
    ggml_new_tensor: (Handle, c_int, c_int, *const i64) -> Handle;
    ggml_set_input: (Handle) -> ();
    ggml_new_graph_custom: (Handle, usize, bool) -> Handle;
    ggml_build_forward_expand: (Handle, Handle) -> ();
    ggml_graph_n_nodes: (Handle) -> c_int;
    ggml_graph_size: (Handle) -> c_int;
    ggml_graph_nodes: (Handle) -> *mut Handle;
    ggml_graph_node: (Handle, c_int) -> Handle;
    ggml_mul_mat: (Handle, Handle, Handle) -> Handle;
    ggml_get_rows: (Handle, Handle, Handle) -> Handle;
    ggml_argsort_top_k: (Handle, Handle, c_int) -> Handle;
    ggml_sum_rows: (Handle, Handle) -> Handle;
    ggml_div: (Handle, Handle, Handle) -> Handle;
    ggml_sqrt: (Handle, Handle) -> Handle;
    ggml_mul: (Handle, Handle, Handle) -> Handle;
    ggml_add: (Handle, Handle, Handle) -> Handle;
    ggml_silu: (Handle, Handle) -> Handle;
    ggml_swiglu_split: (Handle, Handle, Handle) -> Handle;
    ggml_set_rows: (Handle, Handle, Handle, Handle) -> Handle;
    ggml_geglu_split: (Handle, Handle, Handle) -> Handle;
    ggml_rms_norm: (Handle, Handle, f32) -> Handle;
    ggml_nbytes: (Handle) -> usize;
    ggml_element_size: (Handle) -> usize;
    ggml_op_desc: (Handle) -> *const c_char;
    ggml_argmax: (Handle, Handle) -> Handle;
    ggml_is_contiguous: (Handle) -> bool;
    ggml_cont: (Handle, Handle) -> Handle;
    ggml_cast: (Handle, Handle, c_int) -> Handle;
    ggml_cpy: (Handle, Handle, Handle) -> Handle;
    ggml_reshape_1d: (Handle, Handle, i64) -> Handle;
    ggml_reshape_2d: (Handle, Handle, i64, i64) -> Handle;
    ggml_reshape_3d: (Handle, Handle, i64, i64, i64) -> Handle;
    ggml_reshape_4d: (Handle, Handle, i64, i64, i64, i64) -> Handle;
    ggml_view_1d: (Handle, Handle, i64, usize) -> Handle;
    ggml_view_2d: (Handle, Handle, i64, i64, usize, usize) -> Handle;
    ggml_view_3d: (Handle, Handle, i64, i64, i64, usize, usize, usize) -> Handle;
    ggml_permute: (Handle, Handle, c_int, c_int, c_int, c_int) -> Handle;
    ggml_concat: (Handle, Handle, Handle, c_int) -> Handle;
    ggml_scale: (Handle, Handle, f32) -> Handle;
    ggml_sigmoid: (Handle, Handle) -> Handle;
    ggml_softplus: (Handle, Handle) -> Handle;
    ggml_gelu: (Handle, Handle) -> Handle;
    ggml_gelu_erf: (Handle, Handle) -> Handle;
    ggml_clamp: (Handle, Handle, f32, f32) -> Handle;
    ggml_norm: (Handle, Handle, f32) -> Handle;
    ggml_soft_max: (Handle, Handle) -> Handle;
    ggml_rope_ext: (Handle, Handle, Handle, Handle, c_int, c_int, c_int, f32, f32, f32, f32, f32, f32) -> Handle;
    ggml_rope_multi: (Handle, Handle, Handle, Handle, c_int, *const c_int, c_int, c_int, f32, f32, f32, f32, f32, f32) -> Handle;
    ggml_flash_attn_ext: (Handle, Handle, Handle, Handle, Handle, f32, f32, f32) -> Handle;
    ggml_flash_attn_ext_add_sinks: (Handle, Handle) -> ();
    ggml_ssm_conv: (Handle, Handle, Handle) -> Handle;
    ggml_gated_delta_net: (Handle, Handle, Handle, Handle, Handle, Handle, Handle, i64) -> Handle;
}

#[cfg(test)]
mod tests {
    use super::*;
    unsafe extern "C" {
        fn m4a_npu_exception_fixture_check() -> c_int;
        fn m4a_npu_packed_fixture_check() -> c_int;
    }
    #[test]
    fn prepared_expert_checks_expanded_size_and_native_layout_boundary() {
        assert_eq!(unsafe { m4a_npu_packed_fixture_check() }, 0);
    }
    #[test]
    fn native_initialization_exception_does_not_unwind_into_rust() {
        let result = unsafe { m4a_npu_exception_fixture_check() };
        assert_eq!(result, 1);
        assert!(native_error().contains("native exception fixture"));
    }
}
