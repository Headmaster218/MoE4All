//! Opaque-pointer bindings to the pinned GGML kernel runtime. No ggml_tensor layout
//! is copied into Rust; the public C ABI is the only dependency.
use infr_core::{Error, Result};
use std::{
    ffi::{c_char, c_int, c_void},
    path::Path,
};
pub type Handle = *mut c_void;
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
            _libraries: [libloading::Library; 2],
        }
        impl Api {
            pub unsafe fn load(base_path: &Path, plugin_path: &Path) -> Result<Self> {
                #[cfg(windows)]
                let base: libloading::Library = libloading::os::windows::Library::load_with_flags(&base_path, 0x100 | 0x1000).map_err(Error::backend)?.into();
                #[cfg(not(windows))]
                let base = libloading::Library::new(&base_path).map_err(Error::backend)?;
                #[cfg(windows)]
                let library: libloading::Library = libloading::os::windows::Library::load_with_flags(plugin_path, 0x100 | 0x1000).map_err(Error::backend)?.into();
                #[cfg(not(windows))]
                let library = libloading::Library::new(plugin_path).map_err(Error::backend)?;
                Ok(Self {
                    $($name: *library.get::<unsafe extern "C" fn($($arg),*) -> $ret>(if stringify!($name)=="ggml_backend_init" { b"ggml_backend_hexagon_reg\0" } else { concat!(stringify!($name), "\0").as_bytes() })
                        .or_else(|_| library.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!(stringify!($name), "\0").as_bytes()))
                        .or_else(|_| base.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!(stringify!($name), "\0").as_bytes()))
                        .map_err(|e| Error::backend(format!("missing runtime symbol {}: {e}", stringify!($name))))?,)*
                    _libraries: [library, base],
                })
            }
        }
    }
}

api! {
    ggml_commit: () -> *const c_char;
    ggml_backend_init: () -> Handle;
    ggml_backend_reg_dev_count: (Handle) -> usize;
    ggml_backend_reg_dev_get: (Handle, usize) -> Handle;
    ggml_backend_dev_name: (Handle) -> *const c_char;
    ggml_backend_dev_init: (Handle, *const c_char) -> Handle;
    ggml_backend_dev_supports_op: (Handle, Handle) -> bool;
    ggml_backend_free: (Handle) -> ();
    ggml_backend_graph_compute: (Handle, Handle) -> c_int;
    ggml_backend_synchronize: (Handle) -> ();
    ggml_backend_alloc_ctx_tensors: (Handle, Handle) -> Handle;
    ggml_backend_buffer_free: (Handle) -> ();
    ggml_backend_buffer_get_size: (Handle) -> usize;
    ggml_backend_buffer_set_usage: (Handle, c_int) -> ();
    ggml_backend_tensor_set: (Handle, *const c_void, usize, usize) -> ();
    ggml_backend_tensor_get: (Handle, *mut c_void, usize, usize) -> ();
    ggml_init: (InitParams) -> Handle;
    ggml_free: (Handle) -> ();
    ggml_tensor_overhead: () -> usize;
    ggml_graph_overhead_custom: (usize, bool) -> usize;
    ggml_new_tensor: (Handle, c_int, c_int, *const i64) -> Handle;
    ggml_new_graph_custom: (Handle, usize, bool) -> Handle;
    ggml_build_forward_expand: (Handle, Handle) -> ();
    ggml_graph_n_nodes: (Handle) -> c_int;
    ggml_graph_node: (Handle, c_int) -> Handle;
    ggml_mul_mat: (Handle, Handle, Handle) -> Handle;
    ggml_mul: (Handle, Handle, Handle) -> Handle;
    ggml_add: (Handle, Handle, Handle) -> Handle;
    ggml_silu: (Handle, Handle) -> Handle;
    ggml_rms_norm: (Handle, Handle, f32) -> Handle;
    ggml_nbytes: (Handle) -> usize;
}
