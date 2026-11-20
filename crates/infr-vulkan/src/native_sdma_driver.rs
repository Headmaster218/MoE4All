//! Versioned optional bridge. No WKMI binary or SDK import enters the Rust executable.
use super::*;
#[cfg(windows)]
use std::ffi::{c_void, CStr};
#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}
#[cfg(windows)]
type Open = unsafe extern "C" fn(u64, *mut *mut c_void, *mut u64) -> i32;
#[cfg(windows)]
type Submit = unsafe extern "C" fn(*mut c_void, u64, u32, *mut u64) -> i32;
#[cfg(windows)]
type Progress = unsafe extern "C" fn(*mut c_void) -> u64;
#[cfg(windows)]
type Close = unsafe extern "C" fn(*mut c_void);
#[cfg(windows)]
struct Context {
    module: *mut c_void,
    handle: *mut c_void,
    submit: Submit,
    progress: Progress,
    close: Close,
}
#[cfg(windows)]
unsafe impl Send for Context {}
#[cfg(windows)]
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            (self.close)(self.handle);
            FreeLibrary(self.module);
        }
    }
}
pub(super) struct Device {
    pub(super) clock: u64,
    pub(super) disabled: AtomicBool,
    pub(super) qualified: Mutex<bool>,
    pub(super) last_submit: AtomicU64,
    #[cfg(windows)]
    context: Mutex<Option<Context>>,
}
impl Device {
    #[cfg(windows)]
    pub(super) fn open(be: &VulkanBackend) -> std::result::Result<Self, String> {
        use std::os::windows::ffi::OsStrExt;
        let path = std::env::current_exe()
            .map_err(|e| e.to_string())?
            .with_file_name("MoE4All.SDMA.dll");
        if !path.is_file() {
            return Err("optional native component absent".into());
        }
        let path: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
        let module = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), 0x100 | 0x800) };
        if module.is_null() {
            return Err("native component could not be loaded".into());
        }
        let symbol = |name: &CStr| unsafe { GetProcAddress(module, name.as_ptr()) };
        let abi = symbol(c"m4_sdma_abi");
        let open = symbol(c"m4_sdma_open");
        let submit = symbol(c"m4_sdma_submit");
        let progress = symbol(c"m4_sdma_progress");
        let close = symbol(c"m4_sdma_close");
        if [abi, open, submit, progress, close]
            .iter()
            .any(|p| p.is_null())
        {
            unsafe { FreeLibrary(module) };
            return Err("native component ABI missing".into());
        }
        let abi: unsafe extern "C" fn() -> u32 = unsafe { std::mem::transmute(abi) };
        if unsafe { abi() } != 1 {
            unsafe { FreeLibrary(module) };
            return Err("native component ABI mismatch".into());
        }
        let open: Open = unsafe { std::mem::transmute(open) };
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
        unsafe {
            be.shared
                .instance
                .get_physical_device_properties2(be.shared.physical_device, &mut properties)
        };
        if properties.properties.vendor_id != 0x1002 || ids.device_luid_valid == 0 {
            unsafe { FreeLibrary(module) };
            return Err("native adapter interface/LUID unavailable".into());
        }
        let mut handle = std::ptr::null_mut();
        let mut clock = 0;
        let status = unsafe { open(u64::from_le_bytes(ids.device_luid), &mut handle, &mut clock) };
        if status < 0 || handle.is_null() || clock == 0 {
            unsafe { FreeLibrary(module) };
            return Err(format!("native SDMA admission status {status:#x}"));
        }
        Ok(Self {
            clock,
            disabled: AtomicBool::new(false),
            qualified: Mutex::new(false),
            last_submit: AtomicU64::new(0),
            context: Mutex::new(Some(Context {
                module,
                handle,
                submit: unsafe { std::mem::transmute::<*mut c_void, Submit>(submit) },
                progress: unsafe { std::mem::transmute::<*mut c_void, Progress>(progress) },
                close: unsafe { std::mem::transmute::<*mut c_void, Close>(close) },
            })),
        })
    }
    #[cfg(not(windows))]
    pub(super) fn open(_: &VulkanBackend) -> std::result::Result<Self, String> {
        Err("native Windows queue not applicable".into())
    }
    pub(super) fn submit(&self, root: u64, bytes: u32) -> std::result::Result<u64, String> {
        #[cfg(windows)]
        {
            let context = self.context.lock().unwrap();
            let c = context.as_ref().ok_or("native context closed")?;
            let mut ticket = 0;
            let status = unsafe { (c.submit)(c.handle, root, bytes, &mut ticket) };
            self.last_submit.store(ticket, Ordering::Release);
            if status < 0 {
                return Err(format!("native submit {status:#x}"));
            }
            Ok(ticket)
        }
        #[cfg(not(windows))]
        {
            let _ = (root, bytes);
            Err("native queue unavailable".into())
        }
    }
    pub(super) fn progress(&self) -> u64 {
        #[cfg(windows)]
        {
            self.context
                .lock()
                .unwrap()
                .as_ref()
                .map_or(u64::MAX, |c| unsafe { (c.progress)(c.handle) })
        }
        #[cfg(not(windows))]
        {
            u64::MAX
        }
    }
    pub(super) fn abort(&self) {
        self.disabled.store(true, Ordering::Release);
        #[cfg(windows)]
        self.context.lock().unwrap().take();
    }
}
