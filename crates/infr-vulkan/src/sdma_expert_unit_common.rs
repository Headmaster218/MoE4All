//! Windows-only, opt-in isolated SDMA expert unit. No production callers.
use super::*;
use crate::VulkanShared;
use std::{
    ffi::{c_char, c_void},
    path::PathBuf,
    time::Duration,
};
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}
type Open = unsafe extern "C" fn(u64, *mut *mut c_void) -> i32;
type Submit = unsafe extern "C" fn(*mut c_void, u64, u32) -> i32;
type Wait = unsafe extern "C" fn(*mut c_void) -> i32;
type Close = unsafe extern "C" fn(*mut c_void);
pub(super) fn idle() -> bool {
    let mut waited = false;
    if let Some(path) = std::env::var_os("MOE4ALL_SDMA_IDLE_GATE") {
        while std::fs::read_to_string(&path).unwrap_or_default().trim() != "1" {
            waited = true;
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    waited
}
pub(super) fn enabled(key: &str) -> bool {
    std::env::var("MOE4ALL_SDMA_SUITE")
        .map(|s| s == key || s == "all" || s == "smoke")
        .unwrap_or(false)
}
pub(super) fn smoke() -> bool {
    std::env::var("MOE4ALL_SDMA_SUITE").as_deref() == Ok("smoke")
}
pub(super) fn selected_case(kind: &str, format: &str, rows: usize, missing: usize) -> bool {
    std::env::var("MOE4ALL_SDMA_CASES").map_or(true, |list| {
        let key = format!("{kind}:{format}:{rows}:{missing}").to_lowercase();
        list.split(',').any(|x| x.trim().to_lowercase() == key)
    })
}
pub(super) fn selected_shape(kind: &str, format: &str, rows: usize) -> bool {
    std::env::var("MOE4ALL_SDMA_CASES").map_or(true, |list| {
        let prefix = format!("{kind}:{format}:{rows}:").to_lowercase();
        list.split(',')
            .any(|x| x.trim().to_lowercase().starts_with(&prefix))
    })
}
pub(super) fn external_kernel(be: &VulkanBackend, file: &str, name: &'static str) -> ComputeKernel {
    let path = PathBuf::from(std::env::var_os("MOE4ALL_SDMA_UNIT_DIR").unwrap()).join(file);
    let data = std::fs::read(path).unwrap();
    let words: Vec<_> = data
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    be.kernel_sg(name, &words, 0, 64, 32)
}
pub(super) struct Bridge {
    _host: Arc<crate::AlignedHostBuffer>,
    _import: Arc<dyn Buffer>,
    _local_root: Option<Box<dyn Buffer>>,
    _local_control: Option<Box<dyn Buffer>>,
    ptr: *mut u32,
    base: u64,
    control: u64,
    offset: usize,
    bytes: usize,
    max: usize,
    slots: usize,
    kind: u32,
    module: *mut c_void,
    context: *mut c_void,
    submit: Submit,
    wait: Wait,
    close: Close,
    prepare: ComputeKernel,
    join: ComputeKernel,
}
impl Bridge {
    pub(super) fn new(be: &VulkanBackend, max: usize, slots: usize, kind: u32) -> Self {
        let offset = 6 + 3 + 2048;
        let copy_end = offset + max * slots * 8;
        let root_words = (copy_end + 3 + 4).next_multiple_of(8);
        let bytes = root_words * 4;
        let control_offset = (bytes + 255) & !255;
        let host = crate::AlignedHostBuffer::new(control_offset + 4096).unwrap();
        unsafe {
            std::ptr::write_bytes(host.as_ptr(), 0, host.allocated_len());
        }
        let imp = be
            .try_import_host_shard(
                be.shared.external_memory_host.as_ref().unwrap(),
                host.clone(),
                0,
                host.allocated_len(),
            )
            .unwrap()
            .buffer;
        let host_base = imp.device_addr().unwrap();
        let local_root = (std::env::var("MOE4ALL_SDMA_ROOT").as_deref() == Ok("vram"))
            .then(|| be.alloc_mapped_arena_bda(bytes).unwrap().0);
        let base = local_root
            .as_ref()
            .and_then(|b| b.device_addr())
            .unwrap_or(host_base);
        // The GPU-to-GPU ready/done mailbox need not cross PCIe. Reuse the
        // existing mapped device-local allocator, preserving CPU cancellation
        // and final checks while keeping both GPU participants' flags local.
        let local_control = (std::env::var("MOE4ALL_SDMA_CONTROL").as_deref() == Ok("vram"))
            .then(|| be.alloc_mapped_arena_bda(4096).unwrap().0);
        let (control, ptr) = if let Some(b) = &local_control {
            let bda = b.device_addr().unwrap();
            let b = b.as_any().downcast_ref::<crate::VkBuffer>().unwrap();
            (bda, b.mapped_ptr().unwrap().cast::<u32>())
        } else {
            (host_base + control_offset as u64, unsafe {
                host.as_ptr().add(control_offset).cast::<u32>()
            })
        };
        unsafe {
            std::ptr::write_bytes(ptr, 0, 1024);
        }
        println!(
            "SDMA_CONTROL location={}",
            if local_control.is_some() {
                "vram"
            } else {
                "host"
            }
        );
        let mut root = vec![0u32; root_words];
        root[..6].copy_from_slice(&[
            8 | (3 << 28) | (1 << 31),
            control as u32,
            (control >> 32) as u32,
            1,
            u32::MAX,
            10 | (0xfff << 16),
        ]);
        let timestamp = |at: usize, address: u64, r: &mut [u32]| {
            r[at..at + 3].copy_from_slice(&[13 | (2 << 8), address as u32, (address >> 32) as u32]);
        };
        timestamp(6, control + 256, &mut root);
        root[9] = 2047 << 16;
        for i in 0..max * slots {
            root[offset + i * 8] = 7 << 16;
        }
        timestamp(copy_end, control + 264, &mut root);
        root[copy_end + 3..copy_end + 7].copy_from_slice(&[
            5,
            (control + 128) as u32,
            ((control + 128) >> 32) as u32,
            1,
        ]);
        unsafe {
            if let Some(b) = &local_root {
                let b = b.as_any().downcast_ref::<crate::VkBuffer>().unwrap();
                std::ptr::copy_nonoverlapping(
                    root.as_ptr().cast::<u8>(),
                    b.mapped_ptr().unwrap(),
                    bytes,
                );
            } else {
                host.copy_from_slice(0, bytemuck::cast_slice(&root));
            }
        }
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
        unsafe {
            be.shared
                .instance
                .get_physical_device_properties2(be.shared.physical_device, &mut props);
        }
        assert_ne!(ids.device_luid_valid, 0);
        let luid = u64::from_le_bytes(ids.device_luid);
        let path =
            PathBuf::from(std::env::var_os("MOE4ALL_SDMA_UNIT_DIR").unwrap()).join("sdma_unit.dll");
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        assert!(!module.is_null());
        let symbol = |name: &std::ffi::CStr| {
            let p = unsafe { GetProcAddress(module, name.as_ptr()) };
            assert!(!p.is_null());
            p
        };
        let open: Open = unsafe { std::mem::transmute(symbol(c"sdma_open")) };
        let submit: Submit = unsafe { std::mem::transmute(symbol(c"sdma_submit")) };
        let wait: Wait = unsafe { std::mem::transmute(symbol(c"sdma_wait")) };
        let close: Close = unsafe { std::mem::transmute(symbol(c"sdma_close")) };
        let mut context = std::ptr::null_mut();
        assert_eq!(
            unsafe { open(luid, &mut context) },
            0,
            "native SDMA admission failed"
        );
        Self {
            _host: host,
            _import: imp,
            _local_root: local_root,
            _local_control: local_control,
            ptr,
            base,
            control,
            offset,
            bytes,
            max,
            slots,
            kind,
            module,
            context,
            submit,
            wait,
            close,
            prepare: external_kernel(
                be,
                &std::env::var("MOE4ALL_SDMA_PREPARE").unwrap_or_else(|_| "prepare.spv".into()),
                "sdma_expert_prepare",
            ),
            join: external_kernel(be, "wait.spv", "sdma_expert_wait"),
        }
    }
    fn push(
        &self,
        jobs: &dyn Buffer,
        count: u64,
        directory: Option<&dyn Buffer>,
        spans: Option<&dyn Buffer>,
    ) -> [u64; 8] {
        [
            self.base,
            self.control,
            jobs.device_addr().unwrap(),
            directory.and_then(|x| x.device_addr()).unwrap_or(0),
            spans.and_then(|x| x.device_addr()).unwrap_or(0),
            count,
            self.max as u64 | ((self.offset as u64) << 32),
            self.kind as u64 | ((self.slots as u64) << 32),
        ]
    }
    pub(super) fn prepare(
        &self,
        r: &Recorder<'_>,
        jobs: &dyn Buffer,
        count: u64,
        directory: Option<&dyn Buffer>,
        spans: Option<&dyn Buffer>,
    ) {
        r.dispatch(
            self.prepare,
            &[],
            0,
            bytemuck::cast_slice(&self.push(jobs, count, directory, spans)),
            1,
        );
    }
    pub(super) fn join(&self, r: &Recorder<'_>) {
        r.dispatch(
            self.join,
            &[],
            0,
            bytemuck::cast_slice(&[0u64, self.control, 0, 0, 0, 0, 0, 0]),
            1,
        );
        r.global_barrier();
    }
    pub(super) fn start(&self) {
        unsafe {
            std::ptr::write_bytes(self.ptr, 0, 256);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            assert_eq!(
                (self.submit)(self.context, self.base, self.bytes as u32),
                0,
                "native SDMA submit"
            );
        }
    }
    pub(super) fn finish(&self) -> (u32, u32, f64) {
        assert_eq!(
            unsafe { (self.wait)(self.context) },
            0,
            "native SDMA retire"
        );
        let get = |i| unsafe { std::ptr::read_volatile(self.ptr.add(i)) };
        assert_eq!(get(33), 0, "GPU SDMA task/wait error");
        let t = unsafe { self.ptr.add(64).cast::<u64>() };
        let a = unsafe { std::ptr::read_volatile(t) };
        let b = unsafe { std::ptr::read_volatile(t.add(1)) };
        assert!(b >= a);
        (get(34), get(35), (b - a) as f64 * 0.01)
    }
}
impl Drop for Bridge {
    fn drop(&mut self) {
        unsafe {
            std::ptr::write_volatile(self.ptr, 1);
            (self.close)(self.context);
            FreeLibrary(self.module);
        }
    }
}
pub(super) struct Clock {
    shared: Arc<VulkanShared>,
    pool: vk::QueryPool,
    detail: bool,
}
impl Clock {
    pub(super) fn new(be: &VulkanBackend) -> Self {
        Self {
            shared: be.shared.clone(),
            detail: std::env::var("MOE4ALL_SDMA_BREAKDOWN").as_deref() == Ok("1"),
            pool: unsafe {
                be.shared.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(4),
                    None,
                )
            }
            .unwrap(),
        }
    }
    pub(super) fn mark(&self, r: &Recorder<'_>, i: u32) {
        if !self.detail && (i == 1 || i == 2) {
            return;
        }
        unsafe {
            if i == 0 {
                self.shared
                    .device
                    .cmd_reset_query_pool(r.cmd, self.pool, 0, 4);
            }
            self.shared.device.cmd_write_timestamp(
                r.cmd,
                if i == 0 {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                },
                self.pool,
                if !self.detail && i == 3 { 1 } else { i },
            );
        }
    }
    pub(super) fn read(&self) -> [f64; 3] {
        let mut t = [0u64; 4];
        unsafe {
            self.shared.device.get_query_pool_results(
                self.pool,
                0,
                &mut t[..if self.detail { 4 } else { 2 }],
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        let factor = self.shared.submit_timestamp_period_ns as f64 / 1000.;
        if !self.detail {
            return [(t[1] - t[0]) as f64 * factor, 0., 0.];
        }
        [
            (t[3] - t[0]) as f64 * factor,
            (t[1] - t[0]) as f64 * factor,
            (t[2] - t[1]) as f64 * factor,
        ]
    }
}
impl Drop for Clock {
    fn drop(&mut self) {
        unsafe {
            self.shared.device.destroy_query_pool(self.pool, None);
        }
    }
}
pub(super) fn emit(
    kind: &str,
    format: &str,
    rows: usize,
    missing: usize,
    bytes: usize,
    samples: &[[f64; 4]],
) {
    let breakdown = std::env::var("MOE4ALL_SDMA_BREAKDOWN").as_deref() == Ok("1");
    println!("SDMA_RESULT kind={kind} format={format} rows={rows} missing={missing} bytes={bytes} breakdown={breakdown} samples={samples:?}");
}
pub(super) fn epoch() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

/// Paired formal samples: rotate/reverse recipes, same physical source frame
/// for every recipe in a round. Validation must precede this warmup.
pub(super) fn paired_case(kind: &str, fmt: &str, rows: usize, cohorts: usize, miss: usize) -> bool {
    std::env::var("MOE4ALL_PAIRED_CASES").map_or(true, |list| {
        let key = format!("{kind}:{fmt}:{rows}:{cohorts}:{miss}").to_lowercase();
        list.split(',').any(|x| x.trim().to_lowercase() == key)
    })
}

pub(super) fn paired(
    recipes: usize,
    frames: usize,
    mut run: impl FnMut(usize, usize) -> [f64; 3],
) -> Vec<Vec<[f64; 3]>> {
    let mut warm = std::time::Instant::now();
    let mut out = vec![vec![]; recipes];
    let mut round = 0usize;
    let mut warm_rounds = 0usize;
    let target = std::env::var("MOE4ALL_PAIRED_ROUNDS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(24);
    assert!((24..=64).contains(&target));
    let active: Vec<usize> = std::env::var("MOE4ALL_PAIRED_ACTIVE").map_or_else(
        |_| (0..recipes).collect(),
        |s| s.split(',').map(|x| x.parse().unwrap()).collect(),
    );
    assert!(active.contains(&0) && active.iter().all(|&i| i < recipes));
    while out[0].len() < target {
        if idle() {
            warm = std::time::Instant::now();
            warm_rounds = 0;
        }
        let formal = warm_rounds >= 8 && warm.elapsed() >= Duration::from_millis(300);
        if formal && out[0].is_empty() {
            println!("PAIR_MEASURE_START epoch={}", epoch());
        }
        let mut order: Vec<_> = (0..active.len())
            .map(|i| active[(i + round) % active.len()])
            .collect();
        if round % 2 != 0 {
            order.reverse();
        }
        let begin = epoch();
        let mut batch = vec![[0.; 3]; recipes];
        for i in order {
            batch[i] = run(i, round % frames);
        }
        let end = epoch();
        let clear = std::env::var_os("MOE4ALL_SDMA_IDLE_GATE")
            .is_none_or(|path| std::fs::read_to_string(path).is_ok_and(|s| s.trim() == "1"));
        if formal && clear {
            println!("PAIR_ROUND index={} begin={begin} end={end}", out[0].len());
            for &i in &active {
                out[i].push(batch[i]);
            }
        }
        round += 1;
        warm_rounds = if clear { warm_rounds + 1 } else { 0 };
        if !clear {
            warm = std::time::Instant::now();
        }
    }
    println!("PAIR_MEASURE_END epoch={}", epoch());
    out
}

pub(super) struct Stages {
    shared: Arc<VulkanShared>,
    pool: vk::QueryPool,
}
impl Stages {
    pub(super) fn new(be: &VulkanBackend) -> Self {
        let pool = unsafe {
            be.shared.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(8),
                None,
            )
        }
        .unwrap();
        Self {
            shared: be.shared.clone(),
            pool,
        }
    }
    pub(super) fn mark(&self, r: &Recorder<'_>, index: u32) {
        unsafe {
            if index == 0 {
                self.shared
                    .device
                    .cmd_reset_query_pool(r.cmd, self.pool, 0, 8);
            }
            self.shared.device.cmd_write_timestamp(
                r.cmd,
                if index == 0 {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                },
                self.pool,
                index,
            );
        }
    }
    pub(super) fn read(&self, count: usize) -> Vec<f64> {
        let mut t = vec![0u64; count];
        unsafe {
            self.shared.device.get_query_pool_results(
                self.pool,
                0,
                &mut t,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        t.iter()
            .map(|x| (x - t[0]) as f64 * self.shared.submit_timestamp_period_ns as f64 / 1000.)
            .collect()
    }
}
impl Drop for Stages {
    fn drop(&mut self) {
        unsafe { self.shared.device.destroy_query_pool(self.pool, None) };
    }
}
