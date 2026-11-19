//! APP-independent Android foundation. The C ABI is safe to call from a worker-thread JNI
//! adapter: no CLI, process exit, signal handlers, environment mutation or network submission.
use anyhow::{bail, Context, Result};
use infr_core::platform::runtime_paths::RuntimePaths;
use infr_reports::submission::{self, Kind};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
pub mod app;

pub const ABI_VERSION: u32 = 1;
const MAX_REQUEST_BYTES: usize = 512 * 1024;

#[repr(C)]
pub struct M4aAndroidBuffer {
    pub data: *mut u8,
    pub len: usize,
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Version {},
    PreparePaths {
        data_root: PathBuf,
        cache_root: PathBuf,
    },
    Hardware {
        #[serde(default)]
        model_path: Option<PathBuf>,
        #[serde(default)]
        gpu_name: Option<String>,
        #[serde(default)]
        integrated: bool,
        #[serde(default)]
        measure_storage: bool,
    },
    Resources {},
    Devices {},
    NewReportIdentity {},
    EncodeReport {
        kind: String,
        payload: Value,
    },
    DecodeReport {
        text: String,
    },
    SaveReport {
        kind: String,
        payload: Value,
        data_root: PathBuf,
        cache_root: PathBuf,
    },
    App {
        request: Value,
    },
}

fn kind(name: &str) -> Result<Kind> {
    match name {
        "benchmark" => Ok(Kind::Benchmark),
        "error" => Ok(Kind::Error),
        _ => bail!("unknown report kind"),
    }
}

fn device_inventory() -> Result<Value> {
    let cfg = infr_core::config::Config::default();
    let devices = infr_vulkan::VulkanBackend::enumerate_devices(&cfg)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let host_total = infr_core::hostmem::total_bytes();
    Ok(Value::Array(devices.iter().map(|d|json!({
        "index":d.index,"name":d.name,"type":d.device_type,"integrated":d.integrated,
        "vendor_id":d.vendor_id,"device_id":d.device_id,"pci_address":d.pci_address,
        "reported_heap_total_bytes":d.vram_total_bytes,
        "physical_capacity_upper_bound_bytes":if d.integrated {host_total.map(|n|n.min(d.vram_total_bytes))} else {Some(d.vram_total_bytes)},
        "available_bytes":if d.vram_live {Some(d.vram_available_bytes)} else {None},
        "available_is_live":d.vram_live,"shared_system_memory":d.integrated
    })).collect()))
}

pub fn call(request: &[u8]) -> Result<Value> {
    if request.is_empty() || request.len() > MAX_REQUEST_BYTES {
        bail!("request size outside 1..512 KiB");
    }
    let value = infr_reports::submission_validation::parse_json(request)?;
    let request: Request = serde_json::from_value(value).context("invalid foundation request")?;
    match request {
        Request::Version {} => Ok(
            json!({"abi_version":ABI_VERSION,"engine_version":env!("CARGO_PKG_VERSION"),
            "platform":std::env::consts::OS,"architecture":std::env::consts::ARCH,
            "report_format":submission::ARMOR_VERSION,"max_report_bytes":submission::MAX_ARMOR_BYTES,
            "max_decoded_report_bytes":submission::MAX_DECODED_BYTES,"inference_session_jni":true}),
        ),
        Request::PreparePaths {
            data_root,
            cache_root,
        } => {
            let paths = RuntimePaths::new(&data_root, &cache_root)?;
            paths.prepare()?;
            Ok(serde_json::to_value(paths)?)
        }
        Request::Hardware {
            model_path,
            gpu_name,
            integrated,
            measure_storage,
        } => {
            #[cfg(target_os = "android")]
            {
                Ok(infr_core::platform::android::collect(
                    infr_core::platform::android::HardwareRequest {
                        model: model_path.as_deref(),
                        gpu_name: gpu_name.as_deref(),
                        integrated,
                        measure_storage,
                    },
                ))
            }
            #[cfg(not(target_os = "android"))]
            {
                let _ = (model_path, gpu_name, integrated, measure_storage);
                Ok(
                    json!({"hardware":{},"collection":{"status":"unsupported","reason":"android_only"}}),
                )
            }
        }
        Request::Resources {} => Ok(json!({"ram_total_bytes":infr_core::hostmem::total_bytes(),
            "ram_available_bytes":infr_core::hostmem::available_bytes(),"process_resident_bytes":infr_core::hostmem::process_resident_bytes()})),
        Request::Devices {} => device_inventory(),
        Request::NewReportIdentity {} => infr_reports::new_identity(),
        Request::App { request } => app::dispatch(request),
        Request::EncodeReport {
            kind: requested,
            payload,
        } => {
            let kind = kind(&requested)?;
            let text = infr_reports::encode_validated(kind, &payload)?;
            Ok(
                json!({"kind":kind.as_str(),"extension":kind.extension(),"text":text,"requires_user_consent_for_upload":true}),
            )
        }
        Request::DecodeReport { text } => {
            let report = submission::decode(&text)?;
            Ok(
                json!({"kind":report.kind.as_str(),"schema":report.schema,"id":report.id,"created_at_utc":report.created_at,"payload":report.payload}),
            )
        }
        Request::SaveReport {
            kind: requested,
            payload,
            data_root,
            cache_root,
        } => {
            let kind = kind(&requested)?;
            // Reject malformed/private data before creating any directories or files.
            infr_reports::encode_validated(kind, &payload)?;
            let paths = RuntimePaths::new(&data_root, &cache_root)?;
            let path = submission::write_new(&paths.reports, kind, &payload)?;
            Ok(json!({"path":path,"requires_user_consent_for_upload":true}))
        }
    }
}

#[no_mangle]
pub extern "C" fn m4a_android_abi_version() -> u32 {
    ABI_VERSION
}

/// Calls must run off the APP UI thread. Buffers are length-delimited UTF-8, not C strings.
/// Returns 0 on success, -1 for a request error, -2 after a caught panic, -3 for invalid buffers.
///
/// # Safety
/// `input` must identify `input_len` readable bytes. `output` must point to a writable buffer
/// initialized to {NULL,0}; release it with `m4a_android_buffer_release` before reuse.
#[no_mangle]
pub unsafe extern "C" fn m4a_android_call(
    input: *const u8,
    input_len: usize,
    output: *mut M4aAndroidBuffer,
) -> i32 {
    if output.is_null() {
        return -3;
    }
    let out = unsafe { &mut *output };
    if !out.data.is_null()
        || out.len != 0
        || input.is_null()
        || input_len == 0
        || input_len > MAX_REQUEST_BYTES
    {
        return -3;
    }
    let bytes = unsafe { std::slice::from_raw_parts(input, input_len) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(bytes)));
    let (status, response) = match result {
        Ok(Ok(value)) => (0, json!({"ok":true,"result":value})),
        Ok(Err(error)) => (
            -1,
            json!({"ok":false,"error":{"code":"invalid_request","message":error.to_string().chars().take(512).collect::<String>()}}),
        ),
        Err(_) => (-2, json!({"ok":false,"error":{"code":"internal_error"}})),
    };
    match serde_json::to_vec(&response) {
        Ok(buffer) => {
            let mut buffer = buffer.into_boxed_slice();
            out.len = buffer.len();
            out.data = buffer.as_mut_ptr();
            std::mem::forget(buffer);
            status
        }
        Err(_) => -2,
    }
}

/// # Safety
/// `output` must be null or a buffer previously returned by `m4a_android_call`, not modified
/// or freed elsewhere. Releasing the same cleared struct again is harmless.
#[no_mangle]
pub unsafe extern "C" fn m4a_android_buffer_release(output: *mut M4aAndroidBuffer) {
    if output.is_null() {
        return;
    }
    let output = unsafe { &mut *output };
    if !output.data.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(output.data, output.len);
        drop(unsafe { Box::from_raw(slice) });
    }
    output.data = std::ptr::null_mut();
    output.len = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_reports_errors_and_releases_results_without_exiting() {
        for request in [
            br#"{"operation":"version"}"#.as_slice(),
            b"invalid",
            br#"{"operation":"unknown"}"#,
        ] {
            let mut out = M4aAndroidBuffer {
                data: std::ptr::null_mut(),
                len: 0,
            };
            let status = unsafe { m4a_android_call(request.as_ptr(), request.len(), &mut out) };
            let value: Value =
                serde_json::from_slice(unsafe { std::slice::from_raw_parts(out.data, out.len) })
                    .unwrap();
            assert_eq!(value["ok"], status == 0);
            unsafe {
                m4a_android_buffer_release(&mut out);
                m4a_android_buffer_release(&mut out);
            }
            assert!(out.data.is_null());
            assert_eq!(out.len, 0);
        }
    }

    #[test]
    fn duplicate_keys_and_invalid_boundaries_are_rejected() {
        assert!(call(br#"{"operation":"version","operation":"devices"}"#).is_err());
        assert!(call(br#"{"operation":"version","unexpected":1}"#).is_err());
        let mut out = M4aAndroidBuffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(
            unsafe { m4a_android_call(std::ptr::null(), 0, &mut out) },
            -3
        );
        assert_eq!(
            unsafe { m4a_android_call(b"x".as_ptr(), MAX_REQUEST_BYTES + 1, &mut out) },
            -3
        );
    }

    #[test]
    fn native_report_codec_reuses_current_vectors_and_refuses_private_data() {
        let fixtures: Value = serde_json::from_str(include_str!(
            "../../../scripts/fixtures/submission-vectors.json"
        ))
        .unwrap();
        for kind in ["benchmark", "error"] {
            let mut payload = fixtures[kind].clone();
            let request = json!({"operation":"encode_report","kind":kind,"payload":payload});
            let result = call(&serde_json::to_vec(&request).unwrap()).unwrap();
            assert_eq!(result["requires_user_consent_for_upload"], true);
            let decoded = call(
                &serde_json::to_vec(&json!({"operation":"decode_report","text":result["text"]}))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(decoded["payload"], payload);
            payload["serial_number"] = json!("must-not-publish");
            assert!(call(
                &serde_json::to_vec(
                    &json!({"operation":"encode_report","kind":kind,"payload":payload})
                )
                .unwrap()
            )
            .is_err());
        }
    }

    #[test]
    fn app_directories_and_report_ids_are_reusable_without_overwriting() {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        let cache = root.path().join("cache");
        let result = call(
            &serde_json::to_vec(
                &json!({"operation":"prepare_paths","data_root":data,"cache_root":cache}),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(std::path::Path::new(result["reports"].as_str().unwrap()).is_dir());
        let one = call(br#"{"operation":"new_report_identity"}"#).unwrap();
        let two = call(br#"{"operation":"new_report_identity"}"#).unwrap();
        assert_ne!(one["id"], two["id"]);
    }
}
