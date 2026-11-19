//! Dependency-free Android hardware collection, including from an embedded APP process.
//! Only public, allowlisted properties are read. Collection never creates a Vulkan device.
use serde_json::{json, Map, Value};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const TEXT_LIMIT: u64 = 64 * 1024;
const READ_LIMIT: usize = 32 * 1024 * 1024;
static STORAGE_ACTIVE: AtomicBool = AtomicBool::new(false);

pub struct HardwareRequest<'a> {
    pub model: Option<&'a Path>,
    pub gpu_name: Option<&'a str>,
    pub integrated: bool,
    pub measure_storage: bool,
}

fn text(path: &Path) -> Option<String> {
    let mut bytes = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(TEXT_LIMIT)
        .read_to_string(&mut bytes)
        .ok()?;
    Some(bytes)
}

fn record(probes: &mut Map<String, Value>, key: &str, status: &str, reason: &str, source: &str) {
    probes.insert(
        key.into(),
        json!({"status":status,"reason":reason,"source":source}),
    );
}

#[cfg(target_os = "android")]
fn property(name: &str) -> Option<String> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut bytes = [0 as libc::c_char; 92];
    // Android's public system-property API writes at most PROP_VALUE_MAX bytes.
    let length = unsafe { libc::__system_property_get(name.as_ptr(), bytes.as_mut_ptr()) };
    if length <= 0 || length as usize >= bytes.len() {
        return None;
    }
    // The API guarantees a NUL-terminated value. CStr handles either c_char signedness.
    unsafe { std::ffi::CStr::from_ptr(bytes.as_ptr()) }
        .to_str()
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
}

#[cfg(not(target_os = "android"))]
fn property(_: &str) -> Option<String> {
    None
}

pub fn cpu_name() -> Option<String> {
    property("ro.soc.model").or_else(|| {
        text(Path::new("/proc/cpuinfo"))
            .as_deref()
            .and_then(cpu_label)
    })
}

/// Run outside inference timing and off the APP UI thread. A slow storage read has one
/// process-wide worker at most; its timeout cannot create an unbounded set of blocked threads.
pub fn collect(request: HardwareRequest<'_>) -> Value {
    collect_with_properties(request, property)
}

fn collect_with_properties(
    request: HardwareRequest<'_>,
    get: impl Fn(&str) -> Option<String>,
) -> Value {
    let mut probes = Map::new();
    let soc = get("ro.soc.model");
    let cpuinfo = text(Path::new("/proc/cpuinfo"));
    let cpu_name = soc
        .clone()
        .or_else(|| cpuinfo.as_deref().and_then(cpu_label));
    record(
        &mut probes,
        "cpu.name",
        if cpu_name.is_some() {
            "ok"
        } else {
            "unavailable"
        },
        if soc.is_some() {
            "soc_model"
        } else {
            "cpuinfo_label"
        },
        "android_public_properties_or_proc",
    );
    let total = crate::hostmem::total_bytes();
    let available = crate::hostmem::available_bytes();
    record(
        &mut probes,
        "ram.total_bytes",
        if total.is_some() { "ok" } else { "unavailable" },
        "physical_ram",
        "proc_meminfo",
    );
    record(
        &mut probes,
        "ram.memory_generation",
        "unavailable",
        "not_exposed_by_public_android_api",
        "android_public_api",
    );
    let bus_status = if request.integrated || request.gpu_name.is_none() {
        "not_applicable"
    } else {
        "unavailable"
    };
    record(
        &mut probes,
        "gpu.pcie",
        bus_status,
        "android_device_bus",
        "vulkan_device_identity",
    );
    record(
        &mut probes,
        "gpu.h2d",
        bus_status,
        "android_device_bus",
        "vulkan_device_identity",
    );
    let (storage, storage_status) = match request.model {
        Some(path) if request.measure_storage => {
            storage_with_timeout(path, Duration::from_millis(1200))
        }
        Some(_) => (Value::Null, "skipped"),
        None => (Value::Null, "not_applicable"),
    };
    record(
        &mut probes,
        "model_storage.read_probe",
        storage_status,
        match storage_status {
            "ok" => "buffered_read_cache_state_unknown",
            "timeout" => "bounded_read_timeout",
            "busy" => "another_read_probe_is_active",
            _ => "model_read_not_available",
        },
        "rust_read_only_file",
    );
    record(
        &mut probes,
        "model_storage.interface",
        "unavailable",
        "storage_topology_may_be_sandboxed",
        "android_public_api",
    );
    json!({
        "schema_version":1,
        "hardware":{
            "os":"android", "architecture":std::env::consts::ARCH,
            "cpu":{"name":cpu_name,"logical_threads":std::thread::available_parallelism().ok().map(|n|n.get())},
            "ram":{"total_bytes":total,"available_bytes":available,"memory_generation":null,"modules":[],"unified_memory":true},
            "gpu":request.gpu_name.map(|name|json!({"name":name,"type":if request.integrated {"integrated"} else {"unknown"},"unified_memory":request.integrated,"pcie_generation":null,"pcie_width":null})),
            "model_storage":storage,
            "android":{"manufacturer":get("ro.product.manufacturer"),"model":get("ro.product.model"),
                "soc":soc,"release":get("ro.build.version.release"),"api_level":get("ro.build.version.sdk").and_then(|v|v.parse::<u32>().ok())}
        },
        "collection":{"platform":"android","phase":"outside_benchmark_measurement","probes":probes}
    })
}

fn cpu_label(info: &str) -> Option<String> {
    ["model name", "Hardware", "Processor"]
        .iter()
        .find_map(|key| {
            info.lines().find_map(|line| {
                let (label, value) = line.split_once(':')?;
                (label.trim() == *key && !value.trim().is_empty()).then(|| value.trim().to_string())
            })
        })
}

struct ReadPermit;
impl Drop for ReadPermit {
    fn drop(&mut self) {
        STORAGE_ACTIVE.store(false, Ordering::Release);
    }
}

fn storage_with_timeout(path: &Path, timeout: Duration) -> (Value, &'static str) {
    if STORAGE_ACTIVE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return (Value::Null, "busy");
    }
    let permit = ReadPermit;
    let path = path.to_path_buf();
    let (send, receive) = mpsc::sync_channel(1);
    if std::thread::Builder::new()
        .name("m4a-android-storage".into())
        .spawn(move || {
            let _permit = permit;
            let result = read_storage(&path);
            let _ = send.send(result);
        })
        .is_err()
    {
        return (Value::Null, "unavailable");
    }
    match receive.recv_timeout(timeout) {
        Ok(Ok(value)) => (value, "ok"),
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            (Value::Null, "permission_denied")
        }
        Ok(Err(_)) => (Value::Null, "unavailable"),
        Err(_) => (Value::Null, "timeout"),
    }
}

fn sample(file: &mut std::fs::File, size: u64, random: bool) -> std::io::Result<Value> {
    let mut buffer = [0u8; 64 * 1024];
    let start = Instant::now();
    let limit = if random { READ_LIMIT / 4 } else { READ_LIMIT };
    let mut count = 0usize;
    let mut calls = 0u64;
    let mut seed = size ^ 0x9e3779b97f4a7c15;
    while count < limit && start.elapsed() < Duration::from_millis(400) {
        if random {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let slots = size.saturating_sub(buffer.len() as u64) / 4096 + 1;
            file.seek(SeekFrom::Start((seed % slots) * 4096))?;
        }
        let n = file.read(&mut buffer[..(limit - count).min(64 * 1024)])?;
        if n == 0 {
            break;
        }
        count += n;
        calls += 1;
    }
    if count == 0 {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    let seconds = start.elapsed().as_secs_f64().max(f64::EPSILON);
    Ok(json!({"bytes":count,"seconds":seconds,"operations":calls,
        "mib_per_second":count as f64 / 1048576.0 / seconds,"iops":calls as f64 / seconds}))
}

fn read_storage(path: &Path) -> std::io::Result<Value> {
    let mut file = crate::model_file::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let sequential = sample(&mut file, metadata.len(), false)?;
    let random = sample(&mut file, metadata.len(), true)?;
    Ok(json!({"filesystem":null,"interface":null,"model":null,
        "read_probe":{"mode":"buffered_read_only_outside_measurement","target_seconds_per_probe":0.4,
        "max_bytes_per_probe":READ_LIMIT,"sampled_file_bytes":metadata.len(),"sequential":sequential,
        "random_64k":random,"cache_disposition":"unknown","physical_disk_read_bytes":null,"physical_read_fraction":null}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_public_properties_do_not_infer_ram_or_pcie() {
        let queried = std::cell::RefCell::new(Vec::new());
        let result = collect_with_properties(
            HardwareRequest {
                model: None,
                gpu_name: Some("Adreno test"),
                integrated: true,
                measure_storage: false,
            },
            |key| {
                queried.borrow_mut().push(key.to_owned());
                match key {
                    "ro.soc.model" => Some("SM8650".into()),
                    "ro.build.version.sdk" => Some("36".into()),
                    _ => None,
                }
            },
        );
        assert_eq!(result["hardware"]["cpu"]["name"], "SM8650");
        assert_eq!(result["hardware"]["android"]["api_level"], 36);
        assert!(result["hardware"]["ram"]["memory_generation"].is_null());
        assert!(result["hardware"]["gpu"]["pcie_width"].is_null());
        assert_eq!(
            result["collection"]["probes"]["gpu.pcie"]["status"],
            "not_applicable"
        );
        assert!(queried
            .into_inner()
            .iter()
            .all(|k| !k.contains("serial") && !k.contains("fingerprint")));
        assert_eq!(
            cpu_label("processor: 0\nHardware : ARM SoC\n"),
            Some("ARM SoC".into())
        );
        assert_eq!(cpu_label("processor : 0\n"), None);
    }

    #[test]
    fn model_storage_sampling_is_read_only_and_matches_the_existing_report_shape() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model space.gguf");
        let bytes = vec![0x5a; 1024 * 1024];
        std::fs::write(&path, &bytes).unwrap();
        let value = read_storage(&path).unwrap();
        assert!(
            value["read_probe"]["sequential"]["mib_per_second"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert!(
            value["read_probe"]["random_64k"]["bytes"].as_u64().unwrap() <= (READ_LIMIT / 4) as u64
        );
        assert_eq!(value["read_probe"]["cache_disposition"], "unknown");
        assert_eq!(std::fs::read(path).unwrap(), bytes);
    }

    #[test]
    fn missing_or_nonregular_inputs_are_nonfatal() {
        let temp = tempfile::tempdir().unwrap();
        assert!(read_storage(temp.path()).is_err());
        assert!(read_storage(&temp.path().join("missing")).is_err());
    }
}
