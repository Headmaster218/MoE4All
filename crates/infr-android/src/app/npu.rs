//! Optional native HTP runtime. A missing OEM FastRPC library is a diagnostic,
//! never a reason to execute an NPU-assigned graph on another backend.
use super::*;
static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
pub(super) fn initialize(request: &Value) -> Result<()> {
    if let Some(dir) = request["native_library_dir"].as_str() {
        let path = PathBuf::from(dir);
        ensure!(
            path.is_absolute() && path.is_dir(),
            "invalid native library directory"
        );
        if let Some(old) = DIRECTORY.get() {
            ensure!(
                *old == path,
                "NPU runtime directory cannot change in an initialized process"
            );
        } else {
            let _ = DIRECTORY.set(path);
        }
    }
    Ok(())
}
pub(super) fn open(index: usize) -> Result<infr_hexagon::PersistentHexagonBackend> {
    let dir = DIRECTORY
        .get()
        .context("NPU native runtime is not packaged or initialized")?;
    infr_hexagon::PersistentHexagonBackend::open(dir, index).map_err(anyhow::Error::from)
}
pub(super) fn diagnostics(smoke: bool) -> Value {
    let files = DIRECTORY
        .get()
        .map(|p| {
            ["libggml-base.so", "libggml-hexagon.so"]
                .map(|name| json!({"name":name,"present":p.join(name).is_file()}))
        })
        .unwrap_or_else(|| {
            [
                json!({"name":"libggml-base.so","present":false}),
                json!({"name":"libggml-hexagon.so","present":false}),
            ]
        });
    if !smoke {
        let discovery = DIRECTORY
            .get()
            .context("NPU native runtime is not packaged")
            .and_then(|dir| {
                infr_hexagon::HexagonBackend::discover(dir).map_err(anyhow::Error::from)
            });
        return match discovery {
            Ok((names, commit)) => {
                let devices=names.iter().enumerate().map(|(index,name)|json!({"value":format!("NPU{index}"),"label":format!("{name} · Qualcomm NPU")})).collect::<Vec<_>>();
                json!({"backend":"hexagon","available":!devices.is_empty(),"devices":devices,"device":names.first(),"runtime_commit":commit,"files":files,"session_opened":false})
            }
            Err(error) => {
                json!({"backend":"hexagon","available":false,"devices":[],"files":files,"error":format!("{error:#}"),"session_opened":false})
            }
        };
    }
    match open(0) {
        Ok(be) => {
            let operator_test = if smoke {
                match be.qualify() {
                    Ok(error) => json!({"passed":true,"max_abs_error":error}),
                    Err(error) => json!({"passed":false,"error":format!("{error:#}")}),
                }
            } else {
                Value::Null
            };
            json!({"backend":"hexagon","available":true,"device":be.device_name(),"runtime_commit":be.runtime_commit(),"files":files,"devices":[{"value":"NPU0","label":format!("{} · Qualcomm NPU",be.device_name())}],"operator_test":operator_test,"full_model_verified":false,"placement":"fixed","runtime_cpu_fallback":false})
        }
        Err(e) => {
            json!({"backend":"hexagon","available":false,"devices":[],"files":files,"error":format!("{e:#}"),"hint":"Check Qualcomm v73/v75 DSP firmware, optional libcdsprpc.so access, and App FastRPC permissions. Vulkan and CPU remain separately selectable."})
        }
    }
}
