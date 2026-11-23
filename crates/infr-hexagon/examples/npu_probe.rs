//! Real-engine RMSNorm -> complete FFN -> residual-add qualification. The middle
//! segment is explicitly assigned at initialization; the outer device is reused.
use infr_core::{
    fixed_runtime::{Boundary, DeviceIdentity, ExecutionDevice, FixedRuntime, SegmentSpec},
    Activation, AttnMask, Backend, Bindings, BufferUsage, DType, Graph, Op, TensorDesc, TensorId,
    WeightSource,
};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

fn desc(rows: usize, width: usize) -> TensorDesc {
    TensorDesc::new(vec![rows, width], DType::F32)
}
fn identity(backend: &str, physical: &str) -> DeviceIdentity {
    DeviceIdentity {
        backend: backend.into(),
        instance: physical.into(),
        physical: physical.into(),
        memory_domain: "soc-system-ddr".into(),
    }
}
struct Weights {
    hidden: usize,
    ff: usize,
    types: [DType; 3],
    bytes: [Vec<u8>; 3],
}
fn weights(model: Option<&Path>, layer: usize) -> Result<Weights, Box<dyn std::error::Error>> {
    if let Some(model) = model {
        let g = infr_gguf::Gguf::open(model)?;
        let names = ["ffn_gate", "ffn_up", "ffn_down"].map(|n| format!("blk.{layer}.{n}.weight"));
        let ts = names
            .iter()
            .map(|n| {
                g.tensors()
                    .iter()
                    .find(|t| &t.name == n)
                    .ok_or_else(|| format!("missing dense FFN tensor {n}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // GGUF dimensions are inner-first; engine TensorDesc is row-major outer-first.
        if ts.iter().any(|t| t.shape.len() != 2)
            || ts[0].shape != ts[1].shape
            || ts[2].shape != [ts[0].shape[1], ts[0].shape[0]]
        {
            return Err("FFN weight geometry mismatch".into());
        }
        if ts
            .iter()
            .try_fold(0usize, |n, t| n.checked_add(t.nbytes))
            .is_none_or(|n| n > 256 << 20)
        {
            return Err(
                "probe limits source FFN weights to 256 MiB; choose a smaller dense model".into(),
            );
        }
        return Ok(Weights {
            hidden: ts[0].shape[0],
            ff: ts[0].shape[1],
            types: [ts[0].dtype, ts[1].dtype, ts[2].dtype],
            bytes: [
                g.tensor_bytes(&names[0])?.to_vec(),
                g.tensor_bytes(&names[1])?.to_vec(),
                g.tensor_bytes(&names[2])?.to_vec(),
            ],
        });
    }
    let hidden = 256;
    let ff = 512;
    let bytes = std::array::from_fn(|j| {
        (0..hidden * ff)
            .flat_map(|i| {
                half::f16::from_f32((((i * 17 + j * 31) % 97) as f32 - 48.) / 512.)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect()
    });
    Ok(Weights {
        hidden,
        ff,
        types: [DType::F16; 3],
        bytes,
    })
}
struct Fixture {
    runtime: FixedRuntime,
    input: TensorId,
    output: TensorId,
}
fn fixture(
    outer: Arc<dyn Backend>,
    middle: Option<Arc<dyn Backend>>,
    rows: usize,
    w: &Weights,
) -> infr_core::Result<Fixture> {
    let mut pre = Graph::new();
    let x = pre.input(desc(rows, w.hidden));
    let gamma = pre.weight(TensorDesc::new(vec![w.hidden], DType::F32));
    let normalized = pre.output(desc(rows, w.hidden));
    let residual = pre.output(desc(rows, w.hidden));
    pre.push(Op::RmsNorm {
        x,
        weight: gamma,
        dst: normalized,
        rows: rows as u32,
        dim: w.hidden as u32,
        eps: 1e-6,
    });
    pre.push(Op::Copy {
        src: x,
        dst: residual,
        n: (rows * w.hidden) as u32,
        src_off: 0,
        dst_off: 0,
    });
    let mut ffn = Graph::new();
    let fx = ffn.input(desc(rows, w.hidden));
    let wg = ffn.weight(TensorDesc::new(vec![w.ff, w.hidden], w.types[0]));
    let wu = ffn.weight(TensorDesc::new(vec![w.ff, w.hidden], w.types[1]));
    let wd = ffn.weight(TensorDesc::new(vec![w.hidden, w.ff], w.types[2]));
    let gate = ffn.internal(desc(rows, w.ff));
    let up = ffn.internal(desc(rows, w.ff));
    let act = ffn.internal(desc(rows, w.ff));
    let fy = ffn.output(desc(rows, w.hidden));
    for (weight, dst) in [(wg, gate), (wu, up)] {
        ffn.push(Op::Linear {
            x: fx,
            weight,
            dst,
            m: rows as u32,
            in_f: w.hidden as u32,
            out_f: w.ff as u32,
            w_off: 0,
        });
    }
    ffn.push(Op::GatedAct {
        gate,
        up,
        dst: act,
        rows: rows as u32,
        nff: w.ff as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    ffn.push(Op::Linear {
        x: act,
        weight: wd,
        dst: fy,
        m: rows as u32,
        in_f: w.ff as u32,
        out_f: w.hidden as u32,
        w_off: 0,
    });
    let mut post = Graph::new();
    let px = post.input(desc(rows, w.hidden));
    let skip = post.input(desc(rows, w.hidden));
    let y = post.output(desc(rows, w.hidden));
    post.push(Op::Add {
        a: px,
        b: skip,
        dst: y,
        n: (rows * w.hidden) as u32,
    });
    let mut devices = vec![ExecutionDevice {
        identity: identity("outer", "outer:0"),
        backend: outer,
    }];
    let mid = if let Some(b) = middle {
        devices.push(ExecutionDevice {
            identity: identity("hexagon", "htp:0"),
            backend: b,
        });
        1
    } else {
        0
    };
    let mut runtime = FixedRuntime::prepare(
        devices,
        vec![
            SegmentSpec {
                device: 0,
                graph: pre,
            },
            SegmentSpec {
                device: mid,
                graph: ffn,
            },
            SegmentSpec {
                device: 0,
                graph: post,
            },
        ],
        vec![
            Boundary {
                producer: 0,
                output: normalized,
                consumer: 1,
                input: fx,
            },
            Boundary {
                producer: 1,
                output: fy,
                consumer: 2,
                input: px,
            },
            Boundary {
                producer: 0,
                output: residual,
                consumer: 2,
                input: skip,
            },
        ],
    )?;
    runtime.upload(0, gamma, bytemuck::cast_slice(&vec![1f32; w.hidden]))?;
    for (id, data) in [wg, wu, wd].into_iter().zip(&w.bytes) {
        runtime.upload(1, id, data)?;
    }
    Ok(Fixture {
        runtime,
        input: x,
        output: y,
    })
}
fn option(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn attention_stability(
    dir: &Path,
    rows: usize,
    kv: usize,
    repeat: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if kv < rows || kv > 4096 {
        return Err("attention KV must cover rows and be at most 4096".into());
    }
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new([rows, 2048], DType::F32));
    let k = g.input(TensorDesc::new([kv, 512], DType::F16));
    let v = g.input(TensorDesc::new([kv, 512], DType::F16));
    let y = g.output(TensorDesc::new([rows, 2048], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: v,
        dst: y,
        rows: rows as u32,
        kv_len: kv as u32,
        n_head: 8,
        n_kv: 2,
        head_dim: 256,
        scale: 1. / 16.,
        mask: AttnMask::Causal,
        pos: (kv - rows) as u32,
        sinks: None,
    });
    let inputs: Vec<(TensorId, Vec<u8>)> = [q, k, v]
        .into_iter()
        .enumerate()
        .map(|(j, id)| {
            let data =
                (0..g.desc(id).numel()).map(|i| ((i * 17 + j * 13) % 113) as f32 / 113. - 0.5);
            let bytes = if id == q {
                data.flat_map(f32::to_le_bytes).collect()
            } else {
                data.flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                    .collect()
            };
            (id, bytes)
        })
        .collect();
    let cpu = infr_cpu::CpuBackend::new_with(Arc::new(infr_core::config::Config::default()));
    let native = infr_hexagon::PersistentHexagonBackend::open(dir, 0)?;
    native.qualify()?;
    let mut expected = Vec::new();
    for (name, be, runs) in [
        ("cpu", &cpu as &dyn Backend, 1),
        ("hexagon", &native as &dyn Backend, repeat),
    ] {
        let buffers = g
            .tensors
            .iter()
            .map(|t| {
                be.alloc(
                    t.desc.dtype.dense_bytes(t.desc.numel()).unwrap(),
                    BufferUsage::Activations,
                )
            })
            .collect::<infr_core::Result<Vec<_>>>()?;
        let mut bindings = Bindings::new();
        for (i, b) in buffers.iter().enumerate() {
            bindings.bind(TensorId(i as u32), b.as_ref());
        }
        for (id, data) in &inputs {
            be.upload(buffers[id.0 as usize].as_ref(), data)?;
        }
        let plan = be.compile(&g)?;
        let mut first = None::<Vec<f32>>;
        for iteration in 0..runs {
            let start = Instant::now();
            be.execute(plan.as_ref(), &bindings)?;
            be.sync()?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let mut output = vec![0f32; rows * 2048];
            be.download(
                buffers[y.0 as usize].as_ref(),
                bytemuck::cast_slice_mut(&mut output),
            )?;
            if name == "cpu" {
                expected = output.clone();
            }
            let baseline = first.get_or_insert_with(|| output.clone());
            let drift = output
                .iter()
                .zip(baseline.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let error = output
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let changed = output
                .iter()
                .zip(baseline.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let signature = bytemuck::cast_slice::<f32, u8>(&output)
                .iter()
                .fold(0xcbf29ce484222325u64, |h, &v| {
                    (h ^ v as u64).wrapping_mul(0x100000001b3)
                });
            println!("attention backend={name} rows={rows} kv={kv} iteration={iteration} max_error={error:.9} max_drift={drift:.9} changed={changed} signature={signature:016x} ms={ms:.6}");
            if output.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite attention output".into());
            }
        }
    }
    Ok(())
}
fn bias_stability(
    dir: &Path,
    rows: usize,
    width: usize,
    repeat: usize,
    internal: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if width == 0 || width > 4096 {
        return Err("bias width must be 1..4096".into());
    }
    let native = infr_hexagon::PersistentHexagonBackend::open(dir, 0)?;
    native.qualify()?;
    let mut g = Graph::new();
    let x = g.input(desc(rows, width));
    let bias = g.weight(TensorDesc::new([width], DType::F32));
    let y = g.output(desc(rows, width));
    let value = if internal {
        let value = g.internal(desc(rows, width));
        g.push(Op::Scale {
            x,
            dst: value,
            s: 1.,
            n: (rows * width) as u32,
        });
        value
    } else {
        x
    };
    g.push(Op::AddBias {
        x: value,
        bias,
        dst: y,
        rows: rows as u32,
        n: width as u32,
    });
    let buffers = g
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| {
            native.alloc(
                t.desc.numel() * 4,
                if i == bias.0 as usize {
                    BufferUsage::Weights
                } else {
                    BufferUsage::Activations
                },
            )
        })
        .collect::<infr_core::Result<Vec<_>>>()?;
    let mut bindings = Bindings::new();
    for (i, b) in buffers.iter().enumerate() {
        bindings.bind(TensorId(i as u32), b.as_ref());
    }
    // Binary fractions keep the CPU oracle independent of reduction order.
    // Pre-v79 HVX QFloat still has different rounding; test its error bound and
    // repeated bit patterns separately instead of demanding IEEE equality.
    let input: Vec<f32> = (0..rows * width)
        .map(|i| ((i * 7 % 101) as f32 - 50.) / 16.)
        .collect();
    let bias_data: Vec<f32> = (0..width)
        .map(|i| ((i * 13 % 43) as f32 - 21.) / 32.)
        .collect();
    let expected: Vec<f32> = input
        .iter()
        .enumerate()
        .map(|(i, v)| v + bias_data[i % width])
        .collect();
    native.upload(buffers[x.0 as usize].as_ref(), bytemuck::cast_slice(&input))?;
    native.upload(
        buffers[bias.0 as usize].as_ref(),
        bytemuck::cast_slice(&bias_data),
    )?;
    let plan = native.compile(&g)?;
    let mut first = None::<Vec<f32>>;
    for iteration in 0..repeat {
        native.execute(plan.as_ref(), &bindings)?;
        let mut output = vec![0f32; expected.len()];
        native.download(
            buffers[y.0 as usize].as_ref(),
            bytemuck::cast_slice_mut(&mut output),
        )?;
        let cpu_changed = output
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let baseline = first.get_or_insert_with(|| output.clone());
        let changed = output
            .iter()
            .zip(baseline.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max_error = output
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let signature = bytemuck::cast_slice::<f32, u8>(&output)
            .iter()
            .fold(0xcbf29ce484222325u64, |h, &v| {
                (h ^ v as u64).wrapping_mul(0x100000001b3)
            });
        println!("bias width={width} rows={rows} internal={internal} iteration={iteration} changed={changed} cpu_changed={cpu_changed} max_error={max_error:.9} signature={signature:016x}");
        if changed != 0 || max_error > 1e-5 || output.iter().any(|x| !x.is_finite()) {
            return Err("broadcast bias numeric qualification failed".into());
        }
    }
    Ok(())
}
fn mapping_churn(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // Retain a high mapping slot while introducing a larger workspace. Run with
    // GGML_HEXAGON_VMEM=64m to exercise native mapping reclamation, not just alloc.
    let native = infr_hexagon::PersistentHexagonBackend::open(dir, 0)?;
    native.qualify()?;
    let small = 256 * 1024;
    let large = 4 * 1024 * 1024;
    let mut g = Graph::new();
    let x = g.input(desc(1, small));
    let y = g.output(desc(1, small));
    g.push(Op::Scale {
        x,
        dst: y,
        s: 2.,
        n: small as u32,
    });
    let output = native.alloc(small * 4, BufferUsage::Activations)?;
    let inputs = (0..56)
        .map(|_| native.alloc(small * 4, BufferUsage::Activations))
        .collect::<infr_core::Result<Vec<_>>>()?;
    let plan = native.compile(&g)?;
    for (i, input) in inputs.iter().enumerate() {
        let data = vec![1. + i as f32 / 64.; small];
        native.upload(input.as_ref(), bytemuck::cast_slice(&data))?;
        let mut bindings = Bindings::new();
        bindings.bind(x, input.as_ref());
        bindings.bind(y, output.as_ref());
        native.execute(plan.as_ref(), &bindings)?;
    }
    let mut g = Graph::new();
    let x = g.input(desc(1, small));
    let z = g.input(desc(1, large));
    let y = g.output(desc(1, small));
    let w = g.output(desc(1, large));
    g.push(Op::Scale {
        x,
        dst: y,
        s: 2.,
        n: small as u32,
    });
    g.push(Op::Scale {
        x: z,
        dst: w,
        s: 2.,
        n: large as u32,
    });
    let source = native.alloc(large * 4, BufferUsage::Activations)?;
    let target = native.alloc(large * 4, BufferUsage::Activations)?;
    native.upload(source.as_ref(), bytemuck::cast_slice(&vec![3.25f32; large]))?;
    let plan = native.compile(&g)?;
    for iteration in 0..3 {
        let mut bindings = Bindings::new();
        bindings.bind(x, inputs[55].as_ref());
        bindings.bind(z, source.as_ref());
        bindings.bind(y, output.as_ref());
        bindings.bind(w, target.as_ref());
        native.execute(plan.as_ref(), &bindings)?;
        for (buffer, count, expected) in [
            (output.as_ref(), small, 2. * (1. + 55. / 64.)),
            (target.as_ref(), large, 6.5),
        ] {
            let mut actual = vec![0f32; count];
            native.download(buffer, bytemuck::cast_slice_mut(&mut actual))?;
            if actual
                .iter()
                .any(|v| !v.is_finite() || (*v - expected).abs() > 1e-5)
            {
                return Err("mapping churn corrupted an active allocation".into());
            }
        }
        println!("mapping_churn iteration={iteration} active_buffers_preserved=true");
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.iter().any(|s| s == "--help") {
        println!("npu-probe --mode cpu|hexagon|mixed --runtime-dir DIR [--rows 1] [--repeat 10] [--model GGUF --layer 0] [--vulkan-device 0] [--stable-input true]\nMixed mode: this engine's Vulkan RMSNorm -> native Hexagon complete FFN -> same Vulkan residual. No runtime CPU compute fallback. --model validates an actual model FFN, not text generation. Stable input reports repeated-output drift and computes its CPU oracle once.\nOperator checks: --attention-kv N, or --bias-width N [--bias-internal true]. Bias checks allow bounded QFloat rounding against the CPU oracle and separately require repeatable native results.\nMapping check: GGML_HEXAGON_VMEM=64m npu-probe --runtime-dir DIR --mapping-churn true.");
        return Ok(());
    }
    let allowed = [
        "--mode",
        "--runtime-dir",
        "--rows",
        "--repeat",
        "--model",
        "--layer",
        "--vulkan-device",
        "--stable-input",
        "--attention-kv",
        "--bias-width",
        "--bias-internal",
        "--mapping-churn",
    ];
    let mut seen = std::collections::HashSet::new();
    if !(args.len() - 1).is_multiple_of(2)
        || args[1..]
            .chunks_exact(2)
            .any(|pair| !allowed.contains(&pair[0].as_str()) || !seen.insert(pair[0].as_str()))
    {
        return Err("unknown, duplicate or missing option; use --help".into());
    }
    let mode = option(&args, "--mode").unwrap_or_else(|| "hexagon".into());
    if !["cpu", "hexagon", "mixed"].contains(&mode.as_str()) {
        return Err("unknown mode".into());
    }
    let rows: usize = option(&args, "--rows")
        .unwrap_or_else(|| "1".into())
        .parse()?;
    let repeat: usize = option(&args, "--repeat")
        .unwrap_or_else(|| "10".into())
        .parse()?;
    if rows == 0 || rows > 512 || repeat == 0 || repeat > 10000 {
        return Err("rows must be 1..512, repeat 1..10000".into());
    }
    if let Some(kv) = option(&args, "--attention-kv") {
        if mode != "hexagon" {
            return Err("attention stability requires --mode hexagon".into());
        }
        return attention_stability(
            Path::new(&option(&args, "--runtime-dir").ok_or("--runtime-dir required")?),
            rows,
            kv.parse()?,
            repeat,
        );
    }
    if let Some(enabled) = option(&args, "--mapping-churn") {
        if mode != "hexagon" || enabled != "true" {
            return Err("mapping churn requires --mode hexagon --mapping-churn true".into());
        }
        return mapping_churn(Path::new(
            &option(&args, "--runtime-dir").ok_or("--runtime-dir required")?,
        ));
    }
    if let Some(width) = option(&args, "--bias-width") {
        if mode != "hexagon" {
            return Err("bias stability requires --mode hexagon".into());
        }
        return bias_stability(
            Path::new(&option(&args, "--runtime-dir").ok_or("--runtime-dir required")?),
            rows,
            width.parse()?,
            repeat,
            match option(&args, "--bias-internal").as_deref() {
                None | Some("false") => false,
                Some("true") => true,
                _ => return Err("--bias-internal must be true or false".into()),
            },
        );
    }
    let model = option(&args, "--model").map(PathBuf::from);
    let layer = option(&args, "--layer")
        .unwrap_or_else(|| "0".into())
        .parse()?;
    let w = weights(model.as_deref(), layer)?;
    let stable_input = match option(&args, "--stable-input").as_deref() {
        None | Some("false") => false,
        Some("true") => true,
        _ => return Err("--stable-input must be true or false".into()),
    };
    if rows
        .checked_mul(w.hidden.max(w.ff))
        .is_none_or(|n| n > (16 << 20))
    {
        return Err("probe activation exceeds 64 MiB".into());
    }
    let cpu: Arc<dyn Backend> = Arc::new(infr_cpu::CpuBackend::new_with(Arc::new(
        infr_core::config::Config::default(),
    )));
    let mut reference = fixture(cpu.clone(), None, rows, &w)?;
    let (outer, middle): (Arc<dyn Backend>, Option<Arc<dyn Backend>>) = if mode == "cpu" {
        (cpu.clone(), None)
    } else {
        let dir = option(&args, "--runtime-dir")
            .ok_or("--runtime-dir is required; NPU unavailability is an error")?;
        let h = infr_hexagon::PersistentHexagonBackend::open(Path::new(&dir), 0)?;
        println!(
            "native_npu={} runtime_commit={} fixed_placement=true cpu_compute_fallback=false",
            h.name(),
            h.runtime_commit()
        );
        let h: Arc<dyn Backend> = Arc::new(h);
        if mode == "hexagon" {
            (cpu.clone(), Some(h))
        } else {
            #[cfg(feature = "vulkan")]
            {
                let index = option(&args, "--vulkan-device")
                    .unwrap_or_else(|| "0".into())
                    .parse()?;
                (
                    Arc::new(infr_vulkan::VulkanBackend::new_on_with(
                        index,
                        Arc::new(infr_core::config::Config::default()),
                    )?),
                    Some(h),
                )
            }
            #[cfg(not(feature = "vulkan"))]
            {
                return Err("mixed mode requires building with --features vulkan".into());
            }
        }
    };
    let start = Instant::now();
    let mut candidate = fixture(outer, middle, rows, &w)?;
    println!("prepared_ms={:.3} rows={rows} hidden={} ffn={} devices={} memory_domains={} staging_bytes={}",start.elapsed().as_secs_f64()*1e3,w.hidden,w.ff,candidate.runtime.device_count(),candidate.runtime.memory_domain_count(),candidate.runtime.staging_bytes());
    let mut expected = vec![0f32; rows * w.hidden];
    let mut actual = expected.clone();
    let mut elapsed = 0.;
    let mut first = None::<Vec<f32>>;
    for iteration in 0..repeat {
        let input: Vec<f32> = (0..rows * w.hidden)
            .map(|i| {
                let step = if stable_input { 0 } else { iteration };
                ((i * 7 + step * 13) % 101) as f32 / 50. - 1.
            })
            .collect();
        if !stable_input || iteration == 0 {
            reference
                .runtime
                .upload(0, reference.input, bytemuck::cast_slice(&input))?;
            reference.runtime.execute()?;
            reference.runtime.download(
                2,
                reference.output,
                bytemuck::cast_slice_mut(&mut expected),
            )?;
        }
        candidate
            .runtime
            .upload(0, candidate.input, bytemuck::cast_slice(&input))?;
        let t = Instant::now();
        candidate.runtime.execute()?;
        elapsed += t.elapsed().as_secs_f64();
        candidate
            .runtime
            .download(2, candidate.output, bytemuck::cast_slice_mut(&mut actual))?;
        let mut error = 0f64;
        let mut norm = 0f64;
        let mut max = 0f32;
        for (&a, &b) in actual.iter().zip(&expected) {
            if !a.is_finite() || !b.is_finite() {
                return Err("nonfinite output".into());
            }
            error += ((a - b) as f64).powi(2);
            norm += (b as f64).powi(2);
            max = max.max((a - b).abs());
        }
        let rel = (error / norm.max(1e-20)).sqrt();
        println!("iteration={iteration} max_abs={max:.6} relative_l2={rel:.6}");
        if stable_input {
            let baseline = first.get_or_insert_with(|| actual.clone());
            let changed = actual
                .iter()
                .zip(baseline.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let drift = actual
                .iter()
                .zip(baseline.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let signature = bytemuck::cast_slice::<f32, u8>(&actual)
                .iter()
                .fold(0xcbf29ce484222325u64, |h, &v| {
                    (h ^ v as u64).wrapping_mul(0x100000001b3)
                });
            println!("stability iteration={iteration} changed={changed} max_drift={drift:.9} signature={signature:016x}");
        }
        if rel > 0.03 {
            return Err("numeric qualification failed".into());
        }
    }
    println!("PASS mode={mode} repeat={repeat} avg_segment_chain_ms={:.3}; includes CPU-mediated boundaries; not LLM tok/s",elapsed*1e3/repeat as f64);
    Ok(())
}
