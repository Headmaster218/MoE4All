use infr_core::{
    fixed_runtime::*, Backend, Bindings, Buffer, BufferUsage, Capabilities, DType, Graph,
    GraphPlan, Op, Plan, Result, TensorDesc,
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

struct Counted {
    cpu: infr_cpu::CpuBackend,
    calls: Arc<AtomicUsize>,
    fail: bool,
}
impl Backend for Counted {
    fn name(&self) -> &str {
        "counted CPU"
    }
    fn capabilities(&self) -> Capabilities {
        self.cpu.capabilities()
    }
    fn alloc(&self, n: usize, u: BufferUsage) -> Result<Box<dyn Buffer>> {
        self.cpu.alloc(n, u)
    }
    fn upload(&self, b: &dyn Buffer, x: &[u8]) -> Result<()> {
        self.cpu.upload(b, x)
    }
    fn download(&self, b: &dyn Buffer, x: &mut [u8]) -> Result<()> {
        self.cpu.download(b, x)
    }
    fn compile(&self, g: &Graph) -> Result<Box<dyn Plan>> {
        Ok(GraphPlan::boxed(g))
    }
    fn execute(&self, p: &dyn Plan, b: &Bindings) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            return Err(infr_core::Error::backend("deliberate failure"));
        }
        self.cpu.execute(p, b)
    }
    fn sync(&self) -> Result<()> {
        self.cpu.sync()
    }
}
fn device(name: &str, fail: bool) -> (ExecutionDevice, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    (
        ExecutionDevice {
            identity: DeviceIdentity {
                backend: "test".into(),
                instance: name.into(),
                physical: name.into(),
                memory_domain: "shared-ddr".into(),
            },
            backend: Arc::new(Counted {
                cpu: infr_cpu::CpuBackend::new_with(Arc::new(infr_core::config::Config::default())),
                calls: calls.clone(),
                fail,
            }),
        },
        calls,
    )
}
fn graph() -> (Graph, infr_core::TensorId, infr_core::TensorId) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 2], DType::F32));
    let y = g.output(TensorDesc::new(vec![1, 2], DType::F32));
    g.push(Op::Add {
        a: x,
        b: x,
        dst: y,
        n: 2,
    });
    (g, x, y)
}
fn chain(
    fail: bool,
) -> (
    FixedRuntime,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    infr_core::TensorId,
    infr_core::TensorId,
) {
    let (a, ca) = device("a", false);
    let (b, cb) = device("b", fail);
    let (g, x, y) = graph();
    let r = FixedRuntime::prepare(
        vec![a, b],
        vec![
            SegmentSpec {
                device: 0,
                graph: g.clone(),
            },
            SegmentSpec {
                device: 1,
                graph: g.clone(),
            },
            SegmentSpec {
                device: 0,
                graph: g,
            },
        ],
        vec![
            Boundary {
                producer: 0,
                output: y,
                consumer: 1,
                input: x,
            },
            Boundary {
                producer: 1,
                output: y,
                consumer: 2,
                input: x,
            },
        ],
    )
    .unwrap();
    (r, ca, cb, x, y)
}
#[test]
fn repeated_device_and_shared_domain_are_not_counted_per_stage() {
    let (mut r, a, b, x, y) = chain(false);
    assert_eq!(r.device_count(), 2);
    assert_eq!(r.memory_domain_count(), 1);
    assert_eq!(r.staging_bytes(), 16);
    let mut out = [0f32; 2];
    assert!(r
        .download(2, y, bytemuck::cast_slice_mut(&mut out))
        .is_err());
    for i in 1..5 {
        r.upload(0, x, bytemuck::cast_slice(&[i as f32, 2.]))
            .unwrap();
        r.execute().unwrap();
        r.download(2, y, bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        assert_eq!(out, [i as f32 * 8., 16.]);
    }
    assert_eq!(a.load(Ordering::Relaxed), 8);
    assert_eq!(b.load(Ordering::Relaxed), 4);
}
#[test]
fn missing_inputs_fail_before_any_compute() {
    let (mut r, a, b, _, _) = chain(false);
    assert!(r.execute().is_err());
    assert_eq!(a.load(Ordering::Relaxed) + b.load(Ordering::Relaxed), 0);
}
#[test]
fn execution_failure_poisoned_without_replay_or_backend_fallback() {
    let (mut r, a, b, x, y) = chain(true);
    r.upload(0, x, bytemuck::cast_slice(&[1f32, 2.])).unwrap();
    assert!(r.execute().is_err());
    assert!(r.execute().is_err());
    assert_eq!(a.load(Ordering::Relaxed), 1);
    assert_eq!(b.load(Ordering::Relaxed), 1);
    assert!(r.download(2, y, &mut [0; 8]).is_err());
}
#[test]
fn cancel_before_execution_is_retryable_but_partial_work_is_not() {
    let (mut r, a, _, x, _) = chain(false);
    r.upload(0, x, bytemuck::cast_slice(&[1f32, 2.])).unwrap();
    assert!(r.execute_until(|| true).is_err());
    assert_eq!(a.load(Ordering::Relaxed), 0);
    r.execute().unwrap();
    let mut checks = 0;
    assert!(r
        .execute_until(|| {
            checks += 1;
            checks == 3
        })
        .is_err());
    assert!(r.execute().is_err());
}
#[test]
fn backward_edges_and_duplicate_physical_registration_are_rejected() {
    let (a, _) = device("a", false);
    let (g, x, y) = graph();
    assert!(FixedRuntime::prepare(
        vec![a],
        vec![SegmentSpec {
            device: 0,
            graph: g.clone()
        }],
        vec![Boundary {
            producer: 0,
            output: y,
            consumer: 0,
            input: x
        }]
    )
    .is_err());
    let (a, _) = device("a", false);
    let (b, _) = device("a", false);
    assert!(FixedRuntime::prepare(
        vec![a, b],
        vec![SegmentSpec {
            device: 0,
            graph: g
        }],
        vec![]
    )
    .is_err());
}
#[test]
fn missing_npu_runtime_is_an_error_not_a_cpu_backend() {
    assert!(
        infr_hexagon::HexagonBackend::open(std::path::Path::new("missing-hexagon-runtime"), 0)
            .is_err()
    );
}

#[test]
fn same_device_readonly_boundary_reuses_storage() {
    let (a, _) = device("a", false);
    let (g, x, y) = graph();
    let mut r = FixedRuntime::prepare(
        vec![a],
        vec![
            SegmentSpec {
                device: 0,
                graph: g.clone(),
            },
            SegmentSpec {
                device: 0,
                graph: g.clone(),
            },
        ],
        vec![Boundary {
            producer: 0,
            output: y,
            consumer: 1,
            input: x,
        }],
    )
    .unwrap();
    assert_eq!(r.staging_bytes(), 0);
    r.upload(0, x, bytemuck::cast_slice(&[1f32, 2.])).unwrap();
    r.execute().unwrap();
    let mut out = [0f32; 2];
    r.download(1, y, bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    assert_eq!(out, [4., 8.]);
    let (a, _) = device("a", false);
    let mut mutable = g.clone();
    mutable.ops.insert(
        0,
        Op::Add {
            a: x,
            b: x,
            dst: x,
            n: 2,
        },
    );
    let r = FixedRuntime::prepare(
        vec![a],
        vec![
            SegmentSpec {
                device: 0,
                graph: g,
            },
            SegmentSpec {
                device: 0,
                graph: mutable,
            },
        ],
        vec![Boundary {
            producer: 0,
            output: y,
            consumer: 1,
            input: x,
        }],
    )
    .unwrap();
    assert_eq!(r.staging_bytes(), 8);
}
