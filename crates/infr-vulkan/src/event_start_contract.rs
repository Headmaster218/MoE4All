//! Distinguish GU-first dispatch order from an intervening SetEvent command.
//! Clock calibration and intrashader diagnostics are separate from formal timing.
use super::*;

#[derive(Clone, Copy, Debug)]
enum Order {
    CopyGu,
    GuCopy,
    GuSetCopy,
    GuSetCopyWait,
}
struct Tape {
    cmd: RecordedCmd,
    _event: Event,
}
impl Tape {
    fn new(
        f: &FullLayer<'_>,
        p: &Plan,
        payload: &Payloads,
        s: &Sync,
        order: Order,
        trace: Option<&Trace>,
    ) -> Self {
        let event = Event::new(f.f.be, true);
        let gu = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.gu(f, p, r);
            } else {
                p.head.gu_activation(f, r, 1);
            }
        };
        let copy = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.copy(f, payload, r, p.groups);
            } else {
                payload.record(f, r, 0, p.groups);
            }
        };
        let down = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.down(f, p, r);
            } else {
                p.down.record(f, r, 1);
            }
        };
        let cmd = record(f.f.be, |r| {
            s.begin(r);
            // Equal replay reset cost for every arm, including controls without Set.
            event_reset_boundary(r);
            event.reset(r);
            event_reset_boundary(r);
            if matches!(order, Order::GuSetCopyWait) {
                gu(r);
                event.signal(r, f.f.act.as_ref());
                r.suppress_sync(true);
                let scope = IndependentScope(r);
                copy(r);
                event.wait(r, f.f.act.as_ref());
                down(r);
                drop(scope);
            } else {
                let scope = r.independent_dispatch_scope();
                if matches!(order, Order::CopyGu) {
                    copy(r);
                    gu(r);
                } else {
                    gu(r);
                    if matches!(order, Order::GuSetCopy) {
                        event.signal(r, f.f.act.as_ref());
                    }
                    copy(r);
                }
                drop(scope);
                r.global_barrier();
                down(r);
            }
            p.tail.record(f, r, &p.down);
            r.global_barrier();
            r.publish_host_reads();
            s.end(r);
        });
        Self { cmd, _event: event }
    }
    fn run(&self, s: &Sync) -> f64 {
        self.cmd.replay().unwrap();
        s.micros()
    }
}

fn interval(be: &VulkanBackend, b: &dyn Buffer, groups: usize) -> (u64, u64) {
    let bytes = fetch(be, b);
    assert!(bytes[bytes.len() - G..].iter().all(|&x| x == 0xa5));
    let ticks: &[u64] = bytemuck::cast_slice(&bytes[..groups * 16]);
    let values: Vec<_> = ticks
        .chunks_exact(2)
        .map(|x| {
            assert!(x[0] > 0 && x[1] >= x[0]);
            (x[0], x[1])
        })
        .collect();
    (
        values.iter().map(|x| x.0).min().unwrap(),
        values.iter().map(|x| x.1).max().unwrap(),
    )
}

fn calibrate(be: &VulkanBackend, s: &Sync) {
    let properties = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    println!(
        "EVENT_CLOCK_DEVICE name={:?} driver={} timestamp_period_ns={}",
        unsafe { std::ffi::CStr::from_ptr(properties.device_name.as_ptr()) },
        properties.driver_version,
        properties.limits.timestamp_period
    );
    let source = std::fs::read(
        std::env::var_os("MOE4ALL_EVENT_CLOCK_SPV").expect("explicit calibration SPV"),
    )
    .unwrap();
    let words: Vec<_> = source
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let k = be.kernel_sg("event_clock_calibration", &words, 1, 4, 32);
    let out = raw(be, 16);
    for target in [5000u32, 20000, 60000, 120000] {
        let cmd = record(be, |r| {
            s.begin(r);
            r.dispatch(
                k,
                &[Recorder::vkb(out.as_ref())],
                1,
                bytemuck::bytes_of(&target),
                1,
            );
            r.publish_host_reads();
            s.end(r);
        });
        for round in 0..11 {
            cmd.replay().unwrap();
            let gpu = s.micros();
            let (start, end) = interval(be, out.as_ref(), 1);
            assert!(end - start >= target as u64);
            if round >= 3 {
                println!(
                    "EVENT_CLOCK target={target} ticks={} gpu_us={gpu}",
                    end - start
                );
            }
        }
    }
}

#[test]
#[ignore = "explicit locked GPU; event start-order ablation only, no models"]
fn event_start_order_ablation() {
    let be = backend();
    assert!(Trace::supported(&be));
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let s = Sync::new(&be);
    calibrate(&be, &s);
    for (fmt, name, ne, ff, dt, rows) in [
        ("q5k", "35b_q5k", 2048, 512, [DType::Q5K; 3], 1),
        (
            "iq2s",
            "flash_iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            1,
        ),
        (
            "iq2s",
            "flash_iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            4,
        ),
    ] {
        let mut f = FullLayer::new(&be, name, ne, ff, dt, rows);
        f.input(1, 1.);
        let p = selected(&be, &device, fmt, rows);
        let mut payload = Payloads::new(&f, 1);
        payload.update(&mut f, 4, 0);
        let (_, want) = f.reference();
        let orders = [
            Order::CopyGu,
            Order::GuCopy,
            Order::GuSetCopy,
            Order::GuSetCopyWait,
        ];
        let tapes: Vec<_> = orders
            .iter()
            .map(|&o| Tape::new(&f, &p, &payload, &s, o, None))
            .collect();
        let mut samples = [vec![], vec![], vec![], vec![]];
        for round in 0..40 {
            payload.update(&mut f, 4, 17 + round);
            let mut order: Vec<_> = (0..4).map(|i| (i + round) % 4).collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for i in order {
                if round == 0 {
                    f.poison();
                }
                let us = tapes[i].run(&s);
                if round == 0 {
                    f.check(&want, false, false);
                    f.guards();
                }
                if round >= 8 {
                    samples[i].push(us);
                }
            }
        }
        for (order, sample) in orders.iter().zip(&samples) {
            println!("EVENT_ORDER_RESULT fmt={fmt} rows={rows} order={order:?} gpu_us={} samples={sample:?}",median(sample.clone()));
        }
        let trace = Trace::new(&f, &p);
        for order in orders {
            let tape = Tape::new(&f, &p, &payload, &s, order, Some(&trace));
            for round in 0..11 {
                payload.update(&mut f, 4, 51 + round);
                trace.reset(&be);
                f.poison();
                let us = tape.run(&s);
                f.check(&want, false, false);
                if round >= 3 {
                    let gu = interval(
                        &be,
                        trace.buffers[0].as_ref(),
                        rows * P * ff.div_ceil((p.head.local / 64 * p.head.param) as usize),
                    );
                    let copy = interval(&be, trace.buffers[1].as_ref(), p.groups as usize);
                    let origin = gu.0.min(copy.0);
                    println!("EVENT_ORDER_TRACE fmt={fmt} rows={rows} order={order:?} gpu_us={us} gu_start={} gu_end={} copy_start={} copy_end={}",gu.0-origin,gu.1-origin,copy.0-origin,copy.1-origin);
                }
            }
        }
        f.readonly_guards();
    }
}
