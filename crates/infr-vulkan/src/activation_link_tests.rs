//! CPU state/geometry checks plus explicitly gated GPU oracles.
use super::*;
use infr_core::backend::{Backend, BufferUsage};

#[test]
#[ignore = "requires explicit activation-link GPU pair"]
fn activation_execution_envelope_roundtrip_and_abort() -> Result<()> {
    use infr_core::{DType, Graph, Op, TensorDesc};
    let indices = std::env::var("MOE4ALL_TEST_ACTIVATION_LINK_DEVICES").map_err(be)?;
    let indices = indices
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(be)?;
    assert_eq!(indices.len(), 2);
    assert_ne!(indices[0], indices[1]);
    let a = VulkanBackend::new_on(indices[0])?;
    let b = VulkanBackend::new_on(indices[1])?;
    for lanes in [1, 2, 4, 8] {
        let bytes = lanes * 256 * 4;
        let x = a.alloc(bytes, BufferUsage::Activations)?;
        let a_out = a.alloc(bytes, BufferUsage::Activations)?;
        let b_in = b.alloc(bytes, BufferUsage::Activations)?;
        let b_out = b.alloc(bytes, BufferUsage::Activations)?;
        let result = a.alloc(bytes, BufferUsage::Readback)?;
        fn make<'a>(
            be_: &VulkanBackend,
            input: &'a dyn Buffer,
            output: &'a dyn Buffer,
            scale: f32,
            lanes: usize,
        ) -> Result<(Box<dyn infr_core::Plan>, infr_core::Bindings<'a>)> {
            let mut graph = Graph::new();
            let x = graph.input(TensorDesc::new(vec![lanes * 256], DType::F32));
            let y = graph.output(TensorDesc::new(vec![lanes * 256], DType::F32));
            graph.push(Op::Scale {
                x,
                dst: y,
                s: scale,
                n: (lanes * 256) as u32,
            });
            let plan = be_.compile(&graph)?;
            let mut bindings = infr_core::backend::Bindings::new();
            bindings.bind(x, input);
            bindings.bind(y, output);
            Ok::<_, Error>((plan, bindings))
        }
        let (p0, bind0) = make(&a, x.as_ref(), a_out.as_ref(), 2.0, lanes)?;
        let (p0b, bind0b) = make(&a, a_out.as_ref(), a_out.as_ref(), 7.0, lanes)?;
        let (p1, bind1) = make(&b, b_in.as_ref(), b_out.as_ref(), 3.0, lanes)?;
        let (p2, bind2) = make(&a, a_out.as_ref(), result.as_ref(), 5.0, lanes)?;
        let (ab_tx, ab_rx) = shared_activation_link(&a, &b, 1024, lanes)?;
        let (ba_tx, ba_rx) = shared_activation_link(&b, &a, 1024, lanes)?;
        for round in 0..5 {
            let expected = (0..lanes * 256)
                .map(|i| (i + round * 3) as f32 * 0.03125)
                .collect::<Vec<_>>();
            a.upload(x.as_ref(), bytemuck::cast_slice(&expected))?;
            let writes = (0..lanes)
                .map(|lane| ActivationWrite {
                    sender: &ab_tx,
                    sequence: (round * lanes + lane) as u64,
                    parts: vec![(a_out.as_ref(), lane * 1024, 1024)],
                })
                .collect::<Vec<_>>();
            let (_, tickets) = execute_activation_batch(&a, &[], &writes, || {
                a.execute_staged(
                    &[
                        infr_core::backend::ExecutionStage::new(p0.as_ref(), &bind0),
                        infr_core::backend::ExecutionStage::new(p0b.as_ref(), &bind0b),
                    ],
                    &mut |_| Ok(()),
                    None,
                )
            })?;
            let reads = tickets
                .iter()
                .enumerate()
                .map(|(lane, ticket)| ActivationRead {
                    receiver: &ab_rx,
                    ticket,
                    parts: vec![(b_in.as_ref(), lane * 1024, 1024)],
                })
                .collect::<Vec<_>>();
            let writes = (0..lanes)
                .map(|lane| ActivationWrite {
                    sender: &ba_tx,
                    sequence: (round * lanes + lane) as u64,
                    parts: vec![(b_out.as_ref(), lane * 1024, 1024)],
                })
                .collect::<Vec<_>>();
            let (_, returned) =
                execute_activation_batch(&b, &reads, &writes, || b.execute(p1.as_ref(), &bind1))?;
            let reads = returned
                .iter()
                .enumerate()
                .map(|(lane, ticket)| ActivationRead {
                    receiver: &ba_rx,
                    ticket,
                    parts: vec![(a_out.as_ref(), lane * 1024, 1024)],
                })
                .collect::<Vec<_>>();
            execute_activation_batch(&a, &reads, &[], || a.execute(p2.as_ref(), &bind2))?;
            let mut actual = vec![0f32; expected.len()];
            a.download(result.as_ref(), bytemuck::cast_slice_mut(&mut actual))?;
            assert_eq!(
                actual,
                expected.iter().map(|v| v * 210.0).collect::<Vec<_>>()
            );
        }
        println!(
            "activation envelope lanes={lanes}: producer + consumer/producer + consumer passed"
        );
    }
    let source = a.alloc(1024, BufferUsage::Activations)?;
    // Independent sessions can reach the next device in a different cohort order.
    // Both the combined-copy envelope and scalar consumer must retain exact payloads.
    {
        let second_source = a.alloc(1024, BufferUsage::Activations)?;
        a.upload(source.as_ref(), bytemuck::cast_slice(&[3f32; 256]))?;
        a.upload(second_source.as_ref(), bytemuck::cast_slice(&[7f32; 256]))?;
        let input = b.alloc(2048, BufferUsage::Activations)?;
        let output = b.alloc(2048, BufferUsage::Activations)?;
        let (tx, rx) = shared_activation_link(&a, &b, 1024, 2)?;
        let first = tx.publish(&a, source.as_ref(), 1024, 0)?;
        let second = tx.publish(&a, second_source.as_ref(), 1024, 1)?;
        let reads = [
            ActivationRead {
                receiver: &rx,
                ticket: &second,
                parts: vec![(input.as_ref(), 0, 1024)],
            },
            ActivationRead {
                receiver: &rx,
                ticket: &first,
                parts: vec![(input.as_ref(), 1024, 1024)],
            },
        ];
        let mut graph = Graph::new();
        let x = graph.input(TensorDesc::new(vec![512], DType::F32));
        let y = graph.output(TensorDesc::new(vec![512], DType::F32));
        graph.push(Op::Scale {
            x,
            dst: y,
            s: 2.,
            n: 512,
        });
        let plan = b.compile(&graph)?;
        let mut bindings = infr_core::Bindings::new();
        bindings.bind(x, input.as_ref());
        bindings.bind(y, output.as_ref());
        execute_activation_batch(&b, &reads, &[], || b.execute(plan.as_ref(), &bindings))?;
        assert!(execute_activation_batch(&b, &reads, &[], || Ok(())).is_err());
        let mut actual = vec![0f32; 512];
        b.download(output.as_ref(), bytemuck::cast_slice_mut(&mut actual))?;
        assert!(actual[..256].iter().all(|&x| x == 14.));
        assert!(actual[256..].iter().all(|&x| x == 6.));
        drop(reads);
        drop(first);
        drop(second);
        let first = tx.publish(&a, source.as_ref(), 1024, 2)?;
        let second = tx.publish(&a, second_source.as_ref(), 1024, 3)?;
        rx.consume(&b, &second, input.as_ref())?;
        rx.consume(&b, &first, input.as_ref())?;
        assert!(rx.consume(&b, &second, input.as_ref()).is_err());
    }
    let (tx, _) = shared_activation_link(&a, &b, 1024, 1)?;
    let writes = [ActivationWrite {
        sender: &tx,
        sequence: 0,
        parts: vec![(source.as_ref(), 0, 1024)],
    }];
    assert!(execute_activation_batch(&a, &[], &writes, || Err::<(), _>(Error::Aborted)).is_err());
    assert_eq!(
        tx.0.book()?.free.len(),
        1,
        "unsubmitted cancellation releases the reservation"
    );
    let ticket = tx.publish(&a, source.as_ref(), 1024, 1)?;
    drop(ticket);
    assert!(
        crate::execution_edges::run(&a.shared, None, None, || Ok(())).is_ok(),
        "scope unwinds after error"
    );
    let (tx, rx) = shared_activation_link(&a, &b, 1024, 1)?;
    let target = b.alloc(1024, BufferUsage::Activations)?;
    let ticket = tx.publish(&a, source.as_ref(), 1024, 0)?;
    let reads = [ActivationRead {
        receiver: &rx,
        ticket: &ticket,
        parts: vec![(target.as_ref(), 0, 1024)],
    }];
    assert!(execute_activation_batch(&b, &reads, &[], || Err::<(), _>(Error::Aborted)).is_err());
    assert_eq!(ticket.0.phase.load(Ordering::Acquire), READY);
    rx.consume(&b, &ticket, target.as_ref())?;
    drop(reads);
    drop(ticket);
    assert_eq!(tx.0.book()?.free.len(), 1);

    let (tx, _) = shared_activation_link(&a, &b, 1024, 1)?;
    let writes = [ActivationWrite {
        sender: &tx,
        sequence: 0,
        parts: vec![(source.as_ref(), 0, 1024)],
    }];
    let mut graph = Graph::new();
    let out = graph.output(TensorDesc::new(vec![256], DType::F32));
    graph.push(Op::Scale {
        x: out,
        dst: out,
        s: 1.0,
        n: 256,
    });
    let plan = a.compile(&graph)?;
    let mut bindings = infr_core::backend::Bindings::new();
    bindings.bind(out, source.as_ref());
    assert!(execute_activation_batch(&a, &[], &writes, || {
        a.execute(plan.as_ref(), &bindings)?;
        Err::<(), _>(Error::Aborted)
    })
    .is_err());
    assert!(
        tx.0.book().is_err(),
        "uncertain submitted payload stays quarantined"
    );
    Ok(())
}

fn book(slots: usize) -> Book {
    Book {
        free: (0..slots).rev().collect(),
        order: VecDeque::new(),
        sequence: vec![None; slots],
        last: None,
    }
}

#[test]
fn physical_ring_rounding_and_overflow() {
    assert_eq!(geometry(10 * 1024, 2).unwrap(), (65536, 131072));
    assert_eq!(geometry(65536, 3).unwrap(), (65536, 196608));
    for (capacity, slots) in [(0, 1), (4, 0), (3, 1), (usize::MAX - 3, 1), (4, usize::MAX)] {
        assert!(geometry(capacity, slots).is_err());
    }
}

#[test]
fn full_ring_does_not_spend_a_sequence() {
    let mut state = book(1);
    let slot = state.reserve(7).unwrap();
    assert!(state.reserve(8).is_err());
    assert_eq!(state.last, Some(7));
    state.release(slot, 7);
    assert_eq!(state.reserve(8).unwrap(), slot);
}

#[test]
fn independent_delivery_keeps_replay_and_generation_guards() {
    let mut state = book(2);
    let first = state.reserve(4).unwrap();
    let second = state.reserve(9).unwrap();
    assert!(state.reserve(9).is_err());
    assert!(state.reserve(3).is_err());
    state.validate(second, 9).unwrap();
    assert!(state.validate(first, 3).is_err());
    assert!(state.validate(usize::MAX, 4).is_err());
    state.consume(second, 9).unwrap();
    assert!(state.validate(second, 9).is_err());
    state.consume(first, 4).unwrap();
    assert!(state.validate(first, 4).is_err());
    assert!(state.free.is_empty()); // consumed ticket still owns its slot
}

#[test]
fn stale_retirement_cannot_free_a_reused_slot_or_double_free() {
    let mut state = book(1);
    let slot = state.reserve(10).unwrap();
    state.release(slot, 10); // cancellation before consumption
    state.release(slot, 10);
    assert_eq!(state.free.len(), 1);
    state.reserve(11).unwrap();
    state.release(slot, 10);
    assert!(state.free.is_empty());
    state.validate(slot, 11).unwrap();
}

#[test]
fn cancellation_preserves_other_independent_tickets() {
    let mut state = book(3);
    let first = state.reserve(1).unwrap();
    let middle = state.reserve(2).unwrap();
    let last = state.reserve(3).unwrap();
    state.release(middle, 2);
    state.validate(last, 3).unwrap();
    state.release(first, 1);
    state.validate(last, 3).unwrap();
}

#[test]
#[ignore = "GPU window only; set MOE4ALL_TEST_ACTIVATION_LINK_DEVICES=A,B explicitly"]
fn shared_ram_bytes_leases_and_endpoint_guards() -> Result<()> {
    let raw = std::env::var("MOE4ALL_TEST_ACTIVATION_LINK_DEVICES")
        .map_err(|_| be("explicit activation-link GPU pair required"))?;
    let indices = raw
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(be)?;
    if indices.len() != 2 || indices[0] == indices[1] {
        return Err(be("expected distinct A,B"));
    }
    let a = VulkanBackend::new_on(indices[0])?;
    let b = VulkanBackend::new_on(indices[1])?;
    let (sender, receiver) = shared_activation_link(&a, &b, 1024, 1)?;
    let (other, wrong_receiver) = shared_activation_link(&a, &b, 1024, 1)?;
    let source = a.alloc_uninit(1024, BufferUsage::Activations)?;
    let target = b.alloc_uninit(1024, BufferUsage::Activations)?;
    let tiny = b.alloc_uninit(4, BufferUsage::Activations)?;
    let expected: Vec<u8> = (0..1024).map(|i| (i as u8).wrapping_mul(13)).collect();
    a.upload(source.as_ref(), &expected)?;
    assert_eq!(sender.host_bytes(), AlignedHostBuffer::ALIGNMENT);
    assert!(sender.publish(&b, target.as_ref(), 1024, 0).is_err());
    assert!(sender.publish(&a, target.as_ref(), 1024, 0).is_err());
    assert!(sender.publish(&a, source.as_ref(), 1028, 0).is_err());
    assert!(sender.publish(&a, source.as_ref(), 0, 0).is_err());
    let ticket = sender.publish(&a, source.as_ref(), 1024, 1)?;
    let clone = ticket.clone();
    assert_eq!(ticket.sequence(), 1);
    assert_eq!(ticket.len_bytes(), 1024);
    assert!(wrong_receiver
        .consume(&b, &ticket, target.as_ref())
        .is_err());
    assert!(receiver.consume(&a, &ticket, source.as_ref()).is_err());
    assert!(receiver.consume(&b, &ticket, tiny.as_ref()).is_err());
    receiver.consume(&b, &ticket, target.as_ref())?;
    assert!(receiver.consume(&b, &ticket, target.as_ref()).is_err());
    let mut actual = vec![0; 1024];
    b.download(target.as_ref(), &mut actual)?;
    assert_eq!(actual, expected);
    drop(ticket);
    assert!(sender.publish(&a, source.as_ref(), 1024, 2).is_err());
    drop(clone);
    drop(sender.publish(&a, source.as_ref(), 1024, 2)?); // cancel a witnessed publication
    let next = sender.publish(&a, source.as_ref(), 1024, u64::MAX)?;
    receiver.consume(&b, &next, target.as_ref())?;
    drop(next);
    assert!(sender.publish(&a, source.as_ref(), 1024, 0).is_err());
    drop(other);
    Ok(())
}

#[test]
#[ignore = "GPU window only; set MOE4ALL_TEST_ACTIVATION_LINK_DEVICES=A,B explicitly"]
fn shared_ram_multiple_planes_offsets_and_ring_wrap() -> Result<()> {
    let raw = std::env::var("MOE4ALL_TEST_ACTIVATION_LINK_DEVICES").map_err(be)?;
    let indices = raw
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(be)?;
    if indices.len() != 2 || indices[0] == indices[1] {
        return Err(be("expected distinct A,B"));
    }
    let a = VulkanBackend::new_on(indices[0])?;
    let b = VulkanBackend::new_on(indices[1])?;
    let (sender, receiver) = shared_activation_link(&a, &b, 65536, 8)?;
    let source = a.alloc_uninit(65536 + 64, BufferUsage::Activations)?;
    let target = b.alloc_uninit(65536 + 64, BufferUsage::Activations)?;
    let mut elapsed = std::time::Duration::ZERO;
    let mut count = 0;
    for bytes in [8192, 10240, 51200, 65536] {
        for round in 0..4 {
            let expected = (0..bytes + 64)
                .map(|i| (i as u8).wrapping_mul(13).wrapping_add(round))
                .collect::<Vec<_>>();
            a.upload(source.as_ref(), &expected)?;
            let first = bytes / 4;
            let mut tickets = Vec::new();
            let started = std::time::Instant::now();
            for _ in 0..8 {
                count += 1;
                tickets.push(sender.publish_parts(
                    &a,
                    &[
                        (source.as_ref(), 32, first),
                        (source.as_ref(), 32 + first, bytes - first),
                    ],
                    count,
                )?);
            }
            for ticket in tickets {
                receiver.consume_parts(
                    &b,
                    &ticket,
                    &[
                        (target.as_ref(), 16, first),
                        (target.as_ref(), 16 + first, bytes - first),
                    ],
                )?;
            }
            elapsed += started.elapsed();
            let mut actual = vec![0; bytes + 64];
            b.download(target.as_ref(), &mut actual)?;
            assert_eq!(&actual[16..16 + bytes], &expected[32..32 + bytes]);
        }
    }
    eprintln!(
        "activation-link witnessed pairs={count} mean_us={:.2}",
        elapsed.as_secs_f64() * 1e6 / count as f64
    );
    Ok(())
}
