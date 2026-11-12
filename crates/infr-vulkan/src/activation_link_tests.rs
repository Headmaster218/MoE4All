//! CPU state/geometry checks plus explicitly gated GPU oracles.
use super::*;
use infr_core::backend::{Backend, BufferUsage};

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
fn reject_replay_regression_and_out_of_order_delivery() {
    let mut state = book(2);
    let first = state.reserve(4).unwrap();
    let second = state.reserve(9).unwrap();
    assert!(state.reserve(9).is_err());
    assert!(state.reserve(3).is_err());
    assert!(state.validate(second, 9).is_err());
    assert!(state.validate(first, 3).is_err());
    assert!(state.validate(usize::MAX, 4).is_err());
    state.validate(first, 4).unwrap();
    state.order.pop_front(); // successful consumption, not lease retirement
    assert!(state.validate(first, 4).is_err());
    state.validate(second, 9).unwrap();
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
fn cancelling_front_ticket_unblocks_next_without_reordering() {
    let mut state = book(3);
    let first = state.reserve(1).unwrap();
    let middle = state.reserve(2).unwrap();
    let last = state.reserve(3).unwrap();
    state.release(middle, 2);
    assert!(state.validate(last, 3).is_err());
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
