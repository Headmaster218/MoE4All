use super::*;
use crate::blockio::BlockExtent;
use crate::pager::PagerSnapshot;

struct TestIo;
impl BlockIo for TestIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        dst.fill(desc.id as u8);
        Ok(())
    }
}

#[test]
fn gpu_ram_claim_exact_io_handoff_and_cpu_exclusion() {
    let host = InclusiveHostCache::new(2, 16, Arc::new(TestIo)).unwrap();
    for id in 0..4 {
        host.register(BlockDesc {
            id,
            extents: vec![BlockExtent { offset: 0, len: 16 }],
        })
        .unwrap();
    }
    host.preload(&[0, 1]).unwrap();
    let before = host.gpu_owner_snapshot().unwrap();
    host.claim_gpu_owner(7, &before).unwrap();
    assert!(host.claim_gpu_owner(8, &before).is_err());
    assert!(host.preload(&[2]).is_err());
    assert!(host.promote(1, None, |_| Ok(())).is_err());
    assert!(!host.prefetch_cold(2).unwrap());
    assert!(host.materialize_stream(0, 1, 16, &mut [0; 16]).is_err());
    assert!(host.block_state(0).is_err());
    let slot = before.resident_lru().iter().find(|e| e.0 == 0).unwrap().1;
    unsafe {
        assert!(host.service_gpu_slot(6, 2, slot, true, |_| Ok(())).is_err());
        assert!(host.service_gpu_slot(7, 2, 2, true, |_| Ok(())).is_err());
        host.service_gpu_slot(7, 2, slot, true, |bytes| {
            assert_eq!(bytes, &[2; 16]);
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(
        host.gpu_owner_base(7).unwrap(),
        before,
        "CPU pager was modified while GPU owned it"
    );
    let other = before.resident_lru().iter().find(|e| e.0 == 1).unwrap().1;
    let after = PagerSnapshot::from_parts(
        vec![false; 2],
        vec![],
        vec![(1, other), (2, slot)],
        before.stats(),
    );
    assert!(host.validate_gpu_handoff(6, &after).is_err());
    let bad = PagerSnapshot::from_parts(
        vec![false; 2],
        vec![],
        vec![(1, other), (99, slot)],
        before.stats(),
    );
    assert!(unsafe { host.restore_gpu_handoff(7, &bad) }.is_err());
    assert_eq!(host.gpu_owner_base(7).unwrap(), before);
    unsafe { host.restore_gpu_handoff(7, &after) }.unwrap();
    host.promote(2, None, |bytes| {
        assert_eq!(bytes, &[2; 16]);
        Ok(())
    })
    .unwrap();
    host.release_gpu_blocks(&[2]);
    let next = host.gpu_owner_snapshot().unwrap();
    host.claim_gpu_owner(8, &next).unwrap();
    unsafe {
        host.cancel_gpu_claim(7);
    }
    assert!(host.block_state(2).is_err());
    host.service_gpu_stream(8, 3, |bytes| {
        assert_eq!(bytes, &[3; 16]);
        Ok(())
    })
    .unwrap();
    unsafe {
        host.cancel_gpu_claim(8);
    }
    assert_eq!(host.block_state(2).unwrap(), InclusiveBlockState::Ready);
}

#[test]
fn exclusive_bootstrap_and_sealed_relocation_preserve_bytes() {
    let host = InclusiveHostCache::new(3, 16, Arc::new(TestIo)).unwrap();
    for id in 0..5 {
        host.register(BlockDesc {
            id,
            extents: vec![BlockExtent { offset: 0, len: 16 }],
        })
        .unwrap();
    }
    host.preload(&[0, 1, 2]).unwrap();
    let gpu = std::collections::HashSet::from([0, 1]);
    let (loaded, bytes) = host.prepare_exclusive_gpu_owner(&gpu).unwrap();
    assert_eq!((loaded, bytes), (2, 32));
    let before = host.gpu_owner_snapshot().unwrap();
    assert_eq!(
        before
            .resident_lru()
            .iter()
            .map(|e| e.0)
            .collect::<std::collections::HashSet<_>>(),
        std::collections::HashSet::from([2, 3, 4])
    );
    host.claim_gpu_owner(11, &before).unwrap();
    assert!(host.prepare_exclusive_gpu_owner(&gpu).is_err());
    let from = before.resident_lru().iter().find(|e| e.0 == 3).unwrap().1;
    let to = before.resident_lru().iter().find(|e| e.0 == 2).unwrap().1;
    unsafe {
        assert!(host.service_gpu_relocation(10, from, to, 16).is_err());
        assert!(host.service_gpu_relocation(11, from, from, 16).is_err());
        assert!(host.service_gpu_relocation(11, from, to, 17).is_err());
        host.service_gpu_relocation(11, from, to, 16).unwrap();
        host.service_gpu_slot(11, 3, to, false, |data| {
            assert_eq!(data, &[3; 16]);
            Ok(())
        })
        .unwrap();
        let other = before.resident_lru().iter().find(|e| e.0 == 4).unwrap().1;
        let after = PagerSnapshot::from_parts(
            vec![false; 3],
            vec![from],
            vec![(3, to), (4, other)],
            before.stats(),
        );
        host.restore_gpu_handoff(11, &after).unwrap();
    }
}
