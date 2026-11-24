//! Payload, deduplication and ownership tests for the production bulk admission kernels.
use super::*;
use infr_core::{backend::Backend, blockio::BlockExtent};
const S: usize = 64 * 1024;
const E: usize = 4;
const ROLES: [usize; 3] = [101, 101, 103];
struct Pattern;
impl BlockIo for Pattern {
    fn read_block(&self, d: &BlockDesc, out: &mut [u8]) -> Result<()> {
        for (i, v) in out[..d.nbytes()].iter_mut().enumerate() {
            *v = (d.id as u8).wrapping_mul(61).wrapping_add((i % 251) as u8);
        }
        Ok(())
    }
}
fn backend() -> VulkanBackend {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    cfg.paging.host_dma = false;
    cfg.kernels.vulkan.decode_gpu_resident = true;
    cfg.kernels.vulkan.decode_gpu_resident_copy = Some(true);
    cfg.kernels.vulkan.decode_gpu_resident_mapped_metadata = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.prepare_moe_unified_vram(&[(S, 64, 9)], 0, 0, 0, (48 * S) as u64)
        .unwrap();
    be
}
fn session(be: &VulkanBackend, mapped: usize) -> MoePagerSession {
    session_with_budget(be, mapped, 64, 48 * S, 48 * S)
}
fn session_with_budget(
    be: &VulkanBackend,
    mapped: usize,
    slots: usize,
    runtime: usize,
    workspace: usize,
) -> MoePagerSession {
    let mut s = MoePagerSession::new(
        be,
        MoePagerLayout {
            load_reserve_bytes: 0,
            n_blocks: E,
            pools: vec![MoePoolSpec {
                slot_bytes: S,
                n_slots: slots,
                min_enabled_slots: 8,
            }],
            host_tier: None,
            host_store_io: Some(Arc::new(Pattern)),
            dynamic_state_reserve_bytes: 0,
            dynamic_state_max_allocation_bytes: 0,
            prefill_min_lane_bytes: 0,
            runtime_reserve_bytes: runtime as u64,
            host_chunks: vec![MoeHostChunkSpec {
                base_offset: 0,
                bytes: 2 * E * S,
            }],
            prefill_target_lanes: 1,
            prefill_cache_bytes: (8 * S) as u64,
        },
    )
    .unwrap();
    let claim = s
        .unified_pool
        .plan_owner_claim(
            &[workspace],
            crate::unified::UnifiedVramClass::LlmRuntime,
            &[],
        )
        .unwrap();
    drop(s.commit_unified_claim(be, claim).unwrap());
    for (index, (role, id)) in [(Role::Gate, 101), (Role::Down, 103)]
        .into_iter()
        .enumerate()
    {
        s.register(
            role,
            id,
            ExpertSource {
                bank: Arc::new(vec![0; E * S]),
                stride_bytes: S,
                layer_base: 0,
                host_offset: index * E * S,
                file: Some(BlockDesc {
                    id: role.index() as u32,
                    extents: vec![BlockExtent {
                        offset: 0,
                        len: E * S,
                    }],
                }),
            },
            E,
        )
        .unwrap();
    }
    // Device buffers emulate imported host shards; every expert crosses a shard boundary.
    // This isolates source-span correctness from optional driver host-import support.
    let bytes = s.host_store[0].range(0, 2 * E * S).unwrap();
    let mut shards = Vec::new();
    for offset in (0..mapped).step_by(S / 2) {
        let len = (mapped - offset).min(S / 2);
        let b: Arc<dyn Buffer> = Arc::from(be.alloc(len, BufferUsage::Activations).unwrap());
        be.upload(b.as_ref(), &bytes[offset..offset + len]).unwrap();
        shards.push(crate::ImportedHostShard {
            offset,
            len,
            buffer: b,
        });
    }
    let imports = if mapped == 0 {
        Vec::new()
    } else {
        vec![crate::ImportedHostAllocation {
            base: bytes.as_ptr() as usize,
            logical_len: bytes.len(),
            imported_len: mapped,
            shards,
        }]
    };
    for (role, expert) in [(101, 0), (103, 0), (101, 1)] {
        s.begin_role_batches(&[role]).unwrap();
        s.push_roles_cpu(be, &[(role, &[expert])], false)
            .unwrap()
            .complete_without_recorder(be)
            .unwrap();
    }
    s.install_transfer_plan(Arc::new(SessionTransferPlan::new(imports)));
    s
}
fn count_buffer(be: &VulkanBackend, counts: &[u32]) -> Box<dyn Buffer> {
    let b = be
        .alloc(counts.len() * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(counts)).unwrap();
    b
}
fn run_case(be: &VulkanBackend, mapped: usize) {
    let mut s = session(be, mapped);
    assert!(s.prefill_gpu_capacity());
    let gpu = PrefillGpu::new(be, s.prefill_gpu_input().unwrap().unwrap())
        .unwrap()
        .unwrap();
    s.gpu_decode_owner = Some(gpu.owner.clone());
    let bases = ROLES.map(|id| s.sources[&id].2.block_base);
    let geometry = gpu.owner.owned_role_geometry(bases, E as u32).unwrap();
    let mut cursor = 0;
    let windows = ROLES.map(|id| s.resident_lut_coordinates(&mut cursor, id, E).unwrap());
    let tape = s.retained_tape();
    let counts = count_buffer(be, &[7, 5, 3, 0]);
    gpu.owner.begin(be, &mut s).unwrap();
    let r = be.recorder().unwrap();
    r.prefill_owned_prepare(
        counts.as_ref(),
        tape.as_ref(),
        &gpu,
        E,
        15,
        0,
        bases,
        windows,
        geometry,
    );
    r.prefill_owned_payload(&gpu);
    r.publish_host_reads();
    r.finish().unwrap();
    let h = gpu.read_words(gpu.work.as_ref(), 32).unwrap();
    let cpu = if mapped == 0 {
        3
    } else if mapped < 2 * E * S {
        2
    } else {
        0
    };
    assert_eq!(&h[..10], &[1, 3, cpu, 3 - cpu, 3, 1, 2, 7, 8, 15]);
    assert_eq!(h[16], 1);
    let bytes = (u64::from(h[12]) | (u64::from(h[13]) << 32))
        + (u64::from(h[14]) | (u64::from(h[15]) << 32));
    assert_eq!(bytes, 3 * S as u64);
    if h[2] > 0 {
        let plan = gpu.cpu_upload_plan(&s, &h).unwrap();
        let (upload, _leases) = plan.execute(be).unwrap();
        let r = be.recorder().unwrap();
        upload.record(&r).unwrap();
        r.prefill_owned_publish(&gpu, 0);
        r.finish().unwrap();
    } else {
        let r = be.recorder().unwrap();
        r.prefill_owned_publish(&gpu, 0);
        r.finish().unwrap();
    }
    gpu.validate_completed(1).unwrap();
    gpu.owner.finish_owned_forward();
    gpu.owner.handoff_owned(&mut s, be).unwrap();
    for id in [101, 103] {
        let src = &s.sources[&id].2;
        let table = s.pools[0].pager.lut_words(src.block_base as usize, E);
        assert_eq!(
            table[3], NOT_RESIDENT,
            "unselected expert must not be admitted"
        );
        for (e, &slot) in table[..3].iter().enumerate() {
            assert_ne!(slot, NOT_RESIDENT);
            let target = s.pools[0].pager.slot_copy_target(slot).unwrap();
            let out = be.alloc(S, BufferUsage::Readback).unwrap();
            let r = be.recorder().unwrap();
            r.copy(target.buffer(), target.buffer_offset(), out.as_ref(), 0, S);
            r.publish_host_reads();
            r.finish().unwrap();
            let mut got = vec![0u8; S];
            be.download(out.as_ref(), &mut got).unwrap();
            let expected = s.host_store[0].range(src.host_offset + e * S, S).unwrap();
            assert_eq!(
                got.iter().zip(expected).position(|(a, b)| a != b),
                None,
                "expert payload id={id}, e={e}"
            );
        }
    }
    // A new ownership generation and the same repeated assignments copy nothing.
    gpu.owner.begin(be, &mut s).unwrap();
    let r = be.recorder().unwrap();
    r.prefill_owned_prepare(
        counts.as_ref(),
        tape.as_ref(),
        &gpu,
        E,
        15,
        0,
        bases,
        windows,
        geometry,
    );
    r.prefill_owned_payload(&gpu);
    r.prefill_owned_publish(&gpu, 0);
    r.finish().unwrap();
    let h = gpu.read_words(gpu.work.as_ref(), 16).unwrap();
    assert_eq!(&h[..10], &[2, 0, 0, 0, 3, 3, 0, 15, 0, 15]);
    gpu.owner.finish_owned_forward();
    gpu.owner.handoff_owned(&mut s, be).unwrap();
    // An interrupted upload cannot become READY after the ownership handoff.
    let counts = count_buffer(be, &[0, 0, 0, 9]);
    gpu.owner.begin(be, &mut s).unwrap();
    let r = be.recorder().unwrap();
    r.prefill_owned_prepare(
        counts.as_ref(),
        tape.as_ref(),
        &gpu,
        E,
        9,
        0,
        bases,
        windows,
        geometry,
    );
    r.publish_host_reads();
    r.finish().unwrap();
    assert_eq!(gpu.read_words(gpu.work.as_ref(), 2).unwrap(), [1, 2]);
    gpu.owner.finish_owned_forward();
    gpu.owner.handoff_owned(&mut s, be).unwrap();
    for id in [101, 103] {
        let base = s.sources[&id].2.block_base as usize;
        assert_eq!(s.pools[0].pager.lut_words(base, E)[3], NOT_RESIDENT);
    }
    println!("PREFILL_DEMAND mapped={mapped} initial_unique=3 assignments=15 jobs=3 unused_admissions=0 repeat_jobs=0 payload_exact=true handoff=true aborted_fill_discarded=true");
}
#[test]
#[ignore = "explicit idle GPU; real bulk LRU, segmented self-copy, CPU fallback and handoff"]
fn prefill_demand_owner_payload_and_handoff() {
    assert!(gpu_owner::linked_requested());
    for mapped in [0, 5 * S + S / 2, 2 * E * S] {
        let be = backend();
        be.with_unified_exclusive(|| run_case(&be, mapped));
    }
}

#[test]
#[ignore = "qualified native SDMA; production stream, aliased roles, replay and owner handoff"]
fn prefill_progress_owner_handoff() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    cfg.paging.prefill_hit_first = true;
    cfg.paging.prefill_hit_first_stream = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    // A tiny single physical shard would be entirely private if it intersected
    // a compute suffix. Keep this transport fixture mapped and free 64 MiB of
    // expert filler for its real native command banks and owner metadata.
    let mut s = session_with_budget(&be, 0, 2048, 0, 64 * 1024 * 1024);
    // One span per role is the native admission contract. The established
    // fragmented-source tests above continue to exercise the original fallback.
    let bytes = s.host_store[0].range(0, 2 * E * S).unwrap();
    let source: Arc<dyn Buffer> =
        Arc::from(be.alloc(bytes.len(), BufferUsage::Activations).unwrap());
    be.upload(source.as_ref(), bytes).unwrap();
    s.install_transfer_plan(Arc::new(SessionTransferPlan::new(vec![
        crate::ImportedHostAllocation {
            base: bytes.as_ptr() as usize,
            logical_len: bytes.len(),
            imported_len: bytes.len(),
            shards: vec![crate::ImportedHostShard {
                offset: 0,
                len: bytes.len(),
                buffer: source,
            }],
        },
    ])));
    let gpu = PrefillGpu::new(&be, s.prefill_gpu_input().unwrap().unwrap())
        .unwrap()
        .unwrap();
    assert!(gpu.native_sdma && gpu.owner.native_sdma.is_some());
    assert!(gpu.stream.is_some());
    let bases = ROLES.map(|id| s.sources[&id].2.block_base);
    let geometry = gpu.owner.owned_role_geometry(bases, E as u32).unwrap();
    let mut cursor = 0;
    let windows = ROLES.map(|id| s.resident_lut_coordinates(&mut cursor, id, E).unwrap());
    let tape = s.retained_tape();
    for (generation, weights) in [[7, 5, 3, 0], [0, 0, 0, 9], [7, 5, 3, 0]]
        .into_iter()
        .enumerate()
    {
        let counts = count_buffer(&be, &weights);
        gpu.owner.begin(&be, &mut s).unwrap();
        let r = be.recorder().unwrap();
        // Reuse the wave predicates inside one submission, then across ownership
        // generations. The second layer is all-hit and must not inherit a wave.
        for ordinal in 0..2 {
            r.prefill_owned_prepare(
                counts.as_ref(),
                tape.as_ref(),
                &gpu,
                E,
                weights.iter().sum::<u32>() as usize,
                ordinal,
                bases,
                windows,
                geometry,
            );
            r.arena_stream_barrier();
            let stream = r
                .prefill_progress_payload(&gpu, bases, E)
                .expect("production progress admission");
            r.global_barrier();
            for wave in 0..stream.state.policy.waves {
                r.begin_immutable_conditional_at(
                    stream.state.buffer.as_ref(),
                    crate::recorder::prefill_stream::FLAGS + wave,
                );
                stream.collect(&r, gpu.work.as_ref(), None, wave);
                r.end_conditional();
            }
            r.prefill_owned_publish(&gpu, ordinal);
        }
        r.finish().unwrap();
        gpu.validate_completed(2).unwrap();
        gpu.owner.finish_owned_forward();
        gpu.owner.handoff_owned(&mut s, &be).unwrap();
        for id in [101, 103] {
            let src = &s.sources[&id].2;
            let table = s.pools[0].pager.lut_words(src.block_base as usize, E);
            for (expert, &count) in weights.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let target = s.pools[0].pager.slot_copy_target(table[expert]).unwrap();
                let out = be.alloc(S, BufferUsage::Readback).unwrap();
                let r = be.recorder().unwrap();
                r.copy(target.buffer(), target.buffer_offset(), out.as_ref(), 0, S);
                r.publish_host_reads();
                r.finish().unwrap();
                let mut actual = vec![0; S];
                be.download(out.as_ref(), &mut actual).unwrap();
                assert_eq!(
                    &actual,
                    s.host_store[0]
                        .range(src.host_offset + expert * S, S)
                        .unwrap()
                );
            }
        }
        println!(
            "STREAM_OWNER generation={generation} aliases=true payload_exact=true handoff=true"
        );
    }
}

#[test]
#[ignore = "explicit idle GPU; real routed pause, preserved hit results and immutable skip predicates"]
fn prefill_partial_imports_continue_until_actual_cpu_job() {
    let be = backend();
    be.with_unified_exclusive(|| {
  let mut s=session(&be,6*S+S/2);let gpu=PrefillGpu::new(&be,s.prefill_gpu_input().unwrap().unwrap()).unwrap().unwrap();
  let c=gpu.continuation.as_ref().expect("conditional capable test device");
  let bases=ROLES.map(|id|s.sources[&id].2.block_base);let geometry=gpu.owner.owned_role_geometry(bases,E as u32).unwrap();let mut cursor=0;let windows=ROLES.map(|id|s.resident_lut_coordinates(&mut cursor,id,E).unwrap());let tape=s.retained_tape();
  let counts=[count_buffer(&be,&[0,7,0,0]),count_buffer(&be,&[0,0,5,0]),count_buffer(&be,&[0,0,0,3])];
  let marks=(0..3).map(|_|count_buffer(&be,&[99;4])).collect::<Vec<_>>();
  gpu.owner.begin(&be,&mut s).unwrap();
  let r=be.recorder().unwrap();
  for ordinal in 0..3 {
   r.end_conditional();r.prefill_continue(c,gpu.work.as_ref(),ordinal,0);r.begin_immutable_conditional_at(c.flags.as_ref(),ordinal);
   r.prefill_owned_prepare(counts[ordinal].as_ref(),tape.as_ref(),&gpu,E,[7,5,3][ordinal],ordinal,bases,windows,geometry);r.prefill_continue(c,gpu.work.as_ref(),ordinal,1);r.prefill_owned_payload(&gpu);
   r.zero_bytes(marks[ordinal].as_ref(),4,8);r.zero(marks[ordinal].as_ref(),1);r.end_conditional();r.begin_conditional(c.control.as_ref());r.prefill_owned_publish(&gpu,ordinal);
  }
  r.end_conditional();r.publish_host_reads();r.finish().unwrap();
  assert_eq!(gpu.read_words(c.control.as_ref(),3).unwrap(),[0,2,1]);
  let mut out=[0u32;4];for (i,mark) in marks.iter().enumerate(){be.download(mark.as_ref(),bytemuck::cast_slice_mut(&mut out)).unwrap();assert_eq!(out,if i==2 {[99;4]}else{[0,0,0,99]});}
  let logs=gpu.read_words(gpu.log.as_ref(),48).unwrap();assert_eq!(logs[0],2);assert!(logs[7]>0);assert_eq!(logs[12],0);assert_eq!(logs[16],1);assert_eq!(logs[32],0);
  let header=gpu.read_words(gpu.work.as_ref(),16).unwrap();assert_eq!(header[2],1);
  let (upload,leases)=gpu.cpu_upload_plan(&s,&header).unwrap().execute(&be).unwrap();let r=be.recorder().unwrap();upload.record(&r).unwrap();r.prefill_owned_publish(&gpu,1);r.finish().unwrap();drop(leases);
  gpu.validate_completed(2).unwrap();gpu.owner.finish_owned_forward();gpu.owner.handoff_owned(&mut s,&be).unwrap();
  println!("PREFILL_CONTINUE partial_imports=true gpu_only_layer_no_cpu_stop=true hit_survives_stop=true later_layer_skipped=true exact_cpu_jobs=1 resumed=true");
 });
}
