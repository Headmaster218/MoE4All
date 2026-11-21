//! Real session/transport coverage for GPU-owned admission and drained host handoff.
use super::*;
use crate::recorder::{
    RESIDENT_CONTROL_BYTES, RESIDENT_JOURNAL_BYTES, RESIDENT_JOURNAL_JOB_COUNT_WORD,
    RESIDENT_JOURNAL_MASK_WORD, RESIDENT_JOURNAL_STATUS_WORD, RESIDENT_JOURNAL_WORDS,
};
use infr_core::{backend::Backend, blockio::BlockExtent, pager::PagerSnapshot};

#[path = "pager_gpu_owner_lru_parity_tests.rs"]
mod lru_parity_tests;

const SLOT_BYTES: usize = 64 * 1024;
const PHYSICAL_SLOTS: usize = 16;
const RUNTIME_BYTES: usize = (PHYSICAL_SLOTS - 4) * SLOT_BYTES;
const EXPERTS: usize = 4;
const GATE: usize = 101;
const DOWN: usize = 103;
const ROLES: [usize; 3] = [GATE, GATE, DOWN];

#[test]
#[ignore = "explicit idle GPU; retire real exclusive experts, overwrite their VRAM and restore RAM/SSD bytes"]
fn exclusive_prefill_ram_loan_survives_vram_overwrite() {
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    for retain in [false, true] {
        let be = backend_on_device_options(false, device.clone(), true, true);
        be.with_unified_exclusive(|| {
            let mut f = Fixture::new_with_ram_mode(&be, Some(8), false);
            f.session.prefill_ram_loan = retain;
            let host = f.session.pools[0].host.as_ref().unwrap().clone();
            // The fixture has synchronously warmed real GPU payloads. Establish its drained
            // exclusive RAM complement without starting a new, unrecorded GPU forward.
            let gpu = f.snapshot().resident_lru().iter().map(|&(b,_)| b).collect::<Vec<_>>();
            host.release_gpu_blocks(&gpu);
            host.prepare_exclusive_gpu_owner(&gpu.iter().copied().collect()).unwrap();
            // Keep live metadata allocations protected, but allow Prefill to borrow the
            // unused runtime corridor just as the real lane planner does.
            f.session.configure_prefill_runtime(Some(0)).unwrap();
            let plan = (1..=PHYSICAL_SLOTS).find_map(|n| {
                let plan = f.session.unified_pool.plan_owner_claim(
                    &[n * SLOT_BYTES], crate::unified::UnifiedVramClass::Prefill, &[]).ok()?;
                let slots = plan.victims().iter().filter(|v| v.pool == 0).map(|v| v.slot).collect::<Vec<_>>();
                let loan = f.session.pools[0].pager.plan_slot_loan(&slots, 0).ok()?;
                loan.retirement.evicted.iter().any(|&b| host.block_state(b).unwrap() == InclusiveBlockState::Absent)
                    .then_some(plan)
            }).expect("fixture must retire at least one GPU-only expert");
            let slots = plan.victims().iter().filter(|v| v.pool == 0).map(|v| v.slot).collect::<Vec<_>>();
            let loan = f.session.pools[0].pager.plan_slot_loan(&slots, 0).unwrap();
            let expected = loan.retirement.evicted.iter().copied()
                .filter(|&b| host.block_state(b).unwrap() == InclusiveBlockState::Absent)
                .map(|block| {
                    let slot = f.session.pools[0].pager.pager.slot_of(block).unwrap();
                    let target = f.session.pools[0].pager.slot_copy_target(slot).unwrap();
                    let mut bytes = vec![0; SLOT_BYTES];
                    be.download_range(target.buffer(), target.buffer_offset(), &mut bytes).unwrap();
                    (block, bytes)
                }).collect::<Vec<_>>();
            assert!(!expected.is_empty());
            let handles = f.session.commit_unified_claim(&be, plan).unwrap();
            for (block, _) in &expected {
                assert_eq!(host.has_phase_block(*block)
                    || host.block_state(*block).unwrap() == InclusiveBlockState::Ready, retain);
            }
            for handle in &handles {
                let range = handle.range();
                be.upload_range(handle.buffer(), range.offset, &vec![0xa5; range.requested_len]).unwrap();
            }
            // Prove that the source survives physical reuse, not merely metadata retirement.
            for (block, bytes) in &expected {
                let mut restored = vec![0; SLOT_BYTES];
                host.materialize_stream(*block, 1, SLOT_BYTES, &mut restored).unwrap();
                assert!(restored == *bytes, "Prefill source differs retain={retain} block={block}");
            }
            let remaining = f.session.pools[0].pager.pager.snapshot_for_handoff().unwrap()
                .resident_lru().iter().map(|&(b, _)| b).collect::<HashSet<_>>();
            let before = host.stats().preload_reads;
            host.prepare_exclusive_gpu_owner(&remaining).unwrap();
            let ssd = host.stats().preload_reads - before;
            assert_eq!(ssd == 0, retain, "loan bytes must replace bootstrap SSD reads");
            for (block, bytes) in &expected {
                assert!(!host.has_phase_block(*block));
                let mut restored = vec![0; SLOT_BYTES];
                host.materialize_stream(*block, 1, SLOT_BYTES, &mut restored).unwrap();
                assert!(restored == *bytes, "Decode restored bytes differ");
            }
            println!("PHASE_RAM_EXACT retain={retain} retired={} bootstrap_ssd_blocks={ssd} overwritten=true released=true",expected.len());
            drop(handles);
        });
    }
}

// Ownership tables are GPU-private. Unlike the CPU service mailbox, they need
// not have a host mapping; inspecting a fixture must use the public readback path.
fn gpu_words(be: &VulkanBackend, buffer: &dyn Buffer) -> Vec<u32> {
    let mut words = vec![0; buffer.len_bytes() / 4];
    be.download(buffer, bytemuck::cast_slice_mut(&mut words))
        .unwrap();
    words
}
fn gpu_range(be: &VulkanBackend, buffer: &dyn Buffer, word: usize, count: usize) -> Vec<u32> {
    let mut words = vec![0; count];
    be.download_range(buffer, word * 4, bytemuck::cast_slice_mut(&mut words))
        .unwrap();
    words
}

fn pattern(bank: u32, offset: usize) -> u8 {
    (bank as u8)
        .wrapping_mul(61)
        .wrapping_add((offset / SLOT_BYTES) as u8 * 7)
        .wrapping_add((offset % 251) as u8)
}

struct PatternIo;

impl BlockIo for PatternIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        assert!(dst.len() >= desc.nbytes());
        for (offset, byte) in dst[..desc.nbytes()].iter_mut().enumerate() {
            *byte = pattern(desc.id, offset);
        }
        Ok(())
    }
}

struct BoundedPatternIo;
impl BlockIo for BoundedPatternIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        for (offset, byte) in dst[..desc.nbytes()].iter_mut().enumerate() {
            *byte = pattern(
                desc.id / EXPERTS as u32,
                (desc.id as usize % EXPERTS) * SLOT_BYTES + offset,
            );
        }
        Ok(())
    }
}

fn backend() -> VulkanBackend {
    backend_with_stats(false)
}

fn backend_with_stats(stats: bool) -> VulkanBackend {
    backend_on_device(
        stats,
        std::env::var("MOE4ALL_TEST_DEVICE")
            .expect("central GPU runner must explicitly select an idle device"),
    )
}

fn backend_on_device(stats: bool, device: String) -> VulkanBackend {
    backend_on_device_mode(stats, device, false)
}

fn backend_on_device_mode(stats: bool, device: String, ram_gpu_copy: bool) -> VulkanBackend {
    backend_on_device_options(stats, device, ram_gpu_copy, false)
}
fn backend_on_device_options(
    stats: bool,
    device: String,
    ram_gpu_copy: bool,
    exclusive: bool,
) -> VulkanBackend {
    let mut cfg = infr_core::config::Config::default();
    cfg.paging.ram_vram_exclusive = exclusive;
    cfg.device.dev = Some(device);
    cfg.paging.host_dma = ram_gpu_copy;
    cfg.paging.ram_gpu_copy = ram_gpu_copy;
    cfg.paging.stats = stats;
    cfg.paging.expert_prefetch = false;
    cfg.kernels.vulkan.decode_gpu_resident = true;
    cfg.kernels.vulkan.decode_gpu_resident_copy = Some(true);
    cfg.kernels.vulkan.decode_gpu_resident_mapped_metadata = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.prepare_moe_unified_vram(
        &[(SLOT_BYTES, PHYSICAL_SLOTS, 4)],
        0,
        0,
        0,
        RUNTIME_BYTES as u64,
    )
    .unwrap();
    be
}

#[derive(Debug)]
struct Job {
    block: u32,
    slot: u32,
}

struct Fixture {
    session: MoePagerSession,
    copy: Arc<GpuCopyBuffers>,
    initial: PagerSnapshot,
    tape: Arc<dyn Buffer>,
    windows: [u32; 3],
    extra: [u32; 9],
    ids: Box<dyn Buffer>,
    control: Box<dyn Buffer>,
    journal: Box<dyn Buffer>,
}

impl Fixture {
    fn new(be: &VulkanBackend) -> Self {
        Self::new_with_ram(be, None)
    }

    fn new_with_ram(be: &VulkanBackend, ram_slots: Option<usize>) -> Self {
        Self::new_with_ram_mode(be, ram_slots, false)
    }

    fn new_with_ram_mode(
        be: &VulkanBackend,
        ram_slots: Option<usize>,
        native_pressure: bool,
    ) -> Self {
        let host_tier = ram_slots.map(|n| {
            Arc::new(
                InclusiveHostTier::new(
                    n * SLOT_BYTES,
                    &[(SLOT_BYTES, 2 * EXPERTS)],
                    Arc::new(BoundedPatternIo),
                )
                .unwrap(),
            )
        });
        let mut session = MoePagerSession::new(
            be,
            MoePagerLayout {
                load_reserve_bytes: 0,
                n_blocks: EXPERTS,
                pools: vec![MoePoolSpec {
                    slot_bytes: SLOT_BYTES,
                    n_slots: PHYSICAL_SLOTS,
                    min_enabled_slots: 3,
                }],
                host_tier,
                host_store_io: Some(Arc::new(PatternIo)),
                dynamic_state_reserve_bytes: 0,
                dynamic_state_max_allocation_bytes: 0,
                prefill_min_lane_bytes: 0,
                runtime_reserve_bytes: RUNTIME_BYTES as u64,
                host_chunks: vec![MoeHostChunkSpec {
                    base_offset: 0,
                    bytes: 2 * EXPERTS * SLOT_BYTES,
                }],
                prefill_target_lanes: 1,
                prefill_cache_bytes: (4 * SLOT_BYTES) as u64,
            },
        )
        .unwrap();
        // Leave four enabled cache slots and a free runtime corridor for the owned directory.
        // The session is deliberately direct, so metadata allocation cannot retire it implicitly.
        let claim = session
            .unified_pool
            .plan_owner_claim(
                &[RUNTIME_BYTES
                    - if be.cfg().paging.ram_vram_exclusive {
                        6 * SLOT_BYTES
                    } else if ram_slots.is_some() {
                        SLOT_BYTES
                    } else {
                        0
                    }],
                crate::unified::UnifiedVramClass::LlmRuntime,
                &[],
            )
            .unwrap();
        drop(session.commit_unified_claim(be, claim).unwrap());
        if be.cfg().paging.ram_vram_exclusive {
            assert!(session.pools[0].pager.enabled_slots() >= 6);
        } else {
            assert_eq!(session.pools[0].pager.enabled_slots(), 4);
        }
        for (index, (role, id)) in [(Role::Gate, GATE), (Role::Down, DOWN)]
            .into_iter()
            .enumerate()
        {
            if let Some(host) = &session.pools[0].host {
                for expert in 0..EXPERTS {
                    host.register(BlockDesc {
                        id: (role.index() * EXPERTS + expert) as u32,
                        extents: vec![BlockExtent {
                            offset: 0,
                            len: SLOT_BYTES,
                        }],
                    })
                    .unwrap();
                }
            }
            session
                .register(
                    role,
                    id,
                    ExpertSource {
                        bank: Arc::new(vec![0u8; EXPERTS * SLOT_BYTES]),
                        stride_bytes: SLOT_BYTES,
                        layer_base: 0,
                        host_offset: index * EXPERTS * SLOT_BYTES,
                        file: Some(BlockDesc {
                            id: role.index() as u32,
                            extents: vec![BlockExtent {
                                offset: 0,
                                len: EXPERTS * SLOT_BYTES,
                            }],
                        }),
                    },
                    EXPERTS,
                )
                .unwrap();
        }
        let plan = be.build_session_transfer_plan(session.take_transfer_sources());
        session.install_transfer_plan(Arc::new(plan));

        // Down:1 is oldest and will be requested by the last role. Only Gate:0/Down:0 may go.
        for (role, expert) in [(DOWN, 1u32), (GATE, 1), (GATE, 0), (DOWN, 0)] {
            session.begin_role_batches(&[role]).unwrap();
            session
                .push_roles_cpu(be, &[(role, &[expert])], false)
                .unwrap()
                .complete_without_recorder(be)
                .unwrap();
        }
        let initial = session.pools[0].pager.pager.snapshot_for_handoff().unwrap();
        assert_eq!(initial.resident_lru().len(), 4);
        if !be.cfg().paging.ram_vram_exclusive {
            assert!(initial.free().is_empty());
        }
        assert_eq!(initial.resident_lru()[0].0, (2 * EXPERTS + 1) as u32);

        // Reproduce the model failure without loading a large model: qualify Native first,
        // then leave less mapped Runtime room than its operand table needs. Ordinary
        // Staging would remain CPU-readable but lose the required GPU address.
        if be.cfg().paging.ram_vram_exclusive {
            session.native_sdma_pool =
                Some(crate::native_sdma::Pool::new(be).expect("exclusive native qualification"));
        }
        let metadata_pressure = if native_pressure {
            session.native_sdma_pool =
                Some(crate::native_sdma::Pool::new(be).expect("qualified Native control pool"));
            Some(
                be.alloc_unified(
                    RUNTIME_BYTES - SLOT_BYTES - 32 * 1024,
                    crate::unified::UnifiedVramClass::LlmRuntime,
                )
                .unwrap(),
            )
        } else {
            None
        };
        let copy = GpuCopyBuffers::new_owned(
            be,
            session.gpu_copy_sources().unwrap().unwrap(),
            if be.cfg().paging.ram_vram_exclusive {
                2
            } else {
                1
            },
            crate::pager::owned_seed(&session, 0).unwrap(),
        )
        .unwrap()
        .unwrap();
        drop(metadata_pressure);
        assert!(copy.is_owned());
        // The real transfer-plan path, rather than patched metadata, must produce CPU jobs.
        // The source directory is GPU-only metadata; host mapping is not part of
        // its contract (unlike the service journal and transfer job mailbox).
        let mut sources = vec![0u32; copy.sources.len_bytes() / 4];
        be.download(
            copy.sources.as_ref(),
            bytemuck::cast_slice_mut(&mut sources),
        )
        .unwrap();
        for role in [GATE, DOWN] {
            let source = &session.sources[&role].2;
            for expert in 0..EXPERTS {
                let offset = (source.block_base as usize + expert) * 4;
                assert_eq!(&sources[offset..offset + 3], &[0, 0, SLOT_BYTES as u32]);
            }
        }
        session.gpu_decode_owner = Some(copy.clone());
        let mut cursor = 0;
        let windows = ROLES.map(|role| {
            session
                .resident_lut_window(&mut cursor, role, EXPERTS)
                .unwrap()
        });
        let bases = ROLES.map(|role| session.sources[&role].2.block_base);
        let extra = [bases[0], bases[1], bases[2], 0, 0, 0, 0, 0, 0];
        let mapped = |bytes| be.alloc_mapped_arena_bda(bytes).unwrap().0;
        Self {
            tape: session.retained_tape(),
            session,
            copy,
            initial,
            windows,
            extra,
            ids: mapped(5 * 4),
            control: mapped(RESIDENT_CONTROL_BYTES),
            journal: mapped(
                RESIDENT_JOURNAL_BYTES
                    * if be.cfg().paging.ram_vram_exclusive {
                        2
                    } else {
                        1
                    },
            ),
        }
    }

    fn snapshot(&self) -> PagerSnapshot {
        self.session.pools[0]
            .pager
            .pager
            .snapshot_for_handoff()
            .unwrap()
    }

    fn initial_slot(&self, block: u32) -> u32 {
        self.initial
            .resident_lru()
            .iter()
            .find(|&&(owner, _)| owner == block)
            .unwrap()
            .1
    }

    fn prepare(&self, be: &VulkanBackend, routed: [u32; 3]) -> [u32; RESIDENT_JOURNAL_WORDS] {
        self.prepare_impl(be, routed, false)
    }

    fn prepare_recovery(
        &self,
        be: &VulkanBackend,
        routed: [u32; 3],
    ) -> [u32; RESIDENT_JOURNAL_WORDS] {
        self.prepare_impl(be, routed, true)
    }

    fn prepare_impl(
        &self,
        be: &VulkanBackend,
        routed: [u32; 3],
        recovery: bool,
    ) -> [u32; RESIDENT_JOURNAL_WORDS] {
        be.upload(
            self.ids.as_ref(),
            bytemuck::cast_slice(&[routed[0], routed[1], routed[2], 0, 0]),
        )
        .unwrap();
        let mut control = vec![0u32; RESIDENT_CONTROL_BYTES / 4];
        control[0] = 1;
        control[1] = NONE;
        be.upload(self.control.as_ref(), bytemuck::cast_slice(&control))
            .unwrap();
        // Even a retained session Tape containing stale nonzero addresses has no authority.
        be.upload(
            self.tape.as_ref(),
            bytemuck::cast_slice(&[0xdead_beef_dead_beefu64; 12]),
        )
        .unwrap();
        let notice = unsafe {
            be.shared
                .device
                .create_event(&vk::EventCreateInfo::default(), None)
        }
        .unwrap();
        let rec = be.recorder().unwrap();
        let mut params = self.extra;
        params[3] = u32::from(recovery);
        rec.gpu_resident_copy_check(
            self.ids.as_ref(),
            self.tape.as_ref(),
            self.control.as_ref(),
            self.journal.as_ref(),
            self.copy.as_ref(),
            [
                3,
                EXPERTS as u32,
                self.windows[0],
                self.windows[1],
                self.windows[2],
                0,
                3,
                0,
            ],
            params,
            notice,
        );
        // This fixture inspects private GPU metadata, unlike a production mailbox consumer.
        rec.publish_host_reads();
        rec.finish().unwrap();
        let signaled = unsafe { be.shared.device.get_event_status(notice) }.unwrap();
        unsafe { be.shared.device.destroy_event(notice, None) };
        assert!(signaled);
        read_mapped_range(self.journal.as_ref(), 0, RESIDENT_JOURNAL_WORDS)
            .unwrap()
            .try_into()
            .unwrap()
    }

    fn cpu_jobs(
        &self,
        be: &VulkanBackend,
        words: &[u32; RESIDENT_JOURNAL_WORDS],
        expert: u32,
    ) -> Vec<Job> {
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 5);
        assert_eq!(words[RESIDENT_JOURNAL_JOB_COUNT_WORD], 2);
        assert_eq!(words[RESIDENT_JOURNAL_MASK_WORD], 6);
        let control = read_mapped_words(self.control.as_ref()).unwrap();
        assert_eq!(&control[..7], &[0, 0, 1, 0, 1, 0, 1]);
        assert_eq!(
            &read_mapped_words(self.ids.as_ref()).unwrap()[3..5],
            &[6, 0]
        );
        let nodes = gpu_words(be, self.copy.candidates.as_ref());
        let address_base = nodes[7] as usize;
        let words = read_mapped_range(self.copy.jobs.as_ref(), 0, 16).unwrap();
        words
            .chunks_exact(8)
            .zip([expert, (2 * EXPERTS) as u32 + expert])
            .map(|(job, block)| {
                assert_eq!(&job[..2], &[0, 0]);
                assert_eq!(&job[4..6], &[SLOT_BYTES as u32, block]);
                let address = &nodes[(address_base + job[6] as usize) * 4..][..4];
                assert_eq!(&address[..2], &job[2..4]);
                assert_eq!(address[2], 0);
                let slot = address[3];
                assert_eq!(
                    u64::from(job[2]) | (u64::from(job[3]) << 32),
                    self.session.pools[0].pager.slot_addr(slot).unwrap()
                );
                let window = if block < EXPERTS as u32 {
                    self.windows[0]
                } else {
                    self.windows[2]
                };
                assert_eq!(job[7], window + expert);
                Job { block, slot }
            })
            .collect()
    }

    fn assert_payload(&self, be: &VulkanBackend, block: u32, slot: u32) {
        let target = self.session.pools[0].pager.slot_copy_target(slot).unwrap();
        let mut actual = vec![0u8; SLOT_BYTES];
        be.download_range(target.buffer(), target.buffer_offset(), &mut actual)
            .unwrap();
        let bank = block / EXPERTS as u32;
        let expert = block as usize % EXPERTS;
        let mismatch = actual
            .iter()
            .enumerate()
            .position(|(offset, &byte)| byte != pattern(bank, expert * SLOT_BYTES + offset));
        assert_eq!(
            mismatch, None,
            "block={block} slot={slot}: first payload mismatch"
        );
    }

    fn assert_protected_payloads(&self, be: &VulkanBackend) {
        for block in [1, (2 * EXPERTS + 1) as u32] {
            self.assert_payload(be, block, self.initial_slot(block));
        }
    }
}

#[test]
#[ignore = "explicit idle GPU; intrusive VRAM/RAM ownership, exact SSD fills and phase handoff"]
fn linked_ram_owner_payload_and_phase_handoff() {
    assert!(
        super::linked::requested(),
        "run with the linked runtime test environment"
    );
    for capacity in [1usize, 4, 8] {
        let be = backend();
        be.with_unified_exclusive(|| {
            let mut fixture = Fixture::new_with_ram(&be, Some(capacity));
            let host = fixture.session.pools[0].host.as_ref().unwrap().clone();
            // Start, stop and restart the device domain, like Prefill or a runtime
            // allocation phase between token batches. A fresh owner generation is required.
            for phase in 0..2 {
                fixture.copy.begin(&be, &mut fixture.session).unwrap();
                let generation = fixture
                    .copy
                    .owned
                    .as_ref()
                    .unwrap()
                    .generation
                    .load(Ordering::Acquire);
                let before = host.gpu_owner_base(generation).unwrap();
                assert!(host.block_state(0).is_err());
                let mut had_service = false;
                for routed in [[2u32, 1, 1], [0, 1, 1], [3, 1, 1], [2, 1, 1]] {
                    fixture.copy.begin(&be, &mut fixture.session).unwrap();
                    let words = fixture.prepare(&be, routed);
                    if words[RESIDENT_JOURNAL_STATUS_WORD] == 5 {
                        had_service = true;
                        let count = words[RESIDENT_JOURNAL_JOB_COUNT_WORD] as usize;
                        let jobs =
                            read_mapped_range(fixture.copy.jobs.as_ref(), 0, count * 8).unwrap();
                        let (push, leases) = fixture
                            .copy
                            .prepare_owned_upload(&fixture.session, &be, 0, &words)
                            .unwrap();
                        push.complete_without_recorder(&be).unwrap();
                        drop(leases);
                        for job in jobs.chunks_exact(8) {
                            fixture.assert_payload(&be, job[5], job[6]);
                        }
                        let rec = be.recorder().unwrap();
                        rec.publish_owned_cpu(fixture.copy.as_ref(), fixture.journal.as_ref(), 0);
                        rec.publish_host_reads();
                        rec.finish().unwrap();
                        let recovered = fixture.prepare_recovery(&be, routed);
                        assert_eq!(recovered[RESIDENT_JOURNAL_STATUS_WORD], 1);
                    } else {
                        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 1);
                    }
                    fixture.copy.finish_owned_forward();
                    assert_eq!(
                        host.gpu_owner_base(generation).unwrap(),
                        before,
                        "CPU RAM pager changed during Decode"
                    );
                }
                assert!(had_service);
                fixture.session.handoff_gpu_decode(&be).unwrap();
                let snapshot = host.gpu_owner_snapshot().unwrap();
                assert!(snapshot.resident_lru().len() <= capacity);
                for &(block, _) in snapshot.resident_lru() {
                    host.promote(block, None, |bytes| {
                        for (offset, &b) in bytes.iter().enumerate() {
                            assert_eq!(
                                b,
                                pattern(
                                    block / EXPERTS as u32,
                                    (block as usize % EXPERTS) * SLOT_BYTES + offset
                                )
                            );
                        }
                        Ok(())
                    })
                    .unwrap();
                    host.release_gpu_blocks(&[block]);
                }
                eprintln!("LINKED_RAM_PHASE capacity={capacity} phase={phase} passed");
            }
        });
    }
}

#[test]
#[ignore = "explicit idle GPU; mapped bounded RAM hit payloads and mixed CPU jobs"]
fn linked_mapped_ram_gpu_payload_and_handoff() {
    mapped_ram_payload_and_handoff(false);
}

#[test]
#[ignore = "explicit idle GPU and qualified Native component; bounded RAM BDA operands"]
fn linked_mapped_ram_native_payload_and_handoff() {
    mapped_ram_payload_and_handoff(true);
}

fn mapped_ram_payload_and_handoff(require_native: bool) {
    assert!(super::linked::requested(), "select linked owner test mode");
    let device = std::env::var("MOE4ALL_TEST_DEVICE").expect("explicit device");
    let mut direct = 0;
    let mut mixed = 0;
    for capacity in [1usize, 3, 4, 8] {
        let be = backend_on_device_mode(false, device.clone(), true);
        be.with_unified_exclusive(|| {
            let mut fixture = Fixture::new_with_ram_mode(&be, Some(capacity), require_native);
            if require_native {
                assert!(fixture.copy.native_sdma.is_some(), "qualified Native pool required");
                assert!(fixture.copy.jobs.device_addr().is_some(), "Native operands need a GPU address");
            }
            assert!(fixture
                .copy
                .owned
                .as_ref()
                .unwrap()
                .ram_source_words
                .iter()
                .any(|&x| x != 0));
            // The raw address table must retain its import aliases through the owner lease.
            // The fixture also owns legacy full Host Store aliases, which are legitimately
            // reclaimable. Only aliases certified by this RAM address table must survive.
            fixture
                .session
                .transfer_plan
                .shed_unused_import_tails(usize::MAX);
            let after_shed = seed(&fixture.session, 0).unwrap();
            assert_eq!(
                after_shed.state.ram_source_words,
                fixture.copy.owned.as_ref().unwrap().ram_source_words
            );
            for phase in 0..2 {
                for routed in [
                    [2u32, 1, 1],
                    [0, 1, 1],
                    [3, 0, 0],
                    [1, 3, 3],
                    [2, 1, 1],
                    [0, 2, 2],
                ] {
                    fixture.copy.begin(&be, &mut fixture.session).unwrap();
                    let words = fixture.prepare(&be, routed);
                    let status = words[RESIDENT_JOURNAL_STATUS_WORD];
                    assert!(
                        matches!(status, 1 | 4 | 5),
                        "status={status} capacity={capacity}"
                    );
                    if status != 1 {
                        let count = words[RESIDENT_JOURNAL_JOB_COUNT_WORD] as usize;
                        let jobs =
                            read_mapped_range(fixture.copy.jobs.as_ref(), 0, count * 8).unwrap();
                        let mapped = jobs
                            .chunks_exact(8)
                            .filter(|j| j[0] != 0 || j[1] != 0)
                            .count();
                        direct += mapped;
                        mixed += usize::from(mapped != 0 && mapped != count);
                        let rec = be.recorder().unwrap();
                        if require_native {
                            let pool = fixture.copy.native_sdma.as_ref().unwrap();
                            let recording = pool.checkout().expect("Native bank lease");
                            let entry = recording.add(count).expect("bounded Native batch");
                            rec.attach_native_recording(recording.clone());
                            rec.seed_barrier();
                            entry.prepare(
                                &rec,
                                fixture.copy.jobs.as_ref(),
                                0,
                                fixture.journal.device_addr().unwrap()
                                    + (RESIDENT_JOURNAL_JOB_COUNT_WORD * 4) as u64,
                                None, None, 0, 0,
                            );
                            rec.global_barrier();
                            entry.wait(&rec, &recording);
                            rec.publish_host_reads();
                        } else {
                            rec.placement_copy_payload(
                                fixture.journal.as_ref(),
                                fixture.copy.jobs.as_ref(),
                            );
                        }
                        rec.finish().unwrap();
                        if status == 5 {
                            let (push, leases) = fixture
                                .copy
                                .prepare_owned_upload(&fixture.session, &be, 0, &words)
                                .unwrap();
                            push.complete_without_recorder(&be).unwrap();
                            drop(leases);
                        }
                        for job in jobs.chunks_exact(8) {
                            fixture.assert_payload(&be, job[5], job[6]);
                        }
                        let rec = be.recorder().unwrap();
                        rec.publish_owned_cpu(fixture.copy.as_ref(), fixture.journal.as_ref(), 0);
                        rec.publish_host_reads();
                        rec.finish().unwrap();
                        assert_eq!(
                            fixture.prepare_recovery(&be, routed)[RESIDENT_JOURNAL_STATUS_WORD],
                            1
                        );
                    }
                    fixture.copy.finish_owned_forward();
                }
                fixture.session.handoff_gpu_decode(&be).unwrap();
                eprintln!("MAPPED_RAM_PHASE native={require_native} capacity={capacity} phase={phase} passed");
            }
        });
    }
    assert!(direct > 0, "must exercise actual mapped RAM GPU copies");
    assert!(
        mixed > 0,
        "must exercise mapped and CPU-serviced jobs together"
    );
}

fn drive_linked_frame(be: &VulkanBackend, fixture: &mut Fixture, routed: [u32; 3]) {
    fixture.copy.begin(be, &mut fixture.session).unwrap();
    let words = fixture.prepare(be, routed);
    if words[RESIDENT_JOURNAL_STATUS_WORD] == 5 {
        let count = words[RESIDENT_JOURNAL_JOB_COUNT_WORD] as usize;
        let jobs = read_mapped_range(fixture.copy.jobs.as_ref(), 0, count * 8).unwrap();
        let (push, leases) = fixture
            .copy
            .prepare_owned_upload(&fixture.session, be, 0, &words)
            .unwrap();
        push.complete_without_recorder(be).unwrap();
        drop(leases);
        for job in jobs.chunks_exact(8) {
            fixture.assert_payload(be, job[5], job[6]);
        }
        let rec = be.recorder().unwrap();
        rec.publish_owned_cpu(fixture.copy.as_ref(), fixture.journal.as_ref(), 0);
        rec.publish_host_reads();
        rec.finish().unwrap();
        assert_eq!(
            fixture.prepare_recovery(be, routed)[RESIDENT_JOURNAL_STATUS_WORD],
            1
        );
    } else {
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 1);
    }
    fixture.copy.finish_owned_forward();
}

#[test]
#[ignore = "two explicitly selected idle GPUs; independent RAM/VRAM ownership domains"]
fn linked_two_device_domains_never_share_ram_lru() {
    assert!(super::linked::requested());
    let devices = [
        std::env::var("MOE4ALL_TEST_DEVICE").unwrap(),
        std::env::var("MOE4ALL_TEST_SECOND_DEVICE").expect("select a second idle GPU"),
    ];
    assert_ne!(devices[0], devices[1]);
    let backends = devices.map(|d| backend_on_device(false, d));
    let mut fixtures: Vec<_> = backends
        .iter()
        .map(|be| be.with_unified_exclusive(|| Fixture::new_with_ram(be, Some(4))))
        .collect();
    assert!(!Arc::ptr_eq(
        fixtures[0].session.pools[0].host.as_ref().unwrap(),
        fixtures[1].session.pools[0].host.as_ref().unwrap()
    ));
    for frame in 0..8 {
        for d in 0..2 {
            backends[d].with_unified_exclusive(|| {
                drive_linked_frame(
                    &backends[d],
                    &mut fixtures[d],
                    [((frame + d) % 4) as u32, 1, 1],
                )
            });
        }
    }
    // Only one domain changes phase; the other stays authoritative and continues.
    backends[0].with_unified_exclusive(|| {
        fixtures[0]
            .session
            .handoff_gpu_decode(&backends[0])
            .unwrap()
    });
    assert!(fixtures[1].copy.owned_active());
    backends[1]
        .with_unified_exclusive(|| drive_linked_frame(&backends[1], &mut fixtures[1], [2, 1, 1]));
    backends[0]
        .with_unified_exclusive(|| drive_linked_frame(&backends[0], &mut fixtures[0], [3, 1, 1]));
    for d in 0..2 {
        backends[d].with_unified_exclusive(|| {
            fixtures[d]
                .session
                .handoff_gpu_decode(&backends[d])
                .unwrap()
        });
        fixtures[d].session.pools[0]
            .host
            .as_ref()
            .unwrap()
            .gpu_owner_snapshot()
            .unwrap();
    }
}

#[test]
#[ignore = "explicit idle GPU; drained cancellation discards unpublished RAM/VRAM assignments"]
fn linked_cancelled_ram_fill_frees_slots_without_resurrecting_old_bytes() {
    assert!(super::linked::requested());
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new_with_ram(&be, Some(1));
        let host = fixture.session.pools[0].host.as_ref().unwrap().clone();
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let words = fixture.prepare(&be, [2, 1, 1]);
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 5);
        let jobs = read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap();
        assert!(jobs
            .chunks_exact(8)
            .any(|j| j[7] & ram::FILL != 0 && j[7] & ram::SLOT_MASK != ram::SLOT_MASK));
        let before_nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let before_overlay = gpu_words(&be, fixture.copy.overlay.as_ref());
        let rejected = fixture.prepare_recovery(&be, [2, 1, 1]);
        assert_eq!(
            rejected[RESIDENT_JOURNAL_STATUS_WORD], 3,
            "an assigned but unpublished payload must never become a recovery hit"
        );
        assert_eq!(
            gpu_words(&be, fixture.copy.candidates.as_ref()),
            before_nodes
        );
        assert_eq!(
            gpu_words(&be, fixture.copy.overlay.as_ref()),
            before_overlay
        );
        assert_eq!(
            read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap(),
            jobs
        );
        // The prepared recorder has drained; simulate a cancelled CPU service.
        // Neither publish nor recovery may run after unsuccessful I/O.
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        let snapshot = host.gpu_owner_snapshot().unwrap();
        assert!(snapshot.resident_lru().is_empty());
        assert_eq!(snapshot.free().len(), 1);
        for block in [2, (2 * EXPERTS + 2) as u32] {
            assert!(!fixture
                .snapshot()
                .resident_lru()
                .iter()
                .any(|e| e.0 == block));
        }
        drive_linked_frame(&be, &mut fixture, [3, 1, 1]);
        fixture.session.handoff_gpu_decode(&be).unwrap();
        host.gpu_owner_snapshot().unwrap();
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_service_mailbox_rejects_stale_and_malformed_jobs_before_upload() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let words = fixture.prepare(&be, [2, 1, 1]);
        let jobs = fixture.cpu_jobs(&be, &words, 2);
        let original = read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap();
        let before = jobs
            .iter()
            .map(|job| {
                let target = fixture.session.pools[0]
                    .pager
                    .slot_copy_target(job.slot)
                    .unwrap();
                let mut bytes = vec![0; SLOT_BYTES];
                be.download_range(target.buffer(), target.buffer_offset(), &mut bytes)
                    .unwrap();
                bytes
            })
            .collect::<Vec<_>>();
        for case in 0..8 {
            let mut notice = words;
            let mut records = original.clone();
            match case {
                0 => notice[RESIDENT_JOURNAL_JOB_COUNT_WORD + 1] ^= 1,
                1 => notice[RESIDENT_JOURNAL_STATUS_WORD] = 4,
                2 => notice[RESIDENT_JOURNAL_JOB_COUNT_WORD] = u32::MAX,
                3 => {
                    records[14] = records[6];
                    records[10] = records[2];
                    records[11] = records[3];
                }
                4 => records[13] = records[5],
                5 => records[2] ^= 16,
                6 => records[4] += 16,
                7 => records[0] = 16,
                _ => unreachable!(),
            }
            be.upload(fixture.copy.jobs.as_ref(), bytemuck::cast_slice(&records))
                .unwrap();
            assert!(
                fixture
                    .copy
                    .prepare_owned_upload(&fixture.session, &be, 0, &notice)
                    .is_err(),
                "case={case}"
            );
            assert_eq!(fixture.snapshot(), fixture.initial);
            for (job, expected) in jobs.iter().zip(&before) {
                let target = fixture.session.pools[0]
                    .pager
                    .slot_copy_target(job.slot)
                    .unwrap();
                let mut bytes = vec![0; SLOT_BYTES];
                be.download_range(target.buffer(), target.buffer_offset(), &mut bytes)
                    .unwrap();
                assert_eq!(&bytes, expected, "case={case}");
            }
        }
        be.upload(fixture.copy.jobs.as_ref(), bytemuck::cast_slice(&original))
            .unwrap();
        assert!(fixture
            .copy
            .prepare_owned_upload(&fixture.session, &be, usize::MAX, &words)
            .is_err());
        let (upload, leases) = fixture
            .copy
            .prepare_owned_upload(&fixture.session, &be, 0, &words)
            .unwrap();
        upload.complete_without_recorder(&be).unwrap();
        drop(leases);
        for job in jobs {
            fixture.assert_payload(&be, job.block, job.slot);
        }
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_statistics_preserve_gpu_authority_and_host_snapshot() {
    let be = backend_with_stats(true);
    let mut fixture = be.with_unified_exclusive(|| Fixture::new(&be));
    be.with_unified_exclusive(|| {
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let words = fixture.prepare(&be, [1, 1, 1]);
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 1);
        fixture.copy.finish_owned_forward();
    });
    let before = fixture.snapshot();
    let owner = fixture.copy.clone();
    let statistics = be.with_unified_exclusive(|| {
        owner
            .owned_statistics(&be, &fixture.session)
            .unwrap()
            .unwrap()
    });
    assert_eq!(statistics.len(), 1);
    assert_eq!(statistics[0].hits, before.stats().hits + 9);
    assert_eq!(statistics[0].misses, before.stats().misses);
    assert_eq!(statistics[0].evictions, before.stats().evictions);
    let generation = owner
        .owned
        .as_ref()
        .unwrap()
        .generation
        .load(Ordering::Acquire);
    *be.moe_pager.lock().unwrap() = Some(fixture.session);
    be.print_moe_pager_stats();
    assert!(
        owner.owned_active(),
        "statistics must not hand ownership to CPU"
    );
    assert!(!owner.owned_in_forward());
    assert_eq!(
        owner
            .owned
            .as_ref()
            .unwrap()
            .generation
            .load(Ordering::Acquire),
        generation
    );
    let pager = be.moe_pager.lock().unwrap();
    let after = pager.as_ref().unwrap().pools[0]
        .pager
        .pager
        .snapshot_for_handoff()
        .unwrap();
    assert_eq!(
        after, before,
        "statistics must not replay GPU LRU into host state"
    );
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_cpu_upload_publish_and_handoff_match_payload_and_lru() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        let routes = [[2u32, 1, 1], [0, 1, 1]];
        let expected = lru_parity_tests::legacy_alias_snapshot(&fixture.initial, &routes);
        let mut generation = None;
        for routed in routes {
            let expert = routed[0];
            fixture.copy.begin(&be, &mut fixture.session).unwrap();
            let current = fixture
                .copy
                .owned
                .as_ref()
                .unwrap()
                .generation
                .load(Ordering::Acquire);
            assert_eq!(
                *generation.get_or_insert(current),
                current,
                "no reseed between forwards"
            );
            let words = fixture.prepare(&be, routed);
            let jobs = fixture.cpu_jobs(&be, &words, expert);
            assert_eq!(jobs[0].slot, fixture.initial_slot(0));
            assert_eq!(jobs[1].slot, fixture.initial_slot((2 * EXPERTS) as u32));
            fixture.assert_protected_payloads(&be);
            assert!(fixture.session.handoff_gpu_decode(&be).is_err());
            assert_eq!(fixture.snapshot(), fixture.initial);

            let (push, leases) = fixture
                .copy
                .prepare_owned_upload(&fixture.session, &be, 0, &words)
                .unwrap();
            assert_eq!(push.bytes(), 2 * SLOT_BYTES);
            assert_eq!(push.complete_without_recorder(&be).unwrap(), 2);
            // Bounded-tier sources, when present, must stay leased through transfer completion.
            drop(leases);
            assert_eq!(
                fixture.snapshot(),
                fixture.initial,
                "CPU upload must not replay host LRU"
            );
            let before_publish = gpu_words(&be, fixture.copy.overlay.as_ref());
            for job in &jobs {
                assert_eq!(before_publish[job.block as usize * 4 + 2], COPYING);
                fixture.assert_payload(&be, job.block, job.slot);
            }
            let rec = be.recorder().unwrap();
            rec.publish_owned_cpu(fixture.copy.as_ref(), fixture.journal.as_ref(), 0);
            rec.publish_host_reads();
            rec.finish().unwrap();
            let published = gpu_words(&be, fixture.copy.overlay.as_ref());
            for job in &jobs {
                assert_eq!(published[job.block as usize * 4 + 2], READY);
            }
            assert_eq!(
                read_mapped_words(fixture.journal.as_ref()).unwrap()[RESIDENT_JOURNAL_STATUS_WORD],
                5
            );
            let before_refresh = gpu_words(&be, fixture.copy.candidates.as_ref());
            let before_jobs = read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap();
            let replay = fixture.prepare_recovery(&be, routed);
            assert_eq!(replay[RESIDENT_JOURNAL_STATUS_WORD], 1);
            assert_eq!(replay[RESIDENT_JOURNAL_JOB_COUNT_WORD], 0);
            assert_eq!(replay[RESIDENT_JOURNAL_MASK_WORD], 7);
            assert_eq!(
                gpu_words(&be, fixture.copy.candidates.as_ref()),
                before_refresh
            );
            assert_eq!(gpu_words(&be, fixture.copy.overlay.as_ref()), published);
            assert_eq!(
                read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap(),
                before_jobs
            );
            assert_eq!(
                &read_mapped_words(fixture.control.as_ref()).unwrap()[..7],
                &[1, NONE, 1, 0, 1, 1, 1]
            );
            let tape = gpu_range(&be, fixture.tape.as_ref(), 0, 24);
            for (role, base) in [0, 0, 2 * EXPERTS].into_iter().enumerate() {
                for id in routed {
                    let word = (fixture.windows[role] as usize + id as usize) * 2;
                    let block = base + id as usize;
                    assert_eq!(&tape[word..word + 2], &published[block * 4..block * 4 + 2]);
                }
            }
            fixture.assert_protected_payloads(&be);
            assert!(fixture.session.handoff_gpu_decode(&be).is_err());
            fixture.copy.finish_owned_forward();
        }
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(fixture.snapshot(), expected);
        for &(block, slot) in expected.resident_lru() {
            assert_eq!(
                fixture.session.pools[0].pager.lut_host[block as usize],
                slot
            );
            fixture.assert_payload(&be, block, slot);
        }
        for block in [2, (2 * EXPERTS + 2) as u32] {
            assert_eq!(
                fixture.session.pools[0].pager.lut_host[block as usize],
                NOT_RESIDENT
            );
        }
    });
}

fn bump_unrelated_runtime_generation(fixture: &Fixture) -> u64 {
    let before = fixture.snapshot();
    let pool = &fixture.session.unified_pool;
    let generation = pool.generation();
    // Bypass backend allocation hooks: exercise the global version changing while expert
    // ownership stays active, using only a genuinely free, non-Expert range.
    let lease = pool
        .allocate(256, crate::unified::UnifiedVramClass::LlmRuntime)
        .expect("fixture must retain a free runtime range");
    let allocated = pool.generation();
    assert!(allocated > generation);
    assert_eq!(fixture.snapshot(), before);
    drop(lease);
    let released = pool.generation();
    assert!(released > allocated);
    assert_eq!(fixture.snapshot(), before);
    released
}

fn check_benign_runtime_generation(during_forward: bool) {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let owner_generation = fixture
            .copy
            .owned
            .as_ref()
            .unwrap()
            .generation
            .load(Ordering::Acquire);
        let nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let overlay = gpu_words(&be, fixture.copy.overlay.as_ref());
        if !during_forward {
            fixture.copy.finish_owned_forward();
        }
        assert_eq!(fixture.copy.owned_in_forward(), during_forward);
        let global_generation = bump_unrelated_runtime_generation(&fixture);
        assert_eq!(fixture.session.restore_released_unified_slots(), 0);
        assert_eq!(fixture.snapshot(), fixture.initial);

        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let state = fixture.copy.owned.as_ref().unwrap();
        assert!(state.active.load(Ordering::Acquire));
        assert!(state.in_forward.load(Ordering::Acquire));
        assert_eq!(
            state.generation.load(Ordering::Acquire),
            owner_generation,
            "benign frees must not reseed ownership"
        );
        assert_eq!(
            state.layout_generation.load(Ordering::Acquire),
            global_generation
        );
        assert_eq!(gpu_words(&be, fixture.copy.candidates.as_ref()), nodes);
        assert_eq!(gpu_words(&be, fixture.copy.overlay.as_ref()), overlay);
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(fixture.snapshot(), fixture.initial);
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_accepts_unrelated_runtime_generation_between_tokens() {
    check_benign_runtime_generation(false);
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_accepts_unrelated_runtime_generation_during_forward() {
    check_benign_runtime_generation(true);
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_rejects_changed_enabled_mask_after_global_generation_bump() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        fixture.copy.finish_owned_forward();
        let generation = fixture
            .copy
            .owned
            .as_ref()
            .unwrap()
            .generation
            .load(Ordering::Acquire);
        let nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let (block, slot) = fixture.initial.resident_lru()[0];
        assert_eq!(
            fixture.session.pools[0].pager.pager.disable_slot(slot),
            Some(block)
        );
        let tampered = fixture.snapshot();
        // This direct Pager mutation intentionally bypasses production versioning. A real
        // allocator version bump is required to enter the enabled-geometry comparison.
        bump_unrelated_runtime_generation(&fixture);
        let error = fixture.copy.begin(&be, &mut fixture.session).unwrap_err();
        assert!(error
            .to_string()
            .contains("layout changed without a handoff"));
        assert!(!fixture.copy.owned_in_forward());
        assert!(fixture.copy.owned_active());
        assert_eq!(fixture.snapshot(), tampered);
        assert_eq!(gpu_words(&be, fixture.copy.candidates.as_ref()), nodes);
        assert_eq!(
            fixture
                .copy
                .owned
                .as_ref()
                .unwrap()
                .generation
                .load(Ordering::Acquire),
            generation
        );

        // Undo the illicit geometry change before exporting authoritative GPU residency.
        fixture.session.pools[0].pager.pager.enable_slot(slot);
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(
            fixture.snapshot().resident_lru(),
            fixture.initial.resident_lru()
        );
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        assert!(
            fixture
                .copy
                .owned
                .as_ref()
                .unwrap()
                .generation
                .load(Ordering::Acquire)
                > generation
        );
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_claim_rejects_active_forward_then_handoffs_and_reseeds() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let generation = fixture
            .copy
            .owned
            .as_ref()
            .unwrap()
            .generation
            .load(Ordering::Acquire);
        let placement = fixture
            .session
            .unified_pool
            .expert_layout()
            .unwrap()
            .slots(0)
            .unwrap()
            .iter()
            .find(|slot| {
                fixture.session.pools[0]
                    .pager
                    .pager
                    .slot_enabled(slot.id.slot as u32)
            })
            .copied()
            .unwrap();
        let range = crate::unified::PlannedRange {
            shard: placement.shard,
            offset: placement.offset,
            len: placement.len,
            requested_len: placement.len,
        };
        // The remaining four enabled fixture slots are its dispatch floor. Prefill is the
        // production owner allowed to borrow one after a drained handoff.
        let class = crate::unified::UnifiedVramClass::Prefill;
        let plan = fixture
            .session
            .unified_pool
            .plan_exact_owner_claim(&[range], class, &[])
            .unwrap();
        assert_eq!(plan.victims(), &[placement.id]);
        let before = fixture.snapshot();
        let nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let global_generation = fixture.session.unified_pool.generation();
        let error = fixture
            .session
            .commit_unified_claim(&be, plan)
            .err()
            .expect("active forward must reject a claim");
        assert!(error.to_string().contains("during a GPU-owned forward"));
        assert!(fixture.copy.owned_in_forward());
        assert_eq!(fixture.snapshot(), before);
        assert_eq!(fixture.session.unified_pool.generation(), global_generation);
        assert_eq!(gpu_words(&be, fixture.copy.candidates.as_ref()), nodes);

        fixture.copy.finish_owned_forward();
        let plan = fixture
            .session
            .unified_pool
            .plan_exact_owner_claim(&[range], class, &[])
            .unwrap();
        let leases = fixture.session.commit_unified_claim(&be, plan).unwrap();
        assert!(
            !fixture.copy.owned_active(),
            "claim must hand off before retiring slots"
        );
        let after_claim = fixture.snapshot();
        assert!(after_claim.disabled()[placement.id.slot]);
        assert_eq!(fixture.session.pools[0].pager.enabled_slots(), 3);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        assert!(
            fixture
                .copy
                .owned
                .as_ref()
                .unwrap()
                .generation
                .load(Ordering::Acquire)
                > generation
        );
        let nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let slot_base = nodes[6] as usize;
        assert_eq!(nodes[(slot_base + placement.id.slot) * 4 + 3], DISABLED);
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(fixture.snapshot(), after_claim);
        drop(leases);
    });
}

#[test]
#[ignore = "explicit idle GPU; a later allocation must not consume an auxiliary release"]
fn released_expert_slots_survive_an_unrelated_owner_claim() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        let placement = fixture
            .session
            .unified_pool
            .expert_layout()
            .unwrap()
            .slots(0)
            .unwrap()
            .iter()
            .find(|slot| {
                fixture.session.pools[0]
                    .pager
                    .pager
                    .slot_enabled(slot.id.slot as u32)
            })
            .copied()
            .unwrap();
        let range = crate::unified::PlannedRange {
            shard: placement.shard,
            offset: placement.offset,
            len: placement.len,
            requested_len: placement.len,
        };
        let plan = fixture
            .session
            .unified_pool
            .plan_exact_owner_claim(&[range], crate::unified::UnifiedVramClass::Prefill, &[])
            .unwrap();
        let borrowed = fixture.session.commit_unified_claim(&be, plan).unwrap();
        fixture.session.restore_released_unified_slots();
        assert!(!fixture.session.pools[0]
            .pager
            .pager
            .slot_enabled(placement.id.slot as u32));
        drop(borrowed);
        // A real, unrelated runtime allocation follows the release before the next
        // restoration boundary. It must not mark the release as already scanned.
        let plan = fixture
            .session
            .unified_pool
            .plan_owner_claim(&[256], crate::unified::UnifiedVramClass::LlmRuntime, &[])
            .unwrap();
        assert!(plan.victims().is_empty());
        let unrelated = fixture.session.commit_unified_claim(&be, plan).unwrap();
        assert!(fixture.session.restore_released_unified_slots() > 0);
        assert!(fixture.session.pools[0]
            .pager
            .pager
            .slot_enabled(placement.id.slot as u32));
        drop(unrelated);
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_abort_frees_pending_slots_without_restoring_evicted_owners() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let words = fixture.prepare(&be, [2, 1, 1]);
        let jobs = fixture.cpu_jobs(&be, &words, 2);
        let before_abort = gpu_words(&be, fixture.copy.candidates.as_ref());
        let before_overlay = gpu_words(&be, fixture.copy.overlay.as_ref());
        let before_jobs = read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap();
        let rejected = fixture.prepare_recovery(&be, [2, 1, 1]);
        assert_eq!(
            rejected[RESIDENT_JOURNAL_STATUS_WORD], 3,
            "COPYING is not recovery-ready"
        );
        // On STATUS_INVALID this word carries the validator's rejection reason,
        // not a payload job count. No upload may consume it as a job count.
        assert_ne!(rejected[RESIDENT_JOURNAL_JOB_COUNT_WORD], 0);
        assert_eq!(
            gpu_words(&be, fixture.copy.overlay.as_ref()),
            before_overlay
        );
        assert_eq!(
            read_mapped_range(fixture.copy.jobs.as_ref(), 0, 16).unwrap(),
            before_jobs
        );
        fixture.copy.abort(&mut fixture.session);
        assert_eq!(
            gpu_words(&be, fixture.copy.candidates.as_ref()),
            before_abort
        );
        assert!(fixture.session.handoff_gpu_decode(&be).is_err());
        assert_eq!(fixture.snapshot(), fixture.initial);
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();

        let mut stats = fixture.initial.stats();
        stats.hits += 7;
        stats.misses += 2;
        stats.evictions += 2;
        let expected = PagerSnapshot::from_parts(
            fixture.initial.disabled().to_vec(),
            jobs.iter().map(|job| job.slot).collect(),
            [1, (2 * EXPERTS + 1) as u32]
                .map(|block| (block, fixture.initial_slot(block)))
                .to_vec(),
            stats,
        );
        assert_eq!(fixture.snapshot(), expected);
        for block in [0, 2, (2 * EXPERTS) as u32, (2 * EXPERTS + 2) as u32] {
            assert_eq!(fixture.session.pools[0].pager.pager.slot_of(block), None);
            assert_eq!(
                fixture.session.pools[0].pager.lut_host[block as usize],
                NOT_RESIDENT
            );
        }
        fixture.assert_protected_payloads(&be);

        // A fresh generation must seed the exported free slots, never the abandoned owners.
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let slot_base = nodes[6] as usize;
        let pool_base = nodes[5] as usize;
        assert_eq!(&nodes[(pool_base + 1) * 4..(pool_base + 2) * 4], &[0; 4]);
        let overlay = gpu_words(&be, fixture.copy.overlay.as_ref());
        for job in &jobs {
            assert_eq!(overlay[job.block as usize * 4 + 2], 0);
            let slot = &nodes[(slot_base + job.slot as usize) * 4..][..4];
            assert_eq!(&slot[2..4], &[NONE, FREE]);
        }
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(
            fixture.snapshot(),
            expected,
            "handoff counters must not be counted twice"
        );
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_fifo_handoff_accepts_stale_logs_and_discards_copying() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        fixture.copy.finish_owned_forward();
        let mut nodes = gpu_words(&be, fixture.copy.candidates.as_ref());
        let mut overlay = gpu_words(&be, fixture.copy.overlay.as_ref());
        let pool = nodes[5] as usize * 4;
        let queue = nodes[pool] as usize * 4;
        let slot_base = nodes[6] as usize;
        let initial = fixture.initial.resident_lru();
        let (touched_block, touched_slot) = initial[0];
        let (copying_block, copying_slot) = initial[1];
        let clock = u64::from(nodes[10]) | (u64::from(nodes[11]) << 32);
        let next = clock + 1;
        let touched = (slot_base + touched_slot as usize) * 4;
        nodes[touched] = next as u32;
        nodes[touched + 1] = (next >> 32) as u32;
        let tail = nodes[queue + 1] as usize;
        let entry = queue + (1 + tail) * 4;
        nodes[entry..entry + 4].copy_from_slice(&[
            next as u32,
            (next >> 32) as u32,
            touched_slot,
            0,
        ]);
        nodes[queue + 1] += 1;
        nodes[10] = next as u32;
        nodes[11] = (next >> 32) as u32;
        nodes[(slot_base + copying_slot as usize) * 4 + 3] = COPYING;
        overlay[copying_block as usize * 4 + 2] = COPYING;
        be.upload(
            fixture.copy.candidates.as_ref(),
            bytemuck::cast_slice(&nodes),
        )
        .unwrap();
        be.upload(
            fixture.copy.overlay.as_ref(),
            bytemuck::cast_slice(&overlay),
        )
        .unwrap();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        let snapshot = fixture.snapshot();
        let mut expected = initial[2..].to_vec();
        expected.push((touched_block, touched_slot));
        assert_eq!(snapshot.resident_lru(), expected);
        assert_eq!(snapshot.free(), &[copying_slot]);
        assert_eq!(snapshot.stats(), fixture.initial.stats());
        assert!(!fixture.copy.owned_active());
        // A new generation must reproduce the v4 buffer geometry after COPYING was discarded.
        let bytes = fixture.copy.candidates.len_bytes();
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        let reseeded = gpu_words(&be, fixture.copy.candidates.as_ref());
        assert_eq!(reseeded[0], 4);
        assert_eq!(reseeded.len() * 4, bytes);
        assert_eq!(reseeded[3], nodes[3] + 1);
        fixture.copy.finish_owned_forward();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(fixture.snapshot(), snapshot);
    });
}

#[test]
#[ignore = "central serial GPU runner only; requires MOE4ALL_TEST_DEVICE and mapped Vulkan BDA"]
fn owned_session_handoff_rejects_corrupt_queue_and_overlay_without_partial_import() {
    let be = backend();
    be.with_unified_exclusive(|| {
        let mut fixture = Fixture::new(&be);
        fixture.copy.begin(&be, &mut fixture.session).unwrap();
        fixture.copy.finish_owned_forward();
        let original = gpu_words(&be, fixture.copy.candidates.as_ref());
        let overlay = gpu_words(&be, fixture.copy.overlay.as_ref());
        assert_eq!(original[0], 4);
        let pool = original[5] as usize * 4;
        let queue = original[pool] as usize * 4;
        let first = queue + 4;
        for kind in 0..10 {
            let mut bad = original.clone();
            match kind {
                0 => {
                    let entry: [u32; 4] = bad[first..first + 4].try_into().unwrap();
                    bad[first + 4..first + 8].copy_from_slice(&entry);
                }
                1 => bad[queue] = u32::MAX,
                2 => {
                    let slot = bad[first + 2] as usize;
                    let node = (bad[6] as usize + slot) * 4;
                    bad[node + 3] = FREE;
                }
                3 => bad[pool + 1] = u32::MAX,
                4 => bad[queue + 1] = bad[queue + 2] + 1,
                5 => bad[queue + 2] -= 1,
                6 => bad[queue + 3] = 1,
                7 => bad[first] = bad[10] + 1,
                8 => {
                    let entry: [u32; 4] = bad[first..first + 4].try_into().unwrap();
                    let next: [u32; 4] = bad[first + 4..first + 8].try_into().unwrap();
                    bad[first..first + 4].copy_from_slice(&next);
                    bad[first + 4..first + 8].copy_from_slice(&entry);
                }
                _ => bad[queue + 1] -= 1,
            }
            be.upload(fixture.copy.candidates.as_ref(), bytemuck::cast_slice(&bad))
                .unwrap();
            assert!(
                fixture.session.handoff_gpu_decode(&be).is_err(),
                "corruption {kind}"
            );
            assert_eq!(fixture.snapshot(), fixture.initial);
            assert!(fixture.copy.owned_active());
        }
        be.upload(
            fixture.copy.candidates.as_ref(),
            bytemuck::cast_slice(&original),
        )
        .unwrap();
        let mut bad = overlay.clone();
        let block = fixture.initial.resident_lru()[0].0 as usize;
        bad[block * 4 + 3] = u32::MAX;
        be.upload(fixture.copy.overlay.as_ref(), bytemuck::cast_slice(&bad))
            .unwrap();
        assert!(fixture.session.handoff_gpu_decode(&be).is_err());
        assert_eq!(fixture.snapshot(), fixture.initial);
        be.upload(
            fixture.copy.overlay.as_ref(),
            bytemuck::cast_slice(&overlay),
        )
        .unwrap();
        // Corrupt both GPU copies consistently: handoff must still use physical host geometry.
        let slot = overlay[block * 4 + 3] as usize;
        let mut bad_nodes = original.clone();
        let address = (bad_nodes[7] as usize + slot) * 4;
        bad_nodes[address] ^= 16;
        let mut bad_overlay = overlay.clone();
        bad_overlay[block * 4] = bad_nodes[address];
        be.upload(
            fixture.copy.candidates.as_ref(),
            bytemuck::cast_slice(&bad_nodes),
        )
        .unwrap();
        be.upload(
            fixture.copy.overlay.as_ref(),
            bytemuck::cast_slice(&bad_overlay),
        )
        .unwrap();
        assert!(fixture.session.handoff_gpu_decode(&be).is_err());
        assert_eq!(fixture.snapshot(), fixture.initial);
        be.upload(
            fixture.copy.candidates.as_ref(),
            bytemuck::cast_slice(&original),
        )
        .unwrap();
        be.upload(
            fixture.copy.overlay.as_ref(),
            bytemuck::cast_slice(&overlay),
        )
        .unwrap();
        fixture.session.handoff_gpu_decode(&be).unwrap();
        assert_eq!(fixture.snapshot(), fixture.initial);
    });
}

#[test]
#[ignore = "explicit idle GPU and Native component; continuous exclusive H2D/D2H and mixed RAM relocation"]
fn linked_exclusive_native_roundtrips_and_handoff() {
    let device = std::env::var("MOE4ALL_TEST_DEVICE").expect("explicit device");
    for mixed in [false, true] {
        let be = backend_on_device_options(false, device.clone(), true, true);
        be.with_unified_exclusive(|| {
            let (mut f,mixed_expert)=if mixed {exclusive_mixed_fixture(&be)}else {
                let mut f=Fixture::new_with_ram_mode(&be,Some(8),false);
                f.copy.begin(&be,&mut f.session).unwrap();(f,0)
            };
            let mut direct=0usize;let mut cpu=0usize;
            for iteration in 0..if mixed {1}else{64} {
                let routed=if mixed {[mixed_expert;3]}else{match iteration%4 {0=>[2,1,1],1=>[0,3,3],2=>[3,0,0],_=>[1,2,2]}};
                if iteration!=0 {f.copy.begin(&be,&mut f.session).unwrap();}
                let words=f.prepare(&be,routed);
                let status=words[RESIDENT_JOURNAL_STATUS_WORD];
                assert!(matches!(status,1|4|5),"exclusive status {status}, mixed {mixed}, iteration {iteration}");
                let n=words[RESIDENT_JOURNAL_JOB_COUNT_WORD] as usize;
                let jobs=read_mapped_range(f.copy.jobs.as_ref(),0,n*8).unwrap();
                direct+=jobs.chunks_exact(8).filter(|j|j[0]!=0||j[1]!=0).count();
                if status==5 {
                    cpu+=1;
                    let (push,leases)=f.copy.prepare_owned_upload(&f.session,&be,0,&words).unwrap();
                    push.complete_without_recorder(&be).unwrap();drop(leases);
                    let r=be.recorder().unwrap();
                    r.publish_owned_cpu(f.copy.as_ref(),f.journal.as_ref(),0);
                    r.publish_host_reads();r.finish().unwrap();
                    assert_eq!(f.prepare_recovery(&be,routed)[RESIDENT_JOURNAL_STATUS_WORD],1);
                }
                for job in jobs.chunks_exact(8) {f.assert_payload(&be,job[5],job[6]);}
                f.copy.finish_owned_forward();
            }
            let layout=f.copy.exclusive_layout().unwrap();
            let counters=read_mapped_range(f.copy.jobs.as_ref(),(layout.base+2)*4,4).unwrap();
            if !mixed {assert!(direct>0);}assert!(counters[2]>0,"actual returns required");
            if mixed {assert!(cpu>0);assert!(counters[3]>0,"assigned RAM relocation required");}
            f.session.handoff_gpu_decode(&be).unwrap();
            let host=f.session.pools[0].host.as_ref().unwrap();
            let ram=host.gpu_owner_snapshot().unwrap();
            let gpu=f.snapshot();
            let mut unique=HashSet::new();
            for &(b,_) in gpu.resident_lru().iter().chain(ram.resident_lru()) {
                assert!(unique.insert(b),"exclusive RAM/VRAM duplicate");
            }
            assert_eq!(unique.len(),2*EXPERTS,"complete unique expert set must survive exchanges");
            for &(block,_) in ram.resident_lru() {
                host.promote(block,None,|bytes| {
                    for (offset,&byte) in bytes.iter().enumerate() {
                        assert_eq!(byte,pattern(block/EXPERTS as u32,(block as usize%EXPERTS)*SLOT_BYTES+offset),"returned RAM payload {block}");
                    }
                    Ok(())
                }).unwrap();host.release_gpu_blocks(&[block]);
            }
            eprintln!("EXCLUSIVE_NATIVE mixed={mixed} direct={direct} cpu={cpu} counters={counters:?} unique={}",unique.len());
        });
    }
}

fn exclusive_mixed_fixture(be: &VulkanBackend) -> (Fixture, u32) {
    let mut f = Fixture::new_with_ram_mode(be, Some(8), false);
    f.session.pools[0].min_enabled_slots = 4;
    f.copy.begin(be, &mut f.session).unwrap();
    let mixed_expert;
    {
        // Fill the five-slot active GPU cache before restricting aliases.
        // Three blocks remain in RAM, including a single-role miss and a
        // different cold block. One return can now require a true RAM move.
        assert_eq!(f.prepare(be, [2, 1, 1])[RESIDENT_JOURNAL_STATUS_WORD], 4);
        assert_eq!(f.prepare(be, [2, 1, 1])[RESIDENT_JOURNAL_STATUS_WORD], 1);
        let live = gpu_words(be, f.copy.candidates.as_ref());
        let overlay = gpu_words(be, f.copy.overlay.as_ref());
        let root = ram::base(&live).unwrap().unwrap();
        let rs = live[root * 4 + 4] as usize;
        let ready = (0..8)
            .filter(|&r| live[(rs + r) * 4 + 3] == READY)
            .collect::<Vec<_>>();
        let input = *ready
            .iter()
            .find(|&&r| {
                let b = live[(rs + r) * 4 + 2] as usize;
                let sibling = if b < EXPERTS {
                    b + 2 * EXPERTS
                } else {
                    b - 2 * EXPERTS
                };
                overlay[sibling * 4 + 2] == READY
            })
            .expect("one requested role in RAM and its peer in GPU");
        let expert = live[(rs + input) * 4 + 2] as usize % EXPERTS;
        let keep = *ready
            .iter()
            .find(|&&r| live[(rs + r) * 4 + 2] as usize % EXPERTS != expert)
            .unwrap();
        mixed_expert = expert as u32;
        f.session.gpu_decode_owner.take();
        let copy = Arc::get_mut(&mut f.copy).expect("fixture is sole directory owner");
        let state = copy.owned.as_mut().unwrap();
        for (i, row) in state.ram_source_words.chunks_exact_mut(4).enumerate() {
            if i != keep {
                row[0] = 0;
                row[1] = 0;
            }
        }
        let source_words = state.ram_source_words.clone();
        let mut nodes = gpu_words(be, copy.candidates.as_ref());
        let blocks = gpu_words(be, copy.overlay.as_ref());
        let root = ram::base(&nodes).unwrap().unwrap();
        let at = nodes[root * 4 + 7] as usize * 4;
        nodes[at..].copy_from_slice(&source_words);
        copy.upload_owned_seed(be, &nodes, &blocks).unwrap();
        let layout = copy.exclusive_layout().unwrap();
        let ptr = as_vk_buf(copy.jobs.as_ref()).unwrap().mapped_ptr().unwrap();
        unsafe {
            ptr.cast::<u32>().add((layout.pools + 1) * 4 + 2).write(1);
        }
        f.session.gpu_decode_owner = Some(f.copy.clone());
    }

    (f, mixed_expert)
}

#[test]
#[ignore = "explicit idle GPU and Native component; recovery with retained segment and compute windows"]
fn linked_exclusive_recovery_with_retained_prefixes_preserves_bytes() {
    let device = std::env::var("MOE4ALL_TEST_DEVICE").expect("explicit device");
    let be = backend_on_device_options(false, device, true, true);
    be.with_unified_exclusive(|| {
        let (mut f, expert) = exclusive_mixed_fixture(&be);
        let native = f.copy.native_sdma.as_ref().unwrap().clone();
        // Each existing pending window may keep its own private command alive. A
        // prepared continuation must not consume the current encoder's last bank.
        let pending: Vec<_> = (0..2 * crate::recorder::MAX_COMPUTE_INFLIGHT)
            .map(|_| native.checkout().expect("bounded pending windows"))
            .collect();
        let lookahead = be.recorder().unwrap();
        assert!(lookahead.native_copy_supported(f.copy.as_ref()));
        let routed = [expert; 3];
        let words = f.prepare(&be, routed);
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 5);
        let n = words[RESIDENT_JOURNAL_JOB_COUNT_WORD] as usize;
        let jobs = read_mapped_range(f.copy.jobs.as_ref(), 0, n * 8).unwrap();
        let (push, leases) = f
            .copy
            .prepare_owned_upload(&f.session, &be, 0, &words)
            .unwrap();
        push.complete_without_recorder(&be).unwrap();
        drop(leases);
        let ack = be.recorder().unwrap();
        ack.publish_owned_cpu(f.copy.as_ref(), f.journal.as_ref(), 0);
        ack.publish_host_reads();
        ack.finish().unwrap();
        assert_eq!(
            f.prepare_recovery(&be, routed)[RESIDENT_JOURNAL_STATUS_WORD],
            1
        );
        for job in jobs.chunks_exact(8) {
            f.assert_payload(&be, job[5], job[6]);
        }
        f.copy.finish_owned_forward();
        drop(lookahead);
        drop(pending);
        f.session.handoff_gpu_decode(&be).unwrap();
        let ram = f.session.pools[0]
            .host
            .as_ref()
            .unwrap()
            .gpu_owner_snapshot()
            .unwrap();
        let gpu = f.snapshot();
        let mut unique = HashSet::new();
        for &(block, _) in gpu.resident_lru().iter().chain(ram.resident_lru()) {
            assert!(
                unique.insert(block),
                "RAM/VRAM ownership must remain disjoint"
            );
        }
        assert_eq!(unique.len(), 2 * EXPERTS);
    });
}

#[test]
#[ignore = "explicit idle GPU and Native component; aborted exchange cannot publish false RAM readiness"]
fn linked_exclusive_cancel_and_admission_are_safe() {
    let device = std::env::var("MOE4ALL_TEST_DEVICE").expect("explicit device");
    let be = backend_on_device_options(false, device, true, true);
    be.with_unified_exclusive(|| {
        let (mut f, expert) = exclusive_mixed_fixture(&be);
        let words = f.prepare(&be, [expert; 3]);
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 5);
        // The same stopped primary chain may contain later recorded layers.
        // They must not join this return before the CPU has issued its ACK.
        let rec = be.recorder().unwrap();
        rec.gpu_resident_copy_check(
            f.ids.as_ref(),
            f.tape.as_ref(),
            f.control.as_ref(),
            f.journal.as_ref(),
            f.copy.as_ref(),
            [
                3,
                EXPERTS as u32,
                f.windows[0],
                f.windows[1],
                f.windows[2],
                1,
                3,
                0,
            ],
            f.extra,
            vk::Event::null(),
        );
        rec.publish_host_reads();
        rec.finish().unwrap();
        assert_eq!(
            read_mapped_words(f.control.as_ref()).unwrap()[3],
            0,
            "stopped future admission must not wait for a CPU-dependent return"
        );
        assert_eq!(
            read_mapped_range(
                f.journal.as_ref(),
                RESIDENT_JOURNAL_WORDS,
                RESIDENT_JOURNAL_WORDS
            )
            .unwrap()[RESIDENT_JOURNAL_STATUS_WORD],
            0
        );
        // CPU never ACKs this source. The primary native return was NOP, so
        // neither its old destination nor any copied partial source is Ready.
        f.copy.finish_owned_forward();
        f.session.handoff_gpu_decode(&be).unwrap();
        f.session.pools[0]
            .host
            .as_ref()
            .unwrap()
            .gpu_owner_snapshot()
            .unwrap();
        for &(b, slot) in f.snapshot().resident_lru() {
            f.assert_payload(&be, b, slot);
        }
        eprintln!(
            "EXCLUSIVE_CANCEL safely handed back without publishing the unacknowledged input"
        );
    });
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let be = backend_on_device_options(false, device, true, true);
    be.with_unified_exclusive(|| {
        let (mut f, _) = exclusive_mixed_fixture(&be);
        let nodes = gpu_words(&be, f.copy.candidates.as_ref());
        let root = ram::base(&nodes).unwrap().unwrap();
        let rs = nodes[root * 4 + 4] as usize;
        let mut counts = [0usize; EXPERTS];
        for r in 0..8 {
            let at = (rs + r) * 4;
            if nodes[at + 3] == READY {
                counts[nodes[at + 2] as usize % EXPERTS] += 1;
            }
        }
        let expert = counts
            .iter()
            .position(|&n| n == 2)
            .expect("pair entirely in RAM");
        let blocks = gpu_words(&be, f.copy.overlay.as_ref());
        let words = f.prepare(&be, [expert as u32; 3]);
        assert_eq!(words[RESIDENT_JOURNAL_STATUS_WORD], 3);
        assert_eq!(
            gpu_words(&be, f.copy.candidates.as_ref()),
            nodes,
            "reject before LRU/RAM mutation"
        );
        assert_eq!(gpu_words(&be, f.copy.overlay.as_ref()), blocks);
        f.copy.finish_owned_forward();
        f.session.handoff_gpu_decode(&be).unwrap();
        eprintln!(
            "EXCLUSIVE_ADMISSION two returns rejected against one mapped RAM slot before mutation"
        );
    });
}
