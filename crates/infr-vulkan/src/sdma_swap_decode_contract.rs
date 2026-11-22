//! Isolated exclusive-tier exchange experiment. No model/runtime policy changes.
use super::*;
use crate::recorder::sdma_expert_unit_common as sd;

fn mailbox(r: &Recorder<'_>, k: ComputeKernel, address: u64, action: u64, other: u64) {
    r.dispatch(
        k,
        &[],
        0,
        bytemuck::cast_slice(&[address, action, other]),
        1,
    );
}

#[test]
#[ignore = "explicit locked idle GPU; decode swap unit, not an engine benchmark"]
fn sdma_swap_decode() {
    if std::env::var("MOE4ALL_SWAP_TEST").as_deref() != Ok("1") {
        return;
    }
    sd::idle();
    let be = backend();
    let dev = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    // The production transport leases coherent metadata from the unified arena.
    // A plain operator fixture intentionally has no such arena until this point.
    const MIB: usize = 1024 * 1024;
    let layout = crate::unified::ExpertArenaLayout::build(
        &[(MIB, 96, 8)],
        32 * MIB,
        8 * MIB,
        0,
        0,
        32 * MIB,
    )
    .unwrap();
    let arena = crate::unified::UnifiedVramPool::new_for_experts(&be, layout).unwrap();
    *be.unified_pool.lock().unwrap() = Some(arena);
    let metadata_check = be
        .alloc_unified_mapped_metadata(8 * MIB)
        .expect("fixture must preserve a mapped physical shard outside its runtime suffix");
    assert!(crate::pager::coherent_metadata_mapping(metadata_check.as_ref()).unwrap());
    drop(metadata_check);
    let pool = crate::native_sdma::Pool::new(&be).expect("qualified native SDMA");
    let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_SWAP_DIR").unwrap());
    let bytes = std::fs::read(root.join("mailbox.spv")).unwrap();
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let mk = be.kernel_sg("swap_unit_mailbox", &words, 0, 24, 32);
    let shape_filter =
        std::env::var("MOE4ALL_SWAP_SHAPES").unwrap_or("iq2s:1,iq3s:1,q5k:1,iq2s:2,iq2s:4".into());
    for (fmt, ne, ff, dt, rows) in [
        (
            "iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            1,
        ),
        (
            "iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
            1,
        ),
        ("q5k", 2048, 512, [DType::Q5K; 3], 1),
        (
            "iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            2,
        ),
        (
            "iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            4,
        ),
    ] {
        if !shape_filter
            .split(',')
            .any(|x| x == format!("{fmt}:{rows}"))
        {
            continue;
        }
        let mut f = FullLayer::with_cohorts(&be, fmt, ne, ff, dt, rows, rows);
        f.input(1, 1.);
        let plan = selected(&be, &dev, fmt, rows);
        let saved = unsafe { std::slice::from_raw_parts(f.f.host.as_ptr(), f.f.frame) }.to_vec();
        // Spare expert slots hold immutable victims. Uploaded experts use the old
        // working slots; return copies consume the newly vacated RAM source slots.
        let victim_bytes: Vec<Vec<u8>> = (0..3)
            .map(|role| {
                (0..f.f.strides[role] * f.f.experts)
                    .map(|i| ((i.wrapping_mul(37) ^ (i >> 7) ^ (role * 73) ^ 0x5b) & 255) as u8)
                    .collect()
            })
            .collect();
        let victims: Vec<_> = victim_bytes.iter().map(|v| data(&be, v)).collect();
        let down_jobs = raw(&be, JOBS * 32);
        let zero_count = data(&be, &[0u32]);
        let (mail, _) = be.alloc_mapped_arena_bda(256).unwrap();
        let mail_ptr = mail
            .as_any()
            .downcast_ref::<crate::VkBuffer>()
            .unwrap()
            .mapped_ptr()
            .unwrap();
        let ma = mail.device_addr().unwrap();
        let mut cu = be.kernel_sg(
            "swap_return_cu",
            crate::gemm::gpu_resident_copy_payload_spv(false),
            2,
            4,
            32,
        );
        if std::env::var("MOE4ALL_SWAP_CU_ILP4").as_deref() == Ok("1") {
            let b = std::fs::read(root.join("copy-compute-ilp4.spv")).unwrap();
            let w: Vec<_> = b
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            cu = be.kernel_sg("swap_return_cu_ilp4", &w, 2, 4, 32);
        }
        let cu_groups: u32 = std::env::var("MOE4ALL_SWAP_CU_GROUPS")
            .unwrap_or("16".into())
            .parse()
            .unwrap();
        let misses: Vec<usize> = if rows == 1 {
            (0..=8).collect()
        } else {
            vec![0, 1, 2, 4, 8]
        };
        for miss in misses {
            if std::env::var("MOE4ALL_SWAP_MISSES")
                .is_ok_and(|s| !s.split(',').any(|x| x == miss.to_string()))
            {
                continue;
            }
            sd::idle();
            f.setup(miss, 0);
            let (_, want) = f.reference();
            let src = fetch(&be, f.f.jobs.as_ref());
            let mut dj: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&src[..JOBS * 32]).to_vec();
            for row in dj.chunks_mut(8).take(miss * rows * 3) {
                let block = row[5] as usize;
                let role = block / f.f.experts;
                let e = block % f.f.experts;
                let victim = victims[role].device_addr().unwrap() + (e * f.f.strides[role]) as u64;
                row[2] = row[0];
                row[3] = row[1];
                row[0] = victim as u32;
                row[1] = (victim >> 32) as u32;
            }
            be.upload(down_jobs.as_ref(), bytemuck::cast_slice(&dj))
                .unwrap();
            let count =
                f.f.journal.device_addr().unwrap() + (RESIDENT_JOURNAL_JOB_COUNT_WORD * 4) as u64;
            let recording = pool.checkout().unwrap();
            let up = recording.add(rows * 24).unwrap();
            let down = recording.add(rows * 24).unwrap();
            let family = be
                .shared
                .test_aux_compute_family
                .expect("explicit auxiliary compute test queue");
            let auxiliary: Vec<_> = (0..2)
                .map(|variant| {
                    AuxRecord::record(&be, family, |r| {
                        // CPU resets only this tiny per-replay test mailbox, after both
                        // queues and native jobs retire. Every data dependency is GPU-side.
                        mailbox(r, mk, ma, if variant == 0 { 2 } else { 8 }, up.control());
                        r.global_barrier();
                        r.dispatch(
                            cu,
                            &[
                                Recorder::vkb(f.f.journal.as_ref()),
                                Recorder::vkb(down_jobs.as_ref()),
                            ],
                            0,
                            bytemuck::bytes_of(&0u32),
                            cu_groups,
                        );
                        r.global_barrier();
                        mailbox(r, mk, ma, 3, 0);
                    })
                })
                .collect();
            let aux_fence = unsafe {
                be.shared
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .unwrap();
            // Proxy repeats are identical real quantized expert kernels in all
            // variants. They stress CU/VRAM while modeling a following-layer
            // compute window; they are NOT measured GDN/QSA implementations.
            let repeats: Vec<usize> = std::env::var("MOE4ALL_SWAP_REPEATS")
                .unwrap_or("0,2,5".into())
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect();
            for repeats in repeats {
                println!("SWAP_CASE format={fmt} rows={rows} missing={} per_lane={miss} repeats={repeats} bytes={} epoch={}",miss*rows,miss*rows*f.f.strides.iter().sum::<usize>(),sd::epoch());
                // no return, DMA-overlap, DMA-serial, native-up/CU-return.
                let clocks: Vec<_> = (0..8).map(|_| sd::Clock::new(&be)).collect();
                let tapes: Vec<_> = (0..8)
                    .map(|mode| {
                        record(&be, |r| {
                            if mode < 6 {
                                r.attach_native_recording(recording.clone());
                            }
                            clocks[mode].mark(r, 0);
                            event_reset_boundary(r);
                            let scope = r.independent_dispatch_scope();
                            if mode < 6 {
                                up.prepare(
                                    r,
                                    f.f.jobs.as_ref(),
                                    0,
                                    if mode == 4 {
                                        zero_count.device_addr().unwrap()
                                    } else {
                                        count
                                    },
                                    None,
                                    None,
                                    0,
                                    0,
                                );
                                if mode != 2 {
                                    down.prepare(
                                        r,
                                        down_jobs.as_ref(),
                                        0,
                                        if mode == 1 || mode == 4 {
                                            count
                                        } else {
                                            zero_count.device_addr().unwrap()
                                        },
                                        None,
                                        None,
                                        0,
                                        0,
                                    );
                                }
                            } else {
                                r.dispatch(
                                    cu,
                                    &[
                                        Recorder::vkb(f.f.journal.as_ref()),
                                        Recorder::vkb(f.f.jobs.as_ref()),
                                    ],
                                    0,
                                    bytemuck::bytes_of(&0u32),
                                    cu_groups,
                                );
                            }
                            // Publish a test-only 'producer armed' flag, ensuring the
                            // auxiliary waiter cannot consume the previous replay's done.
                            if mode < 6 {
                                r.global_barrier();
                                mailbox(r, mk, ma, 1, 0);
                            }
                            if mode < 4 || mode >= 6 {
                                plan.head.gu_activation(&f, r, 1);
                                r.global_barrier();
                                if mode >= 6 {
                                    mailbox(r, mk, ma, 1, 0);
                                }
                                plan.down.record(&f, r, 1);
                            }
                            if mode < 6 {
                                up.wait(r, &recording);
                            } else {
                                r.global_barrier();
                            }
                            mailbox(r, mk, ma, 4, 0);
                            drop(scope);
                            if mode < 4 || mode >= 6 {
                                plan.tail.record(&f, r, &plan.down);
                                r.global_barrier();
                                for _ in 0..repeats {
                                    plan.head.gu_activation(&f, r, 0);
                                    r.global_barrier();
                                    plan.down.record(&f, r, 0);
                                    r.global_barrier();
                                }
                            }
                            mailbox(r, mk, ma, 5, 0);
                            if mode == 2 {
                                down.prepare(r, down_jobs.as_ref(), 0, count, None, None, 0, 0);
                                r.global_barrier();
                            }
                            if mode == 3 || mode == 7 {
                                mailbox(r, mk, ma, 6, 0);
                                r.global_barrier();
                            } else if mode < 6 {
                                down.wait(r, &recording);
                            }
                            mailbox(r, mk, ma, 7, 0);
                            r.publish_host_reads();
                            clocks[mode].mark(r, 3);
                        })
                    })
                    .collect();
                let restore = || unsafe {
                    std::ptr::copy_nonoverlapping(saved.as_ptr(), f.f.host.as_ptr(), saved.len());
                    std::ptr::write_bytes(mail_ptr, 0, 256);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                };
                let run = |mode: usize| -> [f64; 3] {
                    restore();
                    if mode == 3 || mode == 7 {
                        unsafe {
                            be.shared.device.reset_fences(&[aux_fence]).unwrap();
                            let q = be.shared.device.get_device_queue(family, 0);
                            let cmds = [auxiliary[usize::from(mode == 7)].1.cmd];
                            be.shared
                                .device
                                .queue_submit(
                                    q,
                                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                                    aux_fence,
                                )
                                .unwrap();
                        }
                    }
                    let start = Instant::now();
                    tapes[mode].replay().unwrap();
                    if mode == 3 || mode == 7 {
                        unsafe {
                            be.shared
                                .device
                                .wait_for_fences(&[aux_fence], true, 2_000_000_000)
                                .unwrap();
                        }
                    }
                    be.shared.native_sdma.complete().unwrap();
                    assert_eq!(
                        unsafe { mail_ptr.add(12).cast::<u32>().read_volatile() },
                        0,
                        "GPU mailbox timeout"
                    );
                    let stamp = |word: usize| unsafe {
                        mail_ptr.add(word * 4).cast::<u64>().read_volatile()
                    };
                    let factor = 1e6 / up.timeout(&recording) as f64;
                    let _wall_us = start.elapsed().as_secs_f64() * 1e6;
                    [
                        clocks[mode].read()[0],
                        (stamp(18) - stamp(16)) as f64 * factor,
                        (stamp(22) - stamp(18)) as f64 * factor,
                    ]
                };
                // Poison VRAM before each variant: an upload that never happened
                // must not pass by reading already resident input weights.
                for mode in 0..8 {
                    restore();
                    if mode != 4 {
                        f.poison();
                    }
                    run(mode);
                    if mode < 4 || mode >= 6 {
                        f.check(&want, false, false);
                    }
                    let got = unsafe { std::slice::from_raw_parts(f.f.host.as_ptr(), saved.len()) };
                    let mut expected = saved.clone();
                    if matches!(mode, 1 | 2 | 3 | 4 | 7) {
                        for role in 0..3 {
                            for e in (0..f.f.experts).filter(|e| e % U >= U - miss) {
                                let n = f.f.strides[role];
                                let at = f.f.role_offsets[role] + e * n;
                                expected[at..at + n]
                                    .copy_from_slice(&victim_bytes[role][e * n..(e + 1) * n]);
                            }
                        }
                    }
                    assert_eq!(
                        got,
                        expected.as_slice(),
                        "RAM swap contents or guard changed"
                    );
                    for role in 0..3 {
                        let v = fetch(&be, f.f.weights[role].as_ref());
                        let at = f.f.role_offsets[role];
                        let n = f.f.strides[role] * f.f.experts;
                        assert_eq!(&v[..n], &saved[at..at + n]);
                        assert!(v[v.len() - G..].iter().all(|&x| x == 0xa5));
                        let v = fetch(&be, victims[role].as_ref());
                        assert_eq!(
                            &v[..victim_bytes[role].len()],
                            victim_bytes[role].as_slice()
                        );
                        assert!(v[v.len() - G..].iter().all(|&x| x == 0xa5));
                    }
                }
                let mut samples = vec![Vec::new(); 8];
                let mut warm = Instant::now();
                let mut round = 0;
                while samples[0].len() < 32 {
                    if sd::idle() {
                        warm = Instant::now();
                        round = 0;
                    }
                    let formal = round >= 8 && warm.elapsed().as_millis() >= 300;
                    let begin = sd::epoch();
                    let mut batch = vec![[0.; 3]; 8];
                    for j in 0..8 {
                        let mode = if round % 2 == 0 {
                            (j + round) % 8
                        } else {
                            (7 - j + round) % 8
                        };
                        batch[mode] = run(mode);
                    }
                    let clear = std::env::var_os("MOE4ALL_SDMA_IDLE_GATE")
                        .is_none_or(|p| std::fs::read_to_string(p).is_ok_and(|s| s.trim() == "1"));
                    if formal && clear {
                        println!("SWAP_ROUND begin={begin} end={}", sd::epoch());
                        for mode in 0..8 {
                            samples[mode].push(batch[mode]);
                        }
                    }
                    round += 1;
                }
                for mode in 0..8 {
                    println!("SWAP_RESULT format={fmt} rows={rows} missing={} repeats={repeats} mode={mode} samples={:?}",miss*rows,samples[mode]);
                }
                restore();
            }
            unsafe {
                be.shared.device.destroy_fence(aux_fence, None);
            }
            drop(auxiliary);
            drop(recording);
            unsafe {
                std::ptr::copy_nonoverlapping(saved.as_ptr(), f.f.host.as_ptr(), saved.len());
            }
        }
        f.restore();
        f.guards();
        f.readonly_guards();
    }
}
