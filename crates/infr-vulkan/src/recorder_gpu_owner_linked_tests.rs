//! Exact topology checks and paired metadata timings for the opt-in v5 owner.
use super::*;
use std::collections::VecDeque;

fn linked_probe(be: &VulkanBackend, p: &Probe) -> Probe {
    let mut seed = p.seed.clone();
    let slot_count = 2 * p.slots;
    let mut n = seed[5][..(p.address_base + slot_count) * 4].to_vec();
    n[0] = 5;
    for pool in 0..2 {
        let h = (POOL_BASE + 2 * pool) * 4;
        let old = p.seed[5][h] as usize;
        let head = p.seed[5][old * 4] as usize;
        let tail = p.seed[5][old * 4 + 1] as usize;
        let mut slots = Vec::new();
        for i in head..tail {
            let e = &p.seed[5][(old + 1 + i) * 4..(old + 2 + i) * 4];
            let s = e[2] as usize;
            let at = (SLOT_BASE + s) * 4;
            if p.seed[5][at + 3] == 1 && p.seed[5][at..at + 2] == e[..2] {
                slots.push(s as u32);
            }
        }
        assert_eq!(slots.len(), p.seed[5][h + 1] as usize);
        n[h] = slots.first().copied().unwrap_or(NONE);
        n[h + 1] = slots.last().copied().unwrap_or(NONE);
        for (i, &s) in slots.iter().enumerate() {
            let at = (SLOT_BASE + s as usize) * 4;
            n[at] = i.checked_sub(1).map_or(NONE, |j| slots[j]);
            n[at + 1] = slots.get(i + 1).copied().unwrap_or(NONE);
        }
    }
    seed[5] = n;
    let buffers = seed
        .iter()
        .map(|s| be.alloc_mapped_arena_bda(s.len() * 4).unwrap().0)
        .collect();
    let out = Probe {
        shape: p.shape,
        buffers,
        seed,
        push: p.push,
        address_base: p.address_base,
        slots: p.slots,
    };
    for pool in 0..2 {
        list(&out.seed, pool, out.slots);
    }
    out
}

fn from_seed(be: &VulkanBackend, p: &Probe, seed: Raw) -> Probe {
    let buffers = seed
        .iter()
        .map(|s| be.alloc_mapped_arena_bda(s.len() * 4).unwrap().0)
        .collect();
    Probe {
        shape: p.shape,
        buffers,
        seed,
        push: p.push,
        address_base: p.address_base,
        slots: p.slots,
    }
}

fn add_free_slots(p: &mut Probe, n: usize) {
    for pool in 0..2 {
        let free: Vec<_> = (pool * p.slots..(pool + 1) * p.slots)
            .filter(|&s| {
                let block = p.seed[5][(SLOT_BASE + s) * 4 + 2];
                !(p.push[9]..p.push[11] + EXPERTS as u32).contains(&block)
            })
            .take(n)
            .collect();
        assert_eq!(free.len(), n);
        for (i, &s) in free.iter().enumerate() {
            let at = (SLOT_BASE + s) * 4;
            let block = p.seed[5][at + 2] as usize;
            p.seed[6][block * 4..block * 4 + 4].copy_from_slice(&[0, 0, 0, NONE]);
            p.seed[5][at..at + 4].copy_from_slice(&[
                0,
                free.get(i + 1).map_or(NONE, |&s| s as u32),
                NONE,
                0,
            ]);
        }
        let at = (POOL_BASE + 2 * pool) * 4;
        p.seed[5][at + 1] -= n as u32;
        p.seed[5][at + 2] = free[0] as u32;
    }
}

fn completed_fifo_seed(p: &Probe, linked: &Raw) -> Raw {
    let mut raw = linked.clone();
    let total = 2 * p.slots;
    let mut nodes = raw[5][..(p.address_base + total) * 4].to_vec();
    nodes[0] = 4;
    let clock = 1u64 << 40;
    nodes[10..12].copy_from_slice(&pair(clock));
    for pool in 0..2 {
        let order = list(linked, pool, p.slots);
        let at = (POOL_BASE + 2 * pool) * 4;
        let queue = nodes.len() / 4;
        nodes[at..at + 4].copy_from_slice(&[
            queue as u32,
            order.len() as u32,
            linked[5][at + 2],
            p.slots as u32,
        ]);
        nodes.extend([0, order.len() as u32, (p.slots * 2) as u32, 0]);
        for (rank, &s) in order.iter().enumerate() {
            let stamp = pair(clock - total as u64 + (pool * p.slots + rank + 1) as u64);
            let entry = (SLOT_BASE + s as usize) * 4;
            nodes[entry..entry + 2].copy_from_slice(&stamp);
            nodes[entry + 3] = 1;
            let block = nodes[entry + 2] as usize;
            raw[6][block * 4 + 2] = 1;
            nodes.extend([stamp[0], stamp[1], s, 0]);
        }
        nodes.resize((queue + 1 + 2 * p.slots) * 4, 0);
    }
    raw[5] = nodes;
    raw[2][0] = 1;
    raw
}

fn list(raw: &Raw, pool: usize, capacity: usize) -> VecDeque<u32> {
    let n = &raw[5];
    let h = (POOL_BASE + 2 * pool) * 4;
    let mut prev = NONE;
    let mut s = n[h];
    let mut out = VecDeque::new();
    let mut unique = HashSet::new();
    while s != NONE {
        assert!((pool * capacity..(pool + 1) * capacity).contains(&(s as usize)));
        assert!(unique.insert(s), "linked cycle pool={pool} slot={s}");
        let at = (SLOT_BASE + s as usize) * 4;
        assert_eq!(n[at], prev, "reverse link pool={pool} slot={s}");
        assert!(matches!(n[at + 3], 1 | 2));
        let block = n[at + 2] as usize;
        assert_eq!(raw[6][block * 4 + 3], s);
        assert_eq!(raw[6][block * 4 + 2], n[at + 3]);
        out.push_back(s);
        prev = s;
        s = n[at + 1];
    }
    assert_eq!(n[h + 1], prev);
    out
}

fn check_lists(p: &Probe, got: &Raw, routed: &[u32]) {
    for pool in 0..2 {
        let mut want = list(&p.seed, pool, p.slots);
        let mut expected_blocks = std::collections::HashMap::new();
        for &s in &want {
            expected_blocks.insert(s, p.seed[5][(SLOT_BASE + s as usize) * 4 + 2]);
        }
        let mut requested = Vec::new();
        for r in 0..3 {
            let role = p.push[9 + r];
            if p.push[9..9 + r].contains(&role) || p.push[19 + r * 4] as usize != pool {
                continue;
            }
            for (i, &id) in routed.iter().enumerate() {
                let block = role + id;
                if routed[i + 1..].contains(&id) {
                    continue;
                }
                requested.push(block);
                let e = &p.seed[6][block as usize * 4..block as usize * 4 + 4];
                if e[2] == 1 {
                    let s = e[3];
                    let pos = want.iter().position(|&v| v == s).unwrap();
                    want.remove(pos);
                    want.push_back(s);
                }
            }
        }
        let h = (POOL_BASE + 2 * pool) * 4;
        let mut free = p.seed[5][h + 2];
        for r in 0..3 {
            let role = p.push[9 + r];
            if p.push[9..9 + r].contains(&role) || p.push[19 + r * 4] as usize != pool {
                continue;
            }
            for (i, &id) in routed.iter().enumerate() {
                if routed[..i].contains(&id) {
                    continue;
                }
                let block = role + id;
                let e = &p.seed[6][block as usize * 4..block as usize * 4 + 4];
                if e[2] != 0 {
                    continue;
                }
                let s = if free != NONE {
                    let s = free;
                    free = p.seed[5][(SLOT_BASE + s as usize) * 4 + 1];
                    s
                } else {
                    let s = want.pop_front().unwrap();
                    assert!(
                        !requested.contains(&expected_blocks[&s]),
                        "evicted current hit"
                    );
                    s
                };
                expected_blocks.insert(s, block);
                want.push_back(s);
            }
        }
        let actual = list(got, pool, p.slots);
        assert_eq!(actual, want, "LRU order pool={pool}");
        assert_eq!(got[5][h + 2], free);
        for &s in &actual {
            assert_eq!(
                got[5][(SLOT_BASE + s as usize) * 4 + 2],
                expected_blocks[&s]
            );
        }
    }
}

fn kernels(be: &VulkanBackend, rows: usize) -> (ComputeKernel, Vec<ComputeKernel>) {
    let index = match rows {
        1 => 0,
        2 => 1,
        _ => 2,
    };
    let prod = match rows {
        1 => crate::gemm::gpu_owned_prepare_topk_fused_overlap_spv(),
        2 => crate::gemm::gpu_owned_prepare_topk_fused_two_row_overlap_spv(),
        _ => crate::gemm::gpu_owned_prepare_topk_fused_many_row_spv(true),
    };
    let prod = be.kernel_sg(
        ["linked_oracle_1", "linked_oracle_2", "linked_oracle_many"][index],
        prod,
        11,
        GPU_OWNED_FAST_PUSH_BYTES,
        32,
    );
    let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_LINKED_OWNER_DIR").unwrap());
    let linked = (0..3)
        .map(|v| {
            let path = root.join(format!(
                "linked-{}-{v}.spv",
                if rows < 3 { rows } else { 4 }
            ));
            let words = std::fs::read(path).unwrap();
            let spv = ash::util::read_spv(&mut std::io::Cursor::new(words)).unwrap();
            be.kernel_sg(
                [
                    ["linked_v5_1_0", "linked_v5_1_1", "linked_v5_1_2"],
                    ["linked_v5_2_0", "linked_v5_2_1", "linked_v5_2_2"],
                    ["linked_v5_many_0", "linked_v5_many_1", "linked_v5_many_2"],
                ][index][v],
                &spv,
                11,
                GPU_OWNED_FAST_PUSH_BYTES,
                32,
            )
        })
        .collect();
    (prod, linked)
}

fn queries(be: &VulkanBackend) -> Queries<'_> {
    Queries {
        be,
        pool: unsafe {
            be.shared
                .device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
                .unwrap()
        },
    }
}

#[test]
#[ignore = "explicit idle GPU, external linked-owner SPIR-V; no expert payload"]
fn gpu_owned_linked_correctness_and_cost() {
    let be = backend();
    let q = queries(&be);
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    assert!(name.contains("7900 XTX"));
    eprintln!("LINKED_DEVICE {name}");
    let quick = std::env::var_os("MOE4ALL_LINKED_QUICK").is_some();
    for rows in if quick {
        &[1usize][..]
    } else {
        &[1usize, 2, 3, 4, 5, 6, 7, 8][..]
    } {
        let (fifo, linked) = kernels(&be, *rows);
        for (model, experts, used) in [("35b", 256, 8), ("flash", 512, 10)] {
            for pattern in if quick {
                &[Pattern::Distinct][..]
            } else {
                &[Pattern::Distinct, Pattern::Duplicate, Pattern::AllNan][..]
            } {
                for mixed in [false, true] {
                    let shape = Shape {
                        experts,
                        gating: 0,
                        overlap: true,
                        mixed,
                        pattern: *pattern,
                        ..Shape::new(*rows, used)
                    };
                    let p = Probe::new_geometry(&be, shape, 4096, EXPERTS, 23);
                    let lp = linked_probe(&be, &p);
                    let input = p.buffers[9].as_ref();
                    let run = |probe: &Probe, shader, reps, frames, input: &dyn Buffer, full| {
                        cost_tests::execute(
                            &be,
                            probe,
                            fifo,
                            shader,
                            shader,
                            if probe.seed[5][0] == 5 {
                                0x4c52_5531
                            } else {
                                u32::MAX
                            },
                            reps,
                            frames,
                            input,
                            &q,
                            full,
                        )
                    };
                    let (reference, _) = run(&p, fifo, 1, 1, input, true);
                    for (v, &shader) in linked.iter().enumerate() {
                        let (got, _) = run(&lp, shader, 1, 1, input, true);
                        for b in [0usize, 1, 2, 3, 8, 10] {
                            assert_eq!(
                                got[b], reference[b],
                                "model={model} rows={rows} mixed={mixed} variant={v} binding={b}"
                            );
                        }
                        assert_eq!(&got[5][8..10], &reference[5][8..10], "global counters");
                        for pool in 0..2 {
                            let at = (POOL_BASE + 2 * pool + 1) * 4;
                            assert_eq!(
                                &got[5][at..at + 3],
                                &reference[5][at..at + 3],
                                "pool counters"
                            );
                        }
                        check_lists(&lp, &got, &got[0][..shape.count()]);
                    }
                    eprintln!(
                        "LINKED_EXACT model={model} rows={rows} mixed={mixed} pattern={pattern:?} passed"
                    );
                    if !matches!(pattern, Pattern::Distinct) {
                        continue;
                    }
                    for reps in if mixed {
                        &[1usize][..]
                    } else {
                        &[1usize, 512][..]
                    } {
                        let inputs =
                            cost_tests::inputs(&be, shape, if *reps == 1 { 1 } else { 16 });
                        let mut samples = vec![Vec::new(); 4];
                        for round in 0..8 {
                            for j in 0..4 {
                                let i = if round % 2 == 0 { j } else { 3 - j };
                                let shader = if i == 0 { fifo } else { linked[i - 1] };
                                let probe = if i == 0 { &p } else { &lp };
                                let (raw, us) = run(
                                    probe,
                                    shader,
                                    *reps,
                                    if *reps == 1 { 1 } else { 16 },
                                    inputs.as_ref(),
                                    false,
                                );
                                assert_eq!(
                                    raw[3][shape.ordinal * RESIDENT_JOURNAL_WORDS
                                        + RESIDENT_JOURNAL_WORDS
                                        - 1],
                                    if mixed { 4 } else { 1 }
                                );
                                samples[i].push(us);
                            }
                        }
                        eprintln!(
                            "LINKED_COST {{\"model\":\"{model}\",\"rows\":{rows},\"mixed\":{mixed},\"repetitions\":{reps},\"fifo_bytes\":{},\"linked_bytes\":{},\"samples_us\":{:?}}}",
                            p.seed[5].len() * 4,
                            lp.seed[5].len() * 4,
                            samples
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit idle GPU; free slots, CPU jobs, capacity boundary, completed handoff and recovery"]
fn gpu_owned_linked_free_cpu_and_handoff() {
    let be = backend();
    let q = queries(&be);
    for rows in [1usize, 2, 3, 4, 5, 6, 7, 8] {
        let (fifo, linked) = kernels(&be, rows);
        // 8x16 crosses the 256-thread request prefix (three roles =>384 requests).
        for (experts, used) in [(256, 8), (512, 10), (512, 16)] {
            for case in 0..3 {
                let shape = Shape {
                    experts,
                    gating: 0,
                    overlap: true,
                    mixed: true,
                    ..Shape::new(rows, used)
                };
                let slots = if case == 2 { 2 * shape.count() } else { 4096 };
                let resident = if case == 2 { shape.count() } else { EXPERTS };
                let mut p = Probe::new_geometry(&be, shape, slots, resident, 23);
                if case == 0 {
                    add_free_slots(&mut p, 4);
                }
                if case == 1 {
                    let at = (p.push[9] as usize + 1) * 4;
                    p.seed[4][at..at + 2].fill(0);
                }
                let lp = linked_probe(&be, &p);
                let run = |p: &Probe, k| {
                    cost_tests::execute(
                        &be,
                        p,
                        fifo,
                        k,
                        k,
                        if p.seed[5][0] == 5 {
                            0x4c52_5531
                        } else {
                            u32::MAX
                        },
                        1,
                        1,
                        p.buffers[9].as_ref(),
                        &q,
                        true,
                    )
                    .0
                };
                let want = run(&p, fifo);
                for (v, &k) in linked.iter().enumerate() {
                    let got = run(&lp, k);
                    for b in [0usize, 1, 2, 3, 8, 10] {
                        assert_eq!(
                            got[b], want[b],
                            "extended rows={rows} case={case} variant={v} binding={b}"
                        );
                    }
                    check_lists(&lp, &got, &got[0][..shape.count()]);
                    let host = from_seed(&be, &p, completed_fifo_seed(&lp, &got));
                    let reimport = linked_probe(&be, &host);
                    let next = run(&reimport, k);
                    check_lists(&reimport, &next, &next[0][..shape.count()]);
                    assert_eq!(&next[0][..shape.count()], &got[0][..shape.count()]);
                    for b in [1usize, 10] {
                        assert_eq!(next[b], got[b]);
                    }
                    let mut recovery = from_seed(&be, &reimport, reimport.seed.clone());
                    recovery.push[12] = 1;
                    let recovered = run(&recovery, k);
                    assert_eq!(recovered[5], recovery.seed[5], "recovery touched LRU twice");
                    assert_eq!(recovered[6], recovery.seed[6]);
                }
                eprintln!("LINKED_EXTENDED rows={rows} experts={experts} case={case} passed");
            }
        }
    }
}
