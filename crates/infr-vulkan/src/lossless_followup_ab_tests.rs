//! Explicit GPU experiments; external SPIR-V is never selected by production.
use super::*;
use infr_core::backend::BufferUsage;

fn external_shader(key: &str) -> Vec<u32> {
    let bytes = std::fs::read(std::env::var(key).expect("external SPIR-V required")).unwrap();
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn timed(
    be: &VulkanBackend,
    kernel: ComputeKernel,
    buffers: &[vk::DescriptorBufferInfo],
    push: &[u32],
    grid: (u32, u32),
    reps: usize,
) -> f64 {
    timed_outputs(be, kernel, buffers, push, grid, reps, 1)
}

fn timed_outputs(
    be: &VulkanBackend,
    kernel: ComputeKernel,
    buffers: &[vk::DescriptorBufferInfo],
    push: &[u32],
    grid: (u32, u32),
    reps: usize,
    n_out: usize,
) -> f64 {
    let device = &be.shared.device;
    let pool = unsafe {
        device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )
    }
    .unwrap();
    let rec = be.recorder().unwrap();
    unsafe {
        device.cmd_reset_query_pool(rec.cmd, pool, 0, 2);
        device.cmd_write_timestamp(rec.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
    }
    for _ in 0..reps {
        rec.dispatch3(
            kernel,
            buffers,
            n_out,
            bytemuck::cast_slice(push),
            grid.0,
            grid.1,
            1,
        );
    }
    unsafe {
        device.cmd_write_timestamp(rec.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
    }
    rec.finish().unwrap();
    let mut ticks = [0u64; 2];
    unsafe {
        device
            .get_query_pool_results(
                pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
            .unwrap();
        device.destroy_query_pool(pool, None);
    }
    (ticks[1] - ticks[0]) as f64 * be.shared.submit_timestamp_period_ns as f64
        / 1000.0
        / reps as f64
}

fn read_output(be: &VulkanBackend, output: &dyn Buffer, len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len + 64];
    be.download(output, &mut bytes).unwrap();
    assert!(bytes[len..].iter().all(|b| *b == 0xa5));
    assert!(bytes[..len]
        .chunks_exact(4)
        .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()));
    bytes
}

#[allow(clippy::too_many_arguments)]
fn compare(
    be: &VulkanBackend,
    old: ComputeKernel,
    new: ComputeKernel,
    buffers: &[vk::DescriptorBufferInfo],
    push: &[u32],
    grid: (u32, u32),
    output: &dyn Buffer,
    len: usize,
    label: &str,
) {
    be.upload(output, &vec![0xa5; len + 64]).unwrap();
    timed(be, old, buffers, push, grid, 2);
    let expected = read_output(be, output, len);
    be.upload(output, &vec![0xa5; len + 64]).unwrap();
    timed(be, new, buffers, push, grid, 2);
    assert_eq!(
        expected,
        read_output(be, output, len),
        "{label}: full output differs"
    );
    // These microkernels otherwise finish before the device has left its idle clocks.
    let warm_until = std::time::Instant::now() + std::time::Duration::from_millis(250);
    while std::time::Instant::now() < warm_until {
        timed(be, old, buffers, push, grid, 4);
        timed(be, new, buffers, push, grid, 4);
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..3 {
        a.push(timed(be, old, buffers, push, grid, 4));
        b.push(timed(be, new, buffers, push, grid, 4));
        b.push(timed(be, new, buffers, push, grid, 4));
        a.push(timed(be, old, buffers, push, grid, 4));
    }
    println!("AB {label} old_us={a:?} new_us={b:?}");
}

fn backend() -> VulkanBackend {
    let mut config = infr_core::config::Config::default();
    config.device.dev =
        infr_core::config::Config::load_from_layers(&[infr_core::config::env::parse(&|key| {
            std::env::var(key).ok()
        })
        .unwrap()])
        .device
        .dev;
    VulkanBackend::new_with(Arc::new(config)).unwrap()
}

#[test]
#[ignore = "explicit external-SPIR-V flat quantization grid overhead GPU A/B"]
fn quant_grid_overhead_ab() {
    let be = backend();
    let old = be.kernel_sg(
        "quant_grid_old",
        &external_shader("MOE4ALL_AB_OLD_SPV"),
        4,
        12,
        32,
    );
    let new = be.kernel_sg(
        "quant_grid_new",
        &external_shader("MOE4ALL_AB_NEW_SPV"),
        4,
        12,
        32,
    );
    for (m, k) in [(128usize, 1536usize), (512, 960)] {
        let values: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37 % 1001) as f32 - 500.0) / 73.0)
            .collect();
        let a = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
        be.upload(a.as_ref(), bytemuck::cast_slice(&values))
            .unwrap();
        let blocks = m * k / 32;
        let q = be.alloc(m * k + 64, BufferUsage::Activations).unwrap();
        let d = be.alloc(blocks * 2 + 64, BufferUsage::Activations).unwrap();
        let s = be.alloc(blocks * 2 + 64, BufferUsage::Activations).unwrap();
        let buffers = [
            Recorder::vkb(a.as_ref()),
            Recorder::vkb(q.as_ref()),
            Recorder::vkb(d.as_ref()),
            Recorder::vkb(s.as_ref()),
        ];
        let push = [m as u32, k as u32, 32];
        let grid = (blocks.div_ceil(4) as u32, 1);
        let read = || {
            [
                (q.as_ref(), m * k),
                (d.as_ref(), blocks * 2),
                (s.as_ref(), blocks * 2),
            ]
            .into_iter()
            .map(|(b, len)| {
                let mut bytes = vec![0; len + 64];
                be.download(b, &mut bytes).unwrap();
                assert!(bytes[len..].iter().all(|x| *x == 0xa5));
                bytes
            })
            .collect::<Vec<_>>()
        };
        for b in [q.as_ref(), d.as_ref(), s.as_ref()] {
            be.upload(b, &vec![0xa5; b.len_bytes()]).unwrap();
        }
        timed_outputs(&be, old, &buffers, &push, grid, 2, 3);
        let expected = read();
        for b in [q.as_ref(), d.as_ref(), s.as_ref()] {
            be.upload(b, &vec![0xa5; b.len_bytes()]).unwrap();
        }
        timed_outputs(&be, new, &buffers, &push, grid, 2, 3);
        assert_eq!(expected, read());
        let until = std::time::Instant::now() + std::time::Duration::from_millis(250);
        while std::time::Instant::now() < until {
            timed_outputs(&be, old, &buffers, &push, grid, 16, 3);
            timed_outputs(&be, new, &buffers, &push, grid, 16, 3);
        }
        let (mut ta, mut tb) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            ta.push(timed_outputs(&be, old, &buffers, &push, grid, 32, 3));
            tb.push(timed_outputs(&be, new, &buffers, &push, grid, 32, 3));
            tb.push(timed_outputs(&be, new, &buffers, &push, grid, 32, 3));
            ta.push(timed_outputs(&be, old, &buffers, &push, grid, 32, 3));
        }
        println!("AB quant_grid m={m} k={k} old_us={ta:?} new_us={tb:?}");
    }
}

#[test]
#[ignore = "explicit external-SPIR-V Q4_K header cache GPU A/B"]
fn q4k_header_cache_ab() {
    let be = backend();
    let paged = std::env::var_os("MOE4ALL_AB_HEADER_PAGED").is_some();
    let expert = paged || std::env::var_os("MOE4ALL_AB_HEADER_EXPERT").is_some();
    let nbind = if paged {
        8
    } else if expert {
        7
    } else {
        5
    };
    let pc_bytes = if paged { 28 } else { 24 };
    let old = be.kernel(
        "q4k_header_old",
        &external_shader("MOE4ALL_AB_OLD_SPV"),
        nbind,
        pc_bytes,
    );
    let new = be.kernel(
        "q4k_header_new",
        &external_shader("MOE4ALL_AB_NEW_SPV"),
        nbind,
        pc_bytes,
    );
    for (m, k, n, base) in [
        // Ordinary MMQ requires whole BM64 tiles. Partial expert rows have a distinct ABI.
        (64usize, 512usize, 128usize, 32usize),
        (128, 2048, 512, 256),
        (512, 6144, 1024, 0),
    ] {
        let base = if paged { 0 } else { base };
        let bank_bytes = (n * k + base).div_ceil(256) * 144;
        let mut weights: Vec<u8> = (0..bank_bytes * if expert { 3 } else { 1 })
            .map(|i| (i.wrapping_mul(37) + i / 144 * 13) as u8)
            .collect();
        for (i, block) in weights.chunks_exact_mut(144).enumerate() {
            block[..2].copy_from_slice(&(0x2000u16 + (i * 37 % 0x1c00) as u16).to_le_bytes());
            block[2..4].copy_from_slice(&(0x1800u16 + (i * 19 % 0x1c00) as u16).to_le_bytes());
        }
        let w = be.alloc(weights.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &weights).unwrap();
        // Existing expert tiles stage a full BM64, including rows beyond the last bucket.
        let activation_rows = m + if expert { 64 } else { 0 };
        let a: Vec<u8> = (0..activation_rows * k)
            .map(|i| (i.wrapping_mul(17) % 255) as u8)
            .collect();
        let qa = be.alloc(a.len(), BufferUsage::Activations).unwrap();
        be.upload(qa.as_ref(), &a).unwrap();
        let scales: Vec<u8> = (0..activation_rows * k / 32)
            .flat_map(|i| (0x2000u16 + (i * 53 % 0x1c00) as u16).to_le_bytes())
            .collect();
        let d = be.alloc(scales.len(), BufferUsage::Activations).unwrap();
        be.upload(d.as_ref(), &scales).unwrap();
        let len = m * n * 4;
        let out = be.alloc(len + 64, BufferUsage::Activations).unwrap();
        let addr = w.device_addr().unwrap();
        let mut push = vec![
            if expert { bank_bytes as u32 } else { m as u32 },
            n as u32,
            k as u32,
            base as u32,
            addr as u32,
            (addr >> 32) as u32,
        ];
        let mut buffers = vec![
            Recorder::vkb(qa.as_ref()),
            Recorder::vkb(d.as_ref()),
            Recorder::vkb(d.as_ref()),
            Recorder::vkb(qa.as_ref()),
            Recorder::vkb(out.as_ref()),
        ];
        let mut held: Vec<Box<dyn Buffer>> = Vec::new();
        let mut grid = ((m.div_ceil(64) * (n / 64)) as u32, 1);
        if expert {
            let first = if m >= 128 { 65 } else { 3 };
            let counts = [0u32, first as u32, (m - first) as u32];
            let offsets = [0u32, 0, first as u32];
            if paged {
                // A nonzero LUT window, invalid absent-expert entry, and reversed active banks.
                let addresses: Vec<u32> = [
                    0u64,
                    0,
                    0,
                    addr + (2 * bank_bytes) as u64,
                    addr + bank_bytes as u64,
                ]
                .into_iter()
                .flat_map(|a| [a as u32, (a >> 32) as u32])
                .collect();
                let lut = be
                    .alloc(addresses.len() * 4, BufferUsage::Activations)
                    .unwrap();
                be.upload(lut.as_ref(), bytemuck::cast_slice(&addresses))
                    .unwrap();
                buffers.insert(buffers.len() - 1, Recorder::vkb(lut.as_ref()));
                held.push(lut);
                push[0] = 0;
                push[3] = 2;
                push.push(bank_bytes as u32);
            }
            for values in [&counts, &offsets] {
                let b = be
                    .alloc(values.len() * 4, BufferUsage::Activations)
                    .unwrap();
                be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
                buffers.insert(buffers.len() - 1, Recorder::vkb(b.as_ref()));
                held.push(b);
            }
            grid = (((m - first).max(first).div_ceil(64) * (n / 64)) as u32, 3);
        }
        compare(
            &be,
            old,
            new,
            &buffers,
            &push,
            grid,
            out.as_ref(),
            len,
            &format!("q4k_header m={m} k={k} n={n} base={base} expert={expert} paged={paged}"),
        );
        for (buffer, expected) in [
            (w.as_ref(), weights.as_slice()),
            (qa.as_ref(), a.as_slice()),
            (d.as_ref(), scales.as_slice()),
        ] {
            let mut actual = vec![0; expected.len()];
            be.download(buffer, &mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
#[ignore = "explicit external-SPIR-V NCFA raw K prefetch GPU A/B"]
fn ncfa_raw_k_prefetch_ab() {
    let be = backend();
    let old = be.kernel(
        "ncfa_raw_k_old",
        &external_shader("MOE4ALL_AB_OLD_SPV"),
        4,
        36,
    );
    let new = be.kernel(
        "ncfa_raw_k_new",
        &external_shader("MOE4ALL_AB_NEW_SPV"),
        4,
        36,
    );
    for (rows, kv, nh, nkv, hd) in [
        (1usize, 63usize, 4usize, 2usize, 64usize),
        (3, 64, 4, 2, 128),
        (5, 65, 4, 2, 100),
        (31usize, 513usize, 4usize, 2usize, 64usize),
        (33, 97, 4, 1, 100),
        (128, 2176, 4, 2, 128),
        (256, 2304, 4, 2, 128),
    ] {
        let ring = std::env::var_os("MOE4ALL_AB_NCFA_RING").is_some();
        let cap = if ring { kv.min(512) } else { kv };
        let specials = std::env::var_os("MOE4ALL_AB_NCFA_SPECIALS").is_some();
        let input = |len: usize, salt: usize| {
            (0..len)
                .flat_map(|i| {
                    let bits = if specials && i.is_multiple_of(7) {
                        [0u16, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400][(i / 7 + salt) % 7]
                    } else {
                        half::f16::from_f32((((i * 37 + salt) % 1001) as f32 - 500.0) / 251.0)
                            .to_bits()
                    };
                    bits.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let qdata = input(rows * nh * hd, 1);
        let kdata = input(cap * nkv * hd, 3);
        let vdata = input(cap * nkv * hd, 7);
        let q = be.alloc(qdata.len(), BufferUsage::Activations).unwrap();
        be.upload(q.as_ref(), &qdata).unwrap();
        let k = be.alloc(kdata.len(), BufferUsage::KvCache).unwrap();
        be.upload(k.as_ref(), &kdata).unwrap();
        let v = be.alloc(vdata.len(), BufferUsage::KvCache).unwrap();
        be.upload(v.as_ref(), &vdata).unwrap();
        let len = rows * nh * hd * 4;
        let out = be.alloc(len + 64, BufferUsage::Activations).unwrap();
        let push = [
            rows as u32,
            kv as u32,
            nh as u32,
            nkv as u32,
            hd as u32,
            (kv - rows) as u32,
            if ring { cap.min(128) as u32 } else { 0 },
            0,
            (cap * nkv * hd) as u32,
        ];
        let buffers = [
            Recorder::vkb(q.as_ref()),
            Recorder::vkb(k.as_ref()),
            Recorder::vkb(v.as_ref()),
            Recorder::vkb(out.as_ref()),
        ];
        compare(
            &be,
            old,
            new,
            &buffers,
            &push,
            ((rows.div_ceil(16) * nh) as u32, 1),
            out.as_ref(),
            len,
            &format!("ncfa rows={rows} kv={kv} hd={hd} ring={ring}"),
        );
        for (buffer, expected) in [
            (q.as_ref(), qdata.as_slice()),
            (k.as_ref(), kdata.as_slice()),
            (v.as_ref(), vdata.as_slice()),
        ] {
            let mut actual = vec![0; expected.len()];
            be.download(buffer, &mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}
