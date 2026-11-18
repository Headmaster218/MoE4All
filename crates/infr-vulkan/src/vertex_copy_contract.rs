//! Unit-only stage separation: autonomous BDA copies use vertex CU work;
//! GU/Down retain the optimized compute kernels. Nothing is rasterized.
use super::*;

#[path = "adaptive_copy_contract.rs"]
mod adaptive_copy;

struct VertexCopy {
    shared: Arc<VulkanShared>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    desc_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pass: vk::RenderPass,
    frame: vk::Framebuffer,
    times: Box<dyn Buffer>,
}
impl VertexCopy {
    fn new(f: &FullLayer<'_>, payload: &Payloads, traced: bool) -> Self {
        let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_VERTEX_PROBE_DIR").unwrap());
        let ilp = std::env::var("MOE4ALL_VERTEX_ILP").as_deref() == Ok("4");
        let name = format!(
            "copy{}{}.spv",
            if ilp { "-ilp4" } else { "" },
            if traced { "-clock" } else { "" }
        );
        let bytes = std::fs::read(root.join(name)).unwrap();
        Self::from_bytes(f, payload, &bytes, None)
    }
    fn from_bytes(
        f: &FullLayer<'_>,
        payload: &Payloads,
        bytes: &[u8],
        extra: Option<[&dyn Buffer; 2]>,
    ) -> Self {
        let be = f.f.be;
        let d = &be.shared.device;
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let times = raw(be, 8192 / 64 * 16);
        unsafe {
            let bindings: Vec<_> = (0..4)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .stage_flags(vk::ShaderStageFlags::VERTEX)
                })
                .collect();
            let desc_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .unwrap();
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[vk::DescriptorPoolSize::default()
                            .ty(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(4)]),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[desc_layout]),
                )
                .unwrap()[0];
            let buffers = [
                f.f.journal.as_ref(),
                payload.jobs[0].as_ref(),
                extra.map_or(times.as_ref(), |x| x[0]),
                extra.map_or(times.as_ref(), |x| x[1]),
            ];
            let infos: Vec<_> = buffers
                .iter()
                .map(|b| {
                    let b = Recorder::vkb_exact(*b);
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b.buffer)
                        .offset(b.offset)
                        .range(b.range)]
                })
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[desc_layout])
                        .push_constant_ranges(&[vk::PushConstantRange::default()
                            .stage_flags(vk::ShaderStageFlags::VERTEX)
                            .size(8)]),
                    None,
                )
                .unwrap();
            let pass = d
                .create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .subpasses(&[vk::SubpassDescription::default()
                            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)]),
                    None,
                )
                .unwrap();
            let frame = d
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .width(1)
                        .height(1)
                        .layers(1),
                    None,
                )
                .unwrap();
            let shader = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let stages = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(shader)
                .name(c"main")];
            let input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::POINT_LIST);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .rasterizer_discard_enable(true)
                .line_width(1.);
            let viewport = [vk::Viewport::default().width(1.).height(1.).max_depth(1.)];
            let scissor = [vk::Rect2D::default().extent(vk::Extent2D {
                width: 1,
                height: 1,
            })];
            let view = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewport)
                .scissors(&scissor);
            let multi = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend = vk::PipelineColorBlendStateCreateInfo::default();
            let ci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&input)
                .input_assembly_state(&assembly)
                .rasterization_state(&raster)
                .viewport_state(&view)
                .multisample_state(&multi)
                .color_blend_state(&blend)
                .layout(layout)
                .render_pass(pass);
            let pipeline = d
                .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
                .unwrap()[0];
            d.destroy_shader_module(shader, None);
            Self {
                shared: be.shared.clone(),
                pipeline,
                layout,
                desc_layout,
                pool,
                set,
                pass,
                frame,
                times,
            }
        }
    }
    fn record(&self, r: &Recorder<'_>, vertices: u32) {
        self.record_inner(r, vertices, None);
    }
    fn record_inner(&self, r: &Recorder<'_>, vertices: u32, indirect: Option<&dyn Buffer>) {
        let d = &self.shared.device;
        unsafe {
            d.cmd_begin_render_pass(
                r.cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.pass)
                    .framebuffer(self.frame)
                    .render_area(vk::Rect2D::default().extent(vk::Extent2D {
                        width: 1,
                        height: 1,
                    })),
                vk::SubpassContents::INLINE,
            );
            d.cmd_bind_pipeline(r.cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_descriptor_sets(
                r.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_push_constants(
                r.cmd,
                self.layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::cast_slice(&[0u32, vertices]),
            );
            if let Some(args) = indirect {
                let args = Recorder::vkb_exact(args);
                d.cmd_draw_indirect(r.cmd, args.buffer, args.offset, 1, 16);
            } else {
                d.cmd_draw(r.cmd, vertices, 1, 0, 0);
            }
            d.cmd_end_render_pass(r.cmd);
        }
    }
}
impl Drop for VertexCopy {
    fn drop(&mut self) {
        // All tapes and their final completion fences have retired before this owner.
        unsafe {
            let d = &self.shared.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.desc_layout, None);
            d.destroy_framebuffer(self.frame, None);
            d.destroy_render_pass(self.pass, None);
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Schedule {
    ComputeUg,
    ComputeUg256,
    ComputeUgIlp4,
    VertexJoined,
    VertexFull,
    VertexSerial,
}

fn join_vertex(r: &Recorder<'_>) {
    unsafe {
        r.be.shared.device.cmd_pipeline_barrier(
            r.cmd,
            vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
            &[],
            &[],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn tape(
    f: &FullLayer<'_>,
    p: &Plan,
    payload: &Payloads,
    vertex: &VertexCopy,
    sync: &Sync,
    kind: Schedule,
    vertices: u32,
    trace: Option<&Trace>,
) -> RecordedCmd {
    record(f.f.be, |r| {
        sync.begin(r);
        event_reset_boundary(r); // Include HOST/TRANSFER writes before both shader stages.
        let scope = r.independent_dispatch_scope();
        let gu = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.gu(f, p, r)
            } else {
                p.head.gu_activation(f, r, 1)
            }
        };
        let down = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.down(f, p, r)
            } else {
                p.down.record(f, r, 1)
            }
        };
        match kind {
            Schedule::ComputeUg | Schedule::ComputeUg256 | Schedule::ComputeUgIlp4 => {
                if let Some(t) = trace {
                    // The retained clock copy is local_size=1024. The 256-thread
                    // control is formal timing only, never given a mismatched trace.
                    assert!(matches!(kind, Schedule::ComputeUg));
                    t.copy(f, payload, r, vertices / 1024)
                } else {
                    let wide = matches!(kind, Schedule::ComputeUg);
                    let k = if matches!(kind, Schedule::ComputeUgIlp4) {
                        let root = std::path::PathBuf::from(
                            std::env::var_os("MOE4ALL_VERTEX_PROBE_DIR").unwrap(),
                        );
                        let bytes = std::fs::read(root.join("copy-compute-ilp4.spv")).unwrap();
                        let words: Vec<_> = bytes
                            .chunks_exact(4)
                            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                            .collect();
                        r.be.kernel_sg("vertex_overlap_copy_ilp4", &words, 2, 4, 32)
                    } else {
                        r.kernel(
                            if wide {
                                "gpu_resident_copy_payload1024"
                            } else {
                                "gpu_resident_copy_payload"
                            },
                            crate::gemm::gpu_resident_copy_payload_spv(wide),
                            2,
                            4,
                        )
                    };
                    r.dispatch(
                        k,
                        &[
                            Recorder::vkb(f.f.journal.as_ref()),
                            Recorder::vkb(payload.jobs[0].as_ref()),
                        ],
                        0,
                        bytemuck::bytes_of(&0u32),
                        vertices / if wide { 1024 } else { 256 },
                    );
                }
                gu(r);
                r.global_barrier();
                down(r);
            }
            Schedule::VertexJoined => {
                vertex.record(r, vertices);
                gu(r);
                join_vertex(r);
                down(r);
            }
            Schedule::VertexFull => {
                vertex.record(r, vertices);
                gu(r);
                r.global_barrier(); // COMPUTE-only source: copy remains independent.
                down(r);
                join_vertex(r);
            }
            Schedule::VertexSerial => {
                gu(r);
                r.global_barrier();
                down(r);
                event_reset_boundary(r);
                vertex.record(r, vertices);
                join_vertex(r);
            }
        }
        drop(scope);
        p.tail.record(f, r, &p.down);
        // Copy traces are vertex writes too, so publish that stage explicitly.
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier(
                r.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
        }
        sync.end(r);
    })
}

fn span(be: &VulkanBackend, b: &dyn Buffer, groups: usize) -> (u64, u64) {
    let bytes = fetch(be, b);
    assert!(bytes[bytes.len() - G..].iter().all(|&x| x == 0xa5));
    let ticks: &[u64] = bytemuck::cast_slice(&bytes[..groups * 16]);
    for pair in ticks.chunks_exact(2) {
        assert!(pair[0] > 0 && pair[1] >= pair[0]);
    }
    (
        ticks.chunks_exact(2).map(|x| x[0]).min().unwrap(),
        ticks.chunks_exact(2).map(|x| x[1]).max().unwrap(),
    )
}

#[test]
#[ignore = "explicit locked GPU; no model, vertex-stage copy experiment"]
fn vertex_stage_hit_copy_overlap() {
    assert_eq!(
        std::env::var("MOE4ALL_TEST_VERTEX_COPY").as_deref(),
        Ok("1")
    );
    let be = backend();
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    let queues = unsafe {
        be.shared
            .instance
            .get_physical_device_queue_family_properties(be.shared.physical_device)
    };
    assert!(queues[be.shared.queue_family_index as usize]
        .queue_flags
        .contains(vk::QueueFlags::GRAPHICS));
    println!(
        "VERTEX_DEVICE name={:?} driver={} family={}",
        unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) },
        props.driver_version,
        be.shared.queue_family_index
    );
    let full = std::env::var("MOE4ALL_VERTEX_MATRIX").as_deref() == Ok("1");
    let sync = Sync::new(&be);
    let shapes = [
        ("q5k", "35b_q5k", 2048, 512, [DType::Q5K; 3], 1),
        ("q5k", "35b_q5k", 2048, 512, [DType::Q5K; 3], 2),
        ("q5k", "35b_q5k", 2048, 512, [DType::Q5K; 3], 4),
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
            2,
        ),
        (
            "iq2s",
            "flash_iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            4,
        ),
        (
            "iq3s",
            "flash_iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
            1,
        ),
        (
            "iq3s",
            "flash_iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
            2,
        ),
        (
            "iq3s",
            "flash_iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
            4,
        ),
    ];
    for (fmt, name, ne, ff, dt, rows) in shapes {
        if !full && (rows == 2 || (fmt == "q5k" && rows == 4) || fmt == "iq3s") {
            continue;
        }
        let mut f = FullLayer::new(&be, name, ne, ff, dt, rows);
        f.input(1, 1.);
        let p = selected(&be, &device, fmt, rows);
        let mut payload = Payloads::new(&f, 1);
        payload.update(&mut f, 4, 0);
        let vertex = VertexCopy::new(&f, &payload, false);
        let specs = [
            (Schedule::ComputeUg, 8192),
            (Schedule::ComputeUg, 4096),
            (Schedule::ComputeUg256, 4096),
            (Schedule::ComputeUg256, 8192),
            (Schedule::ComputeUgIlp4, 4096),
            (Schedule::ComputeUgIlp4, 8192),
            (Schedule::VertexFull, 2048),
            (Schedule::VertexFull, 4096),
            (Schedule::VertexFull, 8192),
            (Schedule::VertexJoined, 4096),
            (Schedule::VertexSerial, 4096),
        ];
        let tapes: Vec<_> = specs
            .iter()
            .map(|&(kind, n)| tape(&f, &p, &payload, &vertex, &sync, kind, n, None))
            .collect();
        let misses: Vec<_> = if full { (0..=8).collect() } else { vec![4] };
        // A short isolated unit otherwise samples the clock ramp more than the
        // schedule. Warm the actual math before timing; source frames still
        // rotate identically in every formal round.
        for miss in misses {
            payload.update(&mut f, miss, 0);
            let (experts, want) = f.reference();
            let warm_started = std::time::Instant::now();
            while warm_started.elapsed() < std::time::Duration::from_millis(300) {
                for cmd in &tapes {
                    cmd.replay().unwrap();
                }
            }
            let mut samples = vec![vec![]; specs.len()];
            for round in 0..40 {
                payload.update(&mut f, miss, round + 71);
                let mut order: Vec<_> = (0..specs.len())
                    .map(|i| (i + round) % specs.len())
                    .collect();
                if round % 2 == 1 {
                    order.reverse();
                }
                for i in order {
                    if round == 0 {
                        f.poison();
                    }
                    tapes[i].replay().unwrap();
                    let us = sync.micros();
                    if round == 0 {
                        f.check(&want, false, false);
                        f.check(&experts, true, true);
                        f.guards();
                    }
                    if round >= 8 {
                        samples[i].push(us);
                    }
                }
            }
            for (&(kind, n), sample) in specs.iter().zip(&samples) {
                println!("VERTEX_RESULT fmt={fmt} rows={rows} miss={miss} kind={kind:?} vertices={n} gpu_us={} samples={sample:?}",median(sample.clone()));
            }
        }
        if !full && Trace::supported(&be) {
            payload.update(&mut f, 4, 0);
            let (experts, want) = f.reference();
            let traced_vertex = VertexCopy::new(&f, &payload, true);
            let trace = Trace::new(&f, &p);
            for &(kind, n) in &specs {
                if matches!(kind, Schedule::ComputeUg256 | Schedule::ComputeUgIlp4) {
                    continue;
                }
                let cmd = tape(
                    &f,
                    &p,
                    &payload,
                    &traced_vertex,
                    &sync,
                    kind,
                    n,
                    Some(&trace),
                );
                for round in 0..7 {
                    payload.update(&mut f, 4, 91 + round);
                    trace.reset(&be);
                    be.upload(traced_vertex.times.as_ref(), &vec![0u8; 8192 / 64 * 16])
                        .unwrap();
                    f.poison();
                    cmd.replay().unwrap();
                    let gpu = sync.micros();
                    f.check(&want, false, false);
                    f.check(&experts, true, true);
                    if round >= 3 {
                        let gu = span(
                            &be,
                            trace.buffers[0].as_ref(),
                            rows * P * ff.div_ceil((p.head.local / 64 * p.head.param) as usize),
                        );
                        let down = span(
                            &be,
                            trace.buffers[2].as_ref(),
                            rows * P * ne.div_ceil(p.down.nr as usize),
                        );
                        let copy = if matches!(kind, Schedule::ComputeUg) {
                            span(&be, trace.buffers[1].as_ref(), n as usize / 1024)
                        } else {
                            span(&be, traced_vertex.times.as_ref(), n as usize / 64)
                        };
                        let origin = gu.0.min(copy.0);
                        println!("VERTEX_TRACE fmt={fmt} rows={rows} kind={kind:?} vertices={n} gpu_us={gpu} gu_start={} gu_end={} down_start={} down_end={} copy_start={} copy_end={}",gu.0-origin,gu.1-origin,down.0-origin,down.1-origin,copy.0-origin,copy.1-origin);
                    }
                }
            }
        }
        f.readonly_guards();
    }
}
