//! Prefill-only unit: same MMQ grouping, real host copies, stage-scoped overlap.
use super::*;
#[cfg(target_os = "windows")]
#[path = "sdma_expert_prefill_contract.rs"]
mod sdma_expert_prefill_contract;

#[cfg(target_os = "windows")]
#[path = "sdma_paired_prefill_contract.rs"]
mod sdma_paired_prefill_contract;

struct Graphics {
    shared: Arc<VulkanShared>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    desc_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pass: vk::RenderPass,
    frame: vk::Framebuffer,
}
impl Graphics {
    fn new(be: &VulkanBackend, payload: &Payload) -> Self {
        let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_PREFILL_STAGE_SPV").unwrap());
        let bytes = std::fs::read(root.join("vertex.spv")).unwrap();
        let d = &be.shared.device;
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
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
                payload.work.as_ref(),
                payload.jobs.as_ref(),
                payload.directory.as_ref(),
                payload.spans.as_ref(),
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
                            .size(4)]),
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
                bytemuck::bytes_of(&vertices),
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
impl Drop for Graphics {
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

fn external(be: &VulkanBackend, name: &str, bindings: usize, push: u32) -> ComputeKernel {
    let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_PREFILL_STAGE_SPV").unwrap());
    let bytes = std::fs::read(root.join(format!("{name}.spv"))).unwrap();
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    be.kernel_sg(
        Box::leak(format!("prefill_stage_{name}").into_boxed_str()),
        &words,
        bindings,
        push,
        32,
    )
}
fn boundary(r: &Recorder<'_>, vertex: bool) {
    unsafe {
        r.be.shared.device.cmd_pipeline_barrier(
            r.cmd,
            if vertex {
                vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
            } else {
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST
            },
            if vertex {
                vk::PipelineStageFlags::COMPUTE_SHADER
            } else {
                vk::PipelineStageFlags::ALL_COMMANDS
            },
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(
                    vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE
                        | if vertex {
                            vk::AccessFlags::empty()
                        } else {
                            vk::AccessFlags::HOST_WRITE
                        },
                )
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | if vertex {
                            vk::AccessFlags::empty()
                        } else {
                            vk::AccessFlags::INDIRECT_COMMAND_READ
                        },
                )],
            &[],
            &[],
        );
    }
}
fn publish(r: &Recorder<'_>) {
    unsafe {
        r.be.shared.device.cmd_pipeline_barrier(
            r.cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ)],
            &[],
            &[],
        );
    }
}
struct Shared {
    weights: [Box<dyn Buffer>; 3],
    gate_weight: Box<dyn Buffer>,
    gate: Box<dyn Buffer>,
    scratch: Vec<Box<dyn Buffer>>,
    output: Box<dyn Buffer>,
}
impl Shared {
    fn new<const R: usize, const E: usize, const U: usize>(f: &FixtureShape<'_, R, E, U>) -> Self {
        let padded = R + PAD_ROWS;
        let sizes = [
            padded * NE,
            padded * (NE / 32) * 2,
            padded * (NE / 32) * 2,
            padded * NFF * 4,
            padded * NFF * 4,
            padded * NFF,
            padded * (NFF / 32) * 2,
            padded * (NFF / 32) * 2,
            padded * NE * 4,
        ];
        Self {
            weights: std::array::from_fn(|role| bank(f.be, DType::Q8_0, 970 + role as u32, 1)),
            gate_weight: upload(
                f.be,
                &(0..NE)
                    .map(|i| (i as f32 * 0.03).sin() * 0.001)
                    .collect::<Vec<_>>(),
            ),
            gate: make(f.be, R * 4),
            scratch: sizes.into_iter().map(|n| make(f.be, n)).collect(),
            output: make(f.be, R * NE * 4),
        }
    }
    fn prefix<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
    ) {
        r.quant_q8(
            f.x.as_ref(),
            self.scratch[0].as_ref(),
            self.scratch[1].as_ref(),
            self.scratch[2].as_ref(),
            R,
            NE,
        );
        r.linear_f32(
            self.gate_weight.as_ref(),
            f.x.as_ref(),
            self.gate.as_ref(),
            R,
            NE,
            1,
        );
    }
    fn gu<const R: usize>(&self, r: &Recorder<'_>) {
        for role in 0..2 {
            if role == 1 {
                r.suppress_sync(true);
            }
            r.matmul_mmq(
                DType::Q8_0,
                self.scratch[0].as_ref(),
                self.scratch[1].as_ref(),
                self.scratch[2].as_ref(),
                self.weights[role].as_ref(),
                0,
                self.scratch[3 + role].as_ref(),
                R,
                NE,
                NFF,
            );
            if role == 1 {
                r.suppress_sync(false);
            }
        }
    }
    fn post<const R: usize>(&self, r: &Recorder<'_>) {
        r.silu_mul_quant_q8(
            self.scratch[3].as_ref(),
            Some(self.scratch[4].as_ref()),
            self.scratch[5].as_ref(),
            self.scratch[6].as_ref(),
            self.scratch[7].as_ref(),
            R,
            NFF,
            None,
        );
        r.matmul_mmq(
            DType::Q8_0,
            self.scratch[5].as_ref(),
            self.scratch[6].as_ref(),
            self.scratch[7].as_ref(),
            self.weights[2].as_ref(),
            0,
            self.scratch[8].as_ref(),
            R,
            NFF,
            NE,
        );
    }
    fn merge<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
    ) {
        r.moe_shared_expert_add(
            f.dst.as_ref(),
            self.scratch[8].as_ref(),
            self.gate.as_ref(),
            self.output.as_ref(),
            R,
            NE,
        );
    }
    fn read<const R: usize>(&self, be: &VulkanBackend) -> Vec<u8> {
        let mut out = vec![0; R * NE * 4];
        be.download(self.output.as_ref(), &mut out).unwrap();
        out
    }
    fn check(&self, be: &VulkanBackend) {
        for b in self.scratch.iter().chain([&self.gate, &self.output]) {
            let mut bytes = vec![0; b.len_bytes()];
            be.download(b.as_ref(), &mut bytes).unwrap();
            assert!(bytes[bytes.len() - GUARD..].iter().all(|&v| v == 0xa5));
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    CuGu,
    CuFull,
    VertexGu,
    VertexFull,
    Serial,
    Auto,
}
#[derive(Clone, Copy, Debug)]
struct Spec {
    mode: Mode,
    threads: u32,
    local: u32,
}
fn hit_gu<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    part: &Partition,
    shared: &Shared,
    r: &Recorder<'_>,
) {
    // Prefix/input quantization has completed. These four GEMMs write disjoint
    // outputs, read only resident Hit/Shared weights, and do not consume copied
    // Miss weights. Keep the same dependency proof in both candidate schedules:
    // neither a Gate->Up nor a routed->Shared barrier may fence the CU copy.
    r.suppress_sync(true);
    if part.hits != 0 {
        part.matrix(f, r, false, 0);
        part.matrix(f, r, false, 1);
    }
    shared.gu::<R>(r);
    r.suppress_sync(false);
}
fn cu(r: &Recorder<'_>, p: &Payload, spec: Spec, args: Option<&dyn Buffer>) {
    let k = external(r.be, &format!("cu{}", spec.local), 4, 0);
    let bs = [
        Recorder::vkb(p.work.as_ref()),
        Recorder::vkb(p.jobs.as_ref()),
        Recorder::vkb(p.directory.as_ref()),
        Recorder::vkb(p.spans.as_ref()),
    ];
    if let Some(args) = args {
        let a = Recorder::vkb_exact(args);
        r.dispatch_indirect(k, &bs, 0, &[], a.buffer, a.offset + 16);
    } else {
        r.dispatch(k, &bs, 0, &[], spec.threads / spec.local);
    }
}
#[allow(clippy::too_many_arguments)]
fn tape<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    part: &Partition,
    p: &Payload,
    gfx: &Graphics,
    shared: &Shared,
    args: &dyn Buffer,
    s: &Sync,
    spec: Spec,
) -> RecordedCmd {
    record(f.be, |r| {
        s.begin(r);
        part.prefix(f, r);
        shared.prefix(f, r);
        boundary(r, false);
        let auto = matches!(spec.mode, Mode::Auto);
        let vertex = matches!(spec.mode, Mode::VertexGu | Mode::VertexFull | Mode::Auto);
        let full = matches!(spec.mode, Mode::CuFull | Mode::VertexFull | Mode::Auto);
        if auto {
            let k = external(f.be, "select", 3, 0);
            r.dispatch(
                k,
                &[
                    Recorder::vkb(p.work.as_ref()),
                    Recorder::vkb(part.hf[4].as_ref()),
                    Recorder::vkb(args),
                ],
                1,
                &[],
                1,
            );
            boundary(r, false);
        }
        let overlap = r.independent_dispatch_scope();
        if vertex {
            gfx.record_inner(r, spec.threads, auto.then_some(args));
        }
        if !vertex || auto {
            cu(r, p, spec, auto.then_some(args));
        }
        if matches!(spec.mode, Mode::Serial) {
            boundary(r, true);
        }
        hit_gu(f, part, shared, r);
        if full {
            part.post(f, r, false);
            shared.post::<R>(r);
        }
        if vertex {
            boundary(r, true);
        }
        drop(overlap);
        p.join(r, false);
        part.tail(f, r, full);
        if !full {
            shared.post::<R>(r);
        }
        shared.merge(f, r);
        publish(r);
        s.end(r);
    })
}

fn check<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    shared: &Shared,
    want: &[u8],
) {
    assert_eq!(
        shared.read::<R>(f.be),
        want,
        "Prefill partition/shared result differs"
    );
    f.check_guard();
    shared.check(f.be);
}
fn verify_weights<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    source: &[Vec<u8>; 3],
) {
    for (b, want) in f.weights.iter().zip(source) {
        let mut bytes = vec![0; b.len_bytes()];
        f.be.download(b.as_ref(), &mut bytes).unwrap();
        assert_eq!(&bytes[..want.len()], want);
    }
}
fn isolation<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    part: &Partition,
    payloads: &[Payload; 2],
    graphics: &[Graphics],
    shared: &Shared,
    s: &Sync,
    missing: usize,
) {
    // Prepared buckets/quantized inputs are retained from the completed full
    // units. These separate probes exclude prefix, Miss math and final merge.
    let tapes: Vec<Vec<_>> = payloads
        .iter()
        .enumerate()
        .map(|(frame, p)| {
            (0..9)
                .map(|mode| {
                    record(f.be, |r| {
                        s.begin(r);
                        boundary(r, false);
                        if matches!(mode, 0 | 7 | 8) {
                            cu(
                                r,
                                p,
                                Spec {
                                    mode: Mode::CuGu,
                                    threads: 4096,
                                    local: 256,
                                },
                                None,
                            );
                        }
                        if matches!(mode, 1 | 4 | 5 | 6) {
                            graphics[frame].record(r, 4096);
                        }
                        if mode == 6 {
                            boundary(r, true);
                        }
                        if matches!(mode, 2..=8) {
                            hit_gu(f, part, shared, r);
                            if matches!(mode, 3 | 5 | 6 | 8) {
                                part.post(f, r, false);
                                shared.post::<R>(r);
                            }
                        }
                        boundary(r, true);
                        publish(r);
                        s.end(r);
                    })
                })
                .collect()
        })
        .collect();
    let mut times = vec![vec![]; 9];
    for round in 0..20 {
        let mut order: Vec<_> = (0..9).map(|i| (i + round) % 9).collect();
        if round % 2 != 0 {
            order.reverse();
        }
        for mode in order {
            tapes[round % 2][mode].replay().unwrap();
            if round >= 4 {
                times[mode].push(s.micros());
            }
        }
    }
    for (mode, sample) in times.into_iter().enumerate() {
        println!("PREFILL_STAGE_ISOLATE rows={R} fmt={:?} missing={missing} mode={mode} gpu_us={} samples={sample:?}",f.dtypes[0],median(&mut sample.clone()));
    }
}

fn suite<const R: usize>(be: &VulkanBackend, dt: [DType; 3], cases: &[usize]) {
    const E: usize = 512;
    const U: usize = 10;
    let f = FixtureShape::<R, E, U>::new(be, dt);
    let shared = Shared::new(&f);
    let sync = Sync::new(be);
    let original: [Vec<u8>; 3] =
        std::array::from_fn(|role| bank_bytes_count(dt[role], 70 + role as u32 * 1000, E));
    let baseline = record(be, |r| {
        f.prefix(r);
        shared.prefix(&f, r);
        f.chain(r, 0, E, f.counts.as_ref(), f.offsets.as_ref());
        shared.gu::<R>(r);
        shared.post::<R>(r);
        f.reduce(r);
        shared.merge(&f, r);
        r.publish_host_reads();
    });
    for &missing in cases {
        let hits = E - missing;
        // Match the actual sparse expert grouping: skewed assignment hits and
        // unique weight hits are different quantities, never one common ratio.
        let hit_pairs = if hits == E {
            R * U
        } else if hits == 0 {
            0
        } else {
            R * U * 85 / 100
        };
        let ids: Vec<u32> = (0..R * U)
            .map(|i| {
                if hits == 0 || hits == E {
                    (i % E) as u32
                } else if i < hit_pairs {
                    (i % hits) as u32
                } else {
                    (hits + (i - hit_pairs) % (E - hits)) as u32
                }
            })
            .collect();
        be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
            .unwrap();
        for (b, data) in f.weights.iter().zip(&original) {
            be.upload(b.as_ref(), data).unwrap();
        }
        baseline.replay().unwrap();
        let want = shared.read::<R>(be);
        let readonly: Vec<_> = [
            f.x.as_ref(),
            f.ids.as_ref(),
            f.wts.as_ref(),
            shared.gate_weight.as_ref(),
            shared.weights[0].as_ref(),
            shared.weights[1].as_ref(),
            shared.weights[2].as_ref(),
        ]
        .into_iter()
        .map(|b| {
            let mut bytes = vec![0; b.len_bytes()];
            be.download(b, &mut bytes).unwrap();
            (b, bytes)
        })
        .collect();
        assert!(bytemuck::cast_slice::<u8, f32>(&want)
            .iter()
            .all(|v| v.is_finite()));
        let part = Partition::new(&f, hits);
        let payloads = [Payload::new(&f, hits), Payload::new(&f, hits)];
        let graphics: Vec<_> = payloads.iter().map(|p| Graphics::new(be, p)).collect();
        let args: Vec<_> = (0..2).map(|_| make(be, 48)).collect();
        let specs = [
            Spec {
                mode: Mode::CuGu,
                threads: 2048,
                local: 256,
            },
            Spec {
                mode: Mode::CuGu,
                threads: 4096,
                local: 256,
            },
            Spec {
                mode: Mode::CuGu,
                threads: 8192,
                local: 256,
            },
            Spec {
                mode: Mode::CuGu,
                threads: 4096,
                local: 64,
            },
            Spec {
                mode: Mode::CuFull,
                threads: 2048,
                local: 256,
            },
            Spec {
                mode: Mode::Serial,
                threads: 2048,
                local: 256,
            },
            Spec {
                mode: Mode::VertexGu,
                threads: 2048,
                local: 256,
            },
            Spec {
                mode: Mode::VertexGu,
                threads: 4096,
                local: 256,
            },
            Spec {
                mode: Mode::VertexGu,
                threads: 8192,
                local: 256,
            },
            Spec {
                mode: Mode::VertexFull,
                threads: 2048,
                local: 256,
            },
            Spec {
                mode: Mode::VertexFull,
                threads: 4096,
                local: 256,
            },
            Spec {
                mode: Mode::VertexFull,
                threads: 8192,
                local: 256,
            },
            Spec {
                mode: Mode::Auto,
                threads: 4096,
                local: 256,
            },
        ];
        let tapes: Vec<Vec<_>> = payloads
            .iter()
            .enumerate()
            .map(|(frame, p)| {
                specs
                    .iter()
                    .map(|&spec| {
                        tape(
                            &f,
                            &part,
                            p,
                            &graphics[frame],
                            &shared,
                            args[frame].as_ref(),
                            &sync,
                            spec,
                        )
                    })
                    .collect()
            })
            .collect();
        println!("PREFILL_STAGE_CASE rows={R} fmt={:?} missing={missing} hit_assignments={hit_pairs} assignments={} copy_bytes={} source_frames=2",dt[0],R*U,payloads[0].bytes);
        let warm = Instant::now();
        while warm.elapsed() < std::time::Duration::from_millis(300) {
            for t in &tapes[0] {
                t.replay().unwrap();
            }
        }
        let mut times = vec![vec![]; specs.len()];
        for round in 0..24 {
            let frame = round % 2;
            let mut order: Vec<_> = (0..specs.len())
                .map(|i| (i + round) % specs.len())
                .collect();
            if round % 2 != 0 {
                order.reverse();
            }
            for i in order {
                tapes[frame][i].replay().unwrap();
                let us = sync.micros();
                if round == 0 {
                    check(&f, &shared, &want);
                    verify_weights(&f, &original);
                }
                if matches!(specs[i].mode, Mode::Auto) && (round == 0 || round == 23) {
                    let mut words = [0u32; 12];
                    be.download(args[frame].as_ref(), bytemuck::cast_slice_mut(&mut words))
                        .unwrap();
                    assert_eq!(words[7] != 0, missing != 0 && hit_pairs != 0);
                    assert_eq!(words[8], hit_pairs as u32);
                    assert_eq!(words[9], (R * U - hit_pairs) as u32);
                    assert_eq!(words[10], (missing * 3) as u32);
                }
                if round >= 8 {
                    times[i].push(us);
                }
            }
        }
        for (&spec, t) in specs.iter().zip(times) {
            let med = median(&mut t.clone());
            println!("PREFILL_STAGE_RESULT rows={R} fmt={:?} missing={missing} mode={:?} threads={} local={} gpu_us={med} samples={t:?}",dt[0],spec.mode,spec.threads,spec.local);
        }
        check(&f, &shared, &want);
        verify_weights(&f, &original);
        for (b, want) in readonly {
            let mut bytes = vec![0; b.len_bytes()];
            be.download(b, &mut bytes).unwrap();
            assert_eq!(bytes, want, "read-only input changed");
        }
        if missing != 0 && missing != E {
            isolation(&f, &part, &payloads, &graphics, &shared, &sync, missing);
        }
        f.check_guard();
        shared.check(be);
        verify_weights(&f, &original);
    }
}

#[test]
#[ignore = "locked GPU Prefill expert-unit only; no model"]
fn prefill_stage_separated_copy() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    let matrix = std::env::var("MOE4ALL_PREFILL_STAGE_MATRIX").as_deref() == Ok("1");
    let formats = if matrix {
        vec![
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        ]
    } else {
        vec![[DType::Iq2S, DType::Iq2S, DType::Iq4Nl]]
    };
    for dt in formats {
        let cases = if matrix {
            vec![64, 128, 256]
        } else {
            vec![0, 128, 512]
        };
        suite::<256>(&be, dt, &cases);
        if matrix {
            suite::<512>(&be, dt, &cases);
        }
    }
}
