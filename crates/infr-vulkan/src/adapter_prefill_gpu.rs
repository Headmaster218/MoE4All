//! GPU-first Prefill; only inaccessible payloads enter the existing CPU upload service.
use super::*;

#[derive(Clone)]
pub(super) struct Entry {
    op: usize,
    ordinal: usize,
    blocks: [u32; 3],
    windows: [u32; 3],
    geometry: [u32; 12],
    cursor: usize,
    _notice: Option<Arc<prefill_producer::Notice>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record<'a>(
    be_: &'a VulkanBackend,
    graph: &Graph,
    op_idx: usize,
    op: &Op,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    pool: &ScratchPool,
    scratch: &PagedMmqScratch,
    roles: [usize; 3],
    experts: usize,
    input: &dyn Buffer,
    output: &dyn Buffer,
    ids: &dyn Buffer,
    weights: &dyn Buffer,
    down_scale: Option<&dyn Buffer>,
) -> Result<bool> {
    if ps.prefill_gpu.is_none() && !ps.prefill_gpu_declined {
        // A CPU-only MoE later in this graph must not mutate a still-GPU-owned pager.
        // Decline before the first admission, so heterogeneous graphs keep a clean fallback.
        let compatible = !be_.dense_paged()
            && graph.ops.iter().all(|op| {
                let Op::MoeFfn {
                    x,
                    ne,
                    n_used,
                    n_ff_exp,
                    n_expert,
                    act,
                    weight_before,
                    ..
                } = op
                else {
                    return true;
                };
                let rows = graph.desc(*x).numel() / (*ne as usize);
                *act == infr_core::graph::Activation::Silu
                    && !*weight_before
                    && *n_expert <= 512
                    && be_.can_silu_quant_q8(rows * *n_used as usize, *n_ff_exp as usize)
                    && paged_mmq_scratch_requests(be_, graph, op).is_some()
            });
        if !compatible {
            ps.prefill_gpu_declined = true;
            return Ok(false);
        }
        let input = {
            let guard = be_.moe_pager().lock().unwrap();
            let session = guard.as_ref().unwrap();
            session.prefill_gpu_input()?
        };
        ps.prefill_gpu = match input {
            Some(input) => crate::pager::PrefillGpu::new(be_, input)?.map(Arc::new),
            None => None,
        };
        if let Some(gpu) = ps.prefill_gpu.as_ref() {
            let mut guard = be_.moe_pager().lock().unwrap();
            let session = guard.as_mut().unwrap();
            if !session.prefill_gpu_capacity() {
                ps.prefill_gpu = None;
            } else {
                session.gpu_decode_owner = Some(Arc::clone(&gpu.owner));
                gpu.owner.begin(be_, session)?;
            }
        }
        ps.prefill_gpu_declined = ps.prefill_gpu.is_none();
        if ps
            .prefill_gpu
            .as_ref()
            .is_some_and(|g| g.continuation.is_some())
        {
            ps.prefill_gpu_producer = prefill_producer::Producer::new(be_)?;
        }
    }
    let Some(gpu) = ps.prefill_gpu.clone() else {
        return Ok(false);
    };
    let resumed = ps.prefill_gpu_resume.take();
    let ordinal = resumed.unwrap_or(ps.prefill_gpu_layers);
    if ordinal >= crate::recorder::RESIDENT_MAX_LAYERS {
        return Err(be("Prefill GPU layer log exhausted"));
    }
    let (blocks, windows, tape, geometry) = if resumed.is_some() {
        let e = &ps.prefill_gpu_entries[ordinal];
        let guard = be_.moe_pager().lock().unwrap();
        (
            e.blocks,
            e.windows,
            guard.as_ref().unwrap().retained_tape(),
            e.geometry,
        )
    } else {
        let mut guard = be_.moe_pager().lock().unwrap();
        let session = guard.as_mut().unwrap();
        let params = gpu.owner.role_params(session, &roles)?;
        let blocks = [params[0], params[1], params[2]];
        let geometry = gpu
            .owner
            .owned_role_geometry(blocks, experts as u32)
            .ok_or_else(|| be("Prefill GPU role geometry missing"))?;
        let windows = [
            session.resident_lut_coordinates(&mut ps.tape_cursor, roles[0], experts)?,
            session.resident_lut_coordinates(&mut ps.tape_cursor, roles[1], experts)?,
            session.resident_lut_coordinates(&mut ps.tape_cursor, roles[2], experts)?,
        ];
        (blocks, windows, session.retained_tape(), geometry)
    };
    let banks = std::array::from_fn(|r| moe_compute::ExpertBank::Paged {
        arena: 0,
        stride: 0,
        tape: tape.as_ref(),
        window: windows[r] as usize,
    });
    let record = |rc: &Recorder<'_>, part| {
        moe_compute::record_mmq_part(
            graph, op, rc, pool, scratch, banks, input, output, ids, weights, down_scale, experts,
            part,
        )
    };
    let Op::MoeFfn {
        x,
        ne,
        n_used,
        n_ff_exp,
        ..
    } = op
    else {
        unreachable!()
    };
    let rows = graph.desc(*x).numel() / (*ne as usize);
    let pairs = rows * (*n_used as usize);
    let hf = scratch.hit_first.unwrap().map(|key| pool[&key].as_ref());
    let cpu_possible = !gpu.banks_mapped(blocks, experts);
    // CPU recovery retains its qualified complete-H workspace contract. Autonomous copies
    // default to GU unless this command actually acquired an independent native SDMA entry.
    let full_hit = cpu_possible;
    // Private per-layer event objects outlive all pending segments, including errors.
    let event = if cpu_possible && gpu.continuation.is_none() {
        if ps.prefill_gpu_notices.is_none() {
            ps.prefill_gpu_notices = Some(ResidentNotices::new(be_, 0)?);
        }
        let notices = ps.prefill_gpu_notices.as_mut().unwrap();
        let event = unsafe {
            be_.shared
                .device
                .create_event(&ash::vk::EventCreateInfo::default(), None)
        }
        .map_err(|e| be(format!("Prefill fallback notice: {e}")))?;
        notices.events.push(event);
        Some(event)
    } else {
        None
    };
    let notice = if resumed.is_none() && cpu_possible {
        if let Some(producer) = &ps.prefill_gpu_producer {
            let (notice, result) = producer.enqueue(Arc::clone(&gpu), ordinal)?;
            ps.prefill_gpu_results.insert(ordinal, result);
            Some(notice)
        } else {
            None
        }
    } else {
        None
    };
    let rc = rec.as_ref().unwrap();
    if resumed.is_some() {
        rc.prefill_owned_publish(&gpu, ordinal);
        record(rc, moe_compute::MmqPart::GpuMisses)?;
        begin_pending(rc, ps);
        return Ok(true);
    }
    if let Some(c) = &gpu.continuation {
        rc.end_conditional();
        rc.prefill_continue(c, gpu.work.as_ref(), ordinal, 0);
        rc.begin_immutable_conditional_at(c.flags.as_ref(), ordinal);
        ps.prefill_gpu_entries.push(Entry {
            op: op_idx,
            ordinal,
            blocks,
            windows,
            geometry,
            cursor: ps.tape_cursor,
            _notice: notice.clone(),
        });
    }
    record(rc, moe_compute::MmqPart::GpuRoute)?;
    rc.prefill_owned_prepare(
        pool[&scratch.counts].as_ref(),
        tape.as_ref(),
        &gpu,
        experts,
        pairs,
        ordinal,
        blocks,
        windows,
        geometry,
    );
    rc.moe_prefill_partition(
        pool[&scratch.counts].as_ref(),
        pool[&scratch.offsets].as_ref(),
        tape.as_ref(),
        hf,
        experts,
        0,
        windows.map(|x| x as usize),
        [0u32; 16],
        *n_ff_exp as usize,
        Some(gpu.work.as_ref()),
    );
    record(rc, moe_compute::MmqPart::GpuArgs)?;
    if let Some(c) = &gpu.continuation {
        rc.prefill_continue(c, gpu.work.as_ref(), ordinal, 1);
    }
    rc.arena_stream_barrier();
    if let Some(event) = event {
        rc.prefill_route_notice(event);
    }
    if let Some(notice) = &notice {
        rc.prefill_route_notice(notice.event);
    }
    let auxiliary = !cpu_possible
        && be_.shared.auxiliary_compute_family.is_some()
        && be_.cfg().paging.prefill_gpu_copy_mode == infr_core::config::PrefillCopyMode::CuAux;
    if auxiliary {
        use crate::prefill_copy_queue::{CopySync, Dependency};
        let sync = match &ps.prefill_copy_sync {
            Some(sync) => Arc::clone(sync),
            None => {
                let sync = CopySync::new(be_)?;
                ps.prefill_copy_sync = Some(Arc::clone(&sync));
                sync
            }
        };
        // Recovery may replay an ordinal. Timeline generations cannot be replayed.
        let value = ps
            .prefill_copy_serial
            .checked_add(1)
            .ok_or_else(|| be("Prefill copy timeline exhausted"))?;
        ps.prefill_copy_serial = value;
        rc.end_conditional();
        rc.copy_dependency(Dependency {
            sync: Arc::clone(&sync),
            auxiliary: false,
            wait_value: None,
            signal_value: Some(value),
        })?;
        submit_prefill_compute(be_, rec, ps, pool)?;

        let copy = Recorder::new_auxiliary_copy(
            be_,
            Dependency {
                sync: Arc::clone(&sync),
                auxiliary: true,
                wait_value: Some(value),
                signal_value: Some(value),
            },
        )?;
        if let Some(c) = &gpu.continuation {
            copy.begin_immutable_conditional_at(c.flags.as_ref(), ordinal);
        }
        copy.prefill_owned_payload(&gpu);
        copy.end_conditional();
        ps.prefill_aux_pending.push(copy.finish_nowait()?);

        let hits = be_.recorder()?;
        if !be_.cfg().paging.prefill_upload_async {
            hits.copy_dependency(Dependency {
                sync: Arc::clone(&sync),
                auxiliary: false,
                wait_value: Some(value),
                signal_value: None,
            })?;
        }
        hits.seed_barrier();
        if let Some(c) = &gpu.continuation {
            hits.begin_immutable_conditional_at(c.flags.as_ref(), ordinal);
        }
        record(
            &hits,
            if full_hit {
                moe_compute::MmqPart::GpuHits
            } else {
                moe_compute::MmqPart::GpuHitsGu
            },
        )?;
        hits.end_conditional();
        *rec = Some(hits);
        submit_prefill_compute(be_, rec, ps, pool)?;

        let tail = be_.recorder()?;
        tail.copy_dependency(Dependency {
            sync,
            auxiliary: false,
            wait_value: Some(value),
            signal_value: None,
        })?;
        tail.seed_barrier();
        ps.prefill_gpu_layers += 1;
        begin_pending(&tail, ps);
        tail.prefill_owned_publish(&gpu, ordinal);
        record(
            &tail,
            if full_hit {
                moe_compute::MmqPart::GpuMisses
            } else {
                moe_compute::MmqPart::GpuMissesGu
            },
        )?;
        if !full_hit {
            record(&tail, moe_compute::MmqPart::GpuDown)?;
        }
        *rec = Some(tail);
        return Ok(true);
    }
    let copy_hits = rc.independent_dispatch_scope();
    // Auto prefers qualified native SDMA; explicit transports keep their existing copy route.
    // CU/GU remains the fallback when capability, source, metadata or IB admission declines.
    let prefer_khr =
        be_.cfg().paging.prefill_gpu_copy_mode == infr_core::config::PrefillCopyMode::Khr;
    // KHR copy commands ignore conditional rendering. A mixed-source forward
    // can skip later argument-generation dispatches during CPU recovery; CU
    // copies obey that predicate, whereas KHR could replay stale arguments.
    let khr = (!cpu_possible && gpu.continuation.is_none() && prefer_khr)
        .then_some(gpu.khr.as_ref())
        .flatten();
    let stream = if !cpu_possible && khr.is_none() && hf[6].device_addr().is_some() {
        rc.prefill_progress_payload(&gpu, blocks, experts)
    } else {
        None
    };
    let native_copy = if stream.is_some() {
        true
    } else if let Some(copy) = khr {
        copy.record(
            rc,
            gpu.work.as_ref(),
            gpu.jobs.as_ref(),
            gpu.directory.as_ref(),
            gpu.spans.as_ref(),
        );
        false
    } else {
        rc.prefill_owned_payload(&gpu)
    };
    let full_hit = full_hit || (native_copy && be_.cfg().paging.prefill_hit_first_full);
    tracing::debug!(
        rows,
        full_hit,
        native_copy,
        cpu_possible,
        stream = stream.is_some(),
        "Hit-first Prefill schedule selected"
    );
    if !be_.cfg().paging.prefill_upload_async {
        if let Some(copy) = khr {
            copy.join(rc);
        }
        rc.arena_stream_barrier();
    }
    record(
        rc,
        if full_hit {
            moe_compute::MmqPart::GpuHits
        } else {
            moe_compute::MmqPart::GpuHitsGu
        },
    )?;
    drop(copy_hits);
    if let Some(copy) = khr {
        copy.join(rc);
    }
    ps.prefill_gpu_layers += 1;
    if let Some(stream) = stream {
        for wave in 0..stream.state.policy.waves {
            // Each predicate is written once by its predecessor, before this scope;
            // never change the current scope's predicate while its readers run.
            rc.begin_immutable_conditional_at(
                stream.state.buffer.as_ref(),
                crate::recorder::prefill_stream::FLAGS + wave,
            );
            stream.collect(rc, gpu.work.as_ref(), Some(hf[6]), wave);
            rc.moe_prefill_partition(
                pool[&scratch.counts].as_ref(),
                pool[&scratch.offsets].as_ref(),
                tape.as_ref(),
                hf,
                experts,
                0,
                windows.map(|x| x as usize),
                [0; 16],
                *n_ff_exp as usize,
                Some(stream.state.buffer.as_ref()),
            );
            record(rc, moe_compute::MmqPart::GpuHits)?;
            rc.end_conditional();
        }
        rc.prefill_owned_publish(&gpu, ordinal);
        record(rc, moe_compute::MmqPart::GpuReduce)?;
        return Ok(true);
    }
    if gpu.continuation.is_some() {
        rc.end_conditional();
        begin_pending(rc, ps);
    }
    if let Some(event) = event {
        // The same command buffer is already computing H and copying every mapped M.
        submit_prefill_compute(be_, rec, ps, pool)?;
        let next = be_.recorder()?;
        next.seed_barrier();
        *rec = Some(next);
        let mut spins = 0;
        while !unsafe { be_.shared.device.get_event_status(event) }
            .map_err(|e| be(format!("Prefill notice query: {e}")))?
        {
            if ps
                .compute_pending
                .back()
                .map_or(Ok(true), |pending| pending.is_complete())?
            {
                if unsafe { be_.shared.device.get_event_status(event) }
                    .map_err(|e| be(format!("Prefill notice recheck: {e}")))?
                {
                    break;
                }
                return Err(be("Prefill completed without route notice"));
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        let gpu = ps.prefill_gpu.as_ref().unwrap();
        let header = gpu.read_words(gpu.work.as_ref(), 16)?;
        if header[0] != 1 {
            return Err(be("Prefill GPU admission rejected the routed set"));
        }
        if header[2] != 0 {
            let plan = {
                let guard = be_.moe_pager().lock().unwrap();
                gpu.cpu_upload_plan(guard.as_ref().unwrap(), &header)?
            };
            // CPU uses only GPU-selected slots; it never reads or mutates the LRU.
            let (upload, leases) = plan.execute(be_)?;
            upload.record(rec.as_ref().unwrap())?;
            ps.prefill_gpu_host_leases.extend(leases);
        }
    }
    let gpu = ps.prefill_gpu.as_ref().unwrap();
    let rc = rec.as_ref().unwrap();
    rc.prefill_owned_publish(gpu, ordinal);
    record(
        rc,
        if full_hit {
            moe_compute::MmqPart::GpuMisses
        } else {
            moe_compute::MmqPart::GpuMissesGu
        },
    )?;
    if !full_hit {
        record(rc, moe_compute::MmqPart::GpuDown)?;
    }
    Ok(true)
}

pub(super) fn begin_pending(rc: &Recorder<'_>, ps: &PagedStream) {
    if let Some(c) = ps
        .prefill_gpu
        .as_ref()
        .and_then(|g| g.continuation.as_ref())
    {
        rc.begin_conditional(c.control.as_ref());
    }
}

/// Retire a predicated epoch only at its end. Actual GPU-only layers never need a CPU checkpoint.
pub(super) fn recover<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    pool: &ScratchPool,
    segments: &mut std::collections::VecDeque<crate::recorder::PendingSegment>,
) -> Result<Option<usize>> {
    let Some(gpu) = ps.prefill_gpu.clone() else {
        return Ok(None);
    };
    let Some(c) = &gpu.continuation else {
        return Ok(None);
    };
    if let Some(r) = rec.as_ref() {
        r.end_conditional();
        r.publish_host_reads();
    }
    if rec.is_some() {
        submit_prefill_compute(be_, rec, ps, pool)?;
    }
    for s in segments.drain(..) {
        s.wait()?;
    }
    ps.drain()?;
    let control = gpu.read_words(c.control.as_ref(), 4)?;
    if control[1] == 0 {
        for (_, result) in ps.prefill_gpu_results.drain() {
            if result
                .recv()
                .map_err(|_| be("Prefill CPU producer disconnected"))??
                .is_some()
            {
                return Err(be("Unexpected Prefill CPU job without stop"));
            }
        }
        return Ok(None);
    }
    let ordinal = control[1] as usize - 1;
    let entry = ps
        .prefill_gpu_entries
        .get(ordinal)
        .cloned()
        .ok_or_else(|| be("Invalid Prefill pause ordinal"))?;
    if entry.ordinal != ordinal || control[2] != 1 {
        return Err(be("GPU Prefill admission failed before CPU recovery"));
    }
    let header = gpu.read_words(gpu.work.as_ref(), 16)?;
    let mut completion = None;
    for (index, result) in ps.prefill_gpu_results.drain() {
        if let Some(value) = result
            .recv()
            .map_err(|_| be("Prefill CPU producer disconnected"))??
        {
            if index != ordinal || completion.is_some() {
                return Err(be("Prefill CPU response differs from stop ordinal"));
            }
            completion = Some(value);
        }
    }
    let completion = match completion {
        Some(v) => v,
        None => {
            let plan = {
                let guard = be_.moe_pager().lock().unwrap();
                gpu.cpu_upload_plan(guard.as_ref().unwrap(), &header)?
            };
            let (upload, leases) = plan.execute(be_)?;
            prefill_producer::Completion {
                upload: Some(upload),
                transfer: 0,
                leases,
            }
        }
    };
    be_.upload(c.control.as_ref(), bytemuck::cast_slice(&[1u32, 0, 0, 0]))?;
    let next = be_.recorder()?;
    next.seed_barrier();
    if let Some(upload) = completion.upload {
        upload.record(&next)?;
    }
    if completion.transfer != 0 {
        next.wait_for_dedicated_transfer(completion.transfer);
    }
    ps.prefill_gpu_host_leases.extend(completion.leases);
    if let Some(producer) = &ps.prefill_gpu_producer {
        producer.announced.store(usize::MAX, Ordering::Release);
    }
    ps.prefill_gpu_entries.truncate(ordinal + 1);
    ps.prefill_gpu_layers = ordinal + 1;
    ps.tape_cursor = entry.cursor;
    ps.prefill_gpu_resume = Some(ordinal);
    *rec = Some(next);
    Ok(Some(entry.op))
}
