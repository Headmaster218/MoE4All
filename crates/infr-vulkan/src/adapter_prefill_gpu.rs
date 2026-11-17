//! GPU-first Prefill; only inaccessible payloads enter the existing CPU upload service.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn record<'a>(
    be_: &'a VulkanBackend,
    graph: &Graph,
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
        let input = {
            let guard = be_.moe_pager().lock().unwrap();
            let session = guard.as_ref().unwrap();
            session.prefill_gpu_input()?
        };
        ps.prefill_gpu = match input {
            Some(input) => crate::pager::PrefillGpu::new(be_, input)?,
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
    }
    let Some(gpu) = ps.prefill_gpu.as_ref() else {
        return Ok(false);
    };
    let ordinal = ps.prefill_gpu_layers;
    if ordinal >= crate::recorder::RESIDENT_MAX_LAYERS {
        return Err(be("Prefill GPU layer log exhausted"));
    }
    let (blocks, windows, tape, geometry) = {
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
    // Private per-layer event objects outlive all pending segments, including errors.
    let event = if cpu_possible {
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
    let rc = rec.as_ref().unwrap();
    record(rc, moe_compute::MmqPart::GpuRoute)?;
    rc.prefill_owned_prepare(
        pool[&scratch.counts].as_ref(),
        tape.as_ref(),
        gpu,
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
    rc.arena_stream_barrier();
    if let Some(event) = event {
        rc.prefill_route_notice(event);
    }
    let copy_hits = rc.independent_dispatch_scope();
    rc.prefill_owned_payload(gpu);
    if !be_.cfg().paging.prefill_upload_async {
        rc.arena_stream_barrier();
    }
    record(rc, moe_compute::MmqPart::GpuHits)?;
    drop(copy_hits);
    ps.prefill_gpu_layers += 1;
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
    record(rc, moe_compute::MmqPart::GpuMisses)?;
    Ok(true)
}
