//! Bounded device wake work, independent of model, pager, and elastic scratch lifetimes.
use crate::{be, recorder::RecordedCmd, Result, VulkanBackend};
use infr_core::{Backend, Buffer, BufferUsage};

pub struct DecodeWake {
    tape: RecordedCmd,
    // The recording contains this descriptor. Keep it alive until the recording drops.
    _cell: Box<dyn Buffer>,
    device: std::sync::Weak<crate::VulkanShared>,
    attempts: u64,
    completed: u64,
    host_us: u64,
}

impl DecodeWake {
    pub fn new(backend: &VulkanBackend, dispatches: usize) -> Result<Self> {
        if !(1..=512).contains(&dispatches) {
            return Err(be("Decode wake dispatches must be 1..=512"));
        }
        // Readback allocation is outside the unified elastic arena: a wake may never borrow
        // expert/KV/auxiliary space or retain a stale model scratch descriptor.
        let cell = backend.alloc(4, BufferUsage::Readback)?;
        backend.upload(cell.as_ref(), bytemuck::bytes_of(&1f32))?;
        let recorder = backend.recorder_persistent()?;
        // Order the private read/write cell across replays as well as within each replay.
        recorder.seed_barrier();
        for _ in 0..dispatches {
            recorder.scale(cell.as_ref(), 1., 1);
        }
        Ok(Self {
            tape: recorder.finish_record()?,
            _cell: cell,
            device: std::sync::Arc::downgrade(&backend.shared),
            attempts: 0,
            completed: 0,
            host_us: 0,
        })
    }

    pub fn run(&mut self, backend: &VulkanBackend) -> Result<()> {
        self.attempts += 1;
        if self.device.as_ptr() != std::sync::Arc::as_ptr(&backend.shared) {
            return Err(be("Decode wake belongs to another device"));
        }
        // An auxiliary phase or real forward already keeps this device busy. Do not wait for
        // it and do not change its execution-edge/prepared-command state.
        let Ok(_lease) = backend.unified_exec.try_write() else {
            return Ok(());
        };
        let start = std::time::Instant::now();
        self.tape.replay_isolated()?;
        self.host_us += start.elapsed().as_micros() as u64;
        self.completed += 1;
        Ok(())
    }
}

impl Drop for DecodeWake {
    fn drop(&mut self) {
        tracing::info!(
            attempts = self.attempts,
            completed = self.completed,
            host_us = self.host_us,
            "Decode wake qualification summary"
        );
    }
}
