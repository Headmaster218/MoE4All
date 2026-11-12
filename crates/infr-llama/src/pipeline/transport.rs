use std::sync::{Arc, Condvar, Mutex};

use anyhow::{anyhow, Result};

use super::ActivationFrame;

#[derive(Default)]
pub(crate) struct DeviceStageTransport {
    pub outbound: Option<infr_vulkan::activation_link::ActivationSender>,
    pub inbound: Option<infr_vulkan::activation_link::ActivationReceiver>,
    pub sequence: std::sync::atomic::AtomicU64,
}

struct HostSlot {
    id: usize,
    values: Vec<f32>,
}

struct HostRingInner {
    slots: usize,
    slot_values: usize,
    free: Mutex<Vec<HostSlot>>,
    available: Condvar,
}

/// Fixed-capacity host activation ring used by the Windows host-bounce transport.
///
/// Every slot is allocated at construction. Acquiring, filling, handing off and returning a slot
/// performs no heap allocation. These are pageable host allocations, not pinned DMA storage.
/// A full ring blocks the producer, providing bounded backpressure.
#[derive(Clone)]
pub struct HostActivationRing {
    inner: Arc<HostRingInner>,
}

impl HostActivationRing {
    pub fn new(slots: usize, slot_values: usize) -> Result<Self> {
        if slots == 0 || slot_values == 0 {
            return Err(anyhow!(
                "host activation ring needs positive slot count and capacity"
            ));
        }
        let bytes = slots
            .checked_mul(slot_values)
            .and_then(|n| n.checked_mul(4));
        anyhow::ensure!(
            bytes.is_some_and(|n| n <= isize::MAX as usize),
            "host activation ring size overflows the host address space"
        );
        let mut free = Vec::new();
        free.try_reserve_exact(slots)
            .map_err(|e| anyhow!("host ring slots: {e}"))?;
        for id in 0..slots {
            let mut values = Vec::new();
            values
                .try_reserve_exact(slot_values)
                .map_err(|e| anyhow!("host ring storage: {e}"))?;
            values.resize(slot_values, 0.0);
            free.push(HostSlot { id, values });
        }
        Ok(Self {
            inner: Arc::new(HostRingInner {
                slots,
                slot_values,
                free: Mutex::new(free),
                available: Condvar::new(),
            }),
        })
    }

    pub fn slots(&self) -> usize {
        self.inner.slots
    }

    pub fn slot_values(&self) -> usize {
        self.inner.slot_values
    }

    pub fn available_slots(&self) -> usize {
        self.inner
            .free
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    fn check_len(&self, values: usize) -> Result<()> {
        if values > self.inner.slot_values {
            return Err(anyhow!(
                "activation needs {values} f32 values, host ring slot holds {}",
                self.inner.slot_values
            ));
        }
        Ok(())
    }

    pub fn acquire(&self, values: usize) -> Result<HostActivationLease> {
        self.check_len(values)?;
        let mut free = self
            .inner
            .free
            .lock()
            .map_err(|_| anyhow!("host activation ring lock was poisoned"))?;
        while free.is_empty() {
            free = self
                .inner
                .available
                .wait(free)
                .map_err(|_| anyhow!("host activation ring lock was poisoned"))?;
        }
        let slot = free.pop().expect("non-empty host ring free list");
        Ok(HostActivationLease {
            inner: Arc::clone(&self.inner),
            slot: Some(slot),
            used: values,
        })
    }

    pub fn try_acquire(&self, values: usize) -> Result<Option<HostActivationLease>> {
        self.check_len(values)?;
        let mut free = self
            .inner
            .free
            .lock()
            .map_err(|_| anyhow!("host activation ring lock was poisoned"))?;
        Ok(free.pop().map(|slot| HostActivationLease {
            inner: Arc::clone(&self.inner),
            slot: Some(slot),
            used: values,
        }))
    }

    pub fn copy_frame(&self, frame: &ActivationFrame) -> Result<HostActivation> {
        let residual_values = frame.residual().len();
        let wide_values = frame.wide_residual().map_or(0, <[f32]>::len);
        let mut lease = self.acquire(residual_values + wide_values)?;
        let (residual, wide) = lease.values_mut().split_at_mut(residual_values);
        residual.copy_from_slice(frame.residual());
        if let Some(src) = frame.wide_residual() {
            wide.copy_from_slice(src);
        }
        Ok(HostActivation {
            lease,
            rows: frame.rows(),
            hidden: frame.hidden(),
            residual_values,
            wide_values,
        })
    }

    pub fn acquire_frame(
        &self,
        rows: usize,
        hidden: usize,
        wide_values: usize,
    ) -> Result<HostActivation> {
        if rows == 0 || hidden == 0 {
            return Err(anyhow!("host activation shape must be positive"));
        }
        let residual_values = rows
            .checked_mul(hidden)
            .ok_or_else(|| anyhow!("host activation shape overflows usize"))?;
        let lease = self.acquire(
            residual_values
                .checked_add(wide_values)
                .ok_or_else(|| anyhow!("host activation size overflows usize"))?,
        )?;
        Ok(HostActivation {
            lease,
            rows,
            hidden,
            residual_values,
            wide_values,
        })
    }
}

/// Exclusive ownership of one preallocated ring slot. Dropping the lease returns the exact same
/// allocation to the producer and wakes one blocked acquisition.
pub struct HostActivationLease {
    inner: Arc<HostRingInner>,
    slot: Option<HostSlot>,
    used: usize,
}

impl HostActivationLease {
    pub fn slot_id(&self) -> usize {
        self.slot.as_ref().expect("live host ring lease").id
    }

    pub fn capacity(&self) -> usize {
        self.slot
            .as_ref()
            .expect("live host ring lease")
            .values
            .len()
    }

    pub fn values(&self) -> &[f32] {
        &self.slot.as_ref().expect("live host ring lease").values[..self.used]
    }

    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.slot.as_mut().expect("live host ring lease").values[..self.used]
    }

    #[cfg(test)]
    fn allocation_ptr(&self) -> *const f32 {
        self.slot
            .as_ref()
            .expect("live host ring lease")
            .values
            .as_ptr()
    }
}

impl Drop for HostActivationLease {
    fn drop(&mut self) {
        let Some(slot) = self.slot.take() else {
            return;
        };
        let mut free = self
            .inner
            .free
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        free.push(slot);
        drop(free);
        self.inner.available.notify_one();
    }
}

/// Shape metadata plus a leased host slot. Vulkan upload code can consume `residual()` and
/// `wide_residual()` directly; `to_owned_frame` exists only for compatibility/oracle paths.
pub struct HostActivation {
    lease: HostActivationLease,
    rows: usize,
    hidden: usize,
    residual_values: usize,
    wide_values: usize,
}

impl HostActivation {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn slot_id(&self) -> usize {
        self.lease.slot_id()
    }

    pub fn residual(&self) -> &[f32] {
        &self.lease.values()[..self.residual_values]
    }

    pub fn residual_mut(&mut self) -> &mut [f32] {
        &mut self.lease.values_mut()[..self.residual_values]
    }

    pub fn wide_residual(&self) -> Option<&[f32]> {
        (self.wide_values != 0).then(|| {
            &self.lease.values()[self.residual_values..self.residual_values + self.wide_values]
        })
    }

    pub fn wide_residual_mut(&mut self) -> Option<&mut [f32]> {
        (self.wide_values != 0).then(|| {
            &mut self.lease.values_mut()
                [self.residual_values..self.residual_values + self.wide_values]
        })
    }

    pub fn bytes(&self) -> usize {
        (self.residual_values + self.wide_values) * std::mem::size_of::<f32>()
    }

    pub fn to_owned_frame(&self) -> Result<ActivationFrame> {
        ActivationFrame::new(
            self.rows,
            self.hidden,
            self.residual().to_vec(),
            self.wide_residual().map(<[f32]>::to_vec),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn slot_allocation_is_reused_without_moving() {
        let ring = HostActivationRing::new(1, 16).unwrap();
        let first = ring.acquire(8).unwrap();
        let id = first.slot_id();
        let ptr = first.allocation_ptr();
        drop(first);
        let second = ring.acquire(12).unwrap();
        assert_eq!(second.slot_id(), id);
        assert_eq!(second.allocation_ptr(), ptr);
        assert_eq!(second.capacity(), 16);
    }

    #[test]
    fn full_ring_blocks_until_a_lease_returns() {
        let ring = HostActivationRing::new(1, 4).unwrap();
        let held = ring.acquire(4).unwrap();
        let waiter = ring.clone();
        let (tx, rx) = mpsc::channel();
        let join = std::thread::spawn(move || {
            let lease = waiter.acquire(1).unwrap();
            tx.send(lease.slot_id()).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_millis(25)).is_err());
        drop(held);
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), 0);
        join.join().unwrap();
    }

    #[test]
    fn activation_shape_and_wide_sideband_survive_the_ring() {
        let ring = HostActivationRing::new(2, 32).unwrap();
        let frame = ActivationFrame::new(
            2,
            3,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            Some(vec![7.0; 12]),
        )
        .unwrap();
        let packet = ring.copy_frame(&frame).unwrap();
        assert_eq!(packet.rows(), 2);
        assert_eq!(packet.hidden(), 3);
        assert_eq!(packet.residual(), frame.residual());
        assert_eq!(packet.wide_residual(), frame.wide_residual());
        assert_eq!(packet.bytes(), frame.bytes());
        assert_eq!(packet.to_owned_frame().unwrap(), frame);
        assert_eq!(ring.available_slots(), 1);
        drop(packet);
        assert_eq!(ring.available_slots(), 2);
    }

    #[test]
    fn oversized_activation_fails_without_consuming_a_slot() {
        let ring = HostActivationRing::new(2, 4).unwrap();
        assert!(ring.acquire(5).is_err());
        assert!(ring.try_acquire(5).is_err());
        assert_eq!(ring.available_slots(), 2);
        assert!(HostActivationRing::new(usize::MAX, 2).is_err());
        assert!(HostActivationRing::new(1, usize::MAX).is_err());
    }
}
