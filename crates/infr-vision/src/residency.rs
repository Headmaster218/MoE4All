//! Weight residency is independent of request-local plans and the backend's scratch deadline.
use anyhow::{Context, Result};
use infr_core::{backend::IdleResourceReclaimer, MemoryTier, ResourceTracker};
use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub(crate) struct Residency<T> {
    pub(crate) weights: Option<T>,
    deadline: Option<Instant>,
    stop: bool,
}

pub(crate) struct IdleWeights<T> {
    state: Mutex<Residency<T>>,
    changed: Condvar,
    timeout: Duration,
    resource: Arc<ResourceTracker>,
}

impl<T> IdleWeights<T> {
    pub(crate) fn new(timeout: Duration, resource: Arc<ResourceTracker>) -> Self {
        Self {
            state: Mutex::new(Residency {
                weights: None,
                deadline: None,
                stop: false,
            }),
            changed: Condvar::new(),
            timeout,
            resource,
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, Residency<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn finish(&self, state: &mut Residency<T>, now: Instant) {
        state.deadline = if state.weights.is_some() && !self.timeout.is_zero() {
            now.checked_add(self.timeout)
        } else {
            None
        };
        self.changed.notify_one();
    }

    pub(crate) fn clear(&self, state: &mut Residency<T>) {
        state.deadline = None;
        drop(state.weights.take());
        self.resource.set_residency(MemoryTier::Ssd, 0);
        self.changed.notify_all();
    }

    fn evict_expired(&self, state: &mut Residency<T>, now: Instant) -> bool {
        if self.resource.snapshot().active_requests != 0
            || !state.deadline.is_some_and(|deadline| now >= deadline)
        {
            return false;
        }
        self.clear(state);
        true
    }
}

impl<T: Send> IdleResourceReclaimer for IdleWeights<T> {
    fn try_reclaim_idle(&self) -> bool {
        // Allocation already owns the GPU gate. A request takes the weight lock first, so a
        // blocking lock here would invert their order. Zero-timeout residency has no deadline.
        let Ok(mut state) = self.state.try_lock() else {
            return false;
        };
        if state.weights.is_none()
            || state.deadline.is_none()
            || self.resource.snapshot().active_requests != 0
        {
            return false;
        }
        self.clear(&mut state);
        tracing::info!("idle vision weights released under unified VRAM pressure");
        true
    }
}

pub(crate) struct IdleReaper<T: Send + 'static> {
    cache: Arc<IdleWeights<T>>,
    worker: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> IdleReaper<T> {
    pub(crate) fn spawn(cache: Arc<IdleWeights<T>>) -> Result<Self> {
        let worker_cache = Arc::clone(&cache);
        let worker = thread::Builder::new()
            .name("infr-vision-idle".into())
            .spawn(move || {
                let mut state = worker_cache.lock();
                while !state.stop {
                    let Some(deadline) = state.deadline else {
                        state = worker_cache
                            .changed
                            .wait(state)
                            .unwrap_or_else(|e| e.into_inner());
                        continue;
                    };
                    let now = Instant::now();
                    if now < deadline {
                        state = worker_cache
                            .changed
                            .wait_timeout(state, deadline - now)
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    } else if worker_cache.evict_expired(&mut state, now) {
                        tracing::info!("idle vision weights returned to SSD backing");
                    } else {
                        // A request may have acquired its lease just before waiting for this
                        // mutex. Let it enter and refresh the deadline without spinning.
                        state = worker_cache
                            .changed
                            .wait_timeout(state, Duration::from_millis(10))
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                }
            })
            .context("spawn vision idle reaper")?;
        Ok(Self {
            cache,
            worker: Some(worker),
        })
    }

    pub(crate) fn stop_and_join(&mut self) {
        // Publish stop under the same mutex as the condition-variable predicate, so shutdown
        // cannot lose a notification between the worker's check and its indefinite wait.
        {
            let mut state = self.cache.lock();
            state.stop = true;
            self.cache.changed.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl<T: Send + 'static> Drop for IdleReaper<T> {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::ResourceKind;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Tracked(Arc<AtomicUsize>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn cache(timeout: Duration) -> (Arc<IdleWeights<Tracked>>, Arc<AtomicUsize>) {
        let dropped = Arc::new(AtomicUsize::new(0));
        let resource = Arc::new(ResourceTracker::new(
            "vision:test",
            ResourceKind::VisionWeights,
            100,
            0,
            MemoryTier::Ssd,
            100,
        ));
        (Arc::new(IdleWeights::new(timeout, resource)), dropped)
    }

    fn load(cache: &IdleWeights<Tracked>, dropped: &Arc<AtomicUsize>, now: Instant) {
        let mut state = cache.lock();
        state.weights = Some(Tracked(Arc::clone(dropped)));
        cache.resource.set_residency(MemoryTier::Vram, 100);
        cache.finish(&mut state, now);
    }

    #[test]
    fn requests_reuse_weights_and_refresh_the_completion_deadline() {
        let (cache, dropped) = cache(Duration::from_secs(10));
        let now = Instant::now();
        load(&cache, &dropped, now);
        let mut state = cache.lock();
        assert!(!cache.evict_expired(&mut state, now + Duration::from_secs(9)));
        cache.finish(&mut state, now + Duration::from_secs(9));
        assert!(!cache.evict_expired(&mut state, now + Duration::from_secs(10)));
        assert!(cache.evict_expired(&mut state, now + Duration::from_secs(19)));
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert_eq!(cache.resource.snapshot().resident_bytes, 0);
        assert!(state.weights.is_none());
    }

    #[test]
    fn zero_timeout_keeps_weights_even_under_pressure() {
        let (cache, dropped) = cache(Duration::ZERO);
        let now = Instant::now();
        load(&cache, &dropped, now);
        assert!(!cache.try_reclaim_idle());
        assert!(!cache.evict_expired(&mut cache.lock(), now + Duration::from_secs(86400)));
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        assert_eq!(cache.resource.snapshot().resident_bytes, 100);
    }

    #[test]
    fn active_and_locked_weights_cannot_be_reclaimed() {
        let (cache, dropped) = cache(Duration::from_secs(10));
        let now = Instant::now();
        load(&cache, &dropped, now);
        let lease = cache.resource.acquire();
        assert!(!cache.try_reclaim_idle());
        assert!(!cache.evict_expired(&mut cache.lock(), now + Duration::from_secs(11)));
        drop(lease);
        {
            let _locked = cache.lock();
            assert!(!cache.try_reclaim_idle());
        }
        assert!(cache.try_reclaim_idle());
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cleared_or_expired_weights_can_be_loaded_again() {
        let (cache, dropped) = cache(Duration::from_secs(10));
        load(&cache, &dropped, Instant::now());
        cache.clear(&mut cache.lock());
        assert!(!cache.try_reclaim_idle());
        load(&cache, &dropped, Instant::now());
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert_eq!(cache.resource.snapshot().resident_bytes, 100);
        drop(cache);
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn background_expiry_and_repeated_shutdown_release_their_resources() {
        let (cache, dropped) = cache(Duration::from_millis(10));
        let reaper = IdleReaper::spawn(Arc::clone(&cache)).unwrap();
        load(&cache, &dropped, Instant::now());
        let limit = Instant::now() + Duration::from_secs(2);
        while dropped.load(Ordering::SeqCst) == 0 {
            assert!(Instant::now() < limit);
            thread::sleep(Duration::from_millis(1));
        }
        drop(reaper);
        for _ in 0..32 {
            let (fresh, _) = self::cache(Duration::from_secs(1));
            drop(IdleReaper::spawn(fresh).unwrap());
        }
    }
}
