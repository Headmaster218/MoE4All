//! Private, interruptible deadlines for optional device wake hints.
//! Windows channel timeouts can round a sub-ms wait to a 15.6ms tick. A private
//! high-resolution timer avoids changing system timer resolution or polling the CPU.
#[cfg(windows)]
use std::sync::mpsc::TryRecvError;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Instant;

#[cfg(windows)]
mod native {
    use std::ffi::c_void;
    type Handle = *mut c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub(super) fn CreateEventW(
            sa: *const c_void,
            manual: i32,
            initial: i32,
            name: *const u16,
        ) -> Handle;
        pub(super) fn CreateWaitableTimerExW(
            sa: *const c_void,
            name: *const u16,
            flags: u32,
            access: u32,
        ) -> Handle;
        pub(super) fn SetWaitableTimer(
            timer: Handle,
            due: *const i64,
            period: i32,
            callback: *const c_void,
            arg: *const c_void,
            resume: i32,
        ) -> i32;
        pub(super) fn WaitForMultipleObjects(
            count: u32,
            handles: *const Handle,
            all: i32,
            timeout: u32,
        ) -> u32;
        pub(super) fn SetEvent(event: Handle) -> i32;
        pub(super) fn CloseHandle(handle: Handle) -> i32;
    }
    pub(super) struct Pair {
        pub(super) event: Handle,
        pub(super) timer: Handle,
    }
    // Kernel handles support concurrent notifications. Only the owning worker arms/waits
    // its timer; every caller retains the Arc, so Drop cannot close an active wait.
    unsafe impl Send for Pair {}
    unsafe impl Sync for Pair {}
    impl Drop for Pair {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.timer);
                CloseHandle(self.event);
            }
        }
    }
}

pub(super) struct WakeSignal {
    #[cfg(windows)]
    native: native::Pair,
}
impl WakeSignal {
    pub(super) fn new() -> Option<Self> {
        #[cfg(windows)]
        unsafe {
            let event = native::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            if event.is_null() {
                return None;
            }
            // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE.
            let timer =
                native::CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 2, 0x0010_0002);
            if timer.is_null() {
                native::CloseHandle(event);
                return None;
            }
            Some(Self {
                native: native::Pair { event, timer },
            })
        }
        #[cfg(not(windows))]
        {
            Some(Self {})
        }
    }
    pub(super) fn notify(&self) {
        #[cfg(windows)]
        unsafe {
            native::SetEvent(self.native.event);
        }
    }
    pub(super) fn recv_until<T>(
        &self,
        rx: &Receiver<T>,
        at: Instant,
    ) -> Result<T, RecvTimeoutError> {
        #[cfg(not(windows))]
        {
            rx.recv_timeout(at.saturating_duration_since(Instant::now()))
        }
        #[cfg(windows)]
        loop {
            match rx.try_recv() {
                Ok(value) => return Ok(value),
                Err(TryRecvError::Disconnected) => return Err(RecvTimeoutError::Disconnected),
                Err(TryRecvError::Empty) => {}
            }
            let remaining = at.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(RecvTimeoutError::Timeout);
            }
            let due = -(remaining.as_nanos().div_ceil(100).min(i64::MAX as u128) as i64);
            let handles = [self.native.event, self.native.timer];
            unsafe {
                if native::SetWaitableTimer(
                    self.native.timer,
                    &due,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                ) == 0
                {
                    // Optional hint failure means wake now; never defer real work on a bad timer.
                    return Err(RecvTimeoutError::Timeout);
                }
                if native::WaitForMultipleObjects(2, handles.as_ptr(), 0, u32::MAX) > 1 {
                    return Err(RecvTimeoutError::Timeout);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{mpsc, Arc},
        time::Duration,
    };
    #[test]
    fn wake_deadline_keeps_queued_commands_and_disconnects_visible() {
        let Some(signal) = WakeSignal::new() else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        tx.send(7).unwrap();
        signal.notify();
        assert_eq!(signal.recv_until(&rx, Instant::now()), Ok(7));
        assert_eq!(
            signal.recv_until(&rx, Instant::now()),
            Err(RecvTimeoutError::Timeout)
        );
        drop(tx);
        assert_eq!(
            signal.recv_until(&rx, Instant::now() + Duration::from_secs(1)),
            Err(RecvTimeoutError::Disconnected)
        );
    }
    #[test]
    fn wake_deadline_is_interrupted_by_real_work() {
        let Some(signal) = WakeSignal::new().map(Arc::new) else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        let notify = Arc::clone(&signal);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            tx.send(42).unwrap();
            notify.notify();
        });
        assert_eq!(
            signal.recv_until(&rx, Instant::now() + Duration::from_secs(10)),
            Ok(42)
        );
        worker.join().unwrap();
    }
}
