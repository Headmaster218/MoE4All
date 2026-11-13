//! Scoped copy command envelopes around an ordinary execution. No payload copies on the CPU.
//! The caller pins all source/destination buffers until the synchronous execute has drained.
use crate::{be, VulkanShared};
use ash::vk;
use infr_core::error::Result;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

struct State {
    key: usize,
    prefix: Option<vk::CommandBuffer>,
    suffix: Option<vk::CommandBuffer>,
    finish: bool,
    allow_finish: bool,
    used: Arc<AtomicBool>,
}
thread_local! { static ACTIVE: RefCell<Option<State>> = const { RefCell::new(None) }; }

fn key(shared: &Arc<VulkanShared>) -> usize {
    Arc::as_ptr(shared) as usize
}

pub(crate) fn finish(shared: &Arc<VulkanShared>) {
    ACTIVE.with(|active| {
        if let Some(state) = active
            .borrow_mut()
            .as_mut()
            .filter(|s| s.key == key(shared))
        {
            if state.allow_finish {
                state.finish = true;
            }
        }
    });
}

/// Staged compatibility execution may invoke several ordinary executes in one envelope.
pub(crate) fn stage(shared: &Arc<VulkanShared>, index: usize, count: usize) {
    ACTIVE.with(|active| {
        if let Some(state) = active
            .borrow_mut()
            .as_mut()
            .filter(|s| s.key == key(shared))
        {
            state.allow_finish = index + 1 == count;
        }
    });
}

pub(crate) fn suffix_pending(shared: &Arc<VulkanShared>) -> bool {
    ACTIVE.with(|active| {
        active
            .borrow()
            .as_ref()
            .is_some_and(|s| s.key == key(shared) && s.suffix.is_some())
    })
}

/// Return the input once, and the output only at the explicitly marked final submission.
pub(crate) fn take(
    shared: &Arc<VulkanShared>,
) -> (Option<vk::CommandBuffer>, Option<vk::CommandBuffer>) {
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        let Some(state) = active.as_mut().filter(|s| s.key == key(shared)) else {
            return (None, None);
        };
        if state.prefix.is_some() || (state.finish && state.suffix.is_some()) {
            state.used.store(true, Ordering::Release);
        }
        (
            state.prefix.take(),
            if state.finish {
                state.suffix.take()
            } else {
                None
            },
        )
    })
}

pub(crate) fn run<T>(
    shared: &Arc<VulkanShared>,
    prefix: Option<vk::CommandBuffer>,
    suffix: Option<vk::CommandBuffer>,
    execute: impl FnOnce() -> Result<T>,
) -> Result<T> {
    run_observed(
        shared,
        prefix,
        suffix,
        Arc::new(AtomicBool::new(false)),
        execute,
    )
}

pub(crate) fn run_observed<T>(
    shared: &Arc<VulkanShared>,
    prefix: Option<vk::CommandBuffer>,
    suffix: Option<vk::CommandBuffer>,
    used: Arc<AtomicBool>,
    execute: impl FnOnce() -> Result<T>,
) -> Result<T> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with(|a| {
                a.borrow_mut().take();
            });
        }
    }
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        if active.is_some() {
            return Err(be("nested activation execution envelope"));
        }
        *active = Some(State {
            key: key(shared),
            prefix,
            suffix,
            finish: false,
            allow_finish: true,
            used,
        });
        Ok(())
    })?;
    let _reset = Reset;
    let value = execute()?;
    let complete = ACTIVE.with(|active| {
        let active = active.borrow();
        active
            .as_ref()
            .is_some_and(|s| s.prefix.is_none() && s.suffix.is_none())
    });
    if !complete {
        let pending = ACTIVE.with(|active| {
            active.borrow().as_ref().map(|s| {
                (
                    s.prefix.is_some(),
                    s.suffix.is_some(),
                    s.finish,
                    s.allow_finish,
                )
            })
        });
        return Err(be(format!(
            "execution did not submit every activation edge; forward must not be retried \
             (input_pending, output_pending, finish, finish_allowed)={pending:?}"
        )));
    }
    Ok(value)
}
