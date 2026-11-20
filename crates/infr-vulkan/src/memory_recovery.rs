//! Bounded allocation recovery, with injectable retirement for deterministic CPU qualification.
use ash::vk;

pub(super) fn recover<T>(
    initial: std::result::Result<T, vk::Result>,
    mut allocate: impl FnMut() -> std::result::Result<T, vk::Result>,
    mut retire: impl FnMut(u64, bool) -> std::result::Result<bool, vk::Result>,
) -> std::result::Result<T, vk::Result> {
    let mut error = match initial {
        Ok(value) => return Ok(value),
        Err(error) if super::retryable_queue_submit_error(error) => error,
        Err(error) => return Err(error),
    };
    for (delay, shed) in super::MEMORY_OOM_RETRY_DELAYS_MS
        .into_iter()
        .map(|delay| (delay, false))
        .chain(
            super::MEMORY_OOM_POST_SHED_DELAYS_MS
                .into_iter()
                .map(|delay| (delay, true)),
        )
    {
        if !retire(delay, shed)? {
            break;
        }
        match allocate() {
            Ok(value) => return Ok(value),
            Err(last) if super::retryable_queue_submit_error(last) => error = last,
            Err(last) => return Err(last),
        }
    }
    Err(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn mapped_recovery_keeps_fast_success_and_fatal_errors_untouched() {
        for initial in [Ok(7), Err(vk::Result::ERROR_DEVICE_LOST)] {
            assert_eq!(
                recover(
                    initial,
                    || panic!("must not allocate"),
                    |_, _| panic!("must not retire")
                ),
                initial
            );
        }
    }

    #[test]
    fn mapped_recovery_releases_alias_only_after_retirement_retries() {
        let retired = Cell::new(false);
        let mut steps = Vec::new();
        let mut allocations = 0;
        let result = recover(
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            || {
                allocations += 1;
                if retired.get() {
                    Ok(11)
                } else {
                    Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                }
            },
            |delay, shed| {
                steps.push((delay, shed));
                retired.set(shed);
                Ok(true)
            },
        );
        assert_eq!(result, Ok(11));
        assert_eq!(allocations, 4);
        assert_eq!(steps, [(10, false), (50, false), (200, false), (100, true)]);
    }

    #[test]
    fn mapped_recovery_is_bounded_and_propagates_drain_or_device_failure() {
        let calls = Cell::new(0);
        let result: Result<(), _> = recover(
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            || {
                calls.set(calls.get() + 1);
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            },
            |_, _| Ok(true),
        );
        assert_eq!(calls.get(), 5);
        assert_eq!(result, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        let result: Result<(), _> = recover(
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            || panic!("drain failed"),
            |_, _| Err(vk::Result::ERROR_DEVICE_LOST),
        );
        assert_eq!(result, Err(vk::Result::ERROR_DEVICE_LOST));
        let result: Result<(), _> = recover(
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            || Err(vk::Result::ERROR_DEVICE_LOST),
            |_, _| Ok(true),
        );
        assert_eq!(result, Err(vk::Result::ERROR_DEVICE_LOST));
    }
}
