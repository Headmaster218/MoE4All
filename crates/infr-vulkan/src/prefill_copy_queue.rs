//! GPU-to-GPU dependencies for Prefill expert copies. No host route readback.
use super::*;

pub(crate) fn select_family(properties: &[vk::QueueFamilyProperties], main: u32) -> Option<u32> {
    properties.iter().enumerate().find_map(|(index, q)| {
        (index as u32 != main
            && q.queue_count > 0
            && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .then_some(index as u32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn family(flags: vk::QueueFlags, count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: flags,
            queue_count: count,
            ..Default::default()
        }
    }
    #[test]
    fn select_family_never_duplicates_a_compute_only_main_family() {
        let compute = family(vk::QueueFlags::COMPUTE, 1);
        assert_eq!(select_family(&[compute], 0), None);
        assert_eq!(select_family(&[compute, compute], 0), Some(1));
    }
    #[test]
    fn select_family_requires_live_independent_compute_not_a_transfer_queue() {
        let graphics = family(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, 1);
        let empty = family(vk::QueueFlags::COMPUTE, 0);
        let transfer = family(vk::QueueFlags::TRANSFER, 1);
        let compute = family(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, 1);
        assert_eq!(select_family(&[graphics, empty, transfer], 0), None);
        assert_eq!(
            select_family(&[graphics, empty, transfer, compute], 0),
            Some(3)
        );
    }
}

pub(crate) struct CopySync {
    shared: Arc<VulkanShared>,
    ready: vk::Semaphore,
    done: vk::Semaphore,
}

impl CopySync {
    pub(crate) fn new(be_: &VulkanBackend) -> Result<Arc<Self>> {
        let mut ty =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        let ready = unsafe { be_.shared.device.create_semaphore(&ci, None) }
            .map_err(|e| be(format!("Prefill copy ready semaphore: {e}")))?;
        let done = match unsafe { be_.shared.device.create_semaphore(&ci, None) } {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    be_.shared.device.destroy_semaphore(ready, None);
                }
                return Err(be(format!("Prefill copy done semaphore: {e}")));
            }
        };
        Ok(Arc::new(Self {
            shared: Arc::clone(&be_.shared),
            ready,
            done,
        }))
    }
}
impl Drop for CopySync {
    fn drop(&mut self) {
        unsafe {
            self.shared.device.destroy_semaphore(self.ready, None);
            self.shared.device.destroy_semaphore(self.done, None);
        }
    }
}

#[derive(Clone)]
pub(crate) struct Dependency {
    pub(crate) sync: Arc<CopySync>,
    pub(crate) auxiliary: bool,
    pub(crate) wait_value: Option<u64>,
    pub(crate) signal_value: Option<u64>,
}
impl Dependency {
    pub(crate) fn wait(&self) -> Option<(vk::Semaphore, u64)> {
        self.wait_value.map(|value| {
            (
                if self.auxiliary {
                    self.sync.ready
                } else {
                    self.sync.done
                },
                value,
            )
        })
    }
    pub(crate) fn signal(&self) -> Option<(vk::Semaphore, u64)> {
        self.signal_value.map(|value| {
            (
                if self.auxiliary {
                    self.sync.done
                } else {
                    self.sync.ready
                },
                value,
            )
        })
    }
}

impl Dependency {
    pub(crate) fn precede(&mut self, previous: Self) -> Result<()> {
        if !Arc::ptr_eq(&self.sync, &previous.sync)
            || self.auxiliary
            || previous.auxiliary
            || self.wait_value.is_some()
            || previous.signal_value.is_some()
        {
            return Err(be("incompatible Prefill copy submission dependencies"));
        }
        // A layer's miss tail and the next layer's route share one main CB.
        self.wait_value = previous.wait_value;
        Ok(())
    }
}

/// One private-family command pool. It is recycled/destroyed only after its own fence.
pub(crate) struct CommandPool {
    shared: Arc<VulkanShared>,
    pub(crate) pool: vk::CommandPool,
}
impl CommandPool {
    pub(crate) fn new(be_: &VulkanBackend, family: u32) -> Result<Self> {
        let pool = unsafe {
            be_.shared.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
        }
        .map_err(|e| be(format!("auxiliary copy command pool: {e}")))?;
        Ok(Self {
            shared: Arc::clone(&be_.shared),
            pool,
        })
    }
}
impl Drop for CommandPool {
    fn drop(&mut self) {
        unsafe {
            self.shared.device.destroy_command_pool(self.pool, None);
        }
    }
}

impl VulkanShared {
    pub(crate) fn submit_auxiliary_copy(
        &self,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        dependency: &Dependency,
    ) -> std::result::Result<(), vk::Result> {
        let _queue = self.auxiliary_queue_access.lock().unwrap();
        if let Some(error) = self.queue_submit_failure() {
            return Err(error);
        }
        let family = self
            .auxiliary_compute_family
            .expect("qualified auxiliary compute family");
        let queue = unsafe { self.device.get_device_queue(family, 0) };
        let wait = [dependency.wait().unwrap().0];
        let signal = [dependency.signal().unwrap().0];
        let wait_values = [dependency.wait_value.unwrap()];
        let signal_values = [dependency.signal_value.unwrap()];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let commands = [cmd];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let submits = [vk::SubmitInfo::default()
            .command_buffers(&commands)
            .wait_semaphores(&wait)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signal)
            .push_next(&mut timeline)];
        unsafe { self.device.queue_submit(queue, &submits, fence) }
            .map_err(|e| self.make_queue_unusable(e, "auxiliary Prefill copy"))
    }
}
