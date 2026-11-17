//! One bounded producer for real Prefill CPU jobs; no CPU LRU authority.
use super::*;
use crate::pager::{OwnedHostLease, PreparedHostPush};
pub(super) struct Notice {
    shared: Arc<crate::VulkanShared>,
    pub(super) event: ash::vk::Event,
}
impl Drop for Notice {
    fn drop(&mut self) {
        unsafe { self.shared.device.destroy_event(self.event, None) }
    }
}
pub(super) struct Completion {
    pub(super) upload: Option<PreparedHostPush>,
    pub(super) transfer: u64,
    pub(super) leases: Vec<OwnedHostLease>,
}
pub(super) type Response = mpsc::Receiver<Result<Option<Completion>>>;
struct Job {
    gpu: Arc<crate::pager::PrefillGpu>,
    ordinal: usize,
    notice: Arc<Notice>,
    output: mpsc::Sender<Result<Option<Completion>>>,
}
pub(super) struct Producer {
    sender: Option<mpsc::Sender<Job>>,
    cancelled: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    shared: Arc<crate::VulkanShared>,
    pub(super) announced: Arc<std::sync::atomic::AtomicUsize>,
}
impl Producer {
    pub(super) fn new(be_: &VulkanBackend) -> Result<Option<Self>> {
        let Some(executor) = be_.background_expert_transfer_executor() else {
            return Ok(None);
        };
        let pager = Arc::clone(&be_.moe_pager);
        let cancelled = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancelled);
        let (sender, jobs) = mpsc::channel::<Job>();
        let announced = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let announced_worker = Arc::clone(&announced);
        let thread = std::thread::Builder::new()
            .name("prefill-cpu-source".into())
            .spawn(move || {
                for job in jobs {
                    let result = (|| {
                        let mut spins = 0;
                        loop {
                            if stop.load(Ordering::Acquire) {
                                return Err(Error::Aborted);
                            }
                            if unsafe {
                                job.notice.shared.device.get_event_status(job.notice.event)
                            }
                            .map_err(|e| be(format!("Prefill notice query: {e}")))?
                            {
                                break;
                            }
                            spins += 1;
                            if spins < 64 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                        // Per-layer mailbox is immutable after this event; log/work may advance
                        // on GPU-only layers and are never polled speculatively.
                        let c = job
                            .gpu
                            .continuation
                            .as_ref()
                            .ok_or_else(|| be("Prefill producer lost continuation"))?;
                        let words = job
                            .gpu
                            .read_words(c.notices.as_ref(), (job.ordinal + 1) * 4)?;
                        let row = &words[job.ordinal * 4..];
                        if row[0] == 0 || row[1] == 0 {
                            return Ok(None);
                        }
                        if row[0] != 1 {
                            return Err(be("Invalid Prefill CPU mailbox"));
                        }
                        announced_worker.store(job.ordinal, Ordering::Release);
                        // Nonzero CPU count froze the global work/jobs until this epoch retires.
                        let header = job.gpu.read_words(job.gpu.work.as_ref(), 16)?;
                        if header[10..12] != row[2..4] || header[2] != row[1] {
                            return Err(be("Prefill CPU mailbox generation differs"));
                        }
                        let plan = {
                            let guard = pager.lock().unwrap();
                            job.gpu.cpu_upload_plan(
                                guard
                                    .as_ref()
                                    .ok_or_else(|| be("Prefill source session ended"))?,
                                &header,
                            )?
                        };
                        let (upload, leases) = plan.execute(&executor)?;
                        let (upload, transfer) = if upload.background_compatible() {
                            let value = upload.submit_background(&executor)?.unwrap_or(0);
                            if value != 0 {
                                executor.wait(value)?;
                            }
                            (None, value)
                        } else {
                            (Some(upload), 0)
                        };
                        Ok(Some(Completion {
                            upload,
                            transfer,
                            leases,
                        }))
                    })();
                    let _ = job.output.send(result);
                }
            })
            .map_err(|e| be(format!("Prefill CPU producer: {e}")))?;
        Ok(Some(Self {
            announced,
            sender: Some(sender),
            cancelled,
            thread: Some(thread),
            shared: Arc::clone(&be_.shared),
        }))
    }
    pub(super) fn enqueue(
        &self,
        gpu: Arc<crate::pager::PrefillGpu>,
        ordinal: usize,
    ) -> Result<(Arc<Notice>, Response)> {
        let event = unsafe {
            self.shared
                .device
                .create_event(&ash::vk::EventCreateInfo::default(), None)
        }
        .map_err(|e| be(format!("Prefill notice creation: {e}")))?;
        let notice = Arc::new(Notice {
            shared: Arc::clone(&self.shared),
            event,
        });
        let (output, rx) = mpsc::channel();
        self.sender
            .as_ref()
            .unwrap()
            .send(Job {
                gpu,
                ordinal,
                notice: Arc::clone(&notice),
                output,
            })
            .map_err(|_| be("Prefill CPU producer stopped"))?;
        Ok((notice, rx))
    }
}
impl Drop for Producer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.sender.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
