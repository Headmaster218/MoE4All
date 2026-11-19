//! Physical Vulkan backing for device-addressable arenas.
//!
//! Allocation policy lives above this module. An arena shard guarantees device residency,
//! transfer access and a buffer device address; host mapping is an optional acceleration, not a
//! correctness requirement.

use std::sync::Arc;

use ash::vk;

use infr_core::backend::Buffer;
use infr_core::error::Result;

use crate::{as_vk_buf, be, VulkanBackend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceArenaBacking {
    MappedDeviceLocal,
    DeviceLocal,
    Mixed,
}

fn choose_backing(required: u64, mapped_heap_capacity: u64) -> DeviceArenaBacking {
    if required <= mapped_heap_capacity {
        DeviceArenaBacking::MappedDeviceLocal
    } else {
        DeviceArenaBacking::DeviceLocal
    }
}

/// Preserve mapped transfer targets while selecting ordinary GPU memory for every shard
/// intersecting the already planned, GPU-written runtime suffix. This changes no logical
/// ranges or capacity, and leaves UMA on its original shared-RAM path.
fn shard_backings(
    sizes: &[usize],
    preferred: DeviceArenaBacking,
    runtime_bytes: usize,
    uma: bool,
) -> Vec<DeviceArenaBacking> {
    let total: usize = sizes.iter().sum();
    let runtime_start = total.saturating_sub(runtime_bytes);
    let mut end = 0;
    sizes
        .iter()
        .map(|&bytes| {
            end += bytes;
            if !uma && runtime_bytes != 0 && end > runtime_start {
                DeviceArenaBacking::DeviceLocal
            } else {
                preferred
            }
        })
        .collect()
}

/// Capacity of heaps reachable through a DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT memory type.
/// Count each heap once even when the driver exposes several compatible memory types for it.
fn mapped_device_local_heap_capacity(vk: &VulkanBackend) -> u64 {
    let properties = unsafe {
        vk.shared
            .instance
            .get_physical_device_memory_properties(vk.shared.physical_device)
    };
    let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut counted = vec![false; properties.memory_heap_count as usize];
    let mut bytes = 0u64;
    for index in 0..properties.memory_type_count as usize {
        let memory_type = properties.memory_types[index];
        if !memory_type.property_flags.contains(wanted) {
            continue;
        }
        let heap = memory_type.heap_index as usize;
        if heap < counted.len() && !counted[heap] {
            counted[heap] = true;
            bytes = bytes.saturating_add(properties.memory_heaps[heap].size);
        }
    }
    bytes
}

/// One physical device-addressable allocation. The CPU mapping exists only on a mapped-ReBAR/UMA
/// backing; every caller must be prepared to upload through a Vulkan transfer when it is absent.
pub(crate) struct DeviceArenaShard {
    buffer: Arc<dyn Buffer>,
    base_addr: u64,
    mapped_ptr: Option<usize>,
    bytes: usize,
}

impl DeviceArenaShard {
    pub(crate) fn buffer(&self) -> &dyn Buffer {
        self.buffer.as_ref()
    }

    pub(crate) fn buffer_arc(&self) -> Arc<dyn Buffer> {
        Arc::clone(&self.buffer)
    }

    pub(crate) fn base_addr(&self) -> u64 {
        self.base_addr
    }

    pub(crate) fn mapped_ptr(&self) -> Option<*mut u8> {
        self.mapped_ptr.map(|ptr| ptr as *mut u8)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Physical shard set selected independently from the logical allocator layered above it.
pub(crate) struct DeviceArena {
    backing: DeviceArenaBacking,
    shards: Vec<Arc<DeviceArenaShard>>,
}

impl DeviceArena {
    pub(crate) fn new(
        vk: &VulkanBackend,
        shard_sizes: &[usize],
        runtime_bytes: usize,
    ) -> Result<Self> {
        if shard_sizes.is_empty() || shard_sizes.contains(&0) {
            return Err(be("device arena needs non-empty physical shards"));
        }
        let required = shard_sizes.iter().try_fold(0u64, |total, &bytes| {
            total
                .checked_add(bytes as u64)
                .ok_or_else(|| be("device arena byte size overflow"))
        })?;
        let mapped_capacity = mapped_device_local_heap_capacity(vk);
        let preferred = choose_backing(required, mapped_capacity);

        if preferred == DeviceArenaBacking::MappedDeviceLocal {
            let policy = shard_backings(
                shard_sizes,
                preferred,
                runtime_bytes,
                vk.caps().unified_memory,
            );
            match Self::allocate_policy(vk, shard_sizes, &policy) {
                Ok(arena) => return Ok(arena),
                Err(mapped_error) => {
                    tracing::warn!(
                        "[infr] mapped device-local arena unavailable ({mapped_error}); falling back to ordinary device-local VRAM with staged transfers"
                    );
                }
            }
        } else {
            tracing::info!(
                "[infr] mapped device-local heap is {:.2} MiB, below the {:.2} MiB arena; using ordinary device-local VRAM with staged transfers",
                mapped_capacity as f64 / (1u64 << 20) as f64,
                required as f64 / (1u64 << 20) as f64,
            );
        }

        Self::allocate(vk, shard_sizes, DeviceArenaBacking::DeviceLocal).map_err(|error| {
            be(format!(
                "device arena allocation failed on the ordinary device-local fallback: {error}"
            ))
        })
    }

    fn allocate(
        vk: &VulkanBackend,
        shard_sizes: &[usize],
        backing: DeviceArenaBacking,
    ) -> Result<Self> {
        assert!(backing != DeviceArenaBacking::Mixed);
        Self::allocate_policy(vk, shard_sizes, &vec![backing; shard_sizes.len()])
    }

    fn allocate_policy(
        vk: &VulkanBackend,
        shard_sizes: &[usize],
        policy: &[DeviceArenaBacking],
    ) -> Result<Self> {
        assert_eq!(shard_sizes.len(), policy.len());
        let backing = if policy.iter().all(|&p| p == policy[0]) {
            policy[0]
        } else {
            DeviceArenaBacking::Mixed
        };
        let mut shards = Vec::with_capacity(shard_sizes.len());
        for (&bytes, &kind) in shard_sizes.iter().zip(policy) {
            let (buffer, base_addr) = match kind {
                DeviceArenaBacking::MappedDeviceLocal => vk.alloc_mapped_arena_bda(bytes)?,
                DeviceArenaBacking::DeviceLocal => vk.alloc_device_local_arena_bda(bytes)?,
                DeviceArenaBacking::Mixed => {
                    unreachable!("each shard has one physical memory type")
                }
            };
            let buffer: Arc<dyn Buffer> = Arc::from(buffer);
            let mapped_ptr = as_vk_buf(buffer.as_ref())?
                .mapped_ptr()
                .map(|ptr| ptr as usize);
            if kind == DeviceArenaBacking::MappedDeviceLocal && mapped_ptr.is_none() {
                return Err(be("mapped device-local arena shard has no CPU mapping"));
            }
            shards.push(Arc::new(DeviceArenaShard {
                buffer,
                base_addr,
                mapped_ptr,
                bytes,
            }));
        }
        let arena = Self { backing, shards };
        let regions = arena.vulkan_regions()?;
        #[cfg(target_os = "android")]
        let host_materialized =
            if vk.caps().unified_memory && backing == DeviceArenaBacking::MappedDeviceLocal {
                // These are newly allocated, unleased shards. Their coherent mapping covers the
                // same physical UMA pages the GPU uses; no second payload or extra reserve is made.
                // Some mobile drivers reject vkCmdFillBuffer at high offsets even for small spans.
                for shard in &arena.shards {
                    let pointer = shard
                        .mapped_ptr
                        .ok_or_else(|| be("UMA arena has no coherent mapping"))?;
                    // SAFETY: allocate_policy validated the live HOST_VISIBLE|HOST_COHERENT mapping,
                    // and no client can access a shard before this constructor returns.
                    unsafe { std::ptr::write_bytes(pointer as *mut u8, 0, shard.bytes) };
                }
                tracing::info!(
                    arena_bytes = arena
                        .shards
                        .iter()
                        .map(|shard| shard.bytes as u64)
                        .sum::<u64>(),
                    shards = arena.shards.len(),
                    "Android UMA arena initialized through its coherent host mapping"
                );
                true
            } else {
                false
            };
        #[cfg(not(target_os = "android"))]
        let host_materialized = false;
        if !host_materialized {
            vk.materialize_unified_arena(&regions)?;
        }
        tracing::debug!(
            "[infr] device arena: {} bytes across {} shard(s), backing={backing:?}",
            shard_sizes.iter().sum::<usize>(),
            arena.shards.len(),
        );
        Ok(arena)
    }


    pub(crate) fn backing(&self) -> DeviceArenaBacking {
        self.backing
    }

    pub(crate) fn shard(&self, index: usize) -> Option<Arc<DeviceArenaShard>> {
        self.shards.get(index).cloned()
    }

    pub(crate) fn shard_sizes(&self) -> Vec<usize> {
        self.shards.iter().map(|shard| shard.bytes()).collect()
    }

    pub(crate) fn verify_residency(&self, vk: &VulkanBackend) -> Result<()> {
        vk.verify_unified_arena_residency(&self.vulkan_regions()?)
    }

    fn vulkan_regions(&self) -> Result<Vec<(vk::Buffer, u64)>> {
        self.shards
            .iter()
            .map(|shard| {
                let buffer = as_vk_buf(shard.buffer())?;
                Ok((buffer.buffer, crate::fill_span(shard.bytes())))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{choose_backing, shard_backings, DeviceArena, DeviceArenaBacking};
    use crate::transfer::{DeviceTransferTarget, PreparedTransfer, SessionTransferPlan};
    use crate::VulkanBackend;
    use infr_core::Backend;

    #[test]
    fn compute_suffix_selects_private_shards_without_changing_geometry() {
        use DeviceArenaBacking::{DeviceLocal as D, MappedDeviceLocal as M};
        assert_eq!(
            shard_backings(&[1024, 1024, 512], M, 512, false),
            vec![M, M, D]
        );
        assert_eq!(
            shard_backings(&[1024, 1024, 512], M, 513, false),
            vec![M, D, D]
        );
        assert_eq!(
            shard_backings(&[1024, 1024, 512], M, 0, false),
            vec![M, M, M]
        );
        assert_eq!(
            shard_backings(&[1024, 1024, 512], M, 4096, false),
            vec![D, D, D]
        );
        assert_eq!(
            shard_backings(&[1024, 1024, 512], M, 513, true),
            vec![M, M, M]
        );
        assert_eq!(
            shard_backings(&[1024, 1024, 512], D, 513, false),
            vec![D, D, D]
        );
    }

    #[test]
    fn mapped_backing_is_only_selected_when_the_whole_arena_fits_its_heap() {
        assert_eq!(
            choose_backing(256 << 20, 256 << 20),
            DeviceArenaBacking::MappedDeviceLocal
        );
        assert_eq!(
            choose_backing((256 << 20) + 1, 256 << 20),
            DeviceArenaBacking::DeviceLocal
        );
    }

    #[test]
    fn devices_without_mapped_device_local_memory_use_device_local() {
        assert_eq!(choose_backing(1, 0), DeviceArenaBacking::DeviceLocal);
    }

    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn mixed_shards_preserve_offsets_and_both_transfer_endpoints() {
        let vk = VulkanBackend::new().expect("Vulkan GPU");
        let arena = DeviceArena::new(&vk, &[1 << 20, 1 << 20], 1 << 20).unwrap();
        let plan = SessionTransferPlan::default();
        for index in 0..2 {
            let shard = arena.shard(index).unwrap();
            let data: Vec<u8> = (0..4096)
                .map(|i| (i as u8).wrapping_mul(31).wrapping_add(index as u8))
                .collect();
            let target = DeviceTransferTarget::new(shard.buffer_arc(), 256, data.len()).unwrap();
            plan.upload_now(&vk, &data, &target).unwrap();
            let mut actual = vec![0u8; 256 + data.len() + 256];
            vk.download(shard.buffer(), &mut actual).unwrap();
            assert!(actual[..256].iter().all(|&v| v == 0));
            assert_eq!(actual[256..256 + data.len()], data);
            assert!(actual[256 + data.len()..].iter().all(|&v| v == 0));
        }
        if arena.backing() == DeviceArenaBacking::Mixed {
            assert!(arena.shard(0).unwrap().mapped_ptr().is_some());
            assert!(arena.shard(1).unwrap().mapped_ptr().is_none());
        }
    }

    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn unmapped_device_arena_roundtrips_through_staging() {
        let vk = match VulkanBackend::new() {
            Ok(vk) => vk,
            Err(_) => {
                eprintln!("skip: no Vulkan GPU");
                return;
            }
        };
        let arena = DeviceArena::allocate(&vk, &[1 << 20], DeviceArenaBacking::DeviceLocal)
            .expect("allocate forced device-local arena");
        let shard = arena.shard(0).expect("one shard");
        assert!(shard.mapped_ptr().is_none());

        let bytes: Vec<u8> = (0..64 * 1024)
            .map(|index| (index as u8).wrapping_mul(31).wrapping_add(7))
            .collect();
        let target = DeviceTransferTarget::new(shard.buffer_arc(), 0, bytes.len())
            .expect("build transfer target");
        let plan = SessionTransferPlan::default();
        plan.upload_now(&vk, &bytes, &target)
            .expect("session-planned upload");
        let mut back = vec![0u8; bytes.len()];
        vk.download(shard.buffer(), &mut back).expect("download");
        assert_eq!(back, bytes);

        let replacement: Vec<u8> = bytes.iter().map(|byte| byte ^ 0x5a).collect();
        let mut prepared = PreparedTransfer::default();
        plan.prepare_upload(&vk, &replacement, &target, &mut prepared)
            .expect("prepare recorded transfer");
        let recorder = vk.recorder().expect("create transfer recorder");
        prepared.record(&recorder).expect("record planned transfer");
        recorder
            .finish_nowait()
            .expect("submit recorded staging copy")
            .wait()
            .expect("wait recorded staging copy");
        vk.download(shard.buffer(), &mut back).expect("download");
        assert_eq!(back, replacement);
    }
}
