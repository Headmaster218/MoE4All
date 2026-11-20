//! Cross-token expert weight reuse. Grouping consumes routed IDs only, never ownership state.
use super::*;

#[cfg(test)]
fn module_spv(name: &'static str, builtin: &'static [u32]) -> &'static [u32] {
    static ROOT: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<&'static str, &'static [u32]>>> =
        std::sync::OnceLock::new();
    let Some(root) =
        ROOT.get_or_init(|| std::env::var_os("MOE4ALL_GROUPED_SPV_DIR").map(Into::into))
    else {
        return builtin;
    };
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    *cache.entry(name).or_insert_with(|| {
        let data =
            std::fs::read(root.join(format!("{name}.spv"))).expect("explicit grouped module SPV");
        assert!(data.len().is_multiple_of(4));
        let words = data
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(words[0], 0x07230203);
        Box::leak(words.into_boxed_slice())
    })
}

pub(crate) fn supported(dtype: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(
        dtype,
        Q8_0 | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q2K
            | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Bf16
            | Iq2S
            | Iq3S
            | Iq4Nl
            | Iq4Xs
    )
}

/// Qualified output tiling for bounded expert-pair reuse. Unqualified formats keep the
/// selected baseline. Single-row and large Prefill use their established kernels.
pub(crate) fn selected_nr(dtype: infr_core::DType, rows: usize, per_slot: bool) -> Option<u32> {
    use infr_core::DType::*;
    if !(2..=8).contains(&rows) {
        return None;
    }
    match dtype {
        Iq2S => Some(if rows == 2 { 1 } else { 8 }),
        Iq3S => Some(if rows == 2 { 1 } else { 4 }),
        Iq4Nl => Some(if rows == 2 { 4 } else { 8 }),
        Q4K | Q5K => Some(if rows == 2 { 2 } else { 4 }),
        Q6K if per_slot => Some(4),
        _ => None,
    }
}

fn compact_down(
    dtype: infr_core::DType,
    per_slot: bool,
    k: usize,
    subgroup32: bool,
    portable: bool,
) -> bool {
    // One useful wave covers32 blocks of32 weights. Keep the existing generic path
    // whenever either the geometry or required fixed subgroup is unavailable.
    per_slot
        && k > 0
        && k <= 32 * 32
        && k.is_multiple_of(32)
        && subgroup32
        && !portable
        && matches!(dtype, infr_core::DType::Iq4Nl | infr_core::DType::Q6K)
}

#[test]
fn compact_down_requires_short_k_and_fixed32() {
    use infr_core::DType::*;
    for dtype in [Iq4Nl, Q6K] {
        for k in [32, 512, 640, 1024] {
            assert!(compact_down(dtype, true, k, true, false));
            assert!(!compact_down(dtype, false, k, true, false));
            assert!(!compact_down(dtype, true, k, false, false));
            assert!(!compact_down(dtype, true, k, true, true));
        }
        for k in [0, 31, 1025, 1056] {
            assert!(!compact_down(dtype, true, k, true, false));
        }
    }
    assert!(!compact_down(Iq2S, true, 640, true, false));
}

#[test]
fn default_admission_keeps_unqualified_projections_on_selected_kernels() {
    use infr_core::DType::*;
    for dtype in [Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2K, Q3K, Bf16, Iq4Xs] {
        assert!(supported(dtype));
        for rows in [1, 2, 4, 8, 9] {
            assert_eq!(selected_nr(dtype, rows, false), None);
        }
    }
    for dtype in [Iq2S, Iq3S, Iq4Nl, Q4K, Q5K] {
        for rows in [2, 4, 8] {
            assert!(selected_nr(dtype, rows, false).is_some());
        }
        assert_eq!(selected_nr(dtype, 1, false), None);
        assert_eq!(selected_nr(dtype, 9, false), None);
    }
    assert_eq!(selected_nr(Q6K, 4, false), None);
    assert_eq!(selected_nr(Q6K, 4, true), Some(4));
}

impl Recorder<'_> {
    /// Bounded in-kernel pairing, with no preparation dispatch or indirect command dependency.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_native_id_grouped(
        &self,
        dtype: infr_core::DType,
        lut: &dyn Buffer,
        base: usize,
        ids: &dyn Buffer,
        used: usize,
        input: &dyn Buffer,
        per_slot: bool,
        output: &dyn Buffer,
        k: usize,
        n: usize,
        rows: usize,
        mask: u32,
        mask_bank: u32,
        nr: u32,
    ) -> bool {
        if !(2..=8).contains(&rows)
            || !supported(dtype)
            || used == 0
            || used > 32
            || mask_bank > 2
            || !k.is_multiple_of(32)
            || !matches!(nr, 1 | 2 | 4 | 8)
        {
            return false;
        }
        let buffer = self.be.use_expert_grid_buffer(k, n, rows);
        let grid = match dtype {
            infr_core::DType::Iq2S if buffer => self.be.iq2s_grid.as_ref(),
            infr_core::DType::Iq3S if buffer => self.be.iq3s_grid.as_ref(),
            _ => None,
        };
        let reduce_bytes = nr as usize
            * 2
            * if self.be.portable_subgroups() {
                64 * 4
            } else {
                8 * 4
            };
        let grid_bytes = if grid.is_some() {
            0
        } else {
            match dtype {
                infr_core::DType::Iq2S => 8192,
                infr_core::DType::Iq3S => 2048,
                _ => 0,
            }
        };
        if reduce_bytes + grid_bytes > self.be.max_shared_memory_bytes() as usize {
            return false;
        }
        let compact = compact_down(
            dtype,
            per_slot,
            k,
            self.be.can_run_subgroup32(),
            self.portable_subgroup_reductions(),
        );
        let variant = if compact {
            crate::gemm::native_grouped_compact_spv(dtype, nr)
        } else {
            crate::gemm::native_grouped_spv(dtype, nr, grid.is_some())
        };
        let Some((name, spv)) = variant else {
            return false;
        };
        let (name, spv) = self.portable_matrix_kernel(name, spv);
        #[cfg(test)]
        let spv = module_spv(name, spv);
        let kernel = if compact {
            self.be.kernel_sg(name, spv, 5, 44, 32)
        } else {
            self.kernel(name, spv, 5, 44)
        };
        let pc = [
            k as u32,
            n as u32,
            used as u32,
            base as u32,
            per_slot as u32,
            rows as u32,
            0,
            0,
            0,
            mask,
            mask_bank,
        ];
        self.dispatch_wide(
            kernel,
            &[
                Self::vkb(grid.map_or(input, |v| v.as_ref())),
                Self::vkb(input),
                Self::vkb(ids),
                Self::vkb(lut),
                Self::vkb(output),
            ],
            1,
            bytemuck::cast_slice(&pc),
            (rows * used * n.div_ceil(nr as usize)) as u32,
        );
        true
    }
}
