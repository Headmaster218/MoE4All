//! Flash partial capacities shared by phase admission and lowering. Kernel/split selection is
//! unchanged; reserve only the partials that the selected recorder entry point will write.
use super::*;
use crate::recorder::{flash_split_count, FlashStage};

#[allow(clippy::too_many_arguments)]
pub(super) fn bytes(
    cfg: &VulkanCfg,
    rows: usize,
    kv_len: usize,
    heads: usize,
    hd: usize,
    shared_limit: u32,
    prefer_deep_splits: bool,
    register_o_tail_safe: bool,
    stage: FlashStage,
) -> [usize; 3] {
    let register_o =
        hd == 256 && cfg.flash_warp && rows.is_multiple_of(128) && register_o_tail_safe;
    let (padded, tile) = if register_o {
        let br = if shared_limit >= 128 * crate::FLASH_REG_SHARED_PER_ROW {
            128
        } else {
            64
        };
        (rows.div_ceil(128) * 128, br as usize)
    } else {
        (rows.div_ceil(64) * 64, if hd == 256 { 16 } else { 64 })
    };
    let splits = flash_split_count(
        cfg.flash_splits,
        ((padded / tile) * heads) as u32,
        kv_len,
        hd == 256 && prefer_deep_splits,
    ) as usize;
    // The non-warp hd128, non-staged single pass writes the destination directly. The public
    // recorder signature still accepts three descriptors, so retain only minimal dummy buffers.
    if hd == 128 && !cfg.flash_warp && matches!(stage, FlashStage::Off) && splits == 1 {
        return [4; 3];
    }
    let scalars = splits * padded * heads * 4;
    [scalars * hd, scalars, scalars]
}
