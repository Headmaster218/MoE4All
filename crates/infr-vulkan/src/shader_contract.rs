//! Small SPIR-V resource/feature check before Vulkan sees a production compute module.
//! No shader-name allowlists: the requirements belong to the compiled artifact.

use ash::vk;
use std::collections::HashMap;

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Requirements {
    pub version: u32,
    pub float16: bool,
    pub int16: bool,
    pub int64: bool,
    pub int8: bool,
    pub storage16: bool,
    pub storage8: bool,
    /// This backend enables narrow SSBO storage only, not narrow UBO/push-constant/stage IO.
    pub unsupported_storage_capability: Option<u32>,
    pub subgroup_ops: vk::SubgroupFeatureFlags,
    pub local_size: Option<[u32; 3]>,
    pub local_size_id: bool,
    pub shared_bytes: u32,
}

/// Account for ordinary GLSL shared scalar/vector/matrix/array/struct declarations. Unsupported
/// shared types fail closed; a new representation must teach this checker its allocation size.
fn type_layout(
    id: u32,
    types: &HashMap<u32, (u16, Vec<u32>)>,
    constants: &HashMap<u32, u32>,
    depth: u32,
) -> Option<(u32, u32)> {
    if depth > 32 {
        return None;
    }
    let (op, operands) = types.get(&id)?;
    let align_up = |size: u32, align: u32| size.checked_add(align - 1).map(|s| s / align * align);
    match *op {
        20 => Some((4, 4)), // OpTypeBool
        21 | 22 => {
            // OpTypeInt / OpTypeFloat
            let bytes = *operands.first()? / 8;
            (bytes > 0).then_some((bytes, bytes))
        }
        23 | 24 => {
            // vector / matrix
            let (size, align) = type_layout(*operands.first()?, types, constants, depth + 1)?;
            let count = *operands.get(1)?;
            let alignment = if *op == 23 {
                align.checked_mul(if count == 3 { 4 } else { count })?
            } else {
                align
            };
            Some((align_up(size, align)?.checked_mul(count)?, alignment))
        }
        28 => {
            // OpTypeArray
            let (size, align) = type_layout(*operands.first()?, types, constants, depth + 1)?;
            let count = *constants.get(operands.get(1)?)?;
            Some((align_up(size, align)?.checked_mul(count)?, align))
        }
        30 => {
            // OpTypeStruct
            let mut bytes = 0u32;
            let mut alignment = 1;
            for member in operands {
                let (size, align) = type_layout(*member, types, constants, depth + 1)?;
                bytes = align_up(bytes, align)?.checked_add(size)?;
                alignment = alignment.max(align);
            }
            Some((align_up(bytes, alignment)?, alignment))
        }
        32 => type_layout(*operands.get(1)?, types, constants, depth + 1), // pointer
        _ => None,
    }
}

pub(crate) fn inspect(spv: &[u32]) -> std::result::Result<Requirements, String> {
    if spv.len() < 5 || spv[0] != 0x0723_0203 {
        return Err("invalid SPIR-V header".into());
    }
    let mut result = Requirements {
        version: spv[1],
        ..Requirements::default()
    };
    let mut types = HashMap::new();
    let mut constants = HashMap::new();
    let mut shared = Vec::new();
    let mut local_ids = None;
    let mut i = 5;
    while i < spv.len() {
        let words = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xffff) as u16;
        if words == 0 || words > spv.len() - i {
            return Err(format!("malformed SPIR-V instruction at word {i}"));
        }
        let args = &spv[i + 1..i + words];
        match op {
            17 if !args.is_empty() => match args[0] {
                // OpCapability
                9 => result.float16 = true,
                11 => result.int64 = true,
                22 => result.int16 = true,
                39 => result.int8 = true,
                4433 => result.storage16 = true,
                4448 => result.storage8 = true,
                capability @ (4434..=4436 | 4449..=4450) => {
                    result.unsupported_storage_capability = Some(capability);
                }
                n @ 61..=68 => {
                    result.subgroup_ops |= vk::SubgroupFeatureFlags::from_raw(1 << (n - 61))
                }
                _ => {}
            },
            16 if args.len() >= 5 && args[1] == 17 => {
                // LocalSize
                result.local_size = Some([args[2], args[3], args[4]]);
            }
            331 if args.len() >= 5 && args[1] == 38 => {
                // LocalSizeId
                result.local_size_id = true;
                local_ids = Some([args[2], args[3], args[4]]);
            }
            20..=32 if !args.is_empty() => {
                types.insert(args[0], (op, args[1..].to_vec()));
            }
            43 | 50 if args.len() >= 3 => {
                // Constant / SpecConstant (no overrides here)
                constants.insert(args[1], args[2]);
            }
            59 if args.len() >= 3 && args[2] == 4 => shared.push(args[0]), // Workgroup variable
            _ => {}
        }
        i += words;
    }
    if let Some(ids) = local_ids {
        result.local_size = Some([
            *constants.get(&ids[0]).ok_or("unresolved local size x")?,
            *constants.get(&ids[1]).ok_or("unresolved local size y")?,
            *constants.get(&ids[2]).ok_or("unresolved local size z")?,
        ]);
    }
    for ty in shared {
        let (bytes, align) = type_layout(ty, &types, &constants, 0)
            .ok_or_else(|| format!("unresolved shared-memory type {ty}"))?;
        result.shared_bytes = result
            .shared_bytes
            .checked_add(align - 1)
            .and_then(|n| (n / align * align).checked_add(bytes))
            .ok_or("shared-memory size overflow")?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_q8_writers_need_neither_byte_storage_nor_narrow_arithmetic() {
        // Inspect production binaries, not extension declarations: storage16 is the baseline,
        // but an explicit u16 cast used only for storage must not acquire shaderInt16.
        for base in [
            "quant_q8",
            "quant_q8_gather",
            "quant_q8_row",
            "store_q8",
            "store_q8_dyn",
            "store_q8_f16",
            "store_q8_f16_dyn",
            "store_q8_seg",
            "store_q8_seg_dyn",
            "store_q8_f16_seg",
            "store_q8_f16_seg_dyn",
            "qk_norm_rope_dyn_q8_bda",
            "qk_norm_rope_q8_bda",
            "qk_norm_rope_q8_segmented_q8",
            "qk_norm_rope_q8_segmented_mrope_q8",
            "qk_norm_rope_q8_segmented_dyn_q8",
        ] {
            let (name, spv) = crate::gemm::portable_subgroup_spv(base)
                .unwrap_or_else(|| panic!("missing portable Q8 writer {base}"));
            let r = inspect(spv).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!r.storage8, "{name}: still requires byte storage");
            assert!(
                !r.int8 && !r.int16 && !r.float16,
                "{name}: narrow arithmetic"
            );
            assert!(r.subgroup_ops.is_empty(), "{name}: subgroup-dependent");
            assert!(r.version <= 0x0001_0500, "{name}: Vulkan 1.2 baseline");
            assert!(!r.local_size_id, "{name}: requires maintenance4");
        }
    }

    #[test]
    fn reflects_storage_without_requiring_half_arithmetic() {
        let mut spv = vec![0x0723_0203, 0x0001_0500, 0, 20, 0];
        spv.extend_from_slice(&[(2 << 16) | 17, 4433]);
        spv.extend_from_slice(&[(6 << 16) | 16, 1, 17, 128, 1, 1]);
        // float, uint, constant 128, float[128], workgroup pointer, variable.
        spv.extend_from_slice(&[(3 << 16) | 22, 2, 32]);
        spv.extend_from_slice(&[(4 << 16) | 21, 3, 32, 0]);
        spv.extend_from_slice(&[(4 << 16) | 43, 3, 4, 128]);
        spv.extend_from_slice(&[(4 << 16) | 28, 5, 2, 4]);
        spv.extend_from_slice(&[(4 << 16) | 32, 6, 4, 5]);
        spv.extend_from_slice(&[(4 << 16) | 59, 6, 7, 4]);
        let r = inspect(&spv).unwrap();
        assert!(r.storage16);
        assert!(!r.float16);
        assert!(!r.int16);
        assert_eq!(r.local_size, Some([128, 1, 1]));
        assert_eq!(r.shared_bytes, 512);
    }

    #[test]
    fn malformed_or_unresolved_modules_are_rejected() {
        assert!(inspect(&[0x0723_0203, 0x0001_0500, 0, 20, 0, 17]).is_err());
        assert!(inspect(&[0x0723_0203, 0x0001_0500, 0, 20, 0, (4 << 16) | 59, 99, 1, 4]).is_err());
    }

    #[test]
    fn reflects_local_size_ids_and_integer_requirements() {
        let mut spv = vec![0x0723_0203, 0x0001_0600, 0, 20, 0];
        spv.extend_from_slice(&[(2 << 16) | 17, 22]);
        spv.extend_from_slice(&[(2 << 16) | 17, 11]);
        spv.extend_from_slice(&[(2 << 16) | 17, 63]);
        spv.extend_from_slice(&[(6 << 16) | 331, 1, 38, 3, 4, 4]);
        spv.extend_from_slice(&[(4 << 16) | 21, 2, 32, 0]);
        spv.extend_from_slice(&[(4 << 16) | 50, 2, 3, 64]);
        spv.extend_from_slice(&[(4 << 16) | 43, 2, 4, 1]);
        let r = inspect(&spv).unwrap();
        assert!(r.local_size_id);
        assert_eq!(r.local_size, Some([64, 1, 1]));
        assert!(r.int16 && r.int64);
        assert_eq!(r.subgroup_ops, vk::SubgroupFeatureFlags::ARITHMETIC);
    }

    #[test]
    fn narrow_storage_checks_do_not_confuse_ssbo_with_ubo_push_or_io() {
        for capability in [4434, 4435, 4436, 4449, 4450] {
            let spv = [
                0x0723_0203,
                0x0001_0500,
                0,
                20,
                0,
                (2 << 16) | 17,
                capability,
            ];
            assert_eq!(
                inspect(&spv).unwrap().unsupported_storage_capability,
                Some(capability)
            );
        }
    }
}
