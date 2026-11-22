//! Common long-K/narrow-N F32 projection, using caller-owned pooled partials.
use super::*;

pub(crate) fn choice(
    k: usize,
    n: usize,
    rows: usize,
    configured: Option<u32>,
    qualified: bool,
) -> Option<usize> {
    if rows != 1 || k < 8192 || !k.is_multiple_of(256) || !(1..=64).contains(&n) {
        return None;
    }
    let splits = configured.unwrap_or(if qualified && (k, n) == (20480, 24) {
        8
    } else {
        0
    });
    matches!(splits, 2 | 4 | 8 | 16 | 32).then_some(splits as usize)
}

#[test]
fn split_choice_keeps_unqualified_and_disabled_shapes() {
    assert_eq!(choice(20480, 24, 1, None, true), Some(8));
    for (k, n, m) in [
        (20480, 24, 2),
        (5120, 24, 1),
        (20480, 4, 1),
        (20480, 128, 1),
    ] {
        assert_eq!(choice(k, n, m, None, true), None);
    }
    assert_eq!(choice(20480, 24, 1, None, false), None);
    assert_eq!(choice(20480, 24, 1, Some(0), true), None);
    assert_eq!(choice(20480, 24, 1, Some(8), true), Some(8));
}

impl Recorder<'_> {
    pub(crate) fn linear_f32_split(
        &self,
        weight: &dyn Buffer,
        input: &dyn Buffer,
        partials: &dyn Buffer,
        output: &dyn Buffer,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        assert!(k.is_multiple_of(4) && (2..=32).contains(&splits) && n > 0);
        assert!(
            weight.len_bytes() >= k * n * 4
                && input.len_bytes() >= k * 4
                && partials.len_bytes() >= splits * n * 4
                && output.len_bytes() >= n * 4
        );
        let addr = weight.device_addr().expect("F32 split weight BDA");
        let kernel = self.kernel(
            "linear_f32_split",
            crate::gemm::linear_f32_split_spv(),
            3,
            20,
        );
        self.dispatch(
            kernel,
            &[Self::vkb(weight), Self::vkb(input), Self::vkb(partials)],
            1,
            bytemuck::cast_slice(&[
                k as u32,
                n as u32,
                splits as u32,
                addr as u32,
                (addr >> 32) as u32,
            ]),
            (n * splits) as u32,
        );
        let reduce = self.kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
        self.dispatch(
            reduce,
            &[Self::vkb(partials), Self::vkb(output)],
            1,
            bytemuck::cast_slice(&[n as u32, splits as u32, n as u32]),
            (n as u32).div_ceil(64),
        );
    }
}
