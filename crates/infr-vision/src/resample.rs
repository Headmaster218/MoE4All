//! RGB bicubic resampling with Pillow's pixel-center, antialias and two-pass quantization
//! conventions. Kept separate from model grid planning; Qwen retains its established filter.
//! Reference specification: Pillow 12.0.0 src/libImaging/Resample.c (PIL/Historical Permission
//! Notice and Disclaimer). This is an independent Rust implementation of those conventions.
use image::{Rgb, RgbImage};

const FRACTION_BITS: u32 = 22;

fn cubic(distance: f64) -> f64 {
    let x = distance.abs();
    if x < 1. {
        ((1.5 * x - 2.5) * x) * x + 1.
    } else if x < 2. {
        -0.5 * (((x - 5.) * x + 8.) * x - 4.)
    } else {
        0.
    }
}

fn coefficients(input: u32, output: u32) -> Vec<(u32, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let antialias = scale.max(1.);
    let support = 2. * antialias;
    let inverse = antialias.recip();
    (0..output)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            // The reference truncates signed bounds after adding 0.5, then clips the support.
            let lo = ((center - support + 0.5) as i64).max(0) as u32;
            let hi = ((center + support + 0.5) as u64).min(input as u64) as u32;
            let mut weights: Vec<f64> = (lo..hi)
                .map(|x| cubic((x as f64 - center + 0.5) * inverse))
                .collect();
            let total = weights.iter().sum::<f64>();
            for w in &mut weights {
                if total != 0. {
                    *w /= total;
                }
            }
            (
                lo,
                weights
                    .into_iter()
                    .map(|w| (w * (1u32 << FRACTION_BITS) as f64).round() as i32)
                    .collect(),
            )
        })
        .collect()
}

fn byte(sum: i64) -> u8 {
    (sum >> FRACTION_BITS).clamp(0, 255) as u8
}

pub(crate) fn rgb_bicubic(input: &RgbImage, width: u32, height: u32) -> RgbImage {
    assert!(width > 0 && height > 0 && input.width() > 0 && input.height() > 0);
    let horizontal = if width == input.width() {
        input.clone()
    } else {
        let coefficients = coefficients(input.width(), width);
        RgbImage::from_fn(width, input.height(), |x, y| {
            let (start, weights) = &coefficients[x as usize];
            let mut sums = [1i64 << (FRACTION_BITS - 1); 3];
            for (i, w) in weights.iter().enumerate() {
                let pixel = input.get_pixel(start + i as u32, y);
                for c in 0..3 {
                    sums[c] += pixel[c] as i64 * *w as i64;
                }
            }
            Rgb(sums.map(byte))
        })
    };
    if height == input.height() {
        return horizontal;
    }
    let coefficients = coefficients(input.height(), height);
    RgbImage::from_fn(width, height, |x, y| {
        let (start, weights) = &coefficients[y as usize];
        let mut sums = [1i64 << (FRACTION_BITS - 1); 3];
        for (i, w) in weights.iter().enumerate() {
            let pixel = horizontal.get_pixel(x, start + i as u32);
            for c in 0..3 {
                sums[c] += pixel[c] as i64 * *w as i64;
            }
        }
        Rgb(sums.map(byte))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pillow_rgb_golden_covers_downscale_upscale_and_clipping() {
        let input = RgbImage::from_fn(7, 5, |x, y| {
            Rgb([
                ((x * 37 + y * 11) % 256) as u8,
                ((x * 13 + y * 41) % 256) as u8,
                ((x * 7 + y * 17) % 256) as u8,
            ])
        });
        assert_eq!(
            rgb_bicubic(&input, 3, 2).as_raw(),
            &[36, 44, 20, 120, 74, 36, 207, 104, 52, 62, 138, 58, 148, 168, 74, 196, 198, 90]
        );
        let input =
            RgbImage::from_raw(2, 2, vec![0, 10, 200, 255, 50, 0, 30, 255, 90, 180, 0, 255])
                .unwrap();
        assert_eq!(
            rgb_bicubic(&input, 5, 3).as_raw(),
            &[
                0, 0, 230, 15, 0, 193, 130, 24, 95, 242, 49, 0, 255, 58, 0, 8, 131, 147, 29, 126,
                144, 117, 79, 137, 204, 32, 129, 225, 27, 128, 16, 255, 64, 42, 253, 95, 103, 134,
                178, 166, 15, 255, 191, 0, 255
            ]
        );
        assert_eq!(rgb_bicubic(&input, 2, 2), input);
    }
}
