//! Nonlinear, normalized expert-cache priors for startup planning on every MoE.
//!
//! Decode uses the recorded piecewise exponential miss curve; Prefill uses distinct
//! weight-byte coverage versus cache fraction and logical reuse window. Calibration
//! came from FlashNext AD routes (2026-10-11/2026-11-17); it is a generic prior, not a
//! claim of measured accuracy for every workload. No model/vendor dispatch or GPU
//! hot-path lookup is involved. Exact allocator admission remains independent.
#[path = "expert_cache_data.rs"]
mod data;

fn fraction(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0., 1.)
    } else {
        0.
    }
}

/// Miss fraction, not percent and not the probability of a whole-layer CPU notice.
pub fn decode_miss(cache_fraction: f64) -> f64 {
    let capacity = fraction(cache_fraction);
    if capacity == 0. {
        return 1.;
    }
    if capacity == 1. {
        return 0.;
    }
    let x = capacity * 49.22;
    let segments = data::DECODE_SEGMENTS;
    if x < segments[0].0 {
        return 1. - x / segments[0].0 * (1. - segments[0].2 / 100.);
    }
    for &(low, high, amplitude, decay) in segments {
        if x <= high {
            return amplitude / 100. * (-decay * (x - low)).exp();
        }
    }
    // The observed trace has a tiny tail. A physically complete cache has zero
    // transport; connect those boundaries continuously rather than extrapolating it.
    let &(low, high, amplitude, decay) = segments.last().unwrap();
    let last = amplitude / 100. * (-decay * (high - low)).exp();
    last * ((49.22 - x) / (49.22 - high)).clamp(0., 1.)
}

#[derive(Clone, Copy, Debug)]
pub struct PrefillCoverage {
    /// Fraction of all experts' bytes requested at least once by this window.
    pub requested_fraction: f64,
    /// Fraction of that distinct requested weight payload already resident.
    pub byte_hit: f64,
}

/// Logical reuse rows differ from compute-tile rows. Normalize routing density by
/// top-k / expert count, so models with other geometries use the same prior.
pub fn prefill_coverage(
    cache_fraction: f64,
    rows: usize,
    used: usize,
    experts: usize,
) -> PrefillCoverage {
    let cache = fraction(cache_fraction);
    if rows == 0 || used == 0 || experts == 0 {
        return PrefillCoverage {
            requested_fraction: 0.,
            byte_hit: cache,
        };
    }
    if used >= experts {
        return PrefillCoverage {
            requested_fraction: 1.,
            byte_hit: cache,
        };
    }
    let density = used as f64 / experts as f64;
    let window = rows as f64 * density / (10. / 512.);
    let grid_y = window.clamp(1., 4096.).log2() * 2.;
    let yi = (grid_y as usize).min(23);
    let fy = grid_y - yi as f64;
    let grid_x = cache * 50.;
    let xi = (grid_x as usize).min(49);
    let fx = grid_x - xi as f64;
    let lerp = |a: f64, b: f64, f: f64| a + (b - a) * f;
    let sample = |y: usize| {
        lerp(
            data::PREFILL_HIT[y][xi] as f64,
            data::PREFILL_HIT[y][xi + 1] as f64,
            fx,
        ) / 10000.
    };
    let mut hit = lerp(sample(yi), sample(yi + 1), fy);
    let mut requested = lerp(
        data::PREFILL_DEMAND[yi] as f64,
        data::PREFILL_DEMAND[yi + 1] as f64,
        fy,
    ) / 10000.;
    if window > 4096. {
        // Bounded extension towards the all-expert limit, continuous at the final
        // calibrated window. Re-evaluate this prior when longer traces are available.
        requested = 1. - (1. - requested).powf(window / 4096.);
        hit = cache + (hit - cache) * 4096. / window;
    }
    if rows == 1 {
        requested = density;
    }
    PrefillCoverage {
        requested_fraction: requested.clamp(0., (rows as f64 * density).min(1.)),
        byte_hit: if cache == 0. {
            0.
        } else if cache == 1. {
            1.
        } else {
            hit.clamp(0., 1.)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonlinear_decode_is_monotone_and_has_physical_endpoints() {
        let mut previous = 1.;
        for i in 0..=10000 {
            let m = decode_miss(i as f64 / 10000.);
            assert!((0. ..=1.).contains(&m));
            assert!(m <= previous + 1e-10);
            previous = m;
        }
        assert_eq!(decode_miss(0.), 1.);
        assert_eq!(decode_miss(1.), 0.);
        assert!((decode_miss(15. / 49.22) - 0.14).abs() < 0.02);
        assert!(decode_miss(0.5) < 0.05);
    }
    #[test]
    fn prefill_uses_distinct_weight_bytes_and_window_reuse() {
        let mut last_bytes_per_token = f64::INFINITY;
        for rows in [1, 64, 256, 512, 1024, 2048, 4096, 8192] {
            let mut last_hit = 0.;
            for i in 0..=100 {
                let p = prefill_coverage(i as f64 / 100., rows, 10, 512);
                assert!(p.byte_hit >= last_hit);
                assert!((0. ..=1.).contains(&p.requested_fraction));
                last_hit = p.byte_hit;
            }
            let p = prefill_coverage(0.5, rows, 10, 512);
            let bytes_per_token = p.requested_fraction * (1. - p.byte_hit) / rows as f64;
            assert!(bytes_per_token <= last_bytes_per_token + 1e-6);
            last_bytes_per_token = bytes_per_token;
        }
        assert!((prefill_coverage(0.5, 1024, 10, 512).byte_hit - 0.675).abs() < 0.01);
        assert_eq!(prefill_coverage(0.25, 256, 8, 8).requested_fraction, 1.);
        assert_eq!(prefill_coverage(0.25, 256, 8, 8).byte_hit, 0.25);
        assert_eq!(prefill_coverage(1., 2048, 8, 256).byte_hit, 1.);
        assert_eq!(prefill_coverage(0., 0, 8, 256).requested_fraction, 0.);
        // Equal assignment density gives equal normalized coverage across model
        // geometries, with no model-name or quantization dispatch.
        let a = prefill_coverage(0.5, 512, 10, 512);
        let b = prefill_coverage(0.5, 256, 10, 256);
        assert_eq!(a.byte_hit, b.byte_hit);
        assert_eq!(a.requested_fraction, b.requested_fraction);
    }
}
