//! Tests of SIMD helpers against scalar loops at every tail length.

use inference_engine::engine::quant::f16_to_f32;
use inference_engine::engine::simd;

#[test]
fn half_widening_matches_the_scalar_conversion_for_every_value() {
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let mut out = vec![0.0f32; bits.len()];
    simd::widen(&bits, &mut out);
    for (b, v) in bits.iter().zip(&out) {
        let want = f16_to_f32(*b);
        assert!(want.to_bits() == v.to_bits() || (want.is_nan() && v.is_nan()), "{b:#06x}: {v} against {want}");
    }
}

#[test]
fn vector_dot_and_axpy_match_scalar_loops_at_every_tail_length() {
    let mut seed = 3u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    for n in 0..80 {
        let a: Vec<f32> = (0..n).map(|_| next()).collect();
        let b: Vec<f32> = (0..n).map(|_| next()).collect();
        let exact: f64 = a.iter().zip(&b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
        assert!((f64::from(simd::dot(&a, &b)) - exact).abs() < 1e-5, "dot of length {n}");
        let mut out: Vec<f32> = (0..n).map(|_| next()).collect();
        let want: Vec<f32> = out.iter().zip(&a).map(|(o, x)| o + 0.75 * x).collect();
        simd::axpy(&mut out, 0.75, &a);
        for (o, w) in out.iter().zip(&want) {
            assert!((o - w).abs() < 1e-6, "axpy of length {n}");
        }
    }
}
