//! SIMD helpers: half-to-single widening, dot products and axpy with NEON, AVX2 and AVX-512 paths and scalar fallbacks.

#[cfg(target_arch = "x86_64")]
fn f16c_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| super::quant::avx2_available() && std::arch::is_x86_feature_detected!("f16c"))
}

pub fn widen(bits: &[u16], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if f16c_available() {
        unsafe { x86::widen(bits, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !super::machdep::generic() {
        unsafe { arm::widen(bits, out) };
        return;
    }
    for (o, b) in out.iter_mut().zip(bits) {
        *o = super::quant::f16_to_f32(*b);
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if super::quant::avx2_available() {
        return unsafe { x86::dot(&a[..n], &b[..n]) };
    }
    #[cfg(target_arch = "aarch64")]
    if !super::machdep::generic() {
        return unsafe { arm::dot(&a[..n], &b[..n]) };
    }
    dot_scalar(&a[..n], &b[..n])
}

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut lanes = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// `values[i] = exp(values[i] - shift)` for softmax, returning the sum of the results added in order. The exponential
/// is llama.cpp's `ggml_v_expf` polynomial (about one unit in the last place), in AVX2, NEON or scalar code built from
/// the same fused operations, so every element gets the same value whichever path or position computes it: a prompt
/// read in batches and one read token by token see identical attention weights. Inputs below -87.3 give 0.
pub fn exp_shifted(values: &mut [f32], shift: f32) -> f32 {
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if super::quant::avx2_available() {
        done = values.len() / 8 * 8;
        unsafe { x86::exp_shifted(&mut values[..done], shift) };
    }
    #[cfg(target_arch = "aarch64")]
    if !super::machdep::generic() {
        done = values.len() / 4 * 4;
        unsafe { arm::exp_shifted(&mut values[..done], shift) };
    }
    for value in values[done..].iter_mut() {
        *value = exp_scalar(*value - shift);
    }
    let mut total = 0.0f32;
    for value in values.iter() {
        total += *value;
    }
    total
}

/// The constants of `ggml_v_expf`: 1.5 x 2^23 (rounds to an integer when added), log2(e), ln 2 in two parts, and the
/// polynomial.
const EXP_ROUND: f32 = 12582912.0;
const EXP_LOG2E: f32 = f32::from_bits(0x3fb8aa3b);
const EXP_LN2_HIGH: f32 = f32::from_bits(0x3f317200);
const EXP_LN2_LOW: f32 = f32::from_bits(0x35bfbe8e);
const EXP_C: [f32; 5] = [
    f32::from_bits(0x3c072010),
    f32::from_bits(0x3d2b9f17),
    f32::from_bits(0x3e2aaf33),
    f32::from_bits(0x3efffedb),
    f32::from_bits(0x3f7ffff6),
];
const EXP_FLOOR: f32 = -87.3;

/// One element of `exp_shifted`, with exactly the vector paths' operations.
fn exp_scalar(x: f32) -> f32 {
    let clamped = x.max(EXP_FLOOR);
    let z = clamped.mul_add(EXP_LOG2E, EXP_ROUND);
    let n = z - EXP_ROUND;
    let b = (-n).mul_add(EXP_LN2_LOW, (-n).mul_add(EXP_LN2_HIGH, clamped));
    let k = f32::from_bits((z.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    let u = b * b;
    let j = EXP_C[0].mul_add(b, EXP_C[1]).mul_add(u, EXP_C[2].mul_add(b, EXP_C[3])).mul_add(u, EXP_C[4] * b);
    if x < EXP_FLOOR { 0.0 } else { k.mul_add(j, k) }
}

pub fn axpy(out: &mut [f32], s: f32, x: &[f32]) {
    let n = out.len().min(x.len());
    #[cfg(target_arch = "x86_64")]
    if super::quant::avx2_available() {
        unsafe { x86::axpy(&mut out[..n], s, &x[..n]) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !super::machdep::generic() {
        unsafe { arm::axpy(&mut out[..n], s, &x[..n]) };
        return;
    }
    for (o, v) in out[..n].iter_mut().zip(&x[..n]) {
        *o += s * v;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// Eight elements at a time of `super::exp_scalar`, operation for operation.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn exp_shifted(values: &mut [f32], shift: f32) {
        use super::{EXP_C, EXP_FLOOR, EXP_LN2_HIGH, EXP_LN2_LOW, EXP_LOG2E, EXP_ROUND};
        unsafe {
            let (round, floor) = (_mm256_set1_ps(EXP_ROUND), _mm256_set1_ps(EXP_FLOOR));
            let one = _mm256_castps_si256(_mm256_set1_ps(1.0));
            for chunk in values.as_chunks_mut::<8>().0.iter_mut() {
                let x = _mm256_sub_ps(_mm256_loadu_ps(chunk.as_ptr()), _mm256_set1_ps(shift));
                let clamped = _mm256_max_ps(x, floor);
                let z = _mm256_fmadd_ps(clamped, _mm256_set1_ps(EXP_LOG2E), round);
                let n = _mm256_sub_ps(z, round);
                let b = _mm256_fnmadd_ps(
                    n,
                    _mm256_set1_ps(EXP_LN2_LOW),
                    _mm256_fnmadd_ps(n, _mm256_set1_ps(EXP_LN2_HIGH), clamped),
                );
                let k = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(_mm256_castps_si256(z), 23), one));
                let u = _mm256_mul_ps(b, b);
                let j = _mm256_fmadd_ps(
                    _mm256_fmadd_ps(
                        _mm256_fmadd_ps(_mm256_set1_ps(EXP_C[0]), b, _mm256_set1_ps(EXP_C[1])),
                        u,
                        _mm256_fmadd_ps(_mm256_set1_ps(EXP_C[2]), b, _mm256_set1_ps(EXP_C[3])),
                    ),
                    u,
                    _mm256_mul_ps(_mm256_set1_ps(EXP_C[4]), b),
                );
                let result = _mm256_fmadd_ps(k, j, k);
                let below = _mm256_cmp_ps(x, floor, _CMP_LT_OQ);
                _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_andnot_ps(below, result));
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe {
            let n = a.len();
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 32 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), s3);
                i += 32;
            }
            while i + 8 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
                i += 8;
            }
            let sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            let folded = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            let folded = _mm_add_ps(folded, _mm_movehl_ps(folded, folded));
            let folded = _mm_add_ss(folded, _mm_shuffle_ps(folded, folded, 0x55));
            let mut total = _mm_cvtss_f32(folded);
            while i < n {
                total += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn widen(bits: &[u16], out: &mut [f32]) {
        unsafe {
            let n = bits.len().min(out.len());
            let mut i = 0;
            while i + 8 <= n {
                let packed = _mm_loadu_si128(bits.as_ptr().add(i) as *const __m128i);
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(packed));
                i += 8;
            }
            while i < n {
                out[i] = super::super::quant::f16_to_f32(bits[i]);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn axpy(out: &mut [f32], s: f32, x: &[f32]) {
        unsafe {
            let n = out.len();
            let (po, px) = (out.as_mut_ptr(), x.as_ptr());
            let scale = _mm256_set1_ps(s);
            let mut i = 0;
            while i + 8 <= n {
                _mm256_storeu_ps(
                    po.add(i),
                    _mm256_fmadd_ps(scale, _mm256_loadu_ps(px.add(i)), _mm256_loadu_ps(po.add(i))),
                );
                i += 8;
            }
            while i < n {
                *po.add(i) += s * *px.add(i);
                i += 1;
            }
        }
    }
}

/// NEON is part of every AArch64 core (phones, Raspberry Pi 4 and 5, Apple silicon, Snapdragon laptops), so no runtime check is needed.
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    /// Four elements at a time of `super::exp_scalar`, operation for operation.
    #[target_feature(enable = "neon")]
    pub unsafe fn exp_shifted(values: &mut [f32], shift: f32) {
        use super::{EXP_C, EXP_FLOOR, EXP_LN2_HIGH, EXP_LN2_LOW, EXP_LOG2E, EXP_ROUND};
        unsafe {
            let (round, floor) = (vdupq_n_f32(EXP_ROUND), vdupq_n_f32(EXP_FLOOR));
            let one = vreinterpretq_u32_f32(vdupq_n_f32(1.0));
            for chunk in values.chunks_exact_mut(4) {
                let x = vsubq_f32(vld1q_f32(chunk.as_ptr()), vdupq_n_f32(shift));
                let clamped = vmaxq_f32(x, floor);
                let z = vfmaq_f32(round, clamped, vdupq_n_f32(EXP_LOG2E));
                let n = vsubq_f32(z, round);
                let b = vfmsq_f32(vfmsq_f32(clamped, n, vdupq_n_f32(EXP_LN2_HIGH)), n, vdupq_n_f32(EXP_LN2_LOW));
                let k = vreinterpretq_f32_u32(vaddq_u32(vshlq_n_u32(vreinterpretq_u32_f32(z), 23), one));
                let u = vmulq_f32(b, b);
                let j = vfmaq_f32(
                    vmulq_f32(vdupq_n_f32(EXP_C[4]), b),
                    vfmaq_f32(
                        vfmaq_f32(vdupq_n_f32(EXP_C[3]), vdupq_n_f32(EXP_C[2]), b),
                        vfmaq_f32(vdupq_n_f32(EXP_C[1]), vdupq_n_f32(EXP_C[0]), b),
                        u,
                    ),
                    u,
                );
                let result = vfmaq_f32(k, k, j);
                let below = vcltq_f32(x, floor);
                vst1q_f32(chunk.as_mut_ptr(), vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(result), below)));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe {
            let n = a.len();
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 16 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                i += 4;
            }
            let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
            while i < n {
                total += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy(out: &mut [f32], s: f32, x: &[f32]) {
        unsafe {
            let n = out.len();
            let (po, px) = (out.as_mut_ptr(), x.as_ptr());
            let scale = vdupq_n_f32(s);
            let mut i = 0;
            while i + 4 <= n {
                vst1q_f32(po.add(i), vfmaq_f32(vld1q_f32(po.add(i)), scale, vld1q_f32(px.add(i))));
                i += 4;
            }
            while i < n {
                *po.add(i) += s * *px.add(i);
                i += 1;
            }
        }
    }

    /// Half to single precision with integer lanes: shifting the exponent and mantissa into place and multiplying by
    /// 2^112 rebiases the exponent and turns subnormals into normals exactly; infinities and NaNs get the top exponent back.
    #[target_feature(enable = "neon")]
    pub unsafe fn widen(bits: &[u16], out: &mut [f32]) {
        unsafe {
            let n = bits.len().min(out.len());
            let rebias = vdupq_n_f32(f32::from_bits(0x7780_0000));
            let mut i = 0;
            while i + 4 <= n {
                let h = vmovl_u16(vld1_u16(bits.as_ptr().add(i)));
                let sign = vshlq_n_u32::<16>(vandq_u32(h, vdupq_n_u32(0x8000)));
                let magnitude = vshlq_n_u32::<13>(vandq_u32(h, vdupq_n_u32(0x7fff)));
                let scaled = vreinterpretq_u32_f32(vmulq_f32(vreinterpretq_f32_u32(magnitude), rebias));
                let special = vceqq_u32(vandq_u32(h, vdupq_n_u32(0x7c00)), vdupq_n_u32(0x7c00));
                let value = vorrq_u32(vorrq_u32(scaled, vandq_u32(special, vdupq_n_u32(0x7f80_0000))), sign);
                vst1q_f32(out.as_mut_ptr().add(i), vreinterpretq_f32_u32(value));
                i += 4;
            }
            while i < n {
                out[i] = super::super::quant::f16_to_f32(bits[i]);
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod exp_tests {
    #[test]
    fn softmax_exponential_is_accurate_and_the_same_on_every_path() {
        let inputs: Vec<f32> = (0..2003).map(|i| -(i as f32) * 0.05 + 0.0001 * (i % 7) as f32).collect();
        let mut vector = inputs.clone();
        let total = super::exp_shifted(&mut vector, 0.0);
        let mut sum = 0.0f32;
        for (x, got) in inputs.iter().zip(&vector) {
            assert_eq!(got.to_bits(), super::exp_scalar(*x).to_bits(), "vector and scalar differ at {x}");
            if *x >= -87.0 {
                let exact = (*x as f64).exp();
                assert!(((*got as f64) - exact).abs() <= 3e-7 * exact, "exp({x}) = {got}, expected {exact}");
            } else {
                assert!(*got <= 1e-37);
            }
            sum += *got;
        }
        assert_eq!(total, sum);
        // A shifted slice gives each element the value it gets anywhere else.
        let mut tail = inputs[5..].to_vec();
        super::exp_shifted(&mut tail, 0.0);
        assert!(tail.iter().zip(&vector[5..]).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
