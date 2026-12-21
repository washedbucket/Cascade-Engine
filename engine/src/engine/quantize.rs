//! Quantizing tensors the way llama.cpp's `llama-quantize` does: the legacy formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0),
//! the K-quants (Q2_K to Q6_K), IQ4_NL and IQ4_XS, each with a weighted search for its scales, and an importance
//! matrix (imatrix) that weights the search toward the columns that matter most for the model's outputs. The block
//! layouts are the ones `quant.rs` and `lowbit.rs` read, so every quantized tensor round-trips through Cascade's own
//! dequantizers and kernels.
//!
//! The scale searches follow the published ggml algorithms (make_qx_quants, make_qkx2_quants, the IQ4 table search);
//! results are close to llama.cpp's but not bit-identical.

#![allow(clippy::needless_range_loop)]

use super::gguf::GgmlType;
use super::quant::f32_to_f16_bits;
use anyhow::{Result, bail, ensure};

const QK: usize = 32;
const QK_K: usize = 256;
const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn nearest(x: f32) -> i32 {
    x.round() as i32
}

fn f16(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
}

/// Types this module writes.
pub fn supports(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
            | GgmlType::Tq1_0
            | GgmlType::Tq2_0
            | GgmlType::Mxfp4
            | GgmlType::Nvfp4
            | GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::F8E4m3
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1S
            | GgmlType::Iq1M
    )
}

/// Quantizes `values` (whole rows of `row_len`) to `kind`. `importance`, when given, has one weight per column
/// (an imatrix row) and is applied to every row.
pub fn quantize(kind: GgmlType, values: &[f32], row_len: usize, importance: Option<&[f32]>) -> Result<Vec<u8>> {
    ensure!(row_len > 0 && values.len().is_multiple_of(row_len), "the tensor does not divide into rows of {row_len}");
    let block = kind.block_elements() as usize;
    ensure!(row_len.is_multiple_of(block), "rows of {row_len} do not divide into {} blocks of {block}", kind.name());
    if let Some(weights) = importance {
        ensure!(weights.len() == row_len, "the importance matrix has {} columns, the tensor {row_len}", weights.len());
    }
    // Rows are independent, so large tensors are split across the cores in runs of whole rows.
    let rows = values.len() / row_len;
    if rows >= 64 && values.len() >= 1 << 16 {
        use rayon::prelude::*;
        let per = rows.div_ceil(rayon::current_num_threads() * 4).max(16);
        let parts: Vec<Result<Vec<u8>>> =
            values.par_chunks(per * row_len).map(|part| quantize_rows(kind, part, row_len, importance)).collect();
        let mut out = Vec::with_capacity(values.len() / block * kind.block_bytes() as usize);
        for part in parts {
            out.extend(part?);
        }
        return Ok(out);
    }
    quantize_rows(kind, values, row_len, importance)
}

fn quantize_rows(kind: GgmlType, values: &[f32], row_len: usize, importance: Option<&[f32]>) -> Result<Vec<u8>> {
    let block = kind.block_elements() as usize;
    let mut out = Vec::with_capacity(values.len() / block * kind.block_bytes() as usize);
    for row in values.chunks(row_len) {
        for (index, chunk) in row.chunks(block).enumerate() {
            let weights = importance.map(|w| &w[index * block..(index + 1) * block]);
            match kind {
                GgmlType::F32 => chunk.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
                GgmlType::F16 => chunk.iter().for_each(|v| f16(&mut out, *v)),
                GgmlType::Bf16 => chunk.iter().for_each(|v| {
                    out.extend_from_slice(
                        &((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16).to_le_bytes()[..2],
                    )
                }),
                GgmlType::Q8_0 => q8_0(chunk, &mut out),
                GgmlType::Q4_0 => q4_0(chunk, weights, &mut out),
                GgmlType::Q4_1 => q4_1(chunk, weights, &mut out),
                GgmlType::Q5_0 => q5_0(chunk, weights, &mut out),
                GgmlType::Q5_1 => q5_1(chunk, weights, &mut out),
                GgmlType::Q2K => q2_k(chunk, weights, &mut out),
                GgmlType::Q3K => q3_k(chunk, weights, &mut out),
                GgmlType::Q4K => q4_k(chunk, weights, &mut out),
                GgmlType::Q5K => q5_k(chunk, weights, &mut out),
                GgmlType::Q6K => q6_k(chunk, weights, &mut out),
                GgmlType::Iq4Nl => iq4_nl(chunk, weights, &mut out),
                GgmlType::Iq4Xs => iq4_xs(chunk, weights, &mut out),
                GgmlType::Tq1_0 => tq1_0(chunk, &mut out),
                GgmlType::Tq2_0 => tq2_0(chunk, &mut out),
                GgmlType::Mxfp4 => mxfp4(chunk, weights, &mut out),
                GgmlType::Nvfp4 => nvfp4(chunk, weights, &mut out),
                GgmlType::Q1_0 => q1_0(chunk, weights, &mut out),
                GgmlType::Q2_0 => q2_0(chunk, weights, &mut out),
                GgmlType::F8E4m3 => chunk.iter().for_each(|v| out.push(e4m3_code(*v))),
                GgmlType::Iq2Xxs => super::iquant::iq2_xxs(chunk, weights, &mut out),
                GgmlType::Iq2Xs => super::iquant::iq2_xs(chunk, weights, &mut out),
                GgmlType::Iq3Xxs => super::iquant::iq3_xxs(chunk, weights, &mut out),
                GgmlType::Iq2S => super::iquant::iq2_s(chunk, weights, &mut out),
                GgmlType::Iq3S => super::iquant::iq3_s(chunk, weights, &mut out),
                GgmlType::Iq1S => super::iquant::iq1_s(chunk, weights, &mut out),
                GgmlType::Iq1M => super::iquant::iq1_m(chunk, weights, &mut out),
                other => bail!("quantizing to {} is not supported", other.name()),
            }
        }
    }
    Ok(out)
}

/// The weight of each value in a block's error: the imatrix column weight times the value's own size (as ggml
/// does), or the size alone without an imatrix.
fn weights_for(x: &[f32], importance: Option<&[f32]>) -> Vec<f32> {
    let sigma2 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    match importance {
        Some(w) => x.iter().zip(w).map(|(v, w)| w * (sigma2 + v * v).sqrt()).collect(),
        None => x.iter().map(|v| v * v).collect(),
    }
}

/// Symmetric quantization to [-nmax, nmax-1] with the best weighted scale among nearby candidates
/// (ggml's make_qx_quants). Returns the scale; `levels` get values in [0, 2*nmax).
fn make_qx(x: &[f32], nmax: i32, levels: &mut [u8], weights: &[f32]) -> f32 {
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-30 {
        levels.iter_mut().for_each(|l| *l = nmax as u8);
        return 0.0;
    }
    let fit = |iscale: f32, levels: &mut [u8]| -> (f32, f32) {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        for i in 0..x.len() {
            let l = nearest(iscale * x[i]).clamp(-nmax, nmax - 1);
            levels[i] = (l + nmax) as u8;
            sumlx += weights[i] * x[i] * l as f32;
            suml2 += weights[i] * (l * l) as f32;
        }
        (sumlx, suml2)
    };
    let mut iscale = -(nmax as f32) / max;
    let (sumlx, suml2) = fit(iscale, levels);
    let mut scale = if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    let mut trial = vec![0u8; x.len()];
    for step in -9..=9 {
        if step == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * step as f32) / max;
        let (sumlx, suml2) = fit(iscale, &mut trial);
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            scale = sumlx / suml2;
            best = scale * sumlx;
            levels.copy_from_slice(&trial);
        }
    }
    scale
}

/// Affine quantization to [0, nmax] as `scale * l - min` with a weighted least-squares search over candidate
/// scales (ggml's make_qkx2_quants). Returns (scale, min) with min >= 0.
fn make_qkx(
    x: &[f32],
    weights: &[f32],
    nmax: i32,
    levels: &mut [u8],
    rmin: f32,
    rdelta: f32,
    steps: i32,
) -> (f32, f32) {
    let mut min = x.iter().copied().fold(f32::INFINITY, f32::min);
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        levels.iter_mut().for_each(|l| *l = 0);
        return (0.0, -min);
    }
    let sum_w: f32 = weights.iter().sum();
    let sum_x: f32 = weights.iter().zip(x).map(|(w, v)| w * v).sum();
    let error = |scale: f32, min: f32, levels: &[u8]| -> f32 {
        (0..x.len()).map(|i| weights[i] * (scale * levels[i] as f32 + min - x[i]).powi(2)).sum()
    };
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    for i in 0..x.len() {
        levels[i] = nearest(iscale * (x[i] - min)).clamp(0, nmax) as u8;
    }
    let mut best = error(scale, min, levels);
    let mut trial = vec![0u8; x.len()];
    for step in 0..=steps {
        iscale = (rmin + rdelta * step as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..x.len() {
            let l = nearest(iscale * (x[i] - min)).clamp(0, nmax);
            trial[i] = l as u8;
            sum_l += weights[i] * l as f32;
            sum_l2 += weights[i] * (l * l) as f32;
            sum_xl += weights[i] * l as f32 * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d <= 0.0 {
            continue;
        }
        let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
        let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
        if this_min > 0.0 {
            this_min = 0.0;
            this_scale = sum_xl / sum_l2;
        }
        let this_error = error(this_scale, this_min, &trial);
        if this_error < best {
            best = this_error;
            scale = this_scale;
            min = this_min;
            levels.copy_from_slice(&trial);
        }
    }
    (scale, -min)
}

fn q8_0(x: &[f32], out: &mut Vec<u8>) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    f16(out, d);
    out.extend(x.iter().map(|v| nearest(v * id).clamp(-127, 127) as i8 as u8));
}

/// Q4_0: the scale maps the value with the largest magnitude to -8, then a weighted refinement among nearby scales.
fn q4_0(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = weights_for(x, importance);
    let mut levels = [0u8; QK];
    let d = make_qx(x, 8, &mut levels, &weights);
    f16(out, d);
    for j in 0..QK / 2 {
        out.push(levels[j] | (levels[j + QK / 2] << 4));
    }
}

fn q4_1(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = importance.map_or_else(|| vec![1.0; QK], |_| weights_for(x, importance));
    let mut levels = [0u8; QK];
    let (scale, min) = make_qkx(x, &weights, 15, &mut levels, -1.0, 0.1, 20);
    f16(out, scale);
    f16(out, -min);
    for j in 0..QK / 2 {
        out.push(levels[j] | (levels[j + QK / 2] << 4));
    }
}

fn pack5(levels: &[u8; QK], out: &mut Vec<u8>) {
    let mut qh = 0u32;
    let mut qs = [0u8; QK / 2];
    for j in 0..QK / 2 {
        let (a, b) = (levels[j], levels[j + QK / 2]);
        qs[j] = (a & 0x0f) | ((b & 0x0f) << 4);
        qh |= (((a & 0x10) >> 4) as u32) << j;
        qh |= (((b & 0x10) >> 4) as u32) << (j + QK / 2);
    }
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
}

fn q5_0(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = weights_for(x, importance);
    let mut levels = [0u8; QK];
    let d = make_qx(x, 16, &mut levels, &weights);
    f16(out, d);
    pack5(&levels, out);
}

fn q5_1(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = importance.map_or_else(|| vec![1.0; QK], |_| weights_for(x, importance));
    let mut levels = [0u8; QK];
    let (scale, min) = make_qkx(x, &weights, 31, &mut levels, -0.5, 0.1, 15);
    f16(out, scale);
    f16(out, -min);
    pack5(&levels, out);
}

/// Quantizes eight non-negative sub-block scales to 6 bits against one super-block scale, choosing the super-block
/// scale that minimizes the weighted error of the scales as read back.
fn fit_scales(values: &[f32; 8], weights: &[f32]) -> (f32, [u8; 8]) {
    let max = values.iter().copied().fold(0.0f32, f32::max);
    let mut levels = [0u8; 8];
    if max <= 0.0 {
        return (0.0, levels);
    }
    let mut best = (max / 63.0, f32::INFINITY);
    for step in -8..=8 {
        let iscale = (63.0 + 0.25 * step as f32) / max;
        let mut trial = [0u8; 8];
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        for j in 0..8 {
            trial[j] = nearest(iscale * values[j]).clamp(0, 63) as u8;
            sumlx += weights[j] * values[j] * trial[j] as f32;
            suml2 += weights[j] * (trial[j] as f32).powi(2);
        }
        if suml2 <= 0.0 {
            continue;
        }
        let scale = sumlx / suml2;
        let error: f32 = (0..8).map(|j| weights[j] * (scale * trial[j] as f32 - values[j]).powi(2)).sum();
        if error < best.1 {
            best = (scale, error);
            levels = trial;
        }
    }
    (best.0, levels)
}

/// The 6-bit scale and min packing Q4_K and Q5_K share (read by get_scale_min_k4).
fn pack_scales_k4(scales: &[u8; 8], mins: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..8 {
        let (ls, lm) = (scales[j], mins[j]);
        if j < 4 {
            out[j] = ls;
            out[j + 4] = lm;
        } else {
            out[j + 4] = (ls & 0x0f) | ((lm & 0x0f) << 4);
            out[j - 4] |= (ls >> 4) << 6;
            out[j] |= (lm >> 4) << 6;
        }
    }
    out
}

fn scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Shared by Q4_K (nmax 15) and Q5_K (nmax 31): eight sub-blocks of 32 with an affine fit each, then the sub-block
/// scales and mins quantized to 6 bits against two super-block scales.
fn k4_levels(x: &[f32], importance: Option<&[f32]>, nmax: i32) -> (f32, f32, [u8; 12], [u8; QK_K]) {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; 8];
    let mut mins = [0f32; 8];
    let sigma2 = x.iter().map(|v| v * v).sum::<f32>() / QK_K as f32 * 2.0;
    let av_x = sigma2.sqrt();
    for j in 0..8 {
        let part = &x[32 * j..32 * (j + 1)];
        let weights: Vec<f32> = match importance {
            Some(w) => part.iter().zip(&w[32 * j..32 * (j + 1)]).map(|(v, w)| w * (sigma2 + v * v).sqrt()).collect(),
            None => part.iter().map(|v| av_x + v.abs()).collect(),
        };
        let (scale, min) = make_qkx(part, &weights, nmax, &mut levels[32 * j..32 * (j + 1)], -1.0, 0.1, 20);
        scales[j] = scale;
        mins[j] = min;
    }
    // With an imatrix the sub-block scales themselves are fitted weighted by how much each sub-block matters
    // (ggml's make_qp_quants); without one, plainly against the largest.
    let block_weight: Vec<f32> =
        (0..8).map(|j| importance.map_or(1.0, |w| w[32 * j..32 * (j + 1)].iter().sum::<f32>().max(1e-12))).collect();
    let (d, ls) = fit_scales(&scales, &block_weight);
    let (dmin, lm) = fit_scales(&mins, &block_weight);
    let packed = pack_scales_k4(&ls, &lm);
    // Re-quantize every value against the scales as they will be read back.
    for j in 0..8 {
        let (sc, m) = scale_min_k4(j, &packed);
        let ds = d * sc as f32;
        if ds == 0.0 {
            continue;
        }
        let dm = dmin * m as f32;
        for i in 0..32 {
            levels[32 * j + i] = nearest((x[32 * j + i] + dm) / ds).clamp(0, nmax) as u8;
        }
    }
    (d, dmin, packed, levels)
}

fn q4_k(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let (d, dmin, scales, levels) = k4_levels(x, importance, 15);
    f16(out, d);
    f16(out, dmin);
    out.extend_from_slice(&scales);
    for j in (0..QK_K).step_by(64) {
        for l in 0..32 {
            out.push(levels[j + l] | (levels[j + l + 32] << 4));
        }
    }
}

fn q5_k(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let (d, dmin, scales, levels) = k4_levels(x, importance, 31);
    f16(out, d);
    f16(out, dmin);
    out.extend_from_slice(&scales);
    let mut qh = [0u8; 32];
    let mut ql = [0u8; 128];
    let (mut m1, mut m2) = (1u8, 2u8);
    for (n, j) in (0..QK_K).step_by(64).enumerate() {
        for l in 0..32 {
            let mut a = levels[j + l];
            let mut b = levels[j + l + 32];
            if a > 15 {
                a -= 16;
                qh[l] |= m1;
            }
            if b > 15 {
                b -= 16;
                qh[l] |= m2;
            }
            ql[n * 32 + l] = a | (b << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
    }
    out.extend_from_slice(&qh);
    out.extend_from_slice(&ql);
}

/// Q6_K: sixteen sub-blocks of 16 with signed 6-bit values and 8-bit sub-block scales.
fn q6_k(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; 16];
    for ib in 0..16 {
        let part = &x[16 * ib..16 * (ib + 1)];
        let weights = weights_for(part, importance.map(|w| &w[16 * ib..16 * (ib + 1)]));
        scales[ib] = make_qx(part, 32, &mut levels[16 * ib..16 * (ib + 1)], &weights);
    }
    let mut max_scale = 0.0f32;
    for &s in &scales {
        if s.abs() > max_scale.abs() {
            max_scale = s;
        }
    }
    let mut packed_scales = [0i8; 16];
    let d = if max_scale.abs() < 1e-30 { 0.0 } else { -max_scale / 128.0 };
    if d != 0.0 {
        let iscale = 1.0 / d;
        for ib in 0..16 {
            packed_scales[ib] = nearest(iscale * scales[ib]).clamp(-128, 127) as i8;
            let ds = d * packed_scales[ib] as f32;
            if ds == 0.0 {
                levels[16 * ib..16 * (ib + 1)].iter_mut().for_each(|l| *l = 32);
                continue;
            }
            for i in 0..16 {
                levels[16 * ib + i] = (nearest(x[16 * ib + i] / ds).clamp(-32, 31) + 32) as u8;
            }
        }
    } else {
        levels.iter_mut().for_each(|l| *l = 32);
    }
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for (n, j) in (0..QK_K).step_by(128).enumerate() {
        for l in 0..32 {
            let q1 = levels[j + l] & 0x0f;
            let q2 = levels[j + l + 32] & 0x0f;
            let q3 = levels[j + l + 64] & 0x0f;
            let q4 = levels[j + l + 96] & 0x0f;
            ql[n * 64 + l] = q1 | (q3 << 4);
            ql[n * 64 + l + 32] = q2 | (q4 << 4);
            qh[n * 32 + l] = (levels[j + l] >> 4)
                | ((levels[j + l + 32] >> 4) << 2)
                | ((levels[j + l + 64] >> 4) << 4)
                | ((levels[j + l + 96] >> 4) << 6);
        }
    }
    out.extend_from_slice(&ql);
    out.extend_from_slice(&qh);
    out.extend(packed_scales.iter().map(|s| *s as u8));
    f16(out, d);
}

/// Q3_K: sixteen sub-blocks of 16 with values in [-4, 3] and 6-bit signed sub-block scales.
fn q3_k(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; 16];
    for j in 0..16 {
        let part = &x[16 * j..16 * (j + 1)];
        let weights = weights_for(part, importance.map(|w| &w[16 * j..16 * (j + 1)]));
        scales[j] = make_qx(part, 4, &mut levels[16 * j..16 * (j + 1)], &weights);
    }
    let mut max_scale = 0.0f32;
    for &s in &scales {
        if s.abs() > max_scale.abs() {
            max_scale = s;
        }
    }
    let mut packed = [0u8; 12];
    let d = if max_scale.abs() < 1e-30 { 0.0 } else { -max_scale / 32.0 };
    if d != 0.0 {
        let iscale = 1.0 / d;
        for j in 0..16 {
            let l = (nearest(iscale * scales[j]).clamp(-32, 31) + 32) as u8;
            if j < 8 {
                packed[j] = l & 0x0f;
            } else {
                packed[j - 8] |= (l & 0x0f) << 4;
            }
            packed[j % 4 + 8] |= (l >> 4) << (2 * (j / 4));
        }
    }
    let read = super::lowbit::q3k_scales(&packed);
    for j in 0..16 {
        let ds = d * (read[j] as f32 - 32.0);
        for i in 0..16 {
            levels[16 * j + i] = if ds == 0.0 { 4 } else { (nearest(x[16 * j + i] / ds).clamp(-4, 3) + 4) as u8 };
        }
    }
    let mut hmask = [0u8; 32];
    let (mut m, mut hm) = (0usize, 1u8);
    for j in 0..QK_K {
        if levels[j] > 3 {
            hmask[m] |= hm;
            levels[j] -= 4;
        }
        m += 1;
        if m == QK_K / 8 {
            m = 0;
            hm <<= 1;
        }
    }
    let mut qs = [0u8; 64];
    for (n, j) in (0..QK_K).step_by(128).enumerate() {
        for l in 0..32 {
            qs[n * 32 + l] =
                levels[j + l] | (levels[j + l + 32] << 2) | (levels[j + l + 64] << 4) | (levels[j + l + 96] << 6);
        }
    }
    out.extend_from_slice(&hmask);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&packed);
    f16(out, d);
}

/// Q2_K: sixteen sub-blocks of 16 with 2-bit values and 4-bit scales and mins.
fn q2_k(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; 16];
    let mut mins = [0f32; 16];
    for j in 0..16 {
        let part = &x[16 * j..16 * (j + 1)];
        let weights: Vec<f32> = match importance {
            Some(w) => weights_for(part, Some(&w[16 * j..16 * (j + 1)])),
            None => part.iter().map(|v| v.abs()).collect(),
        };
        let (scale, min) = make_qkx(part, &weights, 3, &mut levels[16 * j..16 * (j + 1)], -0.5, 0.1, 15);
        scales[j] = scale;
        mins[j] = min;
    }
    let max_scale = scales.iter().copied().fold(0.0f32, f32::max);
    let max_min = mins.iter().copied().fold(0.0f32, f32::max);
    let mut packed = [0u8; 16];
    let d = max_scale / 15.0;
    let dmin = max_min / 15.0;
    for j in 0..16 {
        let ls = if max_scale > 0.0 { nearest(15.0 / max_scale * scales[j]).clamp(0, 15) } else { 0 } as u8;
        let lm = if max_min > 0.0 { nearest(15.0 / max_min * mins[j]).clamp(0, 15) } else { 0 } as u8;
        packed[j] = ls | (lm << 4);
        let ds = d * ls as f32;
        if ds == 0.0 {
            levels[16 * j..16 * (j + 1)].iter_mut().for_each(|l| *l = 0);
            continue;
        }
        let dm = dmin * lm as f32;
        for i in 0..16 {
            levels[16 * j + i] = nearest((x[16 * j + i] + dm) / ds).clamp(0, 3) as u8;
        }
    }
    out.extend_from_slice(&packed);
    for j in (0..QK_K).step_by(128) {
        for l in 0..32 {
            out.push(levels[j + l] | (levels[j + l + 32] << 2) | (levels[j + l + 64] << 4) | (levels[j + l + 96] << 6));
        }
    }
    f16(out, d);
    f16(out, dmin);
}

fn best_iq4(value: f32) -> u8 {
    let mut best = 0;
    for (i, v) in IQ4_VALUES.iter().enumerate() {
        if (value - *v as f32).abs() < (value - IQ4_VALUES[best] as f32).abs() {
            best = i;
        }
    }
    best as u8
}

/// A block's IQ4 scale: the weighted best among scales that put the largest value near each end of the table.
fn iq4_block(x: &[f32], weights: &[f32], levels: &mut [u8]) -> f32 {
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-30 {
        levels.iter_mut().for_each(|l| *l = best_iq4(0.0));
        return 0.0;
    }
    let mut best_scale = 0.0;
    let mut best = -1.0f32;
    let mut trial = vec![0u8; x.len()];
    for step in -7..=7 {
        let id = (step as f32 + IQ4_VALUES[0] as f32) / max;
        let (mut sumqx, mut sumq2) = (0.0f32, 0.0f32);
        for i in 0..x.len() {
            trial[i] = best_iq4(id * x[i]);
            let q = IQ4_VALUES[trial[i] as usize] as f32;
            sumqx += weights[i] * q * x[i];
            sumq2 += weights[i] * q * q;
        }
        if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
            best_scale = sumqx / sumq2;
            best = best_scale * sumqx;
            levels.copy_from_slice(&trial);
        }
    }
    best_scale
}

/// The ternary value (-1, 0 or 1) of `v` at scale `inverse`, plus one, as ggml rounds it.
fn trit(v: f32, inverse: f32) -> u8 {
    ((v * inverse).round().clamp(-1.0, 1.0) as i32 + 1) as u8
}

/// Packs five trits (the first most significant) into a byte that `byte * 3^n >> 8` style decoding reads back.
fn pack_trits(trits: impl Iterator<Item = u8>) -> u8 {
    let q = trits.fold(0u16, |q, t| q * 3 + t as u16);
    // Ceiling division by 243 = 3^5, so the top bits of byte * 3^n hold trit n.
    (q * 256).div_ceil(243) as u8
}

/// TQ1_0 (llama.cpp's quantize_row_tq1_0_ref): 256 ternary values in 1.69 bits each, five per byte in the first 48
/// bytes and four per byte in the last 4, with one f16 scale (the block's largest magnitude).
fn tq1_0(x: &[f32], out: &mut Vec<u8>) {
    let d = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
    for m in 0..32 {
        out.push(pack_trits((0..5).map(|n| trit(x[m + n * 32], inverse))));
    }
    for m in 0..16 {
        out.push(pack_trits((0..5).map(|n| trit(x[160 + m + n * 16], inverse))));
    }
    for j in 0..4 {
        // Four values, then a zero trit in the least significant place.
        out.push(pack_trits((0..4).map(|n| trit(x[240 + j + n * 4], inverse)).chain(std::iter::once(0))));
    }
    f16(out, d);
}

/// TQ2_0 (llama.cpp's quantize_row_tq2_0_ref): 256 ternary values as 2-bit codes, four per byte, and one f16 scale.
fn tq2_0(x: &[f32], out: &mut Vec<u8>) {
    let d = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
    for j in (0..64).step_by(32) {
        for m in 0..32 {
            out.push((0..4).fold(0u8, |q, n| q | (trit(x[j * 4 + m + n * 32], inverse) << (2 * n))));
        }
    }
    f16(out, d);
}

fn iq4_nl(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = weights_for(x, importance);
    let mut levels = [0u8; QK];
    let d = iq4_block(x, &weights, &mut levels);
    f16(out, d);
    for j in 0..QK / 2 {
        out.push(levels[j] | (levels[j + QK / 2] << 4));
    }
}

fn iq4_xs(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; 8];
    for ib in 0..8 {
        let part = &x[32 * ib..32 * (ib + 1)];
        let weights = weights_for(part, importance.map(|w| &w[32 * ib..32 * (ib + 1)]));
        scales[ib] = iq4_block(part, &weights, &mut levels[32 * ib..32 * (ib + 1)]);
    }
    let mut max_scale = 0.0f32;
    for &s in &scales {
        if s.abs() > max_scale.abs() {
            max_scale = s;
        }
    }
    let d = if max_scale.abs() < 1e-30 { 0.0 } else { -max_scale / 32.0 };
    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];
    for ib in 0..8 {
        let ls = if d == 0.0 { 32 } else { (nearest(scales[ib] / d).clamp(-32, 31) + 32) as u8 };
        scales_l[ib / 2] |= (ls & 0x0f) << (4 * (ib % 2));
        scales_h |= ((ls >> 4) as u16) << (2 * ib);
        let dl = d * (ls as i32 - 32) as f32;
        if dl != 0.0 {
            for i in 0..32 {
                levels[32 * ib + i] = best_iq4(x[32 * ib + i] / dl);
            }
        }
    }
    f16(out, d);
    out.extend_from_slice(&scales_h.to_le_bytes());
    out.extend_from_slice(&scales_l);
    for ib in 0..8 {
        for j in 0..16 {
            out.push(levels[32 * ib + j] | (levels[32 * ib + j + 16] << 4));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, seed: u64) -> Vec<f32> {
        // A heavy-tailed mix like real weights: mostly small values, a few large ones.
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
                let big = (state >> 20).is_multiple_of(97);
                u * if big { 0.4 } else { 0.05 }
            })
            .collect()
    }

    fn rms_error(kind: GgmlType, x: &[f32], importance: Option<&[f32]>) -> f32 {
        let bytes = quantize(kind, x, x.len(), importance).unwrap();
        assert_eq!(
            bytes.len(),
            x.len() / kind.block_elements() as usize * kind.block_bytes() as usize,
            "{}",
            kind.name()
        );
        let mut back = vec![0f32; x.len()];
        super::super::quant::dequantize(kind, &bytes, &mut back).unwrap();
        let err: f32 = x.iter().zip(&back).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / x.len() as f32;
        let power: f32 = x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32;
        (err / power).sqrt()
    }

    #[test]
    fn every_format_round_trips_with_expected_error() {
        let x = sample(4096, 7);
        // Relative RMS error bounds roughly in line with each format's bits per weight.
        for (kind, bound) in [
            (GgmlType::Q8_0, 0.01),
            (GgmlType::Q6K, 0.03),
            (GgmlType::Q5_0, 0.08),
            (GgmlType::Q5_1, 0.07),
            (GgmlType::Q5K, 0.07),
            (GgmlType::Q4_0, 0.15),
            (GgmlType::Q4_1, 0.13),
            (GgmlType::Q4K, 0.13),
            (GgmlType::Iq4Nl, 0.13),
            (GgmlType::Iq4Xs, 0.13),
            (GgmlType::Q3K, 0.30),
            (GgmlType::Q2K, 0.55),
        ] {
            let error = rms_error(kind, &x, None);
            assert!(error < bound, "{} error {error} exceeds {bound}", kind.name());
        }
        // More bits, less error.
        assert!(rms_error(GgmlType::Q6K, &x, None) < rms_error(GgmlType::Q5K, &x, None));
        assert!(rms_error(GgmlType::Q5K, &x, None) < rms_error(GgmlType::Q4K, &x, None));
        assert!(rms_error(GgmlType::Q4K, &x, None) < rms_error(GgmlType::Q3K, &x, None));
        assert!(rms_error(GgmlType::Q3K, &x, None) < rms_error(GgmlType::Q2K, &x, None));
    }

    #[test]
    fn ternary_formats_are_exact_on_ternary_weights() {
        // BitNet-style weights (scale times -1, 0 or 1) come back exactly from both ternary formats.
        let mut state = 9u32;
        let x: Vec<f32> = (0..1024)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % 3) as f32 - 1.0
            })
            .map(|t| t * 0.75)
            .collect();
        for kind in [GgmlType::Tq1_0, GgmlType::Tq2_0] {
            let bytes = quantize(kind, &x, 1024, None).unwrap();
            assert_eq!(bytes.len(), 4 * kind.block_bytes() as usize);
            let mut back = vec![0f32; 1024];
            super::super::quant::dequantize(kind, &bytes, &mut back).unwrap();
            assert_eq!(back, x, "{}", kind.name());
        }
        // On ordinary weights they are as rough as 1.6-2 bits per weight must be, but stay bounded.
        let y = sample(4096, 5);
        assert!(rms_error(GgmlType::Tq2_0, &y, None) < 0.9);
    }

    #[test]
    fn importance_lowers_the_error_where_it_matters() {
        let x = sample(4096, 11);
        // Columns 0..64 of each 256 matter much more.
        let importance: Vec<f32> = (0..4096).map(|i| if i % 256 < 64 { 50.0 } else { 1.0 }).collect();
        for kind in [GgmlType::Q4K, GgmlType::Q3K, GgmlType::Q2K, GgmlType::Iq4Xs] {
            let weighted = |imp: Option<&[f32]>| -> f32 {
                let bytes = quantize(kind, &x, 4096, imp).unwrap();
                let mut back = vec![0f32; 4096];
                super::super::quant::dequantize(kind, &bytes, &mut back).unwrap();
                (0..4096).map(|i| importance[i] * (x[i] - back[i]).powi(2)).sum::<f32>()
            };
            let plain = weighted(None);
            let guided = weighted(Some(&importance));
            assert!(guided < plain, "{}: {guided} >= {plain}", kind.name());
        }
    }

    #[test]
    fn zero_blocks_and_bad_shapes() {
        let zeros = vec![0f32; 512];
        for kind in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q3K, GgmlType::Q2K, GgmlType::Iq4Xs, GgmlType::Q5_1] {
            let bytes = quantize(kind, &zeros, 512, None).unwrap();
            let mut back = vec![1f32; 512];
            super::super::quant::dequantize(kind, &bytes, &mut back).unwrap();
            assert!(back.iter().all(|v| v.abs() < 1e-6), "{}", kind.name());
        }
        assert!(quantize(GgmlType::Q4K, &[0.0; 300], 300, None).is_err());
        assert!(quantize(GgmlType::Q4K, &[0.0; 512], 256, Some(&[1.0; 128])).is_err());
    }
}

/// The FP4 (E2M1) code nearest to `x / d`, where `d` is the halved block scale and the table holds doubled values.
fn fp4_index(x: f32, d: f32) -> u8 {
    let values = &super::lowbit::FP4_VALUES;
    let mut best = (f32::INFINITY, 0u8);
    for (code, value) in values.iter().enumerate() {
        let error = (x - *value as f32 * d).abs();
        if error < best.0 {
            best = (error, code as u8);
        }
    }
    best.1
}

/// Weighted squared error of a block of FP4 codes at scale `d`.
fn fp4_error(x: &[f32], weights: &[f32], d: f32) -> f32 {
    x.iter()
        .zip(weights)
        .map(|(v, w)| {
            let q = super::lowbit::FP4_VALUES[fp4_index(*v, d) as usize] as f32 * d;
            w * (v - q) * (v - q)
        })
        .sum()
}

/// MXFP4: 32 E2M1 values and a power-of-two (E8M0) scale. ggml takes floor(log2(amax)) - 2; the neighbours of that
/// exponent are tried too and the one with the least (importance-weighted) error is kept.
fn mxfp4(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = weights_for(x, importance).into_iter().map(|w| w.max(1e-12)).collect::<Vec<_>>();
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let start = if amax > 0.0 { (amax.log2().floor() as i32 - 2 + 127).clamp(1, 254) } else { 0 };
    let mut best = (f32::INFINITY, start as u8);
    if amax > 0.0 {
        for e in (start - 1).max(1)..=(start + 1).min(254) {
            let error = fp4_error(x, &weights, e8m0_half_scale(e as u8));
            if error < best.0 {
                best = (error, e as u8);
            }
        }
    }
    let d = e8m0_half_scale(best.1);
    out.push(best.1);
    for j in 0..16 {
        out.push(fp4_index(x[j], d) | (fp4_index(x[j + 16], d) << 4));
    }
}

fn e8m0_half_scale(e: u8) -> f32 {
    let bits = if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 };
    f32::from_bits(bits)
}

/// NVFP4: 64 E2M1 values in four groups of 16, each with an unsigned E4M3 scale. ggml takes amax / 6; the nearby
/// scale codes are tried too and the one with the least error is kept.
fn nvfp4(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = weights_for(x, importance).into_iter().map(|w| w.max(1e-12)).collect::<Vec<_>>();
    let mut codes = [0u8; 4];
    for (sub, code) in codes.iter_mut().enumerate() {
        let part = &x[sub * 16..sub * 16 + 16];
        let w = &weights[sub * 16..sub * 16 + 16];
        let amax = part.iter().fold(0f32, |m, v| m.max(v.abs()));
        let start = super::lowbit::ue4m3_from(amax / 6.0);
        let mut best = (f32::INFINITY, start);
        if amax > 0.0 {
            for candidate in start.saturating_sub(2)..=start.saturating_add(2).min(0x7e) {
                let d = super::lowbit::ue4m3_half(candidate);
                if d <= 0.0 {
                    continue;
                }
                let error = fp4_error(part, w, d);
                if error < best.0 {
                    best = (error, candidate);
                }
            }
        }
        *code = best.1;
    }
    out.extend_from_slice(&codes);
    for (sub, code) in codes.iter().enumerate() {
        let d = super::lowbit::ue4m3_half(*code);
        for j in 0..8 {
            let at = sub * 16 + j;
            out.push(fp4_index(x[at], d) | (fp4_index(x[at + 8], d) << 4));
        }
    }
}

/// Q1_0: 128 signs and one scale, the (importance-weighted) mean magnitude, as ggml's reference does unweighted.
fn q1_0(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = match importance {
        Some(w) => w.to_vec(),
        None => vec![1.0; x.len()],
    };
    let total: f32 = weights.iter().sum();
    let d = if total > 0.0 { x.iter().zip(&weights).map(|(v, w)| v.abs() * w).sum::<f32>() / total } else { 0.0 };
    f16(out, d);
    for byte in 0..16 {
        out.push((0..8).fold(0u8, |bits, bit| bits | (u8::from(x[byte * 8 + bit] >= 0.0) << bit)));
    }
}

/// Q2_0: 64 values as codes 0..3 meaning -1, 0, 1 and 2 times the scale. The scale is searched over fractions of
/// the largest magnitude for the least weighted error.
fn q2_0(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let weights = weights_for(x, importance).into_iter().map(|w| w.max(1e-12)).collect::<Vec<_>>();
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let code = |v: f32, d: f32| if d > 0.0 { ((v / d).round() as i32 + 1).clamp(0, 3) as u8 } else { 1 };
    let mut best = (f32::INFINITY, amax);
    for step in 0..24 {
        let d = amax * (0.3 + step as f32 * 0.05);
        let error: f32 = x
            .iter()
            .zip(&weights)
            .map(|(v, w)| {
                let q = (code(*v, d) as f32 - 1.0) * d;
                w * (v - q) * (v - q)
            })
            .sum();
        if error < best.0 {
            best = (error, d);
        }
    }
    let d = f16_to_f32_round(best.1);
    f16(out, d);
    for byte in 0..16 {
        out.push((0..4).fold(0u8, |bits, n| bits | (code(x[byte * 4 + n], d) << (2 * n))));
    }
}

/// The value an f16 scale actually stores, so codes are chosen against the scale the reader will see.
fn f16_to_f32_round(x: f32) -> f32 {
    super::quant::f16_to_f32(f32_to_f16_bits(x))
}

/// The nearest FP8 E4M3 code to `x`, saturating at 448 (codes are ordered by magnitude within each sign).
fn e4m3_code(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let table = super::lowbit::e4m3_table();
    let magnitude = x.abs().min(448.0);
    let (mut low, mut high) = (0usize, 0x7e);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if table[mid] <= magnitude { low = mid } else { high = mid - 1 }
    }
    let code = if low < 0x7e && (table[low + 1] - magnitude) < (magnitude - table[low]) { low + 1 } else { low };
    (code as u8) | if x.is_sign_negative() && code != 0 { 0x80 } else { 0 }
}

#[cfg(test)]
mod format_tests {
    use super::*;

    fn round_trip(kind: GgmlType, values: &[f32]) -> Vec<f32> {
        let bytes = quantize(kind, values, values.len(), None).unwrap();
        assert_eq!(bytes.len() as u64, kind.bytes_for(values.len() as u64).unwrap(), "{}", kind.name());
        let mut out = vec![0.0; values.len()];
        super::super::quant::dequantize(kind, &bytes, &mut out).unwrap();
        out
    }

    fn rmse(a: &[f32], b: &[f32]) -> f32 {
        (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32).sqrt()
    }

    #[test]
    fn new_formats_round_trip() {
        let values: Vec<f32> = (0..256).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.05).collect();
        let spread = rmse(&values, &vec![0.0; 256]);
        for (kind, limit) in [
            (GgmlType::Mxfp4, 0.2),
            (GgmlType::Nvfp4, 0.15),
            (GgmlType::Q2_0, 0.45),
            (GgmlType::Q1_0, 0.7),
            (GgmlType::F8E4m3, 0.05),
        ] {
            let back = round_trip(kind, &values);
            let relative = rmse(&values, &back) / spread;
            assert!(relative < limit, "{}: relative error {relative}", kind.name());
        }
        // Values on each grid come back exactly.
        let fp4: Vec<f32> = (0..64)
            .map(|i| [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][i % 8] * if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        assert_eq!(round_trip(GgmlType::Mxfp4, &fp4), fp4);
        assert_eq!(round_trip(GgmlType::Nvfp4, &fp4), fp4);
        let fp8 = [0.0f32, 1.0, -1.5, 448.0, -0.001953125, 0.875, 240.0, -3.25];
        assert_eq!(round_trip(GgmlType::F8E4m3, &fp8.repeat(4)), fp8.repeat(4));
        assert_eq!(super::super::lowbit::ue4m3_from(1.0), 0x38);
        assert_eq!(super::super::lowbit::ue4m3_half(0x38), 0.5);
    }
}
