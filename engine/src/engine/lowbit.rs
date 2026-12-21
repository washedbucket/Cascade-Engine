//! Dequantization and dot products for the low-bit formats: Q2_K, Q3_K, the IQ family and FP4.

#![allow(clippy::needless_range_loop)]
use super::gguf::GgmlType;
use super::grids::*;
use super::quant::f16_to_f32;

const IQ1_DELTA: f32 = 0.125;
const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
pub const FP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

fn half(bytes: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn grid8(value: u64) -> [u8; 8] {
    value.to_le_bytes()
}

fn grid4(value: u32) -> [u8; 4] {
    value.to_le_bytes()
}

fn sign(mask: u8, bit: usize) -> f32 {
    if mask & KMASK_IQ2XS[bit] != 0 { -1.0 } else { 1.0 }
}

/// An unsigned E4M3 scale (NVFP4), halved like `e8m0_half` because the FP4 table holds doubled values.
pub fn ue4m3_half(x: u8) -> f32 {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| ue4m3_half_slow(i as u8)))[x as usize]
}

fn ue4m3_half_slow(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let (exponent, mantissa) = (((x >> 3) & 0x0f) as i32, (x & 7) as f32);
    let value = if exponent == 0 { mantissa * 2f32.powi(-9) } else { (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7) };
    value * 0.5
}

/// The nearest unsigned E4M3 code to `x` (ggml's rounding: saturate at 448, subnormals below 2^-6).
pub fn ue4m3_from(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let x = x.min(448.0);
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 7;
    if exponent <= 0 {
        return (x * 512.0 + 0.5).clamp(0.0, 7.0) as u8;
    }
    if exponent >= 15 {
        return 0x7e;
    }
    let mut mantissa = (bits >> 20) & 7;
    let mut exponent = exponent as u32;
    if bits & (1 << 19) != 0 {
        mantissa += 1;
        if mantissa == 8 {
            mantissa = 0;
            exponent += 1;
            if exponent >= 15 {
                return 0x7e;
            }
        }
    }
    ((exponent << 3) | mantissa) as u8
}

/// OCP FP8 E4M3FN (bias 7, no infinities, 0x7f and 0xff are NaN, largest 448).
pub fn e4m3(x: u8) -> f32 {
    let sign = if x & 0x80 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (((x >> 3) & 0x0f) as i32, (x & 7) as f32);
    if exponent == 15 && x & 7 == 7 {
        return f32::NAN;
    }
    sign * if exponent == 0 { mantissa * 2f32.powi(-9) } else { (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7) }
}

/// All 256 FP8 E4M3 values, so a weight row converts with one table lookup per byte.
pub fn e4m3_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| e4m3(i as u8)))
}

pub fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 };
    f32::from_bits(bits)
}

pub fn q3k_scales(raw: &[u8]) -> [i8; 16] {
    let mut aux = [u32_at(raw, 0), u32_at(raw, 4), u32_at(raw, 8), 0];
    let tmp = aux[2];
    let (m1, m2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    aux[2] = ((aux[0] >> 4) & m2) | (((tmp >> 4) & m1) << 4);
    aux[3] = ((aux[1] >> 4) & m2) | (((tmp >> 6) & m1) << 4);
    aux[0] = (aux[0] & m2) | ((tmp & m1) << 4);
    aux[1] = (aux[1] & m2) | (((tmp >> 2) & m1) << 4);
    let mut scales = [0i8; 16];
    for (index, word) in aux.iter().enumerate() {
        for (byte, value) in word.to_le_bytes().iter().enumerate() {
            scales[index * 4 + byte] = *value as i8;
        }
    }
    scales
}

pub fn handles(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1S
            | GgmlType::Iq1M
            | GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
            | GgmlType::Tq1_0
            | GgmlType::Tq2_0
            | GgmlType::Mxfp4
            | GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::Nvfp4
            | GgmlType::F8E4m3
    )
}

pub fn dequantize_block(kind: GgmlType, x: &[u8], y: &mut [f32]) -> bool {
    match kind {
        GgmlType::Q2K => {
            let d = half(x, 80);
            let min = half(x, 82);
            let scales = &x[0..16];
            let mut q = 16;
            let mut is = 0;
            let mut o = 0;
            for _ in 0..2 {
                let mut shift = 0;
                for _ in 0..4 {
                    for part in 0..2 {
                        let sc = scales[is];
                        is += 1;
                        let (dl, ml) = (d * (sc & 0xf) as f32, min * (sc >> 4) as f32);
                        for l in 0..16 {
                            y[o] = dl * ((x[q + part * 16 + l] >> shift) & 3) as f32 - ml;
                            o += 1;
                        }
                    }
                    shift += 2;
                }
                q += 32;
            }
        }
        GgmlType::Q3K => {
            let hm = &x[0..32];
            let d = half(x, 108);
            let scales = q3k_scales(&x[96..108]);
            let mut q = 32;
            let mut m = 1u8;
            let mut is = 0;
            let mut o = 0;
            for _ in 0..2 {
                let mut shift = 0;
                for _ in 0..4 {
                    for part in 0..2 {
                        let dl = d * (scales[is] as f32 - 32.0);
                        is += 1;
                        for l in 0..16 {
                            let low = ((x[q + part * 16 + l] >> shift) & 3) as i32;
                            let high = if hm[part * 16 + l] & m != 0 { 0 } else { 4 };
                            y[o] = dl * (low - high) as f32;
                            o += 1;
                        }
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        GgmlType::Iq2Xxs => {
            let d = half(x, 0);
            for ib in 0..8 {
                let a0 = u32_at(x, 2 + ib * 8);
                let a1 = u32_at(x, 2 + ib * 8 + 4);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                let indices = a0.to_le_bytes();
                for l in 0..4 {
                    let grid = grid8(IQ2XXS_GRID[indices[l] as usize]);
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        y[ib * 32 + l * 8 + j] = db * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        GgmlType::Iq2Xs => {
            let d = half(x, 0);
            for ib in 0..8 {
                let sc = x[66 + ib];
                let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let q = u16_at(x, 2 + (ib * 4 + l) * 2);
                    let grid = grid8(IQ2XS_GRID[(q & 511) as usize]);
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        y[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        GgmlType::Iq2S => {
            let d = half(x, 0);
            let qs = &x[2..66];
            let qh = &x[66..74];
            let scales = &x[74..82];
            for ib in 0..8 {
                let db = [d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib] >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let index = qs[ib * 4 + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                    let grid = grid8(IQ2S_GRID[index]);
                    let signs = qs[32 + ib * 4 + l];
                    for j in 0..8 {
                        y[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        GgmlType::Iq3Xxs => {
            let d = half(x, 0);
            let qs = &x[2..66];
            let tail = &x[66..98];
            for ib in 0..8 {
                let aux = u32_at(tail, ib * 4);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g1 = grid4(IQ3XXS_GRID[qs[ib * 8 + 2 * l] as usize]);
                    let g2 = grid4(IQ3XXS_GRID[qs[ib * 8 + 2 * l + 1] as usize]);
                    for j in 0..4 {
                        y[ib * 32 + l * 8 + j] = db * g1[j] as f32 * sign(signs, j);
                        y[ib * 32 + l * 8 + j + 4] = db * g2[j] as f32 * sign(signs, j + 4);
                    }
                }
            }
        }
        GgmlType::Iq3S => {
            let d = half(x, 0);
            let qs = &x[2..66];
            let qh = &x[66..74];
            let signs = &x[74..106];
            let scales = &x[106..110];
            let mut o = 0;
            for pair in 0..4 {
                let dbs =
                    [d * (1 + 2 * (scales[pair] & 0xf) as i32) as f32, d * (1 + 2 * (scales[pair] >> 4) as i32) as f32];
                for half_block in 0..2 {
                    let ib = pair * 2 + half_block;
                    let h = qh[ib] as usize;
                    for l in 0..4 {
                        let i1 = qs[ib * 8 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256);
                        let i2 = qs[ib * 8 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
                        let (g1, g2) = (grid4(IQ3S_GRID[i1]), grid4(IQ3S_GRID[i2]));
                        let s = signs[ib * 4 + l];
                        for j in 0..4 {
                            y[o + j] = dbs[half_block] * g1[j] as f32 * sign(s, j);
                            y[o + j + 4] = dbs[half_block] * g2[j] as f32 * sign(s, j + 4);
                        }
                        o += 8;
                    }
                }
            }
        }
        GgmlType::Iq1S => {
            let d = half(x, 0);
            let qs = &x[2..34];
            for ib in 0..8 {
                let qh = u16_at(x, 34 + ib * 2) as usize;
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -IQ1_DELTA } else { IQ1_DELTA };
                for l in 0..4 {
                    let grid = grid8(IQ1S_GRID[qs[ib * 4 + l] as usize | (((qh >> (3 * l)) & 7) << 8)]);
                    for j in 0..8 {
                        y[ib * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
                    }
                }
            }
        }
        GgmlType::Iq1M => {
            let qs = &x[0..32];
            let qh = &x[32..48];
            let sc = [u16_at(x, 48), u16_at(x, 50), u16_at(x, 52), u16_at(x, 54)];
            let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            let d = f16_to_f32(bits);
            for ib in 0..8 {
                let s = sc[ib / 2] as i32;
                let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
                let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                let (h0, h1) = (qh[ib * 2] as usize, qh[ib * 2 + 1] as usize);
                let idx = [
                    qs[ib * 4] as usize | ((h0 << 8) & 0x700),
                    qs[ib * 4 + 1] as usize | ((h0 << 4) & 0x700),
                    qs[ib * 4 + 2] as usize | ((h1 << 8) & 0x700),
                    qs[ib * 4 + 3] as usize | ((h1 << 4) & 0x700),
                ];
                let delta = [
                    if h0 & 0x08 != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                    if h0 & 0x80 != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                    if h1 & 0x08 != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                    if h1 & 0x80 != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                ];
                for l in 0..4 {
                    let grid = grid8(IQ1S_GRID[idx[l]]);
                    let dl = if l < 2 { dl1 } else { dl2 };
                    for j in 0..8 {
                        y[ib * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta[l]);
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            let d = half(x, 0);
            for j in 0..16 {
                y[j] = d * IQ4_VALUES[(x[2 + j] & 0xf) as usize] as f32;
                y[j + 16] = d * IQ4_VALUES[(x[2 + j] >> 4) as usize] as f32;
            }
        }
        GgmlType::Iq4Xs => {
            let d = half(x, 0);
            let scales_h = u16_at(x, 2) as i32;
            let scales_l = &x[4..8];
            let qs = &x[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] as i32 >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    y[ib * 32 + j] = dl * IQ4_VALUES[(qs[ib * 16 + j] & 0xf) as usize] as f32;
                    y[ib * 32 + j + 16] = dl * IQ4_VALUES[(qs[ib * 16 + j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::Tq1_0 => {
            let qs = &x[0..48];
            let qh = &x[48..52];
            let d = half(x, 52);
            let pow3 = [1u8, 3, 9, 27, 81, 243];
            let mut o = 0;
            let trit = |byte: u8, n: usize| -> f32 {
                let q = byte.wrapping_mul(pow3[n]);
                (((q as u16 * 3) >> 8) as i16 - 1) as f32
            };
            for n in 0..5 {
                for m in 0..32 {
                    y[o] = trit(qs[m], n) * d;
                    o += 1;
                }
            }
            for n in 0..5 {
                for m in 0..16 {
                    y[o] = trit(qs[32 + m], n) * d;
                    o += 1;
                }
            }
            for n in 0..4 {
                for j in 0..4 {
                    y[o] = trit(qh[j], n) * d;
                    o += 1;
                }
            }
        }
        GgmlType::Tq2_0 => {
            let d = half(x, 64);
            let mut o = 0;
            for j in (0..64).step_by(32) {
                for l in 0..4 {
                    for m in 0..32 {
                        y[o] = (((x[j + m] >> (l * 2)) & 3) as i32 - 1) as f32 * d;
                        o += 1;
                    }
                }
            }
        }
        GgmlType::Mxfp4 => {
            let d = e8m0_half(x[0]);
            for j in 0..16 {
                y[j] = FP4_VALUES[(x[1 + j] & 0xf) as usize] as f32 * d;
                y[j + 16] = FP4_VALUES[(x[1 + j] >> 4) as usize] as f32 * d;
            }
        }
        GgmlType::Nvfp4 => {
            for sub in 0..4 {
                let d = ue4m3_half(x[sub]);
                for j in 0..8 {
                    let byte = x[4 + sub * 8 + j];
                    y[sub * 16 + j] = FP4_VALUES[(byte & 0xf) as usize] as f32 * d;
                    y[sub * 16 + j + 8] = FP4_VALUES[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::F8E4m3 => {
            let table = e4m3_table();
            for (out, byte) in y.iter_mut().zip(x) {
                *out = table[*byte as usize];
            }
        }
        GgmlType::Q1_0 => {
            let d = half(x, 0);
            for j in 0..128 {
                y[j] = if (x[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d };
            }
        }
        GgmlType::Q2_0 => {
            let d = half(x, 0);
            for j in 0..64 {
                let q = (x[2 + j / 4] >> ((j % 4) * 2)) & 3;
                y[j] = (q as i32 - 1) as f32 * d;
            }
        }
        _ => return false,
    }
    true
}

pub fn dot(kind: GgmlType, weight: &[u8], values: &[f32]) -> f32 {
    let elements = kind.block_elements() as usize;
    let bytes = kind.block_bytes() as usize;
    let mut block = [0.0f32; 256];
    let mut sum = 0.0f32;
    for (index, chunk) in values.chunks(elements).enumerate() {
        let target = &mut block[..elements];
        dequantize_block(kind, &weight[index * bytes..(index + 1) * bytes], target);
        sum += super::simd::dot(target, chunk);
    }
    sum
}

/// Byte masks for the IQ sign bytes: byte j of entry s is 0xFF when bit j of s is set.
const SIGN_MASKS: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut s = 0;
    while s < 256 {
        let mut j = 0;
        while j < 8 {
            if s & (1 << j) != 0 {
                table[s] |= 0xFF << (8 * j);
            }
            j += 1;
        }
        s += 1;
    }
    table
};

/// Negates the bytes of `grid` whose sign bit is set. Grid entries are never zero, so `!g + 1` stays inside each byte
/// and the plain 64-bit add cannot carry into the next one.
fn signed8(grid: u64, signs: u8) -> u64 {
    let mask = SIGN_MASKS[signs as usize];
    (grid ^ mask).wrapping_add(mask & 0x0101_0101_0101_0101)
}

fn signed4(grid: u32, signs: u8) -> u32 {
    signed8(grid as u64, signs) as u32
}

/// Whether `decode_i8` handles this format; these are the 256-value IQ formats, whose values are small integers times
/// a scale, so their dot products can run in 8-bit integers against Q8_K activations like llama.cpp's do.
pub fn integer(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1S
            | GgmlType::Iq1M
            | GgmlType::Iq4Xs
            // Small integers under one scale per 16 values (or per larger run), so they decode exactly too.
            | GgmlType::Tq1_0
            | GgmlType::Tq2_0
            | GgmlType::Mxfp4
            | GgmlType::Nvfp4
            | GgmlType::Q1_0
            | GgmlType::Q2_0
    )
}

/// Bytes of 256 values of an integer-path format: one block, or as many smaller blocks as make 256 values.
pub fn integer_bytes(kind: GgmlType) -> usize {
    (kind.block_bytes() * 256 / kind.block_elements()) as usize
}

/// Decodes one 256-value block to signed bytes `q` and one scale per 16 values, so value `j` is `scales[j / 16] * q[j]`.
/// IQ1's ±1/8 offset is folded in by storing `8 * grid ± 1` with an eighth of the scale, which is exact.
pub fn decode_i8(kind: GgmlType, x: &[u8], q: &mut [i8; 256], scales: &mut [f32; 16]) {
    let mut put8 = |at: usize, value: u64| {
        for (j, byte) in value.to_le_bytes().iter().enumerate() {
            q[at + j] = *byte as i8;
        }
    };
    match kind {
        GgmlType::Iq2Xxs => {
            let d = half(x, 0);
            for ib in 0..8 {
                let a0 = u32_at(x, 2 + ib * 8);
                let a1 = u32_at(x, 2 + ib * 8 + 4);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                scales[ib * 2] = db;
                scales[ib * 2 + 1] = db;
                for (l, index) in a0.to_le_bytes().iter().enumerate() {
                    put8(
                        ib * 32 + l * 8,
                        signed8(IQ2XXS_GRID[*index as usize], KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize]),
                    );
                }
            }
        }
        GgmlType::Iq2Xs => {
            let d = half(x, 0);
            for ib in 0..8 {
                let sc = x[66 + ib];
                scales[ib * 2] = d * (0.5 + (sc & 0xf) as f32) * 0.25;
                scales[ib * 2 + 1] = d * (0.5 + (sc >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let v = u16_at(x, 2 + (ib * 4 + l) * 2);
                    put8(ib * 32 + l * 8, signed8(IQ2XS_GRID[(v & 511) as usize], KSIGNS_IQ2XS[(v >> 9) as usize]));
                }
            }
        }
        GgmlType::Iq2S => {
            let d = half(x, 0);
            let (qs, qh, sc) = (&x[2..66], &x[66..74], &x[74..82]);
            for ib in 0..8 {
                scales[ib * 2] = d * (0.5 + (sc[ib] & 0xf) as f32) * 0.25;
                scales[ib * 2 + 1] = d * (0.5 + (sc[ib] >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let index = qs[ib * 4 + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                    put8(ib * 32 + l * 8, signed8(IQ2S_GRID[index], qs[32 + ib * 4 + l]));
                }
            }
        }
        GgmlType::Iq3Xxs => {
            let d = half(x, 0);
            let (qs, tail) = (&x[2..66], &x[66..98]);
            for ib in 0..8 {
                let aux = u32_at(tail, ib * 4);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                scales[ib * 2] = db;
                scales[ib * 2 + 1] = db;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let low = signed4(IQ3XXS_GRID[qs[ib * 8 + 2 * l] as usize], signs) as u64;
                    let high = signed4(IQ3XXS_GRID[qs[ib * 8 + 2 * l + 1] as usize], signs >> 4) as u64;
                    put8(ib * 32 + l * 8, low | (high << 32));
                }
            }
        }
        GgmlType::Iq3S => {
            let d = half(x, 0);
            let (qs, qh, signs, sc) = (&x[2..66], &x[66..74], &x[74..106], &x[106..110]);
            for ib in 0..8 {
                let nibble = (sc[ib / 2] >> (4 * (ib % 2))) & 0xf;
                let db = d * (1 + 2 * nibble as i32) as f32;
                scales[ib * 2] = db;
                scales[ib * 2 + 1] = db;
                let h = qh[ib] as usize;
                for l in 0..4 {
                    let i1 = qs[ib * 8 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256);
                    let i2 = qs[ib * 8 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
                    let s = signs[ib * 4 + l];
                    let low = signed4(IQ3S_GRID[i1], s) as u64;
                    let high = signed4(IQ3S_GRID[i2], s >> 4) as u64;
                    put8(ib * 32 + l * 8, low | (high << 32));
                }
            }
        }
        GgmlType::Iq1S => {
            let d = half(x, 0);
            let qs = &x[2..34];
            for ib in 0..8 {
                let qh = u16_at(x, 34 + ib * 2) as usize;
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32 / 8.0;
                scales[ib * 2] = dl;
                scales[ib * 2 + 1] = dl;
                let delta: i8 = if qh & 0x8000 != 0 { -1 } else { 1 };
                for l in 0..4 {
                    let grid = IQ1S_GRID[qs[ib * 4 + l] as usize | (((qh >> (3 * l)) & 7) << 8)].to_le_bytes();
                    for j in 0..8 {
                        q[ib * 32 + l * 8 + j] = (grid[j] as i8) * 8 + delta;
                    }
                }
            }
        }
        GgmlType::Iq1M => {
            let (qs, qh) = (&x[0..32], &x[32..48]);
            let sc = [u16_at(x, 48), u16_at(x, 50), u16_at(x, 52), u16_at(x, 54)];
            let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            for ib in 0..8 {
                let s = sc[ib / 2] as i32;
                scales[ib * 2] = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32 / 8.0;
                scales[ib * 2 + 1] = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32 / 8.0;
                let (h0, h1) = (qh[ib * 2] as usize, qh[ib * 2 + 1] as usize);
                let idx = [
                    qs[ib * 4] as usize | ((h0 << 8) & 0x700),
                    qs[ib * 4 + 1] as usize | ((h0 << 4) & 0x700),
                    qs[ib * 4 + 2] as usize | ((h1 << 8) & 0x700),
                    qs[ib * 4 + 3] as usize | ((h1 << 4) & 0x700),
                ];
                let negative = [h0 & 0x08 != 0, h0 & 0x80 != 0, h1 & 0x08 != 0, h1 & 0x80 != 0];
                for l in 0..4 {
                    let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                    let delta: i8 = if negative[l] { -1 } else { 1 };
                    for j in 0..8 {
                        q[ib * 32 + l * 8 + j] = (grid[j] as i8) * 8 + delta;
                    }
                }
            }
        }
        GgmlType::Iq4Xs => {
            let d = half(x, 0);
            let scales_h = u16_at(x, 2) as i32;
            let (scales_l, qs) = (&x[4..8], &x[8..136]);
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] as i32 >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
                let dl = d * (ls - 32) as f32;
                scales[ib * 2] = dl;
                scales[ib * 2 + 1] = dl;
                for j in 0..16 {
                    q[ib * 32 + j] = IQ4_VALUES[(qs[ib * 16 + j] & 0xf) as usize];
                    q[ib * 32 + j + 16] = IQ4_VALUES[(qs[ib * 16 + j] >> 4) as usize];
                }
            }
        }
        GgmlType::Tq2_0 => {
            scales.fill(half(x, 64));
            for j in (0..64).step_by(32) {
                for l in 0..4 {
                    for m in 0..32 {
                        q[j * 4 + l * 32 + m] = ((x[j + m] >> (l * 2)) & 3) as i8 - 1;
                    }
                }
            }
        }
        GgmlType::Tq1_0 => {
            // The trit order is intricate; decode to floats and divide the scale back out, which is exact.
            let d = half(x, 52);
            let mut values = [0.0f32; 256];
            dequantize_block(kind, x, &mut values);
            scales.fill(d);
            for (slot, value) in q.iter_mut().zip(values) {
                *slot = if d != 0.0 { (value / d).round() as i8 } else { 0 };
            }
        }
        GgmlType::Mxfp4 => {
            for block in 0..8 {
                let b = &x[block * 17..block * 17 + 17];
                let d = e8m0_half(b[0]);
                scales[block * 2] = d;
                scales[block * 2 + 1] = d;
                for j in 0..16 {
                    q[block * 32 + j] = FP4_VALUES[(b[1 + j] & 0xf) as usize];
                    q[block * 32 + j + 16] = FP4_VALUES[(b[1 + j] >> 4) as usize];
                }
            }
        }
        GgmlType::Nvfp4 => {
            for block in 0..4 {
                let b = &x[block * 36..block * 36 + 36];
                for sub in 0..4 {
                    scales[block * 4 + sub] = ue4m3_half(b[sub]);
                    for j in 0..8 {
                        let byte = b[4 + sub * 8 + j];
                        q[block * 64 + sub * 16 + j] = FP4_VALUES[(byte & 0xf) as usize];
                        q[block * 64 + sub * 16 + j + 8] = FP4_VALUES[(byte >> 4) as usize];
                    }
                }
            }
        }
        GgmlType::Q1_0 => {
            for block in 0..2 {
                let b = &x[block * 18..block * 18 + 18];
                scales[block * 8..block * 8 + 8].fill(half(b, 0));
                for j in 0..128 {
                    q[block * 128 + j] = if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { 1 } else { -1 };
                }
            }
        }
        GgmlType::Q2_0 => {
            for block in 0..4 {
                let b = &x[block * 18..block * 18 + 18];
                scales[block * 4..block * 4 + 4].fill(half(b, 0));
                for j in 0..64 {
                    q[block * 64 + j] = ((b[2 + j / 4] >> ((j % 4) * 2)) & 3) as i8 - 1;
                }
            }
        }
        _ => unreachable!("decode_i8 called for {kind:?}"),
    }
}

/// Integer dot of one decoded block with 256 Q8_K activation bytes: the sum over 16-value groups of the group's scale
/// times its integer product sum. The caller multiplies by the activation scale.
pub fn block_dot_i8(q: &[i8; 256], scales: &[f32; 16], a: &[i8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if super::quant::avx2_available() {
        return unsafe { block_dot_avx2(q, scales, a) };
    }
    let mut sum = 0.0f32;
    for group in 0..16 {
        let mut total = 0i32;
        for j in group * 16..group * 16 + 16 {
            total += q[j] as i32 * a[j] as i32;
        }
        sum += scales[group] * total as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn block_dot_avx2(q: &[i8; 256], scales: &[f32; 16], a: &[i8]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut accumulator = _mm256_setzero_ps();
        for chunk in 0..8 {
            let w = _mm256_loadu_si256(q.as_ptr().add(chunk * 32) as *const __m256i);
            let x = _mm256_loadu_si256(a.as_ptr().add(chunk * 32) as *const __m256i);
            // maddubs wants an unsigned operand: move the weight's sign onto the activation.
            let products =
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)), ones);
            // Lanes 0..3 hold the first 16 values, lanes 4..7 the second 16.
            let scale = _mm256_set_m128(_mm_set1_ps(scales[chunk * 2 + 1]), _mm_set1_ps(scales[chunk * 2]));
            accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), scale, accumulator);
        }
        let folded = _mm_add_ps(_mm256_castps256_ps128(accumulator), _mm256_extractf128_ps(accumulator, 1));
        let folded = _mm_add_ps(folded, _mm_movehl_ps(folded, folded));
        _mm_cvtss_f32(_mm_add_ss(folded, _mm_shuffle_ps(folded, folded, 1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::quant::{Activation, dequantize, dot_quantized, f32_to_f16_bits};

    /// Pseudo-random bytes with every block's scale fields set to a small normal half, so blocks never decode to NaN.
    fn block(kind: GgmlType, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut bytes: Vec<u8> = (0..kind.block_bytes() as usize)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect();
        let d = f32_to_f16_bits(0.0123).to_le_bytes();
        if kind == GgmlType::Iq1M {
            let bits = f32_to_f16_bits(0.0123);
            for (i, at) in [48usize, 50, 52, 54].iter().enumerate() {
                let v = u16::from_le_bytes([bytes[*at], bytes[at + 1]]) & 0x0fff | (((bits >> (4 * i)) & 0xf) << 12);
                bytes[*at..at + 2].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            bytes[0..2].copy_from_slice(&d);
        }
        bytes
    }

    #[test]
    fn integer_dots_match_dequantized_dots() {
        let kinds = [
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq1S,
            GgmlType::Iq1M,
            GgmlType::Iq4Xs,
        ];
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let mut activation = Activation::new();
        activation.fill(&x);
        for kind in kinds {
            let weight = [block(kind, 7), block(kind, 99)].concat();
            let mut values = vec![0.0f32; 512];
            dequantize(kind, &weight, &mut values).unwrap();
            let exact: f32 = values.iter().zip(&x).map(|(w, a)| w * a).sum();
            let fast = dot_quantized(kind, &weight, &activation).unwrap();
            let size: f32 = values.iter().zip(&x).map(|(w, a)| (w * a).abs()).sum();
            assert!((fast - exact).abs() <= 0.02 * size + 1e-4, "{kind:?}: {fast} vs {exact}");
        }
    }

    #[test]
    fn table_formats_match_their_dequantized_rows() {
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let w: Vec<f32> = (0..512).map(|i| ((i * 7919 % 1013) as f32 / 506.0 - 1.0) * 0.03).collect();
        let mut activation = Activation::new();
        activation.fill(&x);
        for kind in [GgmlType::Iq4Nl, GgmlType::Mxfp4, GgmlType::Nvfp4] {
            let weight = super::super::quantize::quantize(kind, &w, 512, None).unwrap();
            let mut values = vec![0.0f32; 512];
            dequantize(kind, &weight, &mut values).unwrap();
            let exact: f32 = values.iter().zip(&x).map(|(w, a)| w * a).sum();
            let fast = dot_quantized(kind, &weight, &activation).unwrap();
            let size: f32 = values.iter().zip(&x).map(|(w, a)| (w * a).abs()).sum();
            assert!((fast - exact).abs() <= 0.01 * size + 1e-5, "{kind:?}: {fast} vs {exact}");
        }
    }

    #[test]
    fn small_block_formats_take_the_integer_path_and_match() {
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let w: Vec<f32> = (0..512).map(|i| ((i * 7919 % 1013) as f32 / 506.0 - 1.0) * 0.03).collect();
        let mut activation = Activation::new();
        activation.fill(&x);
        for kind in [GgmlType::Tq1_0, GgmlType::Tq2_0, GgmlType::Mxfp4, GgmlType::Nvfp4, GgmlType::Q1_0, GgmlType::Q2_0]
        {
            assert!(integer(kind));
            let weight = super::super::quantize::quantize(kind, &w, 512, None).unwrap();
            assert_eq!(weight.len(), 2 * integer_bytes(kind));
            let mut values = vec![0.0f32; 512];
            dequantize(kind, &weight, &mut values).unwrap();
            let exact: f32 = values.iter().zip(&x).map(|(w, a)| w * a).sum();
            let fast = dot_quantized(kind, &weight, &activation).unwrap();
            let size: f32 = values.iter().zip(&x).map(|(w, a)| (w * a).abs()).sum();
            assert!((fast - exact).abs() <= 0.01 * size + 1e-5, "{kind:?}: {fast} vs {exact}");
        }
    }
}
