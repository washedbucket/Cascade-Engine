//! LittleBit (Lee et al., "LittleBit: Ultra Low-Bit Quantization via Latent Factorization", NeurIPS 2025): a weight
//! as binary low-rank factors with three FP16 scale vectors, `W ≈ diag(h) · sign(U) · diag(l) · sign(V)ᵀ · diag(g)`,
//! plus a second path of the same shape fitted to what the first leaves (residual compensation). With the rank picked
//! for the target, a matrix costs 0.1 to about 2 bits per weight. Products never rebuild the matrix:
//! `y = h ⊙ (sign(U) · (l ⊙ (sign(V)ᵀ · (g ⊙ x))))`, so a token costs `rank · (rows + columns)` sign additions per path.
//!
//! Quantizing follows the paper's Dual-SVID: a truncated SVD (randomized, with one power iteration), the singular
//! values split evenly between both sides, the signs of each side kept, and each side's magnitudes approximated by a
//! rank-1 product that gives the row/column scale and half of the latent scale. An importance matrix weights the
//! columns before the SVD (and is divided back out of `g`).
//! Current limit: initialization plus a least-squares refit of h and g; the paper reaches its published perplexities after quantization-aware training
//! (distillation from the full model), so below about 1 bit expect a clearly weaker model until a QAT pass is added.
//! Current limit: the small eigenproblem uses sequential cyclic Jacobi (seconds per large matrix); parallelize it
//! (Brent-Luk ordering) if whole-model quantization time matters.
//!
//! Tensor layout (GGUF type `LITTLEBIT`, dimensions [columns, rows] like any weight): a 32-byte header
//! (`LBT1`, columns, rows, rank, paths, then zeros), then for each path: h (f16 × rows), g (f16 × columns),
//! l (f16 × rank), sign(U) as rows × ⌈rank/8⌉ bytes, sign(V)ᵀ as rank × ⌈columns/8⌉ bytes (bit set = +1).

use super::quant::{f16_to_f32, f32_to_f16_bits};
use anyhow::{Context, Result, bail, ensure};
use std::sync::{Arc, Mutex, OnceLock};

/// A raw pointer that parallel tasks share, each writing only its own entries.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn at(self, i: usize) -> *mut f32 {
        unsafe { self.0.add(i) }
    }
}

const MAGIC: [u8; 4] = *b"LBT1";
const HEADER: usize = 32;
const OVERSAMPLE: usize = 8;
const JACOBI_SWEEPS: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub columns: usize,
    pub rows: usize,
    pub rank: usize,
    pub paths: usize,
}

impl Shape {
    fn path_bytes(&self) -> usize {
        2 * (self.rows + self.columns + self.rank)
            + self.rows * self.rank.div_ceil(8)
            + self.rank * self.columns.div_ceil(8)
    }

    pub fn bytes(&self) -> usize {
        HEADER + self.paths * self.path_bytes()
    }
}

/// The shape a tensor's bytes declare.
pub fn shape(bytes: &[u8]) -> Result<Shape> {
    ensure!(bytes.len() >= HEADER && bytes[..4] == MAGIC, "not a LittleBit tensor");
    let word = |i: usize| u32::from_le_bytes(bytes[4 + 4 * i..8 + 4 * i].try_into().unwrap_or_default()) as usize;
    let shape = Shape { columns: word(0), rows: word(1), rank: word(2), paths: word(3) };
    ensure!(
        shape.columns > 0 && shape.rows > 0 && shape.rank > 0 && (1..=2).contains(&shape.paths),
        "LittleBit header is malformed"
    );
    ensure!(shape.rank <= shape.rows.min(shape.columns), "LittleBit rank {} is larger than the matrix", shape.rank);
    ensure!(bytes.len() >= shape.bytes(), "LittleBit tensor is cut short");
    Ok(shape)
}

/// The rank that gives `bits` per weight (the paper's Eq. 17; FP16 scales, one or two paths).
pub fn rank_for(columns: usize, rows: usize, bits: f64, paths: usize) -> usize {
    let (m, n, p) = (rows as f64, columns as f64, paths as f64);
    let rank = (bits * m * n - 16.0 * p * (m + n)) / (p * (m + n) + 16.0 * p);
    (rank.round().max(1.0) as usize).min(rows.min(columns))
}

/// The paper finds the residual path helps from about 0.3 bits up and hurts at 0.1.
pub fn paths_for(bits: f64) -> usize {
    if bits >= 0.3 { 2 } else { 1 }
}

struct Path<'a> {
    h: &'a [u8],
    g: &'a [u8],
    l: &'a [u8],
    u: &'a [u8],
    vt: &'a [u8],
}

fn paths(bytes: &[u8], s: Shape) -> Vec<Path<'_>> {
    let mut at = HEADER;
    let mut take = |n: usize| {
        let part = &bytes[at..at + n];
        at += n;
        part
    };
    (0..s.paths)
        .map(|_| Path {
            h: take(2 * s.rows),
            g: take(2 * s.columns),
            l: take(2 * s.rank),
            u: take(s.rows * s.rank.div_ceil(8)),
            vt: take(s.rank * s.columns.div_ceil(8)),
        })
        .collect()
}

fn half(bytes: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

/// For each sign byte, the eight masks that flip a float's sign where the bit is clear (a clear bit is -1).
const FLIP: [[u32; 8]; 256] = {
    let mut table = [[0u32; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let mut i = 0;
        while i < 8 {
            table[b][i] = if (b >> i) & 1 == 1 { 0 } else { 0x8000_0000 };
            i += 1;
        }
        b += 1;
    }
    table
};

/// `Σ sign_j · v_j` for one packed sign row. Sign flips by XOR on eight lanes at a time, which the compiler turns
/// into vector code, instead of a multiply per bit.
fn signed_sum(bits: &[u8], values: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let whole = values.len() / 8;
    for (byte, chunk) in bits[..whole].iter().zip(values.as_chunks::<8>().0.iter()) {
        let mask = &FLIP[*byte as usize];
        for i in 0..8 {
            acc[i] += f32::from_bits(chunk[i].to_bits() ^ mask[i]);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    if let Some(byte) = bits.get(whole) {
        let mask = &FLIP[*byte as usize];
        for (i, v) in values[whole * 8..].iter().enumerate() {
            sum += f32::from_bits(v.to_bits() ^ mask[i]);
        }
    }
    sum
}

/// `l ⊙ (sign(V)ᵀ (g ⊙ x))` for each path.
fn latent(bytes: &[u8], s: Shape, x: &[f32]) -> Vec<Vec<f32>> {
    let stride = s.columns.div_ceil(8);
    paths(bytes, s)
        .iter()
        .map(|p| {
            let gx: Vec<f32> = x.iter().enumerate().map(|(j, v)| v * half(p.g, j)).collect();
            let mut z = vec![0f32; s.rank];
            let target = Shared(z.as_mut_ptr());
            super::pool::for_each_task(s.rank.div_ceil(64), &|task| {
                for k in task * 64..((task + 1) * 64).min(s.rank) {
                    // Each task writes its own entries of z.
                    unsafe { *target.at(k) = half(p.l, k) * signed_sum(&p.vt[k * stride..(k + 1) * stride], &gx) };
                }
            });
            z
        })
        .collect()
}

type Latent = Arc<OnceLock<Vec<Vec<f32>>>>;

/// The latent vectors of recent (tensor, input) pairs: the row tasks of one product share them instead of each
/// computing them again.
fn cached_latent(bytes: &[u8], s: Shape, x: &[f32]) -> Arc<OnceLock<Vec<Vec<f32>>>> {
    static CACHE: Mutex<Vec<(usize, u64, Latent)>> = Mutex::new(Vec::new());
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for v in x {
        hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01b3);
    }
    // The address alone could name a different tensor after a buffer is freed and reused, so the shape and the first
    // scales go into the key too.
    for b in bytes.iter().take(HEADER + 64) {
        hash = (hash ^ *b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    hash ^= bytes.len() as u64;
    let key = bytes.as_ptr() as usize;
    let slot = {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        match cache.iter().find(|e| e.0 == key && e.1 == hash) {
            Some(entry) => entry.2.clone(),
            None => {
                let slot: Latent = Arc::new(OnceLock::new());
                if cache.len() >= 64 {
                    cache.remove(0);
                }
                cache.push((key, hash, slot.clone()));
                slot
            }
        }
    };
    slot.get_or_init(|| latent(bytes, s, x));
    slot
}

/// Rows `first_row..first_row + out.len()` of `W · x`.
pub fn rows(bytes: &[u8], first_row: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
    let s = shape(bytes)?;
    ensure!(x.len() == s.columns, "LittleBit weight takes {} inputs, not {}", s.columns, x.len());
    ensure!(first_row + out.len() <= s.rows, "LittleBit rows out of range");
    let latent = cached_latent(bytes, s, x);
    let latent = latent.get().context("LittleBit latent was not computed")?;
    let stride = s.rank.div_ceil(8);
    out.fill(0.0);
    for (p, z) in paths(bytes, s).iter().zip(latent) {
        for (offset, slot) in out.iter_mut().enumerate() {
            let i = first_row + offset;
            *slot += half(p.h, i) * signed_sum(&p.u[i * stride..(i + 1) * stride], z);
        }
    }
    Ok(())
}

/// The whole matrix, row by row (for tools that need the plain weights).
pub fn dequantize(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let s = shape(bytes)?;
    ensure!(
        out.len() == s.rows * s.columns,
        "a LittleBit tensor dequantizes whole ({} values), not {}",
        s.rows * s.columns,
        out.len()
    );
    out.fill(0.0);
    let (us, vs) = (s.rank.div_ceil(8), s.columns.div_ceil(8));
    let bit = |row: &[u8], k: usize| if (row[k / 8] >> (k % 8)) & 1 == 1 { 1.0f32 } else { -1.0 };
    for p in paths(bytes, s) {
        // Columns of sign(V) scaled by g, as rows: vg[k][j] = sign(V)[j,k] · g_j.
        let vg: Vec<Vec<f32>> = (0..s.rank)
            .map(|k| (0..s.columns).map(|j| bit(&p.vt[k * vs..(k + 1) * vs], j) * half(p.g, j)).collect())
            .collect();
        for i in 0..s.rows {
            let row = &mut out[i * s.columns..(i + 1) * s.columns];
            let hi = half(p.h, i);
            #[allow(clippy::needless_range_loop)]
            for k in 0..s.rank {
                let c = hi * half(p.l, k) * bit(&p.u[i * us..(i + 1) * us], k);
                super::simd::axpy(row, c, &vg[k]);
            }
        }
    }
    Ok(())
}

/// ---------------------------------------------------------------- quantizing
/// One path in full precision before packing.
struct Fit {
    h: Vec<f32>,
    g: Vec<f32>,
    l: Vec<f32>,
    /// sign(U), rows × rank, and sign(V), columns × rank, as ±1.
    u: Vec<f32>,
    v: Vec<f32>,
}

/// `values` (rows × columns, row-major) as a LittleBit tensor of about `bits` per weight. `importance` weights the
/// columns (an imatrix row).
pub fn quantize(values: &[f32], columns: usize, bits: f64, importance: Option<&[f32]>) -> Result<Vec<u8>> {
    ensure!(columns > 0 && values.len().is_multiple_of(columns), "LittleBit needs whole rows");
    let rows = values.len() / columns;
    ensure!(rows >= 2 && columns >= 2, "LittleBit needs a matrix");
    ensure!(bits > 0.0 && bits <= 4.0, "LittleBit targets 0 to 4 bits per weight");
    let count = paths_for(bits);
    let rank = rank_for(columns, rows, bits, count);
    let scale: Vec<f32> = match importance.filter(|w| w.len() == columns) {
        Some(w) => {
            let mean = (w.iter().map(|x| x.max(0.0) as f64).sum::<f64>() / columns as f64).max(1e-12) as f32;
            w.iter().map(|x| (x.max(0.0) / mean).sqrt().clamp(0.1, 10.0)).collect()
        }
        None => vec![1.0; columns],
    };
    let mut target: Vec<f32> = values.iter().enumerate().map(|(i, v)| v * scale[i % columns]).collect();
    let mut fits = Vec::with_capacity(count);
    for path in 0..count {
        let mut fit = dual_svid(&target, rows, columns, rank, 0x5eed + path as u64);
        refit(&target, &mut fit, rows, columns);
        if path + 1 < count {
            subtract(&mut target, &fit, rows, columns);
        }
        fits.push(fit);
    }
    for fit in &mut fits {
        for (g, s) in fit.g.iter_mut().zip(&scale) {
            *g /= s;
        }
    }
    let shape = Shape { columns, rows, rank, paths: count };
    let mut out = Vec::with_capacity(shape.bytes());
    out.extend_from_slice(&MAGIC);
    for word in [columns, rows, rank, count] {
        out.extend_from_slice(&(word as u32).to_le_bytes());
    }
    out.resize(HEADER, 0);
    let pack = |out: &mut Vec<u8>, signs: &dyn Fn(usize) -> bool, n: usize| {
        for chunk in 0..n.div_ceil(8) {
            let mut byte = 0u8;
            for i in 0..8 {
                if chunk * 8 + i < n && signs(chunk * 8 + i) {
                    byte |= 1 << i;
                }
            }
            out.push(byte);
        }
    };
    for fit in &fits {
        for v in fit.h.iter().chain(&fit.g).chain(&fit.l) {
            out.extend_from_slice(&f32_to_f16_bits(*v).to_le_bytes());
        }
        for i in 0..rows {
            pack(&mut out, &|k| fit.u[i * rank + k] > 0.0, rank);
        }
        for k in 0..rank {
            pack(&mut out, &|j| fit.v[j * rank + k] > 0.0, columns);
        }
    }
    debug_assert_eq!(out.len(), shape.bytes());
    Ok(out)
}

/// Dual-SVID: truncated SVD, signs of both sides, rank-1 magnitudes giving h, g and the latent scale.
fn dual_svid(w: &[f32], rows: usize, columns: usize, rank: usize, seed: u64) -> Fit {
    let (u, sigma, v) = truncated_svd(w, rows, columns, rank, seed);
    // U' = U √Σ and V' = V √Σ.
    let root: Vec<f32> = sigma.iter().map(|s| s.max(0.0).sqrt()).collect();
    let up: Vec<f32> = (0..rows * rank).map(|x| u[x] * root[x % rank]).collect();
    let vp: Vec<f32> = (0..columns * rank).map(|x| v[x] * root[x % rank]).collect();
    let (h, lu) = rank_one(&up, rows, rank);
    let (g, lv) = rank_one(&vp, columns, rank);
    let sign = |x: &f32| if *x >= 0.0 { 1.0 } else { -1.0 };
    Fit {
        h,
        g,
        l: lu.iter().zip(&lv).map(|(a, b)| a * b).collect(),
        u: up.iter().map(sign).collect(),
        v: vp.iter().map(sign).collect(),
    }
}

/// `|a| ≈ x yᵀ` (n × r, nonnegative) by alternating least squares; both vectors come out nonnegative.
fn rank_one(a: &[f32], n: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    let mut y: Vec<f32> = (0..r).map(|k| (0..n).map(|i| a[i * r + k].abs()).sum::<f32>() / n as f32).collect();
    let mut x = vec![0f32; n];
    for _ in 0..8 {
        let yy = y.iter().map(|v| v * v).sum::<f32>().max(1e-30);
        for i in 0..n {
            x[i] = (0..r).map(|k| a[i * r + k].abs() * y[k]).sum::<f32>() / yy;
        }
        let xx = x.iter().map(|v| v * v).sum::<f32>().max(1e-30);
        for k in 0..r {
            y[k] = (0..n).map(|i| a[i * r + k].abs() * x[i]).sum::<f32>() / xx;
        }
    }
    // Balance the two so neither underflows FP16.
    let (nx, ny) = (
        x.iter().map(|v| v * v).sum::<f32>().sqrt() / (n as f32).sqrt(),
        y.iter().map(|v| v * v).sum::<f32>().sqrt() / (r as f32).sqrt(),
    );
    if nx > 0.0 && ny > 0.0 {
        let c = (ny / nx).sqrt();
        x.iter_mut().for_each(|v| *v *= c);
        y.iter_mut().for_each(|v| *v /= c);
    }
    (x, y)
}

/// Least-squares row and column scales for fixed signs and latent scale: h first, then g, each in closed form, so the
/// path's error never grows. Not in the paper (QAT trains them there); it recovers part of what training would.
fn refit(w: &[f32], fit: &mut Fit, rows: usize, columns: usize) {
    let rank = fit.l.len();
    // s[i][j] = Σ_k sign(U)[i,k] · l_k · sign(V)[j,k], the path without h and g.
    let vt: Vec<f32> =
        (0..rank).flat_map(|k| (0..columns).map(move |j| (j, k))).map(|(j, k)| fit.v[j * rank + k]).collect();
    let mut s = vec![0f32; rows * columns];
    let target = Shared(s.as_mut_ptr());
    super::pool::for_each_task(rows, &|i| {
        // Each task writes its own row.
        let row = unsafe { std::slice::from_raw_parts_mut(target.at(i * columns), columns) };
        for k in 0..rank {
            super::simd::axpy(row, fit.u[i * rank + k] * fit.l[k], &vt[k * columns..(k + 1) * columns]);
        }
    });
    for i in 0..rows {
        let (mut num, mut den) = (0f64, 0f64);
        for j in 0..columns {
            let m = (s[i * columns + j] * fit.g[j]) as f64;
            num += w[i * columns + j] as f64 * m;
            den += m * m;
        }
        if den > 0.0 {
            fit.h[i] = (num / den) as f32;
        }
    }
    let mut num = vec![0f64; columns];
    let mut den = vec![0f64; columns];
    for i in 0..rows {
        for j in 0..columns {
            let m = (s[i * columns + j] * fit.h[i]) as f64;
            num[j] += w[i * columns + j] as f64 * m;
            den[j] += m * m;
        }
    }
    for j in 0..columns {
        if den[j] > 0.0 {
            fit.g[j] = (num[j] / den[j]) as f32;
        }
    }
}

/// `w -= fit` (the path's matrix), for the residual path.
fn subtract(w: &mut [f32], fit: &Fit, rows: usize, columns: usize) {
    let rank = fit.l.len();
    // vg[k] = sign(V)[:,k] ⊙ g, as rows of length `columns`.
    let vg: Vec<f32> = (0..rank)
        .flat_map(|k| (0..columns).map(move |j| (j, k)))
        .map(|(j, k)| fit.v[j * rank + k] * fit.g[j])
        .collect();
    let target = Shared(w.as_mut_ptr());
    super::pool::for_each_task(rows, &|i| {
        // Each task changes its own row.
        let row = unsafe { std::slice::from_raw_parts_mut(target.at(i * columns), columns) };
        for k in 0..rank {
            let c = fit.h[i] * fit.l[k] * fit.u[i * rank + k];
            super::simd::axpy(row, -c, &vg[k * columns..(k + 1) * columns]);
        }
    });
}

/// The top `rank` singular triplets of `w` (rows × columns): U (rows × rank), Σ, V (columns × rank), row-major.
/// Randomized range finder (Halko, Martinsson, Tropp) with one power iteration, then an eigenproblem of size
/// rank + oversampling.
fn truncated_svd(w: &[f32], rows: usize, columns: usize, rank: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let k = (rank + OVERSAMPLE).min(rows.min(columns));
    // Gaussian test vectors, k × columns.
    let mut state = seed | 1;
    let mut gauss = || {
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (next(), next());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    };
    let omega: Vec<f32> = (0..k * columns).map(|_| gauss()).collect();
    // Y = W Ω, kept as k columns of length `rows`.
    let mut y = times(w, rows, columns, &omega, k);
    orthonormalize(&mut y, rows, k);
    // One power iteration: Z = Wᵀ Y, Y = W Z.
    let mut z = transposed_times(w, rows, columns, &y, k);
    orthonormalize(&mut z, columns, k);
    y = times(w, rows, columns, &z, k);
    orthonormalize(&mut y, rows, k);
    // B = Qᵀ W (k rows of length `columns`), C = B Bᵀ.
    let b = transposed_times(w, rows, columns, &y, k);
    let mut c = vec![0f64; k * k];
    for p in 0..k {
        for q in p..k {
            let d = super::simd::dot(&b[p * columns..(p + 1) * columns], &b[q * columns..(q + 1) * columns]) as f64;
            c[p * k + q] = d;
            c[q * k + p] = d;
        }
    }
    let (values, vectors) = jacobi(c, k);
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|a, b| values[*b].partial_cmp(&values[*a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut u = vec![0f32; rows * rank];
    let mut v = vec![0f32; columns * rank];
    let mut sigma = vec![0f32; rank];
    for (t, &e) in order.iter().take(rank).enumerate() {
        let s = values[e].max(0.0).sqrt();
        sigma[t] = s as f32;
        for d in 0..k {
            let coefficient = vectors[d * k + e];
            if coefficient == 0.0 {
                continue;
            }
            for i in 0..rows {
                u[i * rank + t] += (coefficient * y[d * rows + i] as f64) as f32;
            }
            if s > 1e-12 {
                let c = (coefficient / s) as f32;
                for j in 0..columns {
                    v[j * rank + t] += c * b[d * columns + j];
                }
            }
        }
    }
    (u, sigma, v)
}

/// `W · M` where `m` holds k vectors of length `columns`; the result holds k vectors of length `rows`.
fn times(w: &[f32], rows: usize, columns: usize, m: &[f32], k: usize) -> Vec<f32> {
    let mut out = vec![0f32; k * rows];
    let target = Shared(out.as_mut_ptr());
    super::pool::for_each_task(rows, &|i| {
        let row = &w[i * columns..(i + 1) * columns];
        for c in 0..k {
            // Each task writes entry i of every output vector, which no other task touches.
            unsafe { *target.at(c * rows + i) = super::simd::dot(row, &m[c * columns..(c + 1) * columns]) };
        }
    });
    out
}

/// `Wᵀ · Y` where `y` holds k vectors of length `rows`; the result holds k vectors of length `columns`.
fn transposed_times(w: &[f32], rows: usize, columns: usize, y: &[f32], k: usize) -> Vec<f32> {
    let mut out = vec![0f32; k * columns];
    let target = Shared(out.as_mut_ptr());
    super::pool::for_each_task(k, &|c| {
        // Each task writes its own output vector.
        let vector = unsafe { std::slice::from_raw_parts_mut(target.at(c * columns), columns) };
        for i in 0..rows {
            let a = y[c * rows + i];
            if a != 0.0 {
                super::simd::axpy(vector, a, &w[i * columns..(i + 1) * columns]);
            }
        }
    });
    out
}

/// Modified Gram-Schmidt on k vectors of length n (twice, for stability); dependent vectors become zero.
fn orthonormalize(m: &mut [f32], n: usize, k: usize) {
    for _ in 0..2 {
        for c in 0..k {
            let (done, rest) = m.split_at_mut(c * n);
            let vector = &mut rest[..n];
            for p in 0..c {
                let q = &done[p * n..(p + 1) * n];
                let d = super::simd::dot(q, vector);
                super::simd::axpy(vector, -d, q);
            }
            let norm = super::simd::dot(vector, vector).sqrt();
            let scale = if norm > 1e-20 { 1.0 / norm } else { 0.0 };
            vector.iter_mut().for_each(|x| *x *= scale);
        }
    }
}

/// Eigenvalues and eigenvectors (columns of a row-major k × k matrix) of a symmetric matrix, by cyclic Jacobi.
fn jacobi(mut a: Vec<f64>, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    let scale: f64 = (0..k).map(|i| a[i * k + i].abs()).sum::<f64>().max(1e-300);
    for _ in 0..JACOBI_SWEEPS {
        let off: f64 =
            (0..k).flat_map(|p| (p + 1..k).map(move |q| (p, q))).map(|(p, q)| a[p * k + q] * a[p * k + q]).sum();
        if off.sqrt() <= 1e-12 * scale {
            break;
        }
        for p in 0..k {
            for q in p + 1..k {
                let apq = a[p * k + q];
                if apq.abs() <= 1e-15 * scale {
                    continue;
                }
                let theta = (a[q * k + q] - a[p * k + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for r in 0..k {
                    let (arp, arq) = (a[r * k + p], a[r * k + q]);
                    a[r * k + p] = c * arp - s * arq;
                    a[r * k + q] = s * arp + c * arq;
                }
                for r in 0..k {
                    let (apr, aqr) = (a[p * k + r], a[q * k + r]);
                    a[p * k + r] = c * apr - s * aqr;
                    a[q * k + r] = s * apr + c * aqr;
                }
                for r in 0..k {
                    let (vrp, vrq) = (v[r * k + p], v[r * k + q]);
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    ((0..k).map(|i| a[i * k + i]).collect(), v)
}

/// The size of a LittleBit tensor whose data starts at `data` (the GGUF loader reads it from the header).
pub fn size_at(data: &[u8]) -> Result<u64> {
    match shape(data) {
        Ok(s) => Ok(s.bytes() as u64),
        Err(e) => bail!("{e}"),
    }
}
