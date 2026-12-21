//! Matrix products for training on the processor: tiled forward, input-gradient and weight-gradient kernels over
//! quantized or float weights.

use crate::engine::model::Tensor;
use crate::engine::quant;
use anyhow::{Result, ensure};
use rayon::prelude::*;

const ROW_BLOCK: usize = 16;
const TOKEN_BLOCK: usize = 16;
pub const ROW_TILE: usize = 48;
pub const TOKEN_TILE: usize = 256;

pub use crate::engine::simd::{axpy, dot};

#[derive(Clone, Copy)]
pub enum Source<'s> {
    Dense(&'s [f32]),
    Param(&'s [f32]),
    Quant(&'s Tensor<'s>),
}

impl<'s> Source<'s> {
    pub fn rows(&self, cols: usize) -> usize {
        match self {
            Source::Dense(d) | Source::Param(d) => d.len() / cols.max(1),
            Source::Quant(t) => t.rows(),
        }
    }

    fn block<'b>(&self, first: usize, count: usize, cols: usize, buffer: &'b mut Vec<f32>) -> Result<&'b [f32]>
    where
        's: 'b,
    {
        match self {
            Source::Dense(d) | Source::Param(d) => Ok(&d[first * cols..(first + count) * cols]),
            Source::Quant(t) => {
                buffer.resize(count * cols, 0.0);
                let stride = t.row_bytes()?;
                let bytes = t
                    .bytes
                    .get(first * stride..(first + count) * stride)
                    .ok_or_else(|| anyhow::anyhow!("weight rows {first}..{} are out of range", first + count))?;
                if t.row_length().is_multiple_of(t.kind.block_elements() as usize) {
                    quant::dequantize(t.kind, bytes, &mut buffer[..count * cols])?;
                } else {
                    for r in 0..count {
                        quant::dequantize(
                            t.kind,
                            &bytes[r * stride..(r + 1) * stride],
                            &mut buffer[r * cols..(r + 1) * cols],
                        )?;
                    }
                }
                Ok(&buffer[..count * cols])
            }
        }
    }
}

pub fn forward(x: &[f32], tokens: usize, cols: usize, w: Source<'_>) -> Result<Vec<f32>> {
    let rows = w.rows(cols);
    ensure!(x.len() == tokens * cols, "projection input holds {} values, not {tokens}x{cols}", x.len());
    if let Source::Quant(t) = w {
        ensure!(t.row_length() == cols, "frozen weight rows hold {} values but the input has {cols}", t.row_length());
    }
    if let Some(done) = super::device::forward(&w, x, tokens, cols) {
        return done;
    }
    let mut out = vec![0.0f32; tokens * rows];
    let target = Output(out.as_mut_ptr());
    let row_tiles = rows.div_ceil(ROW_TILE);
    // Few output rows (a low-rank adapter, a small head) spread over token tiles instead, so every core works.
    let token_tile = if row_tiles >= rayon::current_num_threads() { TOKEN_TILE } else { TOKEN_BLOCK * 2 };
    let token_tiles = tokens.div_ceil(token_tile).max(1);
    (0..row_tiles * token_tiles).into_par_iter().try_for_each(|task| -> Result<()> {
        let (rt, tt) = (task / token_tiles, task % token_tiles);
        let (r0, t0) = (rt * ROW_TILE, tt * token_tile);
        let (rc, tc) = (ROW_TILE.min(rows - r0), token_tile.min(tokens.saturating_sub(t0)));
        if tc == 0 {
            return Ok(());
        }
        let mut buffer = Vec::new();
        let weights = w.block(r0, rc, cols, &mut buffer)?;
        let base = &target;
        let write = |t: usize, r: usize, v: f32| unsafe { *base.0.add((t0 + t) * rows + r0 + r) = v };
        tile(&x[t0 * cols..(t0 + tc) * cols], tc, weights, rc, cols, &write);
        Ok(())
    })?;
    Ok(out)
}

/// `rows x cols` to `cols x rows`, in cache-sized squares.
pub fn transpose(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const SQUARE: usize = 32;
    let mut out = vec![0.0f32; rows * cols];
    if out.is_empty() {
        return out;
    }
    out.par_chunks_mut(SQUARE * rows).enumerate().for_each(|(cb, chunk)| {
        let c0 = cb * SQUARE;
        let width = chunk.len() / rows.max(1);
        for r0 in (0..rows).step_by(SQUARE) {
            for r in r0..(r0 + SQUARE).min(rows) {
                for c in 0..width {
                    chunk[c * rows + r] = m[r * cols + c0 + c];
                }
            }
        }
    });
    out
}

/// Below this many tokens the transposes the tiled kernels need cost more than they save.
const TILED_TOKENS: usize = 8;

pub fn input_grad(g: &[f32], tokens: usize, cols: usize, w: Source<'_>) -> Result<Vec<f32>> {
    let rows = w.rows(cols);
    ensure!(g.len() == tokens * rows, "gradient holds {} values, not {tokens}x{rows}", g.len());
    if let Some(done) = super::device::input_grad(&w, g, tokens, cols) {
        return done;
    }
    match w {
        Source::Dense(d) | Source::Param(d) if tokens >= TILED_TOKENS => {
            Ok(dense(g, tokens, &transpose(d, rows, cols), cols, rows))
        }
        Source::Dense(_) | Source::Param(_) => {
            let mut out = vec![0.0f32; tokens * cols];
            out.par_chunks_mut(TOKEN_BLOCK * cols).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
                let first_token = c * TOKEN_BLOCK;
                let mut buffer = Vec::new();
                for b in 0..rows.div_ceil(ROW_BLOCK) {
                    let first = b * ROW_BLOCK;
                    let count = ROW_BLOCK.min(rows - first);
                    let weights = w.block(first, count, cols, &mut buffer)?;
                    for (local, target) in chunk.chunks_mut(cols).enumerate() {
                        let t = first_token + local;
                        for r in 0..count {
                            let s = g[t * rows + first + r];
                            if s != 0.0 {
                                axpy(target, s, &weights[r * cols..(r + 1) * cols]);
                            }
                        }
                    }
                }
                Ok(())
            })?;
            Ok(out)
        }
        Source::Quant(_) => {
            // Each worker takes a run of row tiles: dequantize, transpose, then the tiled kernel adds g_tile · W_tile.
            let workers = rayon::current_num_threads().max(1);
            let blocks = rows.div_ceil(ROW_TILE);
            let per = blocks.div_ceil(workers).max(1);
            let partials: Vec<Result<Vec<f32>>> = (0..blocks.div_ceil(per))
                .into_par_iter()
                .map(|p| {
                    let mut acc = vec![0.0f32; tokens * cols];
                    let mut buffer = Vec::new();
                    let mut picked = Vec::new();
                    for b in p * per..((p + 1) * per).min(blocks) {
                        let first = b * ROW_TILE;
                        let count = ROW_TILE.min(rows - first);
                        let weights = w.block(first, count, cols, &mut buffer)?;
                        if tokens < TILED_TOKENS {
                            for t in 0..tokens {
                                let target = &mut acc[t * cols..(t + 1) * cols];
                                for r in 0..count {
                                    let s = g[t * rows + first + r];
                                    if s != 0.0 {
                                        axpy(target, s, &weights[r * cols..(r + 1) * cols]);
                                    }
                                }
                            }
                            continue;
                        }
                        let wt = transpose(weights, count, cols);
                        picked.clear();
                        for t in 0..tokens {
                            picked.extend_from_slice(&g[t * rows + first..t * rows + first + count]);
                        }
                        let sink = Output(acc.as_mut_ptr());
                        let base = &sink;
                        let add = |t: usize, c: usize, v: f32| unsafe { *base.0.add(t * cols + c) += v };
                        tile(&picked, tokens, &wt, cols, count, &add);
                    }
                    Ok(acc)
                })
                .collect();
            let mut partials = partials.into_iter().collect::<Result<Vec<_>>>()?;
            let mut out = partials.pop().unwrap_or_else(|| vec![0.0f32; tokens * cols]);
            out.par_chunks_mut(cols).enumerate().for_each(|(t, target)| {
                for part in &partials {
                    axpy(target, 1.0, &part[t * cols..(t + 1) * cols]);
                }
            });
            Ok(out)
        }
    }
}

pub fn weight_grad(g: &[f32], x: &[f32], tokens: usize, rows: usize, cols: usize) -> Vec<f32> {
    if let Some(done) = super::device::weight_grad(g, x, tokens, rows, cols) {
        return done;
    }
    if tokens >= TILED_TOKENS * 2 {
        // dW = gᵀ x as one tiled product over the token axis.
        return dense(&transpose(g, tokens, rows), rows, &transpose(x, tokens, cols), cols, tokens);
    }
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(ROW_BLOCK * cols).enumerate().for_each(|(b, block)| {
        let first = b * ROW_BLOCK;
        for t in 0..tokens {
            let input = &x[t * cols..(t + 1) * cols];
            for (r, target) in block.chunks_mut(cols).enumerate() {
                let s = g[t * rows + first + r];
                if s != 0.0 {
                    axpy(target, s, input);
                }
            }
        }
    });
    out
}

pub struct Output(pub *mut f32);
unsafe impl Send for Output {}
unsafe impl Sync for Output {}

pub fn dense(x: &[f32], tokens: usize, w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * rows];
    let target = Output(out.as_mut_ptr());
    let row_tiles = rows.div_ceil(ROW_TILE);
    let token_tiles = tokens.div_ceil(TOKEN_TILE);
    (0..row_tiles * token_tiles).into_par_iter().for_each(|task| {
        let (rt, tt) = (task / token_tiles, task % token_tiles);
        let (r0, t0) = (rt * ROW_TILE, tt * TOKEN_TILE);
        let (rc, tc) = (ROW_TILE.min(rows - r0), TOKEN_TILE.min(tokens - t0));
        let base = &target;
        let write = |t: usize, r: usize, v: f32| unsafe { *base.0.add((t0 + t) * rows + r0 + r) = v };
        tile(&x[t0 * cols..(t0 + tc) * cols], tc, &w[r0 * cols..(r0 + rc) * cols], rc, cols, &write);
    });
    out
}

pub fn tile(x: &[f32], tokens: usize, w: &[f32], rows: usize, cols: usize, write: &dyn Fn(usize, usize, f32)) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { tile_avx512(x, tokens, w, rows, cols, write) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { tile_neon(x, tokens, w, rows, cols, write) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::engine::quant::avx2_available() {
        unsafe { tile_avx2(x, tokens, w, rows, cols, write) };
        return;
    }
    for t in 0..tokens {
        for r in 0..rows {
            write(t, r, dot(&x[t * cols..(t + 1) * cols], &w[r * cols..(r + 1) * cols]));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn tile_avx2(x: &[f32], tokens: usize, w: &[f32], rows: usize, cols: usize, write: &dyn Fn(usize, usize, f32)) {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn sum(v: __m256) -> f32 {
        let folded = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let folded = _mm_add_ps(folded, _mm_movehl_ps(folded, folded));
        _mm_cvtss_f32(_mm_add_ss(folded, _mm_shuffle_ps(folded, folded, 0x55)))
    }
    let main = cols / 8 * 8;
    let (px, pw) = (x.as_ptr(), w.as_ptr());
    let tail = |t: usize, r: usize| -> f32 { (main..cols).map(|k| x[t * cols + k] * w[r * cols + k]).sum() };
    let mut t = 0;
    while t + 4 <= tokens {
        let mut r = 0;
        while r + 3 <= rows {
            unsafe {
                let mut acc = [_mm256_setzero_ps(); 12];
                let mut k = 0;
                while k < main {
                    let w0 = _mm256_loadu_ps(pw.add(r * cols + k));
                    let w1 = _mm256_loadu_ps(pw.add((r + 1) * cols + k));
                    let w2 = _mm256_loadu_ps(pw.add((r + 2) * cols + k));
                    for i in 0..4 {
                        let xv = _mm256_loadu_ps(px.add((t + i) * cols + k));
                        acc[i * 3] = _mm256_fmadd_ps(xv, w0, acc[i * 3]);
                        acc[i * 3 + 1] = _mm256_fmadd_ps(xv, w1, acc[i * 3 + 1]);
                        acc[i * 3 + 2] = _mm256_fmadd_ps(xv, w2, acc[i * 3 + 2]);
                    }
                    k += 8;
                }
                for i in 0..4 {
                    for j in 0..3 {
                        write(t + i, r + j, sum(acc[i * 3 + j]) + tail(t + i, r + j));
                    }
                }
            }
            r += 3;
        }
        while r < rows {
            for i in 0..4 {
                write(t + i, r, dot(&x[(t + i) * cols..(t + i + 1) * cols], &w[r * cols..(r + 1) * cols]));
            }
            r += 1;
        }
        t += 4;
    }
    while t < tokens {
        for r in 0..rows {
            write(t, r, dot(&x[t * cols..(t + 1) * cols], &w[r * cols..(r + 1) * cols]));
        }
        t += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn tile_avx512(
    x: &[f32],
    tokens: usize,
    w: &[f32],
    rows: usize,
    cols: usize,
    write: &dyn Fn(usize, usize, f32),
) {
    use std::arch::x86_64::*;
    assert!(x.len() >= tokens * cols && w.len() >= rows * cols);
    let main = cols / 16 * 16;
    let (px, pw) = (x.as_ptr(), w.as_ptr());
    let tail = |t: usize, r: usize| -> f32 { (main..cols).map(|k| x[t * cols + k] * w[r * cols + k]).sum() };
    let one = |t: usize, r: usize| dot(&x[t * cols..(t + 1) * cols], &w[r * cols..(r + 1) * cols]);
    let mut t = 0;
    while t + 4 <= tokens {
        let mut r = 0;
        while r + 6 <= rows {
            // SAFETY: rows r..r + 6 and tokens t..t + 4 hold `cols` values each and k stays below `main`.
            unsafe {
                let mut acc = [_mm512_setzero_ps(); 24];
                let mut k = 0;
                while k < main {
                    let row: [_; 6] = std::array::from_fn(|j| _mm512_loadu_ps(pw.add((r + j) * cols + k)));
                    for i in 0..4 {
                        let xv = _mm512_loadu_ps(px.add((t + i) * cols + k));
                        for j in 0..6 {
                            acc[i * 6 + j] = _mm512_fmadd_ps(xv, row[j], acc[i * 6 + j]);
                        }
                    }
                    k += 16;
                }
                for i in 0..4 {
                    for j in 0..6 {
                        write(t + i, r + j, _mm512_reduce_add_ps(acc[i * 6 + j]) + tail(t + i, r + j));
                    }
                }
            }
            r += 6;
        }
        for r in r..rows {
            for i in 0..4 {
                write(t + i, r, one(t + i, r));
            }
        }
        t += 4;
    }
    for t in t..tokens {
        for r in 0..rows {
            write(t, r, one(t, r));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn tile_neon(x: &[f32], tokens: usize, w: &[f32], rows: usize, cols: usize, write: &dyn Fn(usize, usize, f32)) {
    use std::arch::aarch64::*;
    assert!(x.len() >= tokens * cols && w.len() >= rows * cols);
    let main = cols / 4 * 4;
    let (px, pw) = (x.as_ptr(), w.as_ptr());
    let tail = |t: usize, r: usize| -> f32 { (main..cols).map(|k| x[t * cols + k] * w[r * cols + k]).sum() };
    let one = |t: usize, r: usize| dot(&x[t * cols..(t + 1) * cols], &w[r * cols..(r + 1) * cols]);
    let mut t = 0;
    while t + 4 <= tokens {
        let mut r = 0;
        while r + 4 <= rows {
            // SAFETY: rows r..r + 4 and tokens t..t + 4 hold `cols` values each and k stays below `main`.
            unsafe {
                let mut acc = [vdupq_n_f32(0.0); 16];
                let mut k = 0;
                while k < main {
                    let row: [_; 4] = std::array::from_fn(|j| vld1q_f32(pw.add((r + j) * cols + k)));
                    for i in 0..4 {
                        let xv = vld1q_f32(px.add((t + i) * cols + k));
                        for j in 0..4 {
                            acc[i * 4 + j] = vfmaq_f32(acc[i * 4 + j], xv, row[j]);
                        }
                    }
                    k += 4;
                }
                for i in 0..4 {
                    for j in 0..4 {
                        write(t + i, r + j, vaddvq_f32(acc[i * 4 + j]) + tail(t + i, r + j));
                    }
                }
            }
            r += 4;
        }
        for r in r..rows {
            for i in 0..4 {
                write(t + i, r, one(t + i, r));
            }
        }
        t += 4;
    }
    for t in t..tokens {
        for r in 0..rows {
            write(t, r, one(t, r));
        }
    }
}
