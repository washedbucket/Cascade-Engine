//! The layers picture models are built from. Activations are f32; images are channel-major (C, H, W) like PyTorch,
//! token sequences are row-major (tokens, width). Matrix products run on the GPU when the engine has one, else on
//! every CPU core with the engine's SIMD tiles.

use super::store::View;
use crate::engine::model::Tensor;
use crate::engine::quant;
use crate::train::gemm::{self, Source};
use anyhow::{Result, ensure};
use rayon::prelude::*;

const ROW_TILE: usize = gemm::ROW_TILE;
const TOKEN_TILE: usize = gemm::TOKEN_TILE;

fn widen_rows(w: &Tensor<'_>, first: usize, count: usize, out: &mut [f32]) -> Result<()> {
    let cols = w.row_length();
    let stride = w.row_bytes()?;
    let bytes = &w.bytes[first * stride..(first + count) * stride];
    if cols.is_multiple_of(w.kind.block_elements() as usize) {
        quant::dequantize(w.kind, bytes, &mut out[..count * cols])
    } else {
        for r in 0..count {
            quant::dequantize(w.kind, &bytes[r * stride..(r + 1) * stride], &mut out[r * cols..(r + 1) * cols])?;
        }
        Ok(())
    }
}

/// The GPU picture, video and sound models multiply on (CUDA or ROCm, else any GPU wgpu reaches): opened on first
/// use and dropped whenever a weight store closes, so a later model can never be matched with an earlier model's
/// uploaded weights by address.
static GPU: std::sync::Mutex<Option<Option<crate::engine::accel::Accelerator>>> = std::sync::Mutex::new(None);
/// Inputs per GPU product; longer sequences go in several.
const GPU_TOKENS: usize = 4096;

/// Drops the GPU and everything uploaded to it (called when a weight store closes).
pub fn release_gpu() {
    *GPU.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// `x` times `w` on the GPU, or None to use the processor: no GPU, the weight cannot run there, or another thread
/// is using it right now (a product inside a parallel loop does not wait for it).
fn gpu_matmul(x: &[f32], tokens: usize, w: &Tensor<'_>) -> Result<Option<Vec<f32>>> {
    let Ok(mut slot) = GPU.try_lock() else { return Ok(None) };
    let accelerator = slot.get_or_insert_with(crate::engine::accel::Accelerator::standalone);
    let Some(accelerator) = accelerator.as_mut() else { return Ok(None) };
    let (rows, cols) = (w.rows(), w.row_length());
    let mut out = Vec::with_capacity(tokens * rows);
    for start in (0..tokens).step_by(GPU_TOKENS) {
        let end = (start + GPU_TOKENS).min(tokens);
        let inputs: Vec<&[f32]> = (start..end).map(|t| &x[t * cols..(t + 1) * cols]).collect();
        let Some(result) = accelerator.apply(w, 0, rows, &inputs)? else { return Ok(None) };
        for row in result {
            out.extend_from_slice(&row);
        }
    }
    Ok(Some(out))
}

/// `x` (tokens, cols) times the transpose of `w` (rows, cols): (tokens, rows).
pub fn matmul(x: &[f32], tokens: usize, w: &Tensor<'_>) -> Result<Vec<f32>> {
    let (rows, cols) = (w.rows(), w.row_length());
    ensure!(x.len() == tokens * cols, "a layer got {} values instead of {tokens}x{cols}", x.len());
    if crate::train::device::status().is_some() {
        return gemm::forward(x, tokens, cols, Source::Quant(w));
    }
    if let Some(out) = gpu_matmul(x, tokens, w)? {
        return Ok(out);
    }
    // One or two vectors (timestep embeddings, the modulation of every DiT block) read each weight row once:
    // the engine's row kernels do that without widening the rows into scratch first.
    if tokens <= 2 && cols.is_multiple_of(w.kind.block_elements() as usize) {
        let stride = w.row_bytes()?;
        let mut out = vec![0.0f32; tokens * rows];
        let per_row: Vec<Vec<f32>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                (0..tokens)
                    .map(|t| quant::dot(w.kind, &w.bytes[r * stride..(r + 1) * stride], &x[t * cols..(t + 1) * cols]))
                    .collect::<Result<Vec<f32>>>()
            })
            .collect::<Result<_>>()?;
        for (r, values) in per_row.into_iter().enumerate() {
            for (t, v) in values.into_iter().enumerate() {
                out[t * rows + r] = v * w.scale;
            }
        }
        return Ok(out);
    }
    let mut out = vec![0.0f32; tokens * rows];
    let target = gemm::Output(out.as_mut_ptr());
    let row_tiles = rows.div_ceil(ROW_TILE);
    // Each task widens its weight rows once and runs them over a run of token tiles: a picture has thousands of
    // tokens, and widening the same rows again for every 256 of them cost more than the products. Runs are split
    // only as far as needed to keep every core busy.
    let token_tiles = tokens.div_ceil(TOKEN_TILE);
    let runs = rayon::current_num_threads().div_ceil(row_tiles).clamp(1, token_tiles);
    let per_run = token_tiles.div_ceil(runs);
    (0..row_tiles * runs).into_par_iter().try_for_each(|task| -> Result<()> {
        let (rt, run) = (task / runs, task % runs);
        let r0 = rt * ROW_TILE;
        let rc = ROW_TILE.min(rows - r0);
        let first_tile = run * per_run;
        if first_tile >= token_tiles {
            return Ok(());
        }
        let mut weights = vec![0.0f32; rc * cols];
        widen_rows(w, r0, rc, &mut weights)?;
        for tt in first_tile..(first_tile + per_run).min(token_tiles) {
            let t0 = tt * TOKEN_TILE;
            let tc = TOKEN_TILE.min(tokens - t0);
            let base = &target;
            let write = |t: usize, r: usize, v: f32| unsafe { *base.0.add((t0 + t) * rows + r0 + r) = v };
            gemm::tile(&x[t0 * cols..(t0 + tc) * cols], tc, &weights, rc, cols, &write);
        }
        Ok(())
    })?;
    // FP8 and NVFP4 conversions carry a per-tensor scale that the widened rows leave out.
    if w.scale != 1.0 {
        out.par_iter_mut().for_each(|v| *v *= w.scale);
    }
    Ok(out)
}

pub struct Linear<'a> {
    pub weight: Tensor<'a>,
    pub bias: Option<Vec<f32>>,
}

impl<'a> Linear<'a> {
    pub fn load(v: &View<'a>, name: &str) -> Result<Self> {
        let bias = format!("{name}.bias");
        Ok(Self { weight: v.tensor(&format!("{name}.weight"))?, bias: v.optional(&bias)? })
    }

    pub fn from(weight: Tensor<'a>, bias: Option<Vec<f32>>) -> Self {
        Self { weight, bias }
    }

    pub fn out(&self) -> usize {
        self.weight.rows()
    }

    pub fn inp(&self) -> usize {
        self.weight.row_length()
    }

    pub fn apply(&self, x: &[f32], tokens: usize) -> Result<Vec<f32>> {
        let mut out = matmul(x, tokens, &self.weight)?;
        if let Some(bias) = &self.bias {
            out.par_chunks_mut(bias.len()).for_each(|row| row.iter_mut().zip(bias).for_each(|(o, b)| *o += b));
        }
        Ok(out)
    }

    /// One vector in, one vector out.
    pub fn vec(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.apply(x, 1)
    }
}

pub struct Conv2d<'a> {
    pub weight: Tensor<'a>,
    pub bias: Option<Vec<f32>>,
    pub inp: usize,
    pub out: usize,
    pub k: usize,
    pub stride: usize,
    /// Top, left, bottom, right.
    pub pad: [usize; 4],
}

impl<'a> Conv2d<'a> {
    pub fn load(v: &View<'a>, name: &str, stride: usize, pad: usize) -> Result<Self> {
        let wn = format!("{name}.weight");
        let shape = v.shape(&wn).ok_or_else(|| anyhow::anyhow!("the model has no {}", v.name(&wn)))?.to_vec();
        let (out, inp, k) = match shape.len() {
            4 => (shape[0], shape[1], shape[2]),
            2 => (shape[0], shape[1], 1),
            _ => anyhow::bail!("{} is not a convolution", v.name(&wn)),
        };
        Ok(Self {
            weight: v.tensor(&wn)?,
            bias: v.optional(&format!("{name}.bias"))?,
            inp,
            out,
            k,
            stride,
            pad: [pad; 4],
        })
    }

    pub fn out_size(&self, h: usize, w: usize) -> (usize, usize) {
        (
            (h + self.pad[0] + self.pad[2] - self.k) / self.stride + 1,
            (w + self.pad[1] + self.pad[3] - self.k) / self.stride + 1,
        )
    }

    /// (C, H, W) in, (C', H', W') out.
    pub fn apply(&self, x: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        ensure!(x.len() == self.inp * h * w, "a convolution got {} values instead of {}x{h}x{w}", x.len(), self.inp);
        let (oh, ow) = self.out_size(h, w);
        let positions = oh * ow;
        let cols = self.inp * self.k * self.k;
        let mut out = vec![0.0f32; self.out * positions];
        let chunk = (4096 * 1024 / cols.max(1)).clamp(64, 16384);
        let mut first = 0;
        while first < positions {
            let count = chunk.min(positions - first);
            let patches = if self.k == 1 && self.stride == 1 && self.pad == [0; 4] {
                let mut p = vec![0.0f32; count * cols];
                p.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
                    let at = first + i;
                    for (c, v) in row.iter_mut().enumerate() {
                        *v = x[c * positions + at];
                    }
                });
                p
            } else {
                let mut p = vec![0.0f32; count * cols];
                let (k, s, [pt, pl, _, _]) = (self.k, self.stride, self.pad);
                p.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
                    let at = first + i;
                    let (oy, ox) = (at / ow, at % ow);
                    let mut j = 0;
                    for c in 0..self.inp {
                        let plane = &x[c * h * w..(c + 1) * h * w];
                        for ky in 0..k {
                            let y = (oy * s + ky) as isize - pt as isize;
                            for kx in 0..k {
                                let xx = (ox * s + kx) as isize - pl as isize;
                                row[j] = if y >= 0 && (y as usize) < h && xx >= 0 && (xx as usize) < w {
                                    plane[y as usize * w + xx as usize]
                                } else {
                                    0.0
                                };
                                j += 1;
                            }
                        }
                    }
                });
                p
            };
            let y = matmul(&patches, count, &self.weight)?;
            let target = gemm::Output(out.as_mut_ptr());
            let (n, outc) = (count, self.out);
            (0..outc).into_par_iter().for_each(|o| {
                let b = self.bias.as_ref().map_or(0.0, |b| b[o]);
                let base = &target;
                for i in 0..n {
                    unsafe { *base.0.add(o * positions + first + i) = y[i * outc + o] + b };
                }
            });
            first += count;
        }
        Ok((out, oh, ow))
    }
}

/// Group normalization over (C, H, W) with an optional SiLU after it.
pub struct GroupNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub groups: usize,
    pub eps: f32,
}

impl GroupNorm {
    pub fn load(v: &View<'_>, name: &str, groups: usize, eps: f32) -> Result<Self> {
        Ok(Self { weight: v.vector(&format!("{name}.weight"))?, bias: v.vector(&format!("{name}.bias"))?, groups, eps })
    }

    pub fn apply(&self, x: &[f32], channels: usize, silu_after: bool) -> Vec<f32> {
        let plane = x.len() / channels;
        let per = channels / self.groups;
        let mut out = vec![0.0f32; x.len()];
        out.par_chunks_mut(per * plane).enumerate().for_each(|(g, target)| {
            let src = &x[g * per * plane..(g + 1) * per * plane];
            let n = src.len() as f64;
            let mean = src.iter().map(|&v| v as f64).sum::<f64>() / n;
            let var = src.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n;
            let inv = 1.0 / (var + self.eps as f64).sqrt();
            for c in 0..per {
                let ch = g * per + c;
                let (wt, b) = (self.weight[ch], self.bias[ch]);
                for i in 0..plane {
                    let v = ((src[c * plane + i] as f64 - mean) * inv) as f32 * wt + b;
                    target[c * plane + i] = if silu_after { silu(v) } else { v };
                }
            }
        });
        out
    }
}

/// Layer normalization over each row; no parameters means an affine-free norm.
pub struct LayerNorm {
    pub weight: Option<Vec<f32>>,
    pub bias: Option<Vec<f32>>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn plain(eps: f32) -> Self {
        Self { weight: None, bias: None, eps }
    }

    pub fn load(v: &View<'_>, name: &str, eps: f32) -> Result<Self> {
        Ok(Self { weight: Some(v.vector(&format!("{name}.weight"))?), bias: v.optional(&format!("{name}.bias"))?, eps })
    }

    pub fn apply(&self, x: &[f32], width: usize) -> Vec<f32> {
        let mut out = x.to_vec();
        out.par_chunks_mut(width).for_each(|row| {
            let n = width as f32;
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + self.eps).sqrt();
            for (i, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * inv * self.weight.as_ref().map_or(1.0, |w| w[i])
                    + self.bias.as_ref().map_or(0.0, |b| b[i]);
            }
        });
        out
    }
}

/// RMS normalization of each `scale.len()`-wide piece (per-head query/key norms, T5 layer norms).
pub fn rms(x: &mut [f32], scale: &[f32], eps: f32) {
    let dim = scale.len();
    x.par_chunks_mut(dim).for_each(|piece| {
        let mean = piece.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (mean + eps).sqrt();
        piece.iter_mut().zip(scale).for_each(|(v, s)| *v = *v * inv * s);
    });
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + crate::vision::encoder::erf(x as f64 / std::f64::consts::SQRT_2) as f32)
}

pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

pub fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

pub fn map(values: &mut [f32], f: fn(f32) -> f32) {
    values.par_iter_mut().for_each(|v| *v = f(*v));
}

pub fn add(target: &mut [f32], value: &[f32]) {
    target.par_iter_mut().zip(value.par_iter()).for_each(|(t, v)| *t += v);
}

/// `target += gate * value`, the gate repeated for every row.
pub fn add_gated(target: &mut [f32], gate: &[f32], value: &[f32]) {
    let width = gate.len();
    target.par_chunks_mut(width).zip(value.par_chunks(width)).for_each(|(t, v)| {
        for i in 0..width {
            t[i] += gate[i] * v[i];
        }
    });
}

/// An affine-free layer norm followed by `x * (1 + scale) + shift`.
pub fn modulate(x: &[f32], width: usize, shift: &[f32], scale: &[f32]) -> Vec<f32> {
    let mut out = LayerNorm::plain(1e-6).apply(x, width);
    out.par_chunks_mut(width).for_each(|row| {
        for i in 0..width {
            row[i] = row[i] * (1.0 + scale[i]) + shift[i];
        }
    });
    out
}

/// (C, N) channel-major to (N, C) token-major, and back.
pub fn to_tokens(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    let mut out = vec![0.0f32; x.len()];
    out.par_chunks_mut(channels).enumerate().for_each(|(t, row)| {
        for c in 0..channels {
            row[c] = x[c * n + t];
        }
    });
    out
}

pub fn to_channels(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    let mut out = vec![0.0f32; x.len()];
    out.par_chunks_mut(n).enumerate().for_each(|(c, plane)| {
        for t in 0..n {
            plane[t] = x[t * channels + c];
        }
    });
    out
}

pub fn upsample2(x: &[f32], channels: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * h * w * 4];
    out.par_chunks_mut(h * w * 4).enumerate().for_each(|(c, plane)| {
        for y in 0..h * 2 {
            for xx in 0..w * 2 {
                plane[y * w * 2 + xx] = x[c * h * w + (y / 2) * w + xx / 2];
            }
        }
    });
    out
}

pub fn concat_channels(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

/// Concatenates the rows of two token sequences of different widths side by side.
pub fn concat_columns(a: &[f32], wa: usize, b: &[f32], wb: usize) -> Vec<f32> {
    let n = a.len() / wa;
    let mut out = Vec::with_capacity(n * (wa + wb));
    for t in 0..n {
        out.extend_from_slice(&a[t * wa..(t + 1) * wa]);
        out.extend_from_slice(&b[t * wb..(t + 1) * wb]);
    }
    out
}

/// Columns `from..from + width` of every row.
pub fn columns(x: &[f32], stride: usize, from: usize, width: usize) -> Vec<f32> {
    x.chunks(stride).flat_map(|row| row[from..from + width].iter().copied()).collect()
}

const QUERY_BLOCK: usize = 64;

fn head(x: &[f32], rows: usize, width: usize, h: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        out[r * dim..(r + 1) * dim].copy_from_slice(&x[r * width + h * dim..r * width + (h + 1) * dim]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
/// Scaled dot-product attention. `q` (n, heads*dim), `k`/`v` (m, heads*dim); `mask` adds to the scores of key j
/// for every query (padding), `causal` hides later keys.
pub fn attention(
    q: &[f32],
    n: usize,
    k: &[f32],
    v: &[f32],
    m: usize,
    heads: usize,
    causal: bool,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let width = q.len() / n;
    let dim = width / heads;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = vec![0.0f32; n * width];
    let target = gemm::Output(out.as_mut_ptr());
    let blocks = n.div_ceil(QUERY_BLOCK);
    let prepared: Vec<(Vec<f32>, Vec<f32>)> = (0..heads)
        .into_par_iter()
        .map(|h| {
            let mut vt = vec![0.0f32; dim * m];
            for j in 0..m {
                for d in 0..dim {
                    vt[d * m + j] = v[j * width + h * dim + d];
                }
            }
            (head(k, m, width, h, dim), vt)
        })
        .collect();
    (0..heads * blocks).into_par_iter().for_each(|task| {
        let (h, b) = (task / blocks, task % blocks);
        let (kh, vt) = (&prepared[h].0, &prepared[h].1);
        let first = b * QUERY_BLOCK;
        let count = QUERY_BLOCK.min(n - first);
        let qb = head(&q[first * width..(first + count) * width], count, width, h, dim);
        let mut scores = gemm::dense(&qb, count, kh, m, dim);
        for (i, row) in scores.chunks_mut(m).enumerate() {
            for (j, s) in row.iter_mut().enumerate() {
                *s *= scale;
                if let Some(bias) = bias {
                    *s += bias[(h * n + first + i) * m + j];
                }
                if causal && j > first + i {
                    *s = f32::NEG_INFINITY;
                }
            }
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0;
            for s in row.iter_mut() {
                *s = (*s - top).exp();
                total += *s;
            }
            row.iter_mut().for_each(|s| *s /= total);
        }
        let o = gemm::dense(&scores, count, vt, dim, m);
        let base = &target;
        for i in 0..count {
            for d in 0..dim {
                unsafe { *base.0.add((first + i) * width + h * dim + d) = o[i * dim + d] };
            }
        }
    });
    out
}

/// Sinusoidal embedding of a (possibly fractional) timestep: cosines first, then sines.
pub fn timestep_embedding(t: f32, dim: usize, max_period: f32) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-(max_period.ln()) * i as f32 / half as f32).exp();
        let arg = t * freq;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
    out
}

#[cfg(test)]
mod matmul_tests {
    use super::*;
    use crate::engine::gguf::GgmlType;

    #[test]
    fn every_path_matches_the_widened_product() {
        let (rows, cols) = (100, 64);
        let values: Vec<f32> = (0..rows * cols).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        let mut bytes = Vec::new();
        quant::quantize_q8_0(&values, &mut bytes);
        let w = Tensor { kind: GgmlType::Q8_0, dimensions: vec![cols as u64, rows as u64], bytes: &bytes, scale: 1.0 };
        let mut widened = vec![0.0f32; rows * cols];
        quant::dequantize(GgmlType::Q8_0, &bytes, &mut widened).unwrap();
        // One token (row kernels), and enough tokens to span several token tiles per weight tile.
        for tokens in [1, 2, 3, 700] {
            let x: Vec<f32> = (0..tokens * cols).map(|i| ((i * 13 % 29) as f32 / 14.0) - 1.0).collect();
            let y = matmul(&x, tokens, &w).unwrap();
            for t in (0..tokens).step_by(37) {
                for r in 0..rows {
                    let want: f32 = (0..cols).map(|c| x[t * cols + c] * widened[r * cols + c]).sum();
                    assert!((y[t * rows + r] - want).abs() < 0.05, "token {t} row {r}: {} vs {want}", y[t * rows + r]);
                }
            }
        }
    }
}
