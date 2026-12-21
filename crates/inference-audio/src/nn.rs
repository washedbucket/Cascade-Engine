//! Small building blocks for audio models: weights read from safetensors, GGUF or PyTorch checkpoints into f32,
//! weight-normalized convolutions, 1-D (transposed) convolutions and Snake. Signals are channel-major (C, T).

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// Every tensor of a checkpoint as f32 with its shape (outermost first).
pub struct Weights {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        let mut tensors = HashMap::new();
        if name.ends_with(".bin")
            || name.ends_with(".pt")
            || name.ends_with(".pth")
            || name.ends_with(".ckpt")
            || name.ends_with(".th")
        {
            let file = crate::torchfile::Checkpoint::open(path, 8 << 30)?;
            for key in file.tensors.keys() {
                tensors.insert(key.clone(), file.f32(key)?);
            }
        } else {
            let store = crate::imagegen::store::Store::open(&[path])?;
            for key in store.names().map(str::to_string).collect::<Vec<_>>() {
                let shape = store.shape(&key).unwrap_or(&[]).to_vec();
                tensors.insert(key.clone(), (shape, store.vector(&key)?));
            }
        }
        ensure!(!tensors.is_empty(), "{} holds no tensors", path.display());
        Ok(Self { tensors })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Drops `prefix` from every name that has it (checkpoints saved as `{"state": …}`).
    pub fn strip_prefix(&mut self, prefix: &str) {
        let keys: Vec<String> = self.tensors.keys().filter(|k| k.starts_with(prefix)).cloned().collect();
        for k in keys {
            if let Some(v) = self.tensors.remove(&k) {
                self.tensors.insert(k[prefix.len()..].to_string(), v);
            }
        }
    }

    pub fn get(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name).with_context(|| format!("the model has no {name}"))
    }

    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.get(name)?.1.clone())
    }

    /// A convolution weight under `prefix`, with weight normalization folded in (PyTorch's old `weight_g`/`weight_v`
    /// or new `parametrizations.weight.original0/1`).
    pub fn normed(&self, prefix: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let pair =
            [("parametrizations.weight.original0", "parametrizations.weight.original1"), ("weight_g", "weight_v")]
                .into_iter()
                .find(|(g, _)| self.has(&format!("{prefix}.{g}")));
        let Some((g, v)) = pair else {
            return Ok(self.get(&format!("{prefix}.weight"))?.clone());
        };
        let (_, g) = self.get(&format!("{prefix}.{g}"))?;
        let (shape, v) = self.get(&format!("{prefix}.{v}"))?;
        let rows = shape[0];
        let per = v.len() / rows;
        let mut w = v.clone();
        w.par_chunks_mut(per).enumerate().for_each(|(r, row)| {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x *= g[r] / norm);
        });
        Ok((shape.clone(), w))
    }
}

/// A 1-D convolution (weights `(out, in/groups, k)`).
pub struct Conv1d {
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub inp: usize,
    pub out: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Conv1d {
    pub fn load(w: &Weights, prefix: &str, stride: usize, pad: usize, dilation: usize, groups: usize) -> Result<Self> {
        let (shape, weight) = w.normed(prefix)?;
        ensure!(shape.len() == 3, "{prefix} is not a 1-D convolution");
        let bias = format!("{prefix}.bias");
        Ok(Self {
            b: if w.has(&bias) { Some(w.vector(&bias)?) } else { None },
            inp: shape[1] * groups,
            out: shape[0],
            k: shape[2],
            stride,
            pad,
            dilation,
            groups,
            w: weight,
        })
    }

    /// (in, t) to (out, t').
    pub fn apply(&self, x: &[f32], t: usize) -> Vec<f32> {
        let to = self.out_len(t);
        let (gi, go) = (self.inp / self.groups, self.out / self.groups);
        // Ordinary convolutions with enough taps become one matrix product over unfolded windows, which runs on
        // the SIMD tiles; grouped and depthwise ones stay direct, each tap over the range of outputs it reaches.
        if self.groups == 1 && gi * self.k >= 32 && self.out >= 8 {
            return self.unfolded(x, t, to);
        }
        let mut y = vec![0.0f32; self.out * to];
        y.par_chunks_mut(to).enumerate().for_each(|(o, row)| {
            let g = o / go;
            if let Some(b) = &self.b {
                row.iter_mut().for_each(|v| *v = b[o]);
            }
            for i in 0..gi {
                let input = &x[(g * gi + i) * t..(g * gi + i + 1) * t];
                let weights = &self.w[(o * gi + i) * self.k..(o * gi + i + 1) * self.k];
                for (kk, &wk) in weights.iter().enumerate() {
                    let shift = (kk * self.dilation) as isize - self.pad as isize;
                    let (lo, hi) = reach(shift, self.stride, t, to);
                    if self.stride == 1 {
                        let from = (lo as isize + shift) as usize;
                        crate::train::gemm::axpy(&mut row[lo..hi], wk, &input[from..from + hi - lo]);
                    } else {
                        for j in lo..hi {
                            row[j] += wk * input[((j * self.stride) as isize + shift) as usize];
                        }
                    }
                }
            }
        });
        y
    }

    /// The convolution as unfolded windows (time, in*k) times the weights (out, in*k), a slice of time at a time.
    fn unfolded(&self, x: &[f32], t: usize, to: usize) -> Vec<f32> {
        let cols = self.inp * self.k;
        let mut y = vec![0.0f32; self.out * to];
        let chunk = (4096 * 1024 / cols.max(1)).clamp(64, 16384);
        let mut first = 0;
        while first < to {
            let count = chunk.min(to - first);
            let mut patches = vec![0.0f32; count * cols];
            patches.par_chunks_mut(cols).enumerate().for_each(|(n, row)| {
                let j = first + n;
                for i in 0..self.inp {
                    let input = &x[i * t..(i + 1) * t];
                    for kk in 0..self.k {
                        let at = (j * self.stride + kk * self.dilation) as isize - self.pad as isize;
                        row[i * self.k + kk] = if at >= 0 && (at as usize) < t { input[at as usize] } else { 0.0 };
                    }
                }
            });
            let product = crate::train::gemm::dense(&patches, count, &self.w, self.out, cols);
            let out = self.out;
            y.par_chunks_mut(to).enumerate().for_each(|(o, row)| {
                let b = self.b.as_ref().map_or(0.0, |b| b[o]);
                for n in 0..count {
                    row[first + n] = product[n * out + o] + b;
                }
            });
            first += count;
        }
        y
    }

    pub fn out_len(&self, t: usize) -> usize {
        (t + 2 * self.pad).saturating_sub(self.dilation * (self.k - 1) + 1) / self.stride + 1
    }
}

/// The outputs `lo..hi` whose input `j*stride + shift` falls inside `0..t`.
fn reach(shift: isize, stride: usize, t: usize, to: usize) -> (usize, usize) {
    let lo = if shift >= 0 { 0 } else { ((-shift) as usize).div_ceil(stride) };
    let hi = if (t as isize) <= shift { 0 } else { ((t as isize - shift) as usize).div_ceil(stride) };
    (lo.min(to), hi.min(to).max(lo.min(to)))
}

/// A 1-D transposed convolution (weights `(in, out, k)`, one group).
pub struct ConvT1d {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    inp: usize,
    pub out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    output_pad: usize,
}

impl ConvT1d {
    pub fn load(w: &Weights, prefix: &str, stride: usize, pad: usize, output_pad: usize) -> Result<Self> {
        let (shape, weight) = w.normed(prefix)?;
        ensure!(shape.len() == 3, "{prefix} is not a 1-D convolution");
        let bias = format!("{prefix}.bias");
        Ok(Self {
            b: if w.has(&bias) { Some(w.vector(&bias)?) } else { None },
            inp: shape[0],
            out: shape[1],
            k: shape[2],
            stride,
            pad,
            output_pad,
            w: weight,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        w: Vec<f32>,
        b: Option<Vec<f32>>,
        inp: usize,
        out: usize,
        k: usize,
        stride: usize,
        pad: usize,
        output_pad: usize,
    ) -> Self {
        Self { w, b, inp, out, k, stride, pad, output_pad }
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn apply(&self, x: &[f32], t: usize) -> (Vec<f32>, usize) {
        let to = (t - 1) * self.stride + self.k + self.output_pad - 2 * self.pad;
        let mut y = vec![0.0f32; self.out * to];
        y.par_chunks_mut(to).enumerate().for_each(|(o, row)| {
            if let Some(b) = &self.b {
                row.iter_mut().for_each(|v| *v = b[o]);
            }
            for i in 0..self.inp {
                let input = &x[i * t..(i + 1) * t];
                let weights = &self.w[(i * self.out + o) * self.k..(i * self.out + o + 1) * self.k];
                // Tap kk of input j lands on output j*stride - pad + kk: walk each tap over the inputs that land
                // inside the output instead of testing every pair.
                for (kk, &wk) in weights.iter().enumerate() {
                    let shift = kk as isize - self.pad as isize;
                    let lo = if shift >= 0 { 0 } else { ((-shift) as usize).div_ceil(self.stride) };
                    let hi = if (to as isize) <= shift {
                        0
                    } else {
                        (((to as isize - shift) as usize).div_ceil(self.stride)).min(t)
                    };
                    for j in lo..hi {
                        row[((j * self.stride) as isize + shift) as usize] += wk * input[j];
                    }
                }
            }
        });
        (y, to)
    }
}

/// Snake activation `x + sin²(αx)/α`, one α per channel.
pub fn snake(x: &mut [f32], alpha: &[f32]) {
    let t = x.len() / alpha.len();
    x.par_chunks_mut(t).zip(alpha.par_iter()).for_each(|(row, &a)| {
        let inv = 1.0 / (a + 1e-9);
        row.iter_mut().for_each(|v| {
            let s = (a * *v).sin();
            *v += inv * s * s;
        });
    });
}

pub fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y.par_iter()).for_each(|(a, b)| *a += b);
}

/// 16-bit PCM WAV, mono.
pub fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    let data = (samples.len() * 2) as u32;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

/// Any WAV as mono samples and its rate.
pub fn read_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let (channels, rate) = read_wav_channels(bytes)?;
    let n = channels.len() as f32;
    let len = channels[0].len();
    Ok(((0..len).map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / n).collect(), rate))
}

/// Stereo 16-bit PCM WAV.
pub fn wav_stereo(left: &[f32], right: &[f32], rate: u32) -> Vec<u8> {
    let frames = left.len().min(right.len());
    let data = (frames * 4) as u32;
    let mut out = Vec::with_capacity(44 + frames * 4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for i in 0..frames {
        for s in [left[i], right[i]] {
            out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
        }
    }
    out
}

/// Any WAV (8/16/24/32-bit PCM or 32-bit float, any channel count) as one sample list per channel and its rate.
pub fn read_wav_channels(bytes: &[u8]) -> Result<(Vec<Vec<f32>>, u32)> {
    ensure!(bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE", "the audio is not a WAV file");
    let mut at = 12;
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into()?) as usize;
        let body = bytes.get(at + 8..(at + 8 + size).min(bytes.len())).context("a WAV chunk is cut short")?;
        if id == b"fmt " {
            ensure!(body.len() >= 16, "the WAV format chunk is too short");
            format = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes(body[4..8].try_into()?);
            bits = u16::from_le_bytes([body[14], body[15]]);
            if format == 0xFFFE && body.len() >= 26 {
                format = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            ensure!(channels > 0 && rate > 0, "the WAV file has no format before its samples");
            let width = (bits / 8) as usize;
            let frame = width * channels as usize;
            let sample = |s: &[u8]| -> f32 {
                match (format, bits) {
                    (3, 32) => f32::from_le_bytes(s.try_into().unwrap_or([0; 4])),
                    (_, 8) => (s[0] as f32 - 128.0) / 128.0,
                    (_, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                    (_, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
                    (_, 32) => i32::from_le_bytes(s.try_into().unwrap_or([0; 4])) as f32 / 2_147_483_648.0,
                    _ => 0.0,
                }
            };
            if !matches!((format, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
                bail!("this WAV encoding ({format}, {bits} bits) is not supported");
            }
            let mut out = vec![Vec::with_capacity(body.len() / frame.max(1)); channels as usize];
            for f in body.chunks_exact(frame) {
                for (c, s) in f.chunks_exact(width).enumerate() {
                    out[c].push(sample(s));
                }
            }
            return Ok((out, rate));
        }
        at += 8 + size + (size & 1);
    }
    bail!("the WAV file has no samples")
}

/// Linear-phase resampling with a windowed sinc (good enough for voice and music references).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let n = (x.len() as f64 * ratio).round() as usize;
    let cutoff = ratio.min(1.0);
    let half = 16.0 / cutoff;
    (0..n)
        .into_par_iter()
        .map(|i| {
            let center = i as f64 / ratio;
            let (lo, hi) =
                ((center - half).floor().max(0.0) as usize, ((center + half).ceil() as usize).min(x.len() - 1));
            let mut sum = 0.0;
            for (j, &v) in x.iter().enumerate().take(hi + 1).skip(lo) {
                let d = j as f64 - center;
                let sinc = if d.abs() < 1e-9 {
                    1.0
                } else {
                    (std::f64::consts::PI * d * cutoff).sin() / (std::f64::consts::PI * d)
                };
                let window = 0.5 + 0.5 * (std::f64::consts::PI * d / half).cos();
                if d.abs() <= half {
                    sum += v as f64 * sinc * window * if d.abs() < 1e-9 { cutoff } else { 1.0 };
                }
            }
            sum as f32
        })
        .collect()
}

/// A dense layer over f32 weights `(out, in)`, using the engine's matrix kernels.
pub struct Dense {
    weight: Vec<f32>,
    /// The weights as little-endian bytes, made the first time the GPU needs them.
    bytes: std::sync::OnceLock<Vec<u8>>,
    pub out: usize,
    pub inp: usize,
    bias: Option<Vec<f32>>,
}

impl Dense {
    pub fn new(weight: &[f32], out: usize, bias: Option<Vec<f32>>) -> Self {
        Self { weight: weight.to_vec(), bytes: std::sync::OnceLock::new(), out, inp: weight.len() / out.max(1), bias }
    }

    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let (shape, weight) = w.get(&format!("{prefix}.weight"))?;
        let bias = format!("{prefix}.bias");
        Ok(Self::new(weight, shape[0], if w.has(&bias) { Some(w.vector(&bias)?) } else { None }))
    }

    /// Rows `first..first + count` of a fused weight (and bias), as their own layer.
    pub fn rows(w: &Weights, weight: &str, bias: &str, first: usize, count: usize) -> Result<Self> {
        let (shape, all) = w.get(weight)?;
        let cols = shape[1..].iter().product::<usize>();
        let b = w.vector(bias)?;
        Ok(Self::new(&all[first * cols..(first + count) * cols], count, Some(b[first..first + count].to_vec())))
    }

    /// `x` (tokens, in) to (tokens, out).
    pub fn apply(&self, x: &[f32], tokens: usize) -> Result<Vec<f32>> {
        ensure!(x.len() == tokens * self.inp, "a dense layer got {} values instead of {tokens}x{}", x.len(), self.inp);
        // On the processor the float weights go straight into the tiled kernel; going through the quantized path
        // copied every row into a scratch buffer first. The GPU path takes them as an f32 tensor.
        let mut y = if crate::train::device::status().is_some() {
            let bytes = self.bytes.get_or_init(|| self.weight.iter().flat_map(|v| v.to_le_bytes()).collect());
            let t = crate::engine::model::Tensor {
                kind: crate::engine::gguf::GgmlType::F32,
                dimensions: vec![self.inp as u64, self.out as u64],
                bytes,
                scale: 1.0,
            };
            crate::imagegen::ops::matmul(x, tokens, &t)?
        } else {
            crate::train::gemm::dense(x, tokens, &self.weight, self.out, self.inp)
        };
        if let Some(b) = &self.bias {
            y.par_chunks_mut(self.out).for_each(|row| row.iter_mut().zip(b).for_each(|(v, b)| *v += b));
        }
        Ok(y)
    }
}

/// Layer norm over the last dimension of `width` with weight and bias.
pub fn layer_norm(x: &[f32], width: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    out.par_chunks_mut(width).for_each(|row| {
        let mean = row.iter().sum::<f32>() / width as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * inv * weight[i] + bias[i];
        }
    });
    out
}

/// Group norm with one group over a whole (C, T) signal, with per-channel weight and bias.
pub fn group_norm_one(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = x.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
    let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
    let t = x.len() / weight.len();
    let mean = mean as f32;
    x.par_chunks_mut(t)
        .enumerate()
        .for_each(|(c, row)| row.iter_mut().for_each(|v| *v = (*v - mean) * inv * weight[c] + bias[c]));
}

/// Gated linear unit over channels: the first half times the sigmoid of the second.
pub fn glu(x: &[f32], channels: usize) -> Vec<f32> {
    let t = x.len() / channels;
    let half = channels / 2;
    (0..half * t).into_par_iter().map(|i| x[i] / (1.0 + (-x[half * t + i]).exp())).collect()
}

/// In-place radix-2 FFT of `re`/`im` (length a power of two); `inverse` without the 1/n.
pub fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = 2.0 * std::f64::consts::PI / len as f64 * if inverse { 1.0 } else { -1.0 };
        let (wr, wi) = (angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                (cr, ci) = (cr * wr - ci * wi, cr * wi + ci * wr);
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod convolution_tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// The textbook loops, to check the fast paths against.
    fn direct(c: &Conv1d, x: &[f32], t: usize) -> Vec<f32> {
        let to = c.out_len(t);
        let (gi, go) = (c.inp / c.groups, c.out / c.groups);
        let mut y = vec![0.0f32; c.out * to];
        for o in 0..c.out {
            for j in 0..to {
                let mut v = c.b.as_ref().map_or(0.0, |b| b[o]);
                for i in 0..gi {
                    for kk in 0..c.k {
                        let at = (j * c.stride + kk * c.dilation) as isize - c.pad as isize;
                        if at >= 0 && (at as usize) < t {
                            v += c.w[(o * gi + i) * c.k + kk] * x[((o / go) * gi + i) * t + at as usize];
                        }
                    }
                }
                y[o * to + j] = v;
            }
        }
        y
    }

    #[test]
    fn fast_convolutions_match_the_direct_loops() {
        // (in, out, k, stride, pad, dilation, groups): unfolded, depthwise, strided and dilated cases.
        for &(inp, out, k, stride, pad, dilation, groups) in &[
            (16, 24, 7, 1, 3, 1, 1),
            (12, 12, 7, 1, 3, 1, 12),
            (8, 16, 8, 4, 2, 1, 1),
            (6, 6, 3, 2, 1, 1, 2),
            (10, 10, 3, 1, 9, 9, 1),
        ] {
            let t = 101;
            let c = Conv1d {
                w: values(out * inp / groups * k, 1),
                b: Some(values(out, 2)),
                inp,
                out,
                k,
                stride,
                pad,
                dilation,
                groups,
            };
            let x = values(inp * t, 3);
            let (fast, slow) = (c.apply(&x, t), direct(&c, &x, t));
            assert_eq!(fast.len(), slow.len());
            for (a, b) in fast.iter().zip(&slow) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b} for {:?}", (inp, out, k, stride, pad, dilation, groups));
            }
        }
    }

    #[test]
    fn transposed_convolution_matches_the_direct_loop() {
        for &(inp, out, k, stride, pad, output_pad) in &[(6, 4, 16, 8, 4, 0), (5, 3, 4, 2, 1, 1), (3, 3, 3, 1, 1, 0)] {
            let t = 37;
            let c = ConvT1d::from_parts(
                values(inp * out * k, 4),
                Some(values(out, 5)),
                inp,
                out,
                k,
                stride,
                pad,
                output_pad,
            );
            let x = values(inp * t, 6);
            let (fast, to) = c.apply(&x, t);
            let mut slow = vec![0.0f32; out * to];
            for o in 0..out {
                slow[o * to..(o + 1) * to].iter_mut().for_each(|v| *v = c.b.as_ref().unwrap()[o]);
                for i in 0..inp {
                    for j in 0..t {
                        for kk in 0..k {
                            let at = (j * stride + kk) as isize - pad as isize;
                            if at >= 0 && (at as usize) < to {
                                slow[o * to + at as usize] += c.w[(i * out + o) * k + kk] * x[i * t + j];
                            }
                        }
                    }
                }
            }
            for (a, b) in fast.iter().zip(&slow) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn dense_layer_matches_plain_products() {
        let (inp, out, tokens) = (37, 11, 5);
        let w = values(inp * out, 7);
        let d = Dense::new(&w, out, Some(values(out, 8)));
        let x = values(tokens * inp, 9);
        let y = d.apply(&x, tokens).unwrap();
        for t in 0..tokens {
            for o in 0..out {
                let want: f32 =
                    (0..inp).map(|i| x[t * inp + i] * w[o * inp + i]).sum::<f32>() + d.bias.as_ref().unwrap()[o];
                assert!((y[t * out + o] - want).abs() < 1e-4);
            }
        }
    }
}
