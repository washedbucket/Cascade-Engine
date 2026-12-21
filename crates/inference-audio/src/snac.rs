//! SNAC, the multi-scale neural audio codec Orpheus speaks in (hubertsiuzdak/snac_24khz): codes at three time scales
//! to a 24 kHz waveform, and a waveform back to codes (for a voice to clone).

use super::nn::{self, Conv1d, ConvT1d, Weights};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;

struct Residual {
    alpha1: Vec<f32>,
    conv1: Conv1d,
    alpha2: Vec<f32>,
    conv2: Conv1d,
}

impl Residual {
    fn load(w: &Weights, p: &str, dilation: usize, groups: usize) -> Result<Self> {
        Ok(Self {
            alpha1: w.vector(&format!("{p}.block.0.alpha"))?,
            conv1: Conv1d::load(w, &format!("{p}.block.1"), 1, 3 * dilation, dilation, groups)?,
            alpha2: w.vector(&format!("{p}.block.2.alpha"))?,
            conv2: Conv1d::load(w, &format!("{p}.block.3"), 1, 0, 1, 1)?,
        })
    }

    fn run(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        nn::snake(&mut h, &self.alpha1);
        let mut h = self.conv1.apply(&h, t);
        nn::snake(&mut h, &self.alpha2);
        let mut y = self.conv2.apply(&h, t);
        nn::add(&mut y, x);
        y
    }
}

struct DecoderBlock {
    alpha: Vec<f32>,
    up: ConvT1d,
    noise: Option<Conv1d>,
    units: Vec<Residual>,
}

struct Quantizer {
    stride: usize,
    in_proj: Conv1d,
    out_proj: Conv1d,
    codebook: Vec<f32>,
    dim: usize,
}

pub struct Snac {
    quantizers: Vec<Quantizer>,
    first: Vec<Conv1d>,
    blocks: Vec<DecoderBlock>,
    last_alpha: Vec<f32>,
    last: Conv1d,
    encoder: Option<Encoder>,
    pub rate: u32,
    hop: usize,
}

struct EncoderBlock {
    units: Vec<Residual>,
    alpha: Vec<f32>,
    down: Conv1d,
}

struct Encoder {
    first: Conv1d,
    blocks: Vec<EncoderBlock>,
    last: Conv1d,
}

/// The time strides of SNAC 24 kHz's three code levels (coarse to fine).
const STRIDES: [usize; 3] = [4, 2, 1];
const ENCODER_RATES: [usize; 4] = [2, 4, 8, 8];
const DECODER_RATES: [usize; 4] = [8, 8, 4, 2];

impl Snac {
    pub fn load(path: &Path) -> Result<Self> {
        let w = Weights::open(path)?;
        let w = &w;
        ensure!(w.has("decoder.model.0.bias"), "{} is not a SNAC codec", path.display());
        let quantizers = (0..STRIDES.len())
            .map(|i| -> Result<Quantizer> {
                let p = format!("quantizer.quantizers.{i}");
                let (shape, codebook) = w.get(&format!("{p}.codebook.weight"))?.clone();
                Ok(Quantizer {
                    stride: STRIDES[i],
                    in_proj: Conv1d::load(w, &format!("{p}.in_proj"), 1, 0, 1, 1)?,
                    out_proj: Conv1d::load(w, &format!("{p}.out_proj"), 1, 0, 1, 1)?,
                    dim: shape[1],
                    codebook,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let latent = quantizers[0].out_proj.out;
        let first =
            vec![Conv1d::load(w, "decoder.model.0", 1, 3, 1, latent)?, Conv1d::load(w, "decoder.model.1", 1, 0, 1, 1)?];
        let mut blocks = Vec::new();
        for (i, &stride) in DECODER_RATES.iter().enumerate() {
            let p = format!("decoder.model.{}", i + 2);
            let up = ConvT1d::load(w, &format!("{p}.block.1"), stride, stride.div_ceil(2), stride % 2)?;
            let groups = up.out;
            let has_noise = w.has(&format!("{p}.block.2.linear.parametrizations.weight.original1"))
                || w.has(&format!("{p}.block.2.linear.weight_v"))
                || w.has(&format!("{p}.block.2.linear.weight"));
            let offset = if has_noise { 3 } else { 2 };
            blocks.push(DecoderBlock {
                alpha: w.vector(&format!("{p}.block.0.alpha"))?,
                up,
                noise: if has_noise {
                    Some(Conv1d::load(w, &format!("{p}.block.2.linear"), 1, 0, 1, 1)?)
                } else {
                    None
                },
                units: [1, 3, 9]
                    .iter()
                    .enumerate()
                    .map(|(j, &d)| Residual::load(w, &format!("{p}.block.{}", offset + j), d, groups))
                    .collect::<Result<_>>()?,
            });
        }
        let n = DECODER_RATES.len() + 2;
        let encoder = if w.has("encoder.block.0.bias") {
            let mut eblocks = Vec::new();
            for (i, &stride) in ENCODER_RATES.iter().enumerate() {
                let p = format!("encoder.block.{}", i + 1);
                let down = Conv1d::load(w, &format!("{p}.block.4"), stride, stride.div_ceil(2), 1, 1)?;
                let groups = down.inp;
                eblocks.push(EncoderBlock {
                    units: [1, 3, 9]
                        .iter()
                        .enumerate()
                        .map(|(j, &d)| Residual::load(w, &format!("{p}.block.{j}"), d, groups))
                        .collect::<Result<_>>()?,
                    alpha: w.vector(&format!("{p}.block.3.alpha"))?,
                    down,
                });
            }
            let last_p = format!("encoder.block.{}", ENCODER_RATES.len() + 1);
            let dim = eblocks.last().map_or(0, |b| b.down.out);
            Some(Encoder {
                first: Conv1d::load(w, "encoder.block.0", 1, 3, 1, 1)?,
                blocks: eblocks,
                last: Conv1d::load(w, &last_p, 1, 3, 1, dim)?,
            })
        } else {
            None
        };
        Ok(Self {
            quantizers,
            first,
            blocks,
            last_alpha: w.vector(&format!("decoder.model.{n}.alpha"))?,
            last: Conv1d::load(w, &format!("decoder.model.{}", n + 1), 1, 3, 1, 1)?,
            encoder,
            rate: 24_000,
            hop: ENCODER_RATES.iter().product(),
        })
    }

    /// Codes (coarse level first; level `i` has `frames * 4 / stride` entries) to samples in -1..1. `noise` adds the
    /// codec's learned noise from that seed, as the original does; `None` leaves it out.
    pub fn decode(&self, codes: &[Vec<u32>], noise: Option<u64>) -> Result<Vec<f32>> {
        ensure!(codes.len() == self.quantizers.len(), "SNAC needs {} code levels", self.quantizers.len());
        let t = codes[0].len() * self.quantizers[0].stride;
        let latent = self.quantizers[0].out_proj.out;
        let mut z = vec![0.0f32; latent * t];
        for (q, level) in self.quantizers.iter().zip(codes) {
            ensure!(level.len() * q.stride == t, "the SNAC code levels have mismatched lengths");
            let mut picked = vec![0.0f32; q.dim * level.len()];
            for (j, &c) in level.iter().enumerate() {
                let row = q
                    .codebook
                    .get(c as usize * q.dim..(c as usize + 1) * q.dim)
                    .context("a SNAC code is outside the codebook")?;
                for d in 0..q.dim {
                    picked[d * level.len() + j] = row[d];
                }
            }
            let y = q.out_proj.apply(&picked, level.len());
            z.par_chunks_mut(t).enumerate().for_each(|(c, row)| {
                for (j, v) in row.iter_mut().enumerate() {
                    *v += y[c * level.len() + j / q.stride];
                }
            });
        }
        let mut x = self.first[0].apply(&z, t);
        x = self.first[1].apply(&x, t);
        let mut len = t;
        let mut rng = noise.map(crate::imagegen::Noise::new);
        for block in &self.blocks {
            nn::snake(&mut x, &block.alpha);
            let (y, l) = block.up.apply(&x, len);
            x = y;
            len = l;
            if let Some(linear) = &block.noise {
                let h = linear.apply(&x, len);
                if let Some(r) = rng.as_mut() {
                    let n = r.fill(len);
                    x.par_chunks_mut(len)
                        .zip(h.par_chunks(len))
                        .for_each(|(row, hr)| row.iter_mut().zip(hr).zip(&n).for_each(|((v, h), n)| *v += n * h));
                }
            }
            for unit in &block.units {
                x = unit.run(&x, len);
            }
        }
        nn::snake(&mut x, &self.last_alpha);
        let mut y = self.last.apply(&x, len);
        y.iter_mut().for_each(|v| *v = v.tanh());
        Ok(y)
    }

    /// Samples at 24 kHz to codes (coarse level first), padded to a whole number of coarse frames.
    pub fn encode(&self, audio: &[f32]) -> Result<Vec<Vec<u32>>> {
        let e = self.encoder.as_ref().context("this SNAC file has no encoder")?;
        let pad_to = self.hop * self.quantizers[0].stride;
        let mut x = audio.to_vec();
        x.resize(audio.len().div_ceil(pad_to).max(1) * pad_to, 0.0);
        let mut len = x.len();
        let mut h = e.first.apply(&x, len);
        for block in &e.blocks {
            for unit in &block.units {
                h = unit.run(&h, len);
            }
            nn::snake(&mut h, &block.alpha);
            let next = block.down.out_len(len);
            h = block.down.apply(&h, len);
            len = next;
        }
        let mut residual = e.last.apply(&h, len);
        let channels = residual.len() / len;
        let mut codes = Vec::new();
        for q in &self.quantizers {
            let tl = len / q.stride;
            let mut pooled = vec![0.0f32; channels * tl];
            for c in 0..channels {
                for j in 0..tl {
                    pooled[c * tl + j] =
                        residual[c * len + j * q.stride..c * len + (j + 1) * q.stride].iter().sum::<f32>()
                            / q.stride as f32;
                }
            }
            let e_proj = q.in_proj.apply(&pooled, tl);
            let norms: Vec<f32> = (0..q.codebook.len() / q.dim)
                .map(|k| q.codebook[k * q.dim..(k + 1) * q.dim].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12))
                .collect();
            let level: Vec<u32> = (0..tl)
                .into_par_iter()
                .map(|j| {
                    let v: Vec<f32> = (0..q.dim).map(|d| e_proj[d * tl + j]).collect();
                    let vn = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                    let mut best = (f32::NEG_INFINITY, 0u32);
                    for (k, norm) in norms.iter().enumerate() {
                        let dot: f32 =
                            v.iter().zip(&q.codebook[k * q.dim..(k + 1) * q.dim]).map(|(a, b)| a * b).sum::<f32>()
                                / (vn * norm);
                        if dot > best.0 {
                            best = (dot, k as u32);
                        }
                    }
                    best.1
                })
                .collect();
            let mut picked = vec![0.0f32; q.dim * tl];
            for (j, &c) in level.iter().enumerate() {
                for d in 0..q.dim {
                    picked[d * tl + j] = q.codebook[c as usize * q.dim + d];
                }
            }
            let y = q.out_proj.apply(&picked, tl);
            for c in 0..channels {
                for t in 0..len {
                    residual[c * len + t] -= y[c * tl + t / q.stride];
                }
            }
            codes.push(level);
        }
        Ok(codes)
    }
}
