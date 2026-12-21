//! LTX-2's decoders: the video autoencoder (latents 32x smaller on each side and 8x shorter, 128 channels), the
//! audio autoencoder (mel spectrograms, 4x shorter and 4x fewer bins, 8 channels) and the vocoders that turn the
//! mels into sound (LTX-2's HiFi-GAN at 24 kHz; LTX-2.3's anti-aliased BigVGAN plus a bandwidth extender at 48 kHz).

use super::ops::{self, Conv2d};
use super::store::View;
use crate::audiogen::nn::{Conv1d, ConvT1d};
use crate::engine::gguf::GgmlType;
use crate::engine::model::Tensor;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

/// `x / sqrt(mean over channels of x^2 + eps)` at every position of a (C, positions) map.
fn pixel_norm(x: &mut [f32], channels: usize, eps: f32) {
    let positions = x.len() / channels;
    let inv: Vec<f32> = (0..positions)
        .into_par_iter()
        .map(|p| {
            1.0 / ((0..channels).map(|c| x[c * positions + p].powi(2)).sum::<f32>() / channels as f32 + eps).sqrt()
        })
        .collect();
    x.par_chunks_mut(positions).for_each(|plane| plane.iter_mut().zip(&inv).for_each(|(v, s)| *v *= s));
}

fn silu(x: &mut [f32]) {
    ops::map(x, ops::silu);
}

/// A 3-D convolution (kernel 3 in time) run frame by frame; time is padded by repeating the first and last frames,
/// space by reflection or zeros.
struct Conv3 {
    weight: Vec<u8>,
    bias: Option<Vec<f32>>,
    inp: usize,
    out: usize,
    frames: usize,
    k: usize,
}

impl Conv3 {
    fn load(v: &View<'_>, name: &str) -> Result<Self> {
        let wn = format!("{name}.weight");
        let shape = v.shape(&wn).with_context(|| format!("the autoencoder has no {}", v.name(&wn)))?.to_vec();
        ensure!(shape.len() == 5, "{} is not a 3-D convolution", v.name(&wn));
        let (out, inp, frames, k) = (shape[0], shape[1], shape[2], shape[3]);
        let raw = v.tensor(&wn)?.to_vec()?;
        let area = k * k;
        let mut weight = Vec::with_capacity(raw.len() * 4);
        for o in 0..out {
            for t in 0..frames {
                for i in 0..inp {
                    let at = ((o * inp + i) * frames + t) * area;
                    raw[at..at + area].iter().for_each(|x| weight.extend_from_slice(&x.to_le_bytes()));
                }
            }
        }
        Ok(Self { weight, bias: v.optional(&format!("{name}.bias"))?, inp, out, frames, k })
    }

    fn run(&self, input: &[Vec<f32>], h: usize, w: usize, reflect: bool) -> Result<Vec<Vec<f32>>> {
        let pad = self.k / 2;
        let cols = self.frames * self.inp;
        let conv = Conv2d {
            weight: Tensor {
                kind: GgmlType::F32,
                dimensions: vec![(cols * self.k * self.k) as u64, self.out as u64],
                bytes: &self.weight,
                scale: 1.0,
            },
            bias: self.bias.clone(),
            inp: cols,
            out: self.out,
            k: self.k,
            stride: 1,
            pad: if reflect { [0; 4] } else { [pad; 4] },
        };
        let padded: Vec<Vec<f32>> = if reflect && pad > 0 {
            input.par_iter().map(|f| reflect_pad(f, self.inp, h, w, pad)).collect()
        } else {
            input.to_vec()
        };
        let (ph, pw) = if reflect { (h + 2 * pad, w + 2 * pad) } else { (h, w) };
        let side = (self.frames - 1) / 2;
        let n = input.len() as isize;
        let mut out = Vec::with_capacity(input.len());
        for t in 0..n {
            let window: Vec<&[f32]> = (0..self.frames as isize)
                .map(|j| padded[(t + j - side as isize).clamp(0, n - 1) as usize].as_slice())
                .collect();
            out.push(conv.apply(&window.concat(), ph, pw)?.0);
        }
        Ok(out)
    }
}

/// Reflection padding of every (h, w) plane of a (C, h, w) map.
fn reflect_pad(x: &[f32], channels: usize, h: usize, w: usize, pad: usize) -> Vec<f32> {
    let (ph, pw) = (h + 2 * pad, w + 2 * pad);
    let at = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let mut i = i;
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * (n - 1) - i;
        }
        i.clamp(0, n - 1) as usize
    };
    let mut out = vec![0.0f32; channels * ph * pw];
    out.par_chunks_mut(ph * pw).enumerate().for_each(|(c, plane)| {
        let src = &x[c * h * w..(c + 1) * h * w];
        for y in 0..ph {
            let sy = at(y as isize - pad as isize, h);
            for xx in 0..pw {
                plane[y * pw + xx] = src[sy * w + at(xx as isize - pad as isize, w)];
            }
        }
    });
    out
}

struct ResBlock {
    conv1: Conv3,
    conv2: Conv3,
}

impl ResBlock {
    fn run(&self, frames: Vec<Vec<f32>>, h: usize, w: usize, reflect: bool) -> Result<Vec<Vec<f32>>> {
        let c = self.conv1.inp;
        let mut a = frames.clone();
        a.par_iter_mut().for_each(|f| {
            pixel_norm(f, c, 1e-8);
            silu(f);
        });
        let mut a = self.conv1.run(&a, h, w, reflect)?;
        a.par_iter_mut().for_each(|f| {
            pixel_norm(f, c, 1e-8);
            silu(f);
        });
        let mut a = self.conv2.run(&a, h, w, reflect)?;
        a.iter_mut().zip(&frames).for_each(|(o, i)| ops::add(o, i));
        Ok(a)
    }
}

/// Depth to space: a convolution makes `stride` copies of `channels / multiplier` channels, which become frames and
/// pixels; the residual path rearranges the input the same way. Time grows `2t - 1` (the first frame stays one).
struct Upsample {
    conv: Conv3,
    stride: [usize; 3],
    residual: bool,
    multiplier: usize,
}

fn depth_to_space(frames: &[Vec<f32>], channels: usize, h: usize, w: usize, stride: [usize; 3]) -> Vec<Vec<f32>> {
    let [st, sh, sw] = stride;
    let prod = st * sh * sw;
    let c = channels / prod;
    let (oh, ow) = (h * sh, w * sw);
    let mut out = Vec::with_capacity(frames.len() * st);
    for f in frames {
        for it in 0..st {
            let mut frame = vec![0.0f32; c * oh * ow];
            frame.par_chunks_mut(oh * ow).enumerate().for_each(|(ch, plane)| {
                for ih in 0..sh {
                    for iw in 0..sw {
                        let src = &f[(ch * prod + (it * sh + ih) * sw + iw) * h * w..][..h * w];
                        for y in 0..h {
                            for x in 0..w {
                                plane[(y * sh + ih) * ow + x * sw + iw] = src[y * w + x];
                            }
                        }
                    }
                }
            });
            out.push(frame);
        }
    }
    out
}

impl Upsample {
    fn run(&self, frames: Vec<Vec<f32>>, h: usize, w: usize, reflect: bool) -> Result<(Vec<Vec<f32>>, usize, usize)> {
        let channels = self.conv.inp;
        let [st, sh, sw] = self.stride;
        let prod = st * sh * sw;
        let residual = self.residual.then(|| {
            let mut r = depth_to_space(&frames, channels, h, w, self.stride);
            let repeats = prod / self.multiplier;
            r.iter_mut().for_each(|f| *f = f.repeat(repeats));
            r.split_off(st - 1)
        });
        let y = self.conv.run(&frames, h, w, reflect)?;
        let mut out = depth_to_space(&y, self.conv.out, h, w, self.stride).split_off(st - 1);
        if let Some(r) = residual {
            out.iter_mut().zip(&r).for_each(|(o, r)| ops::add(o, r));
        }
        Ok((out, h * sh, w * sw))
    }
}

enum Stage {
    Res(Vec<ResBlock>),
    Up(Upsample),
}

pub fn video_decoder_present(v: &View<'_>) -> bool {
    v.has("decoder.conv_in.conv.weight") && v.has("decoder.up_blocks.0.res_blocks.0.conv1.conv.weight")
}

/// LTX-2's video decoder (not causal in time).
pub struct VideoDecoder {
    conv_in: Conv3,
    stages: Vec<Stage>,
    conv_out: Conv3,
    patch: usize,
    reflect: bool,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl VideoDecoder {
    pub fn load(v: &View<'_>) -> Result<Self> {
        let config = v.config("vae");
        let reflect =
            config.and_then(|c| c.get("spatial_padding_mode")).and_then(|m| m.as_str()).is_none_or(|m| m == "reflect");
        // The decoder's blocks in the order they run (the config lists them encoder-first).
        let residuals: Vec<bool> = config
            .and_then(|c| c.get("decoder_blocks"))
            .and_then(|b| b.as_array())
            .map(|blocks| {
                blocks
                    .iter()
                    .rev()
                    .filter(|b| b[0].as_str().is_some_and(|n| n.starts_with("compress")))
                    .map(|b| b[1].get("residual").and_then(|r| r.as_bool()).unwrap_or(false))
                    .collect()
            })
            .unwrap_or_default();
        let count = v.count("decoder.up_blocks.");
        let conv_out = Conv3::load(v, "decoder.conv_out.conv")?;
        let channels_after = |i: usize| -> Result<usize> {
            for j in i + 1..count {
                let p = format!("decoder.up_blocks.{j}");
                if let Some(s) = v.shape(&format!("{p}.res_blocks.0.conv1.conv.weight")) {
                    return Ok(s[1]);
                }
                if let Some(s) = v.shape(&format!("{p}.conv.conv.weight")) {
                    return Ok(s[1]);
                }
            }
            Ok(conv_out.inp)
        };
        let mut stages = Vec::new();
        let mut ups = 0;
        for i in 0..count {
            let p = format!("decoder.up_blocks.{i}");
            if v.has(&format!("{p}.res_blocks.0.conv1.conv.weight")) {
                let n = v.count(&format!("{p}.res_blocks."));
                let blocks = (0..n)
                    .map(|j| -> Result<ResBlock> {
                        Ok(ResBlock {
                            conv1: Conv3::load(v, &format!("{p}.res_blocks.{j}.conv1.conv"))?,
                            conv2: Conv3::load(v, &format!("{p}.res_blocks.{j}.conv2.conv"))?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    blocks.iter().all(|b| b.conv1.inp == b.conv2.out),
                    "{} changes its channel count, which this decoder does not handle",
                    v.name(&p)
                );
                stages.push(Stage::Res(blocks));
            } else if v.has(&format!("{p}.conv.conv.weight")) {
                let conv = Conv3::load(v, &format!("{p}.conv.conv"))?;
                let next = channels_after(i)?;
                ensure!(
                    next > 0 && conv.inp % next == 0 && conv.out % next == 0,
                    "cannot tell how {} upsamples",
                    v.name(&p)
                );
                let (multiplier, prod) = (conv.inp / next, conv.out / next);
                let stride = match prod {
                    2 => [2, 1, 1],
                    4 => [1, 2, 2],
                    8 => [2, 2, 2],
                    _ => bail!("{} grows the video {prod} times, which is not a known layout", v.name(&p)),
                };
                // Without a config, LTX-2's layout (three full upsamplers) has residual paths and LTX-2.3's does not.
                let residual = residuals.get(ups).copied().unwrap_or(prod == 8 && multiplier == 2);
                ups += 1;
                stages.push(Stage::Up(Upsample { conv, stride, residual, multiplier }));
            } else {
                bail!("{} is not a block this decoder knows", v.name(&p));
            }
        }
        let stats = |names: &[&str]| -> Result<Vec<f32>> {
            for n in names {
                if let Some(x) = v.optional(n)? {
                    return Ok(x);
                }
            }
            bail!("the autoencoder has no latent statistics ({})", names[0])
        };
        let patch = ((conv_out.out / 3) as f64).sqrt().round() as usize;
        Ok(Self {
            conv_in: Conv3::load(v, "decoder.conv_in.conv")?,
            stages,
            conv_out,
            patch,
            reflect,
            mean: stats(&["per_channel_statistics.mean-of-means", "latents_mean"])?,
            std: stats(&["per_channel_statistics.std-of-means", "latents_std"])?,
        })
    }

    pub fn channels(&self) -> usize {
        self.conv_in.inp
    }

    /// Normalized latents (channels, frames, h, w) to RGB frames in [-1, 1], each (3, H, W).
    pub fn decode(
        &self,
        z: &[f32],
        frames: usize,
        h: usize,
        w: usize,
        progress: impl Fn(usize, usize),
    ) -> Result<(Vec<Vec<f32>>, usize, usize)> {
        let c = self.channels();
        ensure!(z.len() == c * frames * h * w, "the latents have the wrong size for the autoencoder");
        let plane = h * w;
        let mut x: Vec<Vec<f32>> = (0..frames)
            .map(|f| {
                let mut frame = vec![0.0f32; c * plane];
                for ch in 0..c {
                    let (m, s) = (self.mean[ch], self.std[ch]);
                    frame[ch * plane..(ch + 1) * plane]
                        .iter_mut()
                        .zip(&z[(ch * frames + f) * plane..][..plane])
                        .for_each(|(o, v)| *o = v * s + m);
                }
                frame
            })
            .collect();
        let (mut h, mut w) = (h, w);
        x = self.conv_in.run(&x, h, w, self.reflect)?;
        let total = self.stages.len() + 1;
        for (i, stage) in self.stages.iter().enumerate() {
            progress(i, total);
            match stage {
                Stage::Res(blocks) => {
                    for b in blocks {
                        x = b.run(x, h, w, self.reflect)?;
                    }
                }
                Stage::Up(u) => {
                    let (y, nh, nw) = u.run(x, h, w, self.reflect)?;
                    (x, h, w) = (y, nh, nw);
                }
            }
        }
        let channels = self.conv_out.inp;
        x.par_iter_mut().for_each(|f| {
            pixel_norm(f, channels, 1e-8);
            silu(f);
        });
        let y = self.conv_out.run(&x, h, w, self.reflect)?;
        progress(total, total);
        // Unpatchify: channel c*p*p + px*p + py goes to pixel (y*p + py, x*p + px).
        let p = self.patch;
        let (oh, ow) = (h * p, w * p);
        let pictures = y
            .par_iter()
            .map(|f| {
                let mut out = vec![0.0f32; 3 * oh * ow];
                for c in 0..3 {
                    for px in 0..p {
                        for py in 0..p {
                            let src = &f[((c * p + px) * p + py) * h * w..][..h * w];
                            for yy in 0..h {
                                for xx in 0..w {
                                    out[c * oh * ow + (yy * p + py) * ow + xx * p + px] = src[yy * w + xx];
                                }
                            }
                        }
                    }
                }
                out
            })
            .collect();
        Ok((pictures, oh, ow))
    }
}

/// --- Audio -------------------------------------------------------------------------------------------------------
/// A 2-D convolution over (time, mel), causal in time: padded two rows before and none after.
struct CausalConv(Conv2d<'static>, Vec<u8>);

fn causal_conv(v: &View<'_>, name: &str) -> Result<CausalConv> {
    let wn = format!("{name}.weight");
    let shape = v.shape(&wn).with_context(|| format!("the audio autoencoder has no {}", v.name(&wn)))?.to_vec();
    ensure!(shape.len() == 4, "{} is not a 2-D convolution", v.name(&wn));
    let (out, inp, k) = (shape[0], shape[1], shape[2]);
    let bytes: Vec<u8> = v.tensor(&wn)?.to_vec()?.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tensor =
        Tensor { kind: GgmlType::F32, dimensions: vec![(inp * k * k) as u64, out as u64], bytes: &[], scale: 1.0 };
    let conv = Conv2d {
        weight: tensor,
        bias: v.optional(&format!("{name}.bias"))?,
        inp,
        out,
        k,
        stride: 1,
        pad: [k - 1, (k - 1) / 2, 0, (k - 1) - (k - 1) / 2],
    };
    Ok(CausalConv(conv, bytes))
}

impl CausalConv {
    fn apply(&self, x: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let c = &self.0;
        let conv = Conv2d {
            weight: Tensor { kind: GgmlType::F32, dimensions: c.weight.dimensions.clone(), bytes: &self.1, scale: 1.0 },
            bias: c.bias.clone(),
            inp: c.inp,
            out: c.out,
            k: c.k,
            stride: 1,
            pad: c.pad,
        };
        Ok(conv.apply(x, h, w)?.0)
    }
}

struct AudioRes {
    conv1: CausalConv,
    conv2: CausalConv,
    shortcut: Option<CausalConv>,
}

impl AudioRes {
    fn load(v: &View<'_>, p: &str) -> Result<Self> {
        let s = format!("{p}.nin_shortcut.conv");
        Ok(Self {
            conv1: causal_conv(v, &format!("{p}.conv1.conv"))?,
            conv2: causal_conv(v, &format!("{p}.conv2.conv"))?,
            shortcut: if v.has(&format!("{s}.weight")) { Some(causal_conv(v, &s)?) } else { None },
        })
    }

    fn run(&self, x: Vec<f32>, h: usize, w: usize) -> Result<Vec<f32>> {
        let mut a = x.clone();
        pixel_norm(&mut a, self.conv1.0.inp, 1e-6);
        silu(&mut a);
        let mut a = self.conv1.apply(&a, h, w)?;
        pixel_norm(&mut a, self.conv1.0.out, 1e-6);
        silu(&mut a);
        let mut a = self.conv2.apply(&a, h, w)?;
        let skip = match &self.shortcut {
            Some(s) => s.apply(&x, h, w)?,
            None => x,
        };
        ops::add(&mut a, &skip);
        Ok(a)
    }
}

pub fn audio_decoder_present(v: &View<'_>) -> bool {
    v.has("decoder.conv_in.conv.weight") && v.has("decoder.mid.block_1.conv1.conv.weight")
}

/// The audio autoencoder's decoder: latents (8, frames, 16) to a stereo mel spectrogram (2, 4*frames - 3, 64).
pub struct AudioDecoder {
    conv_in: CausalConv,
    mid: Vec<AudioRes>,
    levels: Vec<(Vec<AudioRes>, Option<CausalConv>)>,
    conv_out: CausalConv,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl AudioDecoder {
    pub fn load(v: &View<'_>) -> Result<Self> {
        let count = v.count("decoder.up.");
        let mut levels = Vec::new();
        for level in (0..count).rev() {
            let p = format!("decoder.up.{level}");
            let blocks = (0..v.count(&format!("{p}.block.")))
                .map(|j| AudioRes::load(v, &format!("{p}.block.{j}")))
                .collect::<Result<Vec<_>>>()?;
            let up = format!("{p}.upsample.conv.conv");
            levels.push((blocks, if v.has(&format!("{up}.weight")) { Some(causal_conv(v, &up)?) } else { None }));
        }
        Ok(Self {
            conv_in: causal_conv(v, "decoder.conv_in.conv")?,
            mid: vec![AudioRes::load(v, "decoder.mid.block_1")?, AudioRes::load(v, "decoder.mid.block_2")?],
            levels,
            conv_out: causal_conv(v, "decoder.conv_out.conv")?,
            mean: v.vector("per_channel_statistics.mean-of-means")?,
            std: v.vector("per_channel_statistics.std-of-means")?,
        })
    }

    pub fn latent_channels(&self) -> usize {
        self.conv_in.0.inp
    }

    /// Normalized latent tokens (frames, channels * bins) to the mel spectrogram (2, time, 64) and its time length.
    pub fn decode(&self, tokens: &[f32], frames: usize, mel_bins: usize) -> Result<(Vec<f32>, usize)> {
        let c = self.latent_channels();
        let width = tokens.len() / frames.max(1);
        ensure!(width == self.mean.len() && width.is_multiple_of(c), "the audio latents have the wrong width");
        let bins = width / c;
        // Denormalize, then (frames, c * bins) to (c, frames, bins).
        let mut x = vec![0.0f32; tokens.len()];
        for f in 0..frames {
            for j in 0..width {
                let (ch, b) = (j / bins, j % bins);
                x[(ch * frames + f) * bins + b] = tokens[f * width + j] * self.std[j] + self.mean[j];
            }
        }
        let (mut h, mut w) = (frames, bins);
        let mut x = self.conv_in.apply(&x, h, w)?;
        for b in &self.mid {
            x = b.run(x, h, w)?;
        }
        for (blocks, up) in &self.levels {
            for b in blocks {
                x = b.run(x, h, w)?;
            }
            if let Some(conv) = up {
                let ch = x.len() / (h * w);
                let mut big = vec![0.0f32; ch * 4 * h * w];
                big.par_chunks_mut(4 * h * w).enumerate().for_each(|(c, plane)| {
                    for y in 0..2 * h {
                        for xx in 0..2 * w {
                            plane[y * 2 * w + xx] = x[c * h * w + (y / 2) * w + xx / 2];
                        }
                    }
                });
                let y = conv.apply(&big, 2 * h, 2 * w)?;
                // Drop the first time row (the causal padding's echo).
                let (nh, nw) = (2 * h - 1, 2 * w);
                x = (0..ch).flat_map(|c| y[c * 2 * h * nw + nw..(c + 1) * 2 * h * nw].to_vec()).collect();
                (h, w) = (nh, nw);
            }
        }
        let ch = x.len() / (h * w);
        pixel_norm(&mut x, ch, 1e-6);
        silu(&mut x);
        let y = self.conv_out.apply(&x, h, w)?;
        let out_ch = self.conv_out.0.out;
        let time = (frames * 4).saturating_sub(3).max(1);
        let mut mel = vec![0.0f32; out_ch * time * mel_bins];
        for c in 0..out_ch {
            for t in 0..time.min(h) {
                for m in 0..mel_bins.min(w) {
                    mel[(c * time + t) * mel_bins + m] = y[(c * h + t) * w + m];
                }
            }
        }
        Ok((mel, time))
    }
}

fn conv1d(v: &View<'_>, name: &str, pad: usize, dilation: usize) -> Result<Conv1d> {
    let shape =
        v.shape(&format!("{name}.weight")).with_context(|| format!("the vocoder has no {}", v.name(name)))?.to_vec();
    ensure!(shape.len() == 3, "{} is not a 1-D convolution", v.name(name));
    Ok(Conv1d {
        w: v.vector(&format!("{name}.weight"))?,
        b: v.optional(&format!("{name}.bias"))?,
        inp: shape[1],
        out: shape[0],
        k: shape[2],
        stride: 1,
        pad,
        dilation,
        groups: 1,
    })
}

fn conv_t1d(v: &View<'_>, name: &str, stride: usize) -> Result<ConvT1d> {
    let shape =
        v.shape(&format!("{name}.weight")).with_context(|| format!("the vocoder has no {}", v.name(name)))?.to_vec();
    ensure!(shape.len() == 3, "{} is not a 1-D convolution", v.name(name));
    let k = shape[2];
    Ok(ConvT1d::from_parts(
        v.vector(&format!("{name}.weight"))?,
        v.optional(&format!("{name}.bias"))?,
        shape[0],
        shape[1],
        k,
        stride,
        (k - stride) / 2,
        0,
    ))
}

fn leaky(x: &mut [f32], slope: f32) {
    x.par_iter_mut().for_each(|v| {
        if *v < 0.0 {
            *v *= slope;
        }
    });
}

/// Depthwise filtering of every channel of (C, T) with one kernel, after replicate padding.
fn filter(x: &[f32], channels: usize, kernel: &[f32], left: usize, right: usize, stride: usize) -> Vec<f32> {
    let t = x.len() / channels;
    let k = kernel.len();
    let padded = t + left + right;
    let out_len = (padded - k) / stride + 1;
    let mut out = vec![0.0f32; channels * out_len];
    out.par_chunks_mut(out_len).enumerate().for_each(|(c, row)| {
        let src = &x[c * t..(c + 1) * t];
        let at = |i: usize| src[(i as isize - left as isize).clamp(0, t as isize - 1) as usize];
        for (j, o) in row.iter_mut().enumerate() {
            *o = (0..k).map(|kk| kernel[kk] * at(j * stride + kk)).sum();
        }
    });
    out
}

/// Depthwise transposed filtering (upsampling by `ratio`), times `ratio`, cropped.
fn upsample(
    x: &[f32],
    channels: usize,
    kernel: &[f32],
    ratio: usize,
    pad: usize,
    crop_left: usize,
    crop_right: usize,
) -> Vec<f32> {
    let t = x.len() / channels;
    let tp = t + 2 * pad;
    let k = kernel.len();
    let full = (tp - 1) * ratio + k;
    let keep = full - crop_left - crop_right;
    let mut out = vec![0.0f32; channels * keep];
    out.par_chunks_mut(keep).enumerate().for_each(|(c, row)| {
        let src = &x[c * t..(c + 1) * t];
        let mut acc = vec![0.0f32; full];
        for i in 0..tp {
            let v = src[(i as isize - pad as isize).clamp(0, t as isize - 1) as usize] * ratio as f32;
            for (kk, w) in kernel.iter().enumerate() {
                acc[i * ratio + kk] += v * w;
            }
        }
        row.copy_from_slice(&acc[crop_left..crop_left + keep]);
    });
    out
}

/// Snake with separate frequency and amplitude (both stored as logarithms): `x + sin^2(e^a x) / e^b`.
struct SnakeBeta {
    alpha: Vec<f32>,
    beta: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

impl SnakeBeta {
    fn load(v: &View<'_>, p: &str) -> Result<Self> {
        Ok(Self {
            alpha: v.vector(&format!("{p}.act.alpha"))?.iter().map(|a| a.exp()).collect(),
            beta: v.vector(&format!("{p}.act.beta"))?.iter().map(|b| 1.0 / (b.exp() + 1e-9)).collect(),
            up: v.vector(&format!("{p}.upsample.filter"))?,
            down: v.vector(&format!("{p}.downsample.lowpass.filter"))?,
        })
    }

    /// Anti-aliased: upsample 2x, Snake, downsample 2x.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let c = self.alpha.len();
        let k = self.up.len();
        let pad = k / 2 - 1;
        let mut y = upsample(x, c, &self.up, 2, pad, pad * 2 + (k - 2) / 2, pad * 2 + (k - 2).div_ceil(2));
        let t = y.len() / c;
        y.par_chunks_mut(t).enumerate().for_each(|(ch, row)| {
            let (a, b) = (self.alpha[ch], self.beta[ch]);
            row.iter_mut().for_each(|v| *v += b * (*v * a).sin().powi(2));
        });
        let kd = self.down.len();
        filter(&y, c, &self.down, kd / 2 + kd % 2 - 1, kd / 2, 2)
    }
}

enum Act {
    Leaky(f32),
    Snake(SnakeBeta),
}

impl Act {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Act::Leaky(s) => {
                let mut y = x.to_vec();
                leaky(&mut y, *s);
                y
            }
            Act::Snake(s) => s.apply(x),
        }
    }
}

struct VocoderRes {
    first: Vec<(Act, Conv1d)>,
    second: Vec<(Act, Conv1d)>,
}

/// A HiFi-GAN-style generator: a convolution in, upsampling stages each followed by the mean of three residual
/// stacks, an activation and a convolution out.
struct Generator {
    conv_pre: Conv1d,
    ups: Vec<ConvT1d>,
    res: Vec<VocoderRes>,
    act_post: Act,
    conv_post: Conv1d,
    snake: bool,
    tanh: bool,
}

impl Generator {
    fn load(v: &View<'_>, p: &str) -> Result<Self> {
        let snake = v.has(&format!("{p}resblocks.0.acts1.0.act.alpha"));
        let count = v.count(&format!("{p}ups."));
        // Upsampling factors are not stored; the kernels give them (factor = kernel - 2 * padding, padding = (k - s)/2).
        let strides: Vec<usize> = (0..count)
            .map(|i| {
                let k = v.shape(&format!("{p}ups.{i}.weight")).map_or(4, |s| s[2]);
                match k {
                    16 => 6,
                    15 | 11 => 5,
                    12 => 6,
                    8 | 4 => 2,
                    _ => k / 2,
                }
            })
            .collect();
        let ups = (0..count).map(|i| conv_t1d(v, &format!("{p}ups.{i}"), strides[i])).collect::<Result<Vec<_>>>()?;
        let per = v.count(&format!("{p}resblocks.")) / count.max(1);
        let mut res = Vec::new();
        for i in 0..count * per {
            let r = format!("{p}resblocks.{i}");
            let n = v.count(&format!("{r}.convs1."));
            let k = v.shape(&format!("{r}.convs1.0.weight")).map_or(3, |s| s[2]);
            let dilations = [1, 3, 5];
            let mut first = Vec::new();
            let mut second = Vec::new();
            for j in 0..n {
                let d = dilations.get(j).copied().unwrap_or(1);
                let act = |which: &str| -> Result<Act> {
                    if snake {
                        Ok(Act::Snake(SnakeBeta::load(v, &format!("{r}.{which}.{j}"))?))
                    } else {
                        Ok(Act::Leaky(0.1))
                    }
                };
                first.push((act("acts1")?, conv1d(v, &format!("{r}.convs1.{j}"), d * (k - 1) / 2, d)?));
                second.push((act("acts2")?, conv1d(v, &format!("{r}.convs2.{j}"), (k - 1) / 2, 1)?));
            }
            res.push(VocoderRes { first, second });
        }
        Ok(Self {
            conv_pre: conv1d(v, &format!("{p}conv_pre"), 3, 1)?,
            ups,
            res,
            act_post: if snake { Act::Snake(SnakeBeta::load(v, &format!("{p}act_post"))?) } else { Act::Leaky(0.01) },
            conv_post: conv1d(v, &format!("{p}conv_post"), 3, 1)?,
            snake,
            tanh: !snake,
        })
    }

    /// (channels, t) features to (out channels, t * total factor) samples.
    fn run(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut h = self.conv_pre.apply(x, t);
        let mut t = t;
        let per = self.res.len() / self.ups.len().max(1);
        for (i, up) in self.ups.iter().enumerate() {
            if !self.snake {
                leaky(&mut h, 0.1);
            }
            let (y, nt) = up.apply(&h, t);
            t = nt;
            let mut sum = vec![0.0f32; y.len()];
            for r in &self.res[i * per..(i + 1) * per] {
                let mut x = y.clone();
                for ((a1, c1), (a2, c2)) in r.first.iter().zip(&r.second) {
                    let xt = c1.apply(&a1.apply(&x), t);
                    let xt = c2.apply(&a2.apply(&xt), t);
                    ops::add(&mut x, &xt);
                }
                ops::add(&mut sum, &x);
            }
            let scale = 1.0 / per as f32;
            sum.par_iter_mut().for_each(|v| *v *= scale);
            h = sum;
        }
        let h = self.act_post.apply(&h);
        let mut out = self.conv_post.apply(&h, t);
        if self.tanh {
            out.par_iter_mut().for_each(|v| *v = v.tanh());
        }
        out
    }
}

/// LTX-2.3's mel analysis for the bandwidth extender: a causal STFT by convolution and a mel matrix, as logs.
struct MelStft {
    basis: Vec<f32>,
    bins: usize,
    window: usize,
    hop: usize,
    mel: Vec<f32>,
    mels: usize,
}

impl MelStft {
    fn load(v: &View<'_>, p: &str) -> Result<Self> {
        let shape = v.shape(&format!("{p}.stft_fn.forward_basis")).context("the vocoder has no STFT basis")?.to_vec();
        let mel_shape = v.shape(&format!("{p}.mel_basis")).context("the vocoder has no mel basis")?.to_vec();
        Ok(Self {
            basis: v.vector(&format!("{p}.stft_fn.forward_basis"))?,
            bins: shape[0] / 2,
            window: shape[2],
            hop: 80,
            mel: v.vector(&format!("{p}.mel_basis"))?,
            mels: mel_shape[0],
        })
    }

    /// One channel's samples to (mels, frames) log-mel.
    fn run(&self, x: &[f32]) -> (Vec<f32>, usize) {
        let left = self.window - self.hop;
        let n = x.len() + left;
        let frames = (n - self.window) / self.hop + 1;
        let sample = |i: usize| if i < left { 0.0 } else { x[i - left] };
        let mag: Vec<f32> = (0..frames * self.bins)
            .into_par_iter()
            .map(|j| {
                let (f, b) = (j / self.bins, j % self.bins);
                let (re_k, im_k) = (
                    &self.basis[b * self.window..(b + 1) * self.window],
                    &self.basis[(b + self.bins) * self.window..(b + self.bins + 1) * self.window],
                );
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for k in 0..self.window {
                    let s = sample(f * self.hop + k);
                    re += re_k[k] * s;
                    im += im_k[k] * s;
                }
                (re * re + im * im).sqrt()
            })
            .collect();
        let mut out = vec![0.0f32; self.mels * frames];
        out.par_chunks_mut(frames).enumerate().for_each(|(m, row)| {
            let w = &self.mel[m * self.bins..(m + 1) * self.bins];
            for (f, o) in row.iter_mut().enumerate() {
                let v: f32 = (0..self.bins).map(|b| w[b] * mag[f * self.bins + b]).sum();
                *o = v.max(1e-5).ln();
            }
        });
        (out, frames)
    }
}

pub fn vocoder_present(v: &View<'_>) -> bool {
    v.has("conv_pre.weight") || v.has("vocoder.conv_pre.weight")
}

/// Mel spectrograms to stereo sound.
pub struct Vocoder {
    main: Generator,
    bwe: Option<(Generator, MelStft)>,
    pub rate: u32,
}

impl Vocoder {
    pub fn load(v: &View<'_>) -> Result<Self> {
        if v.has("vocoder.conv_pre.weight") {
            let main = Generator::load(v, "vocoder.")?;
            let bwe = Generator::load(v, "bwe_generator.")?;
            Ok(Self { main, bwe: Some((bwe, MelStft::load(v, "mel_stft")?)), rate: 48000 })
        } else {
            Ok(Self { main: Generator::load(v, "")?, bwe: None, rate: 24000 })
        }
    }

    /// The decoder's (channels, time, bins) mel to one list of samples per channel.
    pub fn run(&self, mel: &[f32], channels: usize, time: usize, bins: usize) -> Result<Vec<Vec<f32>>> {
        // (c, t, m) to (c * m, t).
        let mut x = vec![0.0f32; mel.len()];
        for c in 0..channels {
            for t in 0..time {
                for m in 0..bins {
                    x[(c * bins + m) * time + t] = mel[(c * time + t) * bins + m];
                }
            }
        }
        let wave = self.main.run(&x, time);
        let samples = wave.len() / channels;
        let Some((bwe, stft)) = &self.bwe else {
            return Ok(wave.chunks(samples).map(<[f32]>::to_vec).collect());
        };
        // LTX-2.3: 16 kHz from the main generator, a residual from the extender on its mels, plus a 3x resampling.
        let hop = stft.hop;
        let padded = samples.div_ceil(hop) * hop;
        let mut mels = Vec::new();
        let mut frames = 0;
        for c in 0..channels {
            let mut ch = wave[c * samples..(c + 1) * samples].to_vec();
            ch.resize(padded, 0.0);
            let (m, f) = stft.run(&ch);
            frames = f;
            mels.push(m);
        }
        // (c, mels, frames) is already the (c * mels, frames) layout the extender reads.
        let residual = bwe.run(&mels.concat(), frames);
        let ratio = 3;
        let (kernel, width) = hann_kernel(ratio);
        let mut src = Vec::with_capacity(channels * padded);
        for c in 0..channels {
            src.extend_from_slice(&wave[c * samples..(c + 1) * samples]);
            src.extend(std::iter::repeat_n(0.0, padded - samples));
        }
        let skip = upsample(&src, channels, &kernel, ratio, width, 2 * width * ratio, kernel.len() - ratio);
        let rlen = residual.len() / channels;
        let slen = skip.len() / channels;
        let keep = (samples * ratio).min(rlen).min(slen);
        Ok((0..channels)
            .map(|c| (0..keep).map(|i| (residual[c * rlen + i] + skip[c * slen + i]).clamp(-1.0, 1.0)).collect())
            .collect())
    }
}

/// The windowed-sinc kernel of torchaudio-style resampling by an integer ratio, and its half width in input samples.
fn hann_kernel(ratio: usize) -> (Vec<f32>, usize) {
    let rolloff = 0.99f64;
    let lowpass = 6.0f64;
    let width = (lowpass / rolloff).ceil() as usize;
    let size = 2 * width * ratio + 1;
    let kernel = (0..size)
        .map(|i| {
            let t = (i as f64 / ratio as f64 - width as f64) * rolloff;
            let clamped = t.clamp(-lowpass, lowpass);
            let window = (clamped * std::f64::consts::PI / lowpass / 2.0).cos().powi(2);
            let sinc = if t == 0.0 { 1.0 } else { (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t) };
            (sinc * window * rolloff / ratio as f64) as f32
        })
        .collect();
    (kernel, width)
}
