//! Wan 2.1 and Wan 2.2 video models: text to video (T2V), video from a first (and last) picture (I2V, FLF2V, Wan 2.2
//! I2V A14B) and Wan 2.2 TI2V 5B, with the causal 3-D autoencoders of Wan 2.1 and 2.2. Read from the original tensor
//! names (Wan-AI, ComfyUI and city96 GGUF files use them). Videos are channel-major (C, F, H, W) like PyTorch.

use super::flux::{apply_rope, rope};
use super::ops::{self, Conv2d, LayerNorm, Linear, attention};
use super::store::View;
use crate::engine::gguf::GgmlType;
use crate::engine::model::Tensor;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

/// The Wan 2.1 autoencoder's latent statistics: latents are `(z - mean) / std`.
pub const LATENT_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922,
    -0.9497, 0.2503, -0.2921,
];
pub const LATENT_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253,
    2.8251, 1.9160,
];

pub fn present(v: &View<'_>) -> bool {
    v.has("patch_embedding.weight") && v.has("blocks.0.self_attn.q.weight") && v.has("text_embedding.0.weight")
}

struct Attn<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    norm_q: Option<Vec<f32>>,
    norm_k: Option<Vec<f32>>,
    /// Wan 2.1 I2V: keys and values for the picture's CLIP tokens, attended to beside the text.
    k_img: Option<Linear<'a>>,
    v_img: Option<Linear<'a>>,
    norm_k_img: Option<Vec<f32>>,
}

impl<'a> Attn<'a> {
    fn load(v: &View<'a>, p: &str) -> Result<Self> {
        let lin = |n: &str| Linear::load(v, &format!("{p}.{n}"));
        let has = |n: &str| v.has(&format!("{p}.{n}.weight"));
        Ok(Self {
            q: lin("q")?,
            k: lin("k")?,
            v: lin("v")?,
            o: lin("o")?,
            norm_q: v.optional(&format!("{p}.norm_q.weight"))?,
            norm_k: v.optional(&format!("{p}.norm_k.weight"))?,
            k_img: if has("k_img") { Some(lin("k_img")?) } else { None },
            v_img: if has("v_img") { Some(lin("v_img")?) } else { None },
            norm_k_img: v.optional(&format!("{p}.norm_k_img.weight"))?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        x: &[f32],
        n: usize,
        source: &[f32],
        m: usize,
        heads: usize,
        pe: Option<&[(f32, f32)]>,
        image: Option<(&[f32], usize)>,
    ) -> Result<Vec<f32>> {
        let mut q = self.q.apply(x, n)?;
        let mut k = self.k.apply(source, m)?;
        let v = self.v.apply(source, m)?;
        if let Some(w) = &self.norm_q {
            ops::rms(&mut q, w, 1e-6);
        }
        if let Some(w) = &self.norm_k {
            ops::rms(&mut k, w, 1e-6);
        }
        if let Some(pe) = pe {
            let dim = q.len() / n / heads;
            apply_rope(&mut q, n, heads, dim, pe);
            apply_rope(&mut k, m, heads, dim, pe);
        }
        let mut out = attention(&q, n, &k, &v, m, heads, false, None);
        if let (Some((tokens, count)), Some(k_img), Some(v_img)) = (image, &self.k_img, &self.v_img) {
            let mut ki = k_img.apply(tokens, count)?;
            if let Some(w) = &self.norm_k_img {
                ops::rms(&mut ki, w, 1e-6);
            }
            let vi = v_img.apply(tokens, count)?;
            ops::add(&mut out, &attention(&q, n, &ki, &vi, count, heads, false, None));
        }
        self.o.apply(&out, n)
    }
}

struct Block<'a> {
    modulation: Vec<f32>,
    self_attn: Attn<'a>,
    cross_attn: Attn<'a>,
    cross_norm: Option<LayerNorm>,
    ffn_in: Linear<'a>,
    ffn_out: Linear<'a>,
}

/// Wan 2.1 I2V/FLF2V: CLIP picture tokens to the model's width.
struct ImageProjection<'a> {
    position: Option<Vec<f32>>,
    norm_in: LayerNorm,
    up: Linear<'a>,
    down: Linear<'a>,
    norm_out: LayerNorm,
}

pub struct Wan<'a> {
    patch: Linear<'a>,
    patch_size: [usize; 3],
    /// 16 for text to video, 36 with a picture's mask and latents beside the noise (I2V), 48 for Wan 2.2 TI2V 5B.
    pub in_channels: usize,
    out_channels: usize,
    text_in: Linear<'a>,
    text_out: Linear<'a>,
    time_in: Linear<'a>,
    time_out: Linear<'a>,
    time_projection: Linear<'a>,
    blocks: Vec<Block<'a>>,
    head_modulation: Vec<f32>,
    head: Linear<'a>,
    image: Option<ImageProjection<'a>>,
    dim: usize,
    pub heads: usize,
    pub text_width: usize,
}

/// The time step of every token: one for all, or one per token (Wan 2.2 TI2V keeps its first frame at 0).
pub enum Steps<'s> {
    All(f32),
    PerToken(&'s [f32]),
}

/// Layer norm, then `x * (1 + scale) + shift` with each token's own modulation row.
fn modulate_by(x: &[f32], dim: usize, which: &[usize], mods: &[Vec<f32>], shift: usize, scale: usize) -> Vec<f32> {
    let mut out = LayerNorm::plain(1e-6).apply(x, dim);
    out.par_chunks_mut(dim).zip(which.par_iter()).for_each(|(row, &k)| {
        let m = &mods[k];
        for i in 0..dim {
            row[i] = row[i] * (1.0 + m[scale * dim + i]) + m[shift * dim + i];
        }
    });
    out
}

fn add_gated_by(x: &mut [f32], dim: usize, which: &[usize], mods: &[Vec<f32>], gate: usize, value: &[f32]) {
    x.par_chunks_mut(dim).zip(value.par_chunks(dim)).zip(which.par_iter()).for_each(|((row, v), &k)| {
        let g = &mods[k][gate * dim..(gate + 1) * dim];
        for i in 0..dim {
            row[i] += g[i] * v[i];
        }
    });
}

impl<'a> Wan<'a> {
    pub fn load(v: &View<'a>) -> Result<Self> {
        let shape = v.shape("patch_embedding.weight").context("the Wan model has no patch embedding")?.to_vec();
        ensure!(shape.len() == 5, "the Wan patch embedding is not a 3-D convolution");
        let (dim, in_channels) = (shape[0], shape[1]);
        ensure!(
            matches!(in_channels, 16 | 36 | 48),
            "this Wan model reads {in_channels} channels; Cascade runs Wan 2.1 and 2.2 T2V, I2V, FLF2V and TI2V models"
        );
        let lin = |n: &str| Linear::load(v, n);
        let count = v.count("blocks.");
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            let p = format!("blocks.{i}");
            blocks.push(Block {
                modulation: v.vector(&format!("{p}.modulation"))?,
                self_attn: Attn::load(v, &format!("{p}.self_attn"))?,
                cross_attn: Attn::load(v, &format!("{p}.cross_attn"))?,
                cross_norm: if v.has(&format!("{p}.norm3.weight")) {
                    Some(LayerNorm::load(v, &format!("{p}.norm3"), 1e-6)?)
                } else {
                    None
                },
                ffn_in: lin(&format!("{p}.ffn.0"))?,
                ffn_out: lin(&format!("{p}.ffn.2"))?,
            });
        }
        let image = if v.has("img_emb.proj.0.weight") {
            Some(ImageProjection {
                position: v.optional("img_emb.emb_pos")?,
                norm_in: LayerNorm::load(v, "img_emb.proj.0", 1e-5)?,
                up: lin("img_emb.proj.1")?,
                down: lin("img_emb.proj.3")?,
                norm_out: LayerNorm::load(v, "img_emb.proj.4", 1e-5)?,
            })
        } else {
            None
        };
        let head = lin("head.head")?;
        let patch_size = [shape[2], shape[3], shape[4]];
        let text_in = lin("text_embedding.0")?;
        Ok(Self {
            patch: lin("patch_embedding")?,
            patch_size,
            in_channels,
            out_channels: head.out() / patch_size.iter().product::<usize>(),
            text_width: text_in.inp(),
            text_in,
            text_out: lin("text_embedding.2")?,
            time_in: lin("time_embedding.0")?,
            time_out: lin("time_embedding.2")?,
            time_projection: lin("time_projection.1")?,
            blocks,
            head_modulation: v.vector("head.modulation")?,
            head,
            image,
            dim,
            heads: (dim / 128).max(1),
        })
    }

    /// Spatial and temporal size multiples the latent video must have.
    pub fn patch_size(&self) -> [usize; 3] {
        self.patch_size
    }

    /// The latent channels it predicts (16 for Wan 2.1 and 2.2 A14B, 48 for TI2V 5B).
    pub fn latent_channels(&self) -> usize {
        self.out_channels
    }

    /// Whether it reads a picture through CLIP (Wan 2.1 I2V and FLF2V).
    pub fn reads_clip(&self) -> bool {
        self.image.is_some()
    }

    /// CLIP picture tokens (`count` of them, 1280 wide; two pictures for FLF2V) to the model's width.
    pub fn project_image(&self, tokens: &[f32], count: usize) -> Result<Vec<f32>> {
        let p = self.image.as_ref().context("this Wan model does not read pictures through CLIP")?;
        let width = p.up.inp();
        let mut x = tokens.to_vec();
        if let Some(pos) = &p.position {
            ensure!(pos.len() == x.len(), "this model expects {} picture tokens, not {count}", pos.len() / width);
            ops::add(&mut x, pos);
        }
        let mut h = p.up.apply(&p.norm_in.apply(&x, width), count)?;
        ops::map(&mut h, ops::gelu);
        Ok(p.norm_out.apply(&p.down.apply(&h, count)?, self.dim))
    }

    /// The flow velocity for latents `x` (C, F, H, W) at time step(s) `t` (0..1000), given the text (`length`, text
    /// width) and, for Wan 2.1 I2V, the projected picture tokens.
    pub fn forward(
        &self,
        x: &[f32],
        (f, h, w): (usize, usize, usize),
        t: Steps<'_>,
        context: &[f32],
        length: usize,
        image: Option<(&[f32], usize)>,
    ) -> Result<Vec<f32>> {
        let [pt, ph, pw] = self.patch_size;
        let (gf, gh, gw) = (f / pt, h / ph, w / pw);
        let n = gf * gh * gw;
        let c = self.in_channels;
        ensure!(x.len() == c * f * h * w, "the Wan model got a latent video of the wrong size");
        let cols = c * pt * ph * pw;
        let mut tokens = vec![0.0f32; n * cols];
        tokens.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
            let (a, b, d) = (i / (gh * gw), (i / gw) % gh, i % gw);
            let mut j = 0;
            for ch in 0..c {
                for p in 0..pt {
                    for q in 0..ph {
                        for r in 0..pw {
                            row[j] = x[((ch * f + a * pt + p) * h + b * ph + q) * w + d * pw + r];
                            j += 1;
                        }
                    }
                }
            }
        });
        let dim = self.dim;
        let mut xs = self.patch.apply(&tokens, n)?;
        // Each distinct time step gets its embedding once; tokens point at theirs.
        let (values, which): (Vec<f32>, Vec<usize>) = match t {
            Steps::All(t) => (vec![t], vec![0; n]),
            Steps::PerToken(ts) => {
                ensure!(ts.len() == n, "{} time steps for {n} tokens", ts.len());
                let mut values: Vec<f32> = Vec::new();
                let which = ts
                    .iter()
                    .map(|t| {
                        values.iter().position(|v| v == t).unwrap_or_else(|| {
                            values.push(*t);
                            values.len() - 1
                        })
                    })
                    .collect();
                (values, which)
            }
        };
        let mut embeds = Vec::with_capacity(values.len());
        let mut projected = Vec::with_capacity(values.len());
        for t in &values {
            let mut e = self.time_in.vec(&ops::timestep_embedding(*t, self.time_in.inp(), 10000.0))?;
            ops::map(&mut e, ops::silu);
            let e = self.time_out.vec(&e)?;
            let mut active = e.clone();
            ops::map(&mut active, ops::silu);
            projected.push(self.time_projection.vec(&active)?);
            embeds.push(e);
        }
        let mut text = self.text_in.apply(context, length)?;
        ops::map(&mut text, ops::gelu_tanh);
        let text = self.text_out.apply(&text, length)?;
        let head_dim = dim / self.heads;
        let axes = [head_dim - 4 * (head_dim / 6), 2 * (head_dim / 6), 2 * (head_dim / 6)];
        let ids: Vec<[f32; 3]> =
            (0..n).map(|i| [(i / (gh * gw)) as f32, ((i / gw) % gh) as f32, (i % gw) as f32]).collect();
        let pe = rope(&ids, axes);
        for block in &self.blocks {
            let mods: Vec<Vec<f32>> =
                projected.iter().map(|e6| block.modulation.iter().zip(e6).map(|(a, b)| a + b).collect()).collect();
            let normed = modulate_by(&xs, dim, &which, &mods, 0, 1);
            let a = block.self_attn.run(&normed, n, &normed, n, self.heads, Some(&pe), None)?;
            add_gated_by(&mut xs, dim, &which, &mods, 2, &a);
            let normed = match &block.cross_norm {
                Some(norm) => norm.apply(&xs, dim),
                None => xs.clone(),
            };
            let a = block.cross_attn.run(&normed, n, &text, length, self.heads, None, image)?;
            ops::add(&mut xs, &a);
            let normed = modulate_by(&xs, dim, &which, &mods, 3, 4);
            let mut hidden = block.ffn_in.apply(&normed, n)?;
            ops::map(&mut hidden, ops::gelu_tanh);
            add_gated_by(&mut xs, dim, &which, &mods, 5, &block.ffn_out.apply(&hidden, n)?);
        }
        let mods: Vec<Vec<f32>> = embeds
            .iter()
            .map(|e| self.head_modulation.iter().zip(e.iter().chain(e)).map(|(a, b)| a + b).collect())
            .collect();
        let y = self.head.apply(&modulate_by(&xs, dim, &which, &mods, 0, 1), n)?;
        let oc = self.out_channels;
        let per = oc * pt * ph * pw;
        let mut out = vec![0.0f32; oc * f * h * w];
        for i in 0..n {
            let (a, b, d) = (i / (gh * gw), (i / gw) % gh, i % gw);
            let row = &y[i * per..(i + 1) * per];
            for p in 0..pt {
                for q in 0..ph {
                    for r in 0..pw {
                        for ch in 0..oc {
                            out[((ch * f + a * pt + p) * h + b * ph + q) * w + d * pw + r] =
                                row[((p * ph + q) * pw + r) * oc + ch];
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// A causal 3-D convolution, run a few frames at a time: it remembers the frames it needs from the previous call.
struct Conv3 {
    weight: Vec<u8>,
    bias: Option<Vec<f32>>,
    inp: usize,
    out: usize,
    frames: usize,
    k: usize,
    stride: usize,
    /// Top, left, bottom, right.
    pad: [usize; 4],
    past: Vec<Vec<f32>>,
}

impl Conv3 {
    fn load(v: &View<'_>, name: &str) -> Result<Self> {
        let wn = format!("{name}.weight");
        let shape = v.shape(&wn).with_context(|| format!("the autoencoder has no {}", v.name(&wn)))?.to_vec();
        let (out, inp, frames, k) = match shape.len() {
            5 => (shape[0], shape[1], shape[2], shape[3]),
            4 => (shape[0], shape[1], 1, shape[2]),
            _ => bail!("{} is not a convolution", v.name(&wn)),
        };
        let raw = v.tensor(&wn)?.to_vec()?;
        // (out, in, frames, k, k) to (out, frames, in, k, k): the frames become extra input channels.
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
        Ok(Self {
            weight,
            bias: v.optional(&format!("{name}.bias"))?,
            inp,
            out,
            frames,
            k,
            stride: 1,
            pad: [k / 2; 4],
            past: Vec::new(),
        })
    }

    /// A stride-2 convolution padded on the bottom and right only (the autoencoder's spatial downsampling).
    fn halving(mut self) -> Self {
        self.stride = 2;
        self.pad = [0, 0, 1, 1];
        self
    }

    fn conv(&self) -> Conv2d<'_> {
        let cols = self.frames * self.inp;
        Conv2d {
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
            stride: self.stride,
            pad: self.pad,
        }
    }

    fn out_size(&self, h: usize, w: usize) -> (usize, usize) {
        (
            (h + self.pad[0] + self.pad[2] - self.k) / self.stride + 1,
            (w + self.pad[1] + self.pad[3] - self.k) / self.stride + 1,
        )
    }

    /// One output frame from exactly `frames` input frames.
    fn window(&self, input: &[&[f32]], h: usize, w: usize) -> Result<Vec<f32>> {
        Ok(self.conv().apply(&input.concat(), h, w)?.0)
    }

    fn run(&mut self, input: &[Vec<f32>], h: usize, w: usize) -> Result<Vec<Vec<f32>>> {
        let conv = self.conv();
        let keep = self.frames - 1;
        let zero = vec![0.0f32; self.inp * h * w];
        let mut history: Vec<&[f32]> = (0..keep.saturating_sub(self.past.len())).map(|_| zero.as_slice()).collect();
        history.extend(self.past.iter().map(|f| f.as_slice()));
        history.extend(input.iter().map(|f| f.as_slice()));
        let mut out = Vec::with_capacity(input.len());
        for t in 0..input.len() {
            out.push(conv.apply(&history[t..t + self.frames].concat(), h, w)?.0);
        }
        let start = history.len().saturating_sub(keep);
        self.past = history[start..].iter().map(|f| f.to_vec()).collect();
        Ok(out)
    }
}

/// A few consecutive frames, each (channels, h, w).
struct Chunk {
    frames: Vec<Vec<f32>>,
    c: usize,
    h: usize,
    w: usize,
}

/// RMS normalization over the channels of a (C, H, W) frame, then SiLU when asked.
fn channel_rms(x: &mut [f32], gamma: &[f32], silu: bool) {
    let c = gamma.len();
    let positions = x.len() / c;
    let scale = (c as f32).sqrt();
    let norms: Vec<f32> = (0..positions)
        .into_par_iter()
        .map(|p| (0..c).map(|ch| x[ch * positions + p].powi(2)).sum::<f32>().sqrt().max(1e-12))
        .collect();
    x.par_chunks_mut(positions).enumerate().for_each(|(ch, plane)| {
        for (v, n) in plane.iter_mut().zip(&norms) {
            *v = *v / n * scale * gamma[ch];
            if silu {
                *v = ops::silu(*v);
            }
        }
    });
}

struct Residual {
    norm1: Vec<f32>,
    conv1: Conv3,
    norm2: Vec<f32>,
    conv2: Conv3,
    shortcut: Option<Conv3>,
}

impl Residual {
    fn load(v: &View<'_>, p: &str) -> Result<Self> {
        Ok(Self {
            norm1: v.vector(&format!("{p}.residual.0.gamma"))?,
            conv1: Conv3::load(v, &format!("{p}.residual.2"))?,
            norm2: v.vector(&format!("{p}.residual.3.gamma"))?,
            conv2: Conv3::load(v, &format!("{p}.residual.6"))?,
            shortcut: if v.has(&format!("{p}.shortcut.weight")) {
                Some(Conv3::load(v, &format!("{p}.shortcut"))?)
            } else {
                None
            },
        })
    }

    fn run(&mut self, x: Chunk) -> Result<Chunk> {
        let (h, w) = (x.h, x.w);
        let skip = match &mut self.shortcut {
            Some(s) => s.run(&x.frames, h, w)?,
            None => x.frames.clone(),
        };
        let mut a = x.frames;
        a.iter_mut().for_each(|f| channel_rms(f, &self.norm1, true));
        let mut a = self.conv1.run(&a, h, w)?;
        a.iter_mut().for_each(|f| channel_rms(f, &self.norm2, true));
        let mut a = self.conv2.run(&a, h, w)?;
        a.iter_mut().zip(&skip).for_each(|(f, s)| ops::add(f, s));
        Ok(Chunk { frames: a, c: self.conv2.out, h, w })
    }
}

/// Single-head attention over each frame's positions.
struct FrameAttention {
    norm: Vec<f32>,
    qkv: Conv3,
    proj: Conv3,
}

impl FrameAttention {
    fn load(v: &View<'_>, p: &str) -> Result<Self> {
        Ok(Self {
            norm: v.vector(&format!("{p}.norm.gamma"))?,
            qkv: Conv3::load(v, &format!("{p}.to_qkv"))?,
            proj: Conv3::load(v, &format!("{p}.proj"))?,
        })
    }

    fn run(&mut self, x: Chunk) -> Result<Chunk> {
        let (c, h, w) = (x.c, x.h, x.w);
        let n = h * w;
        let mut out = Vec::with_capacity(x.frames.len());
        for frame in x.frames {
            let mut a = frame.clone();
            channel_rms(&mut a, &self.norm, false);
            let qkv = ops::to_tokens(&self.qkv.run(&[a], h, w)?.remove(0), 3 * c);
            let part = |i: usize| ops::columns(&qkv, 3 * c, i * c, c);
            let o = ops::to_channels(&attention(&part(0), n, &part(1), &part(2), n, 1, false, None), c);
            let mut o = self.proj.run(&[o], h, w)?.remove(0);
            ops::add(&mut o, &frame);
            out.push(o);
        }
        Ok(Chunk { frames: out, c, h, w })
    }
}

/// Doubles the size (and, after the first chunk, the frame count when it has a time convolution).
struct Upsample {
    conv: Conv3,
    time: Option<Conv3>,
    started: bool,
}

impl Upsample {
    fn run(&mut self, x: Chunk) -> Result<Chunk> {
        let (c, h, w) = (x.c, x.h, x.w);
        let frames = match &mut self.time {
            Some(time) if self.started => {
                let mut doubled = Vec::with_capacity(x.frames.len() * 2);
                for f in time.run(&x.frames, h, w)? {
                    doubled.push(f[..c * h * w].to_vec());
                    doubled.push(f[c * h * w..].to_vec());
                }
                doubled
            }
            _ => x.frames,
        };
        self.started = true;
        let frames = frames
            .into_iter()
            .map(|f| Ok(self.conv.run(&[ops::upsample2(&f, c, h, w)], h * 2, w * 2)?.remove(0)))
            .collect::<Result<_>>()?;
        Ok(Chunk { frames, c: self.conv.out, h: h * 2, w: w * 2 })
    }
}

/// Halves the size and, after the first chunk, the frame count when it has a time convolution.
struct Downsample {
    conv: Conv3,
    time: Option<Conv3>,
    last: Option<Vec<f32>>,
}

impl Downsample {
    fn run(&mut self, x: Chunk) -> Result<Chunk> {
        let (oh, ow) = self.conv.out_size(x.h, x.w);
        let frames: Vec<Vec<f32>> = x.frames.iter().map(|f| self.conv.window(&[f], x.h, x.w)).collect::<Result<_>>()?;
        let frames = match &self.time {
            Some(time) => {
                let previous = self.last.replace(frames.last().cloned().unwrap_or_default());
                match previous {
                    None => frames,
                    Some(prev) => {
                        let mut all: Vec<&[f32]> = vec![prev.as_slice()];
                        all.extend(frames.iter().map(|f| f.as_slice()));
                        (0..)
                            .step_by(2)
                            .take_while(|t| t + 3 <= all.len())
                            .map(|t| time.window(&all[t..t + 3], oh, ow))
                            .collect::<Result<_>>()?
                    }
                }
            }
            None => frames,
        };
        Ok(Chunk { frames, c: self.conv.out, h: oh, w: ow })
    }
}

/// Wan 2.2: channels repeated and spread over space (and time) as the shortcut of an upsampling block.
struct DupUp {
    out: usize,
    ft: usize,
    fs: usize,
}

impl DupUp {
    fn run(&self, x: &Chunk, first: bool) -> Chunk {
        let (inp, h, w, ft, fs) = (x.c, x.h, x.w, self.ft, self.fs);
        let repeats = self.out * ft * fs * fs / inp;
        let (oh, ow) = (h * fs, w * fs);
        let mut frames = Vec::with_capacity(x.frames.len() * ft);
        for f in &x.frames {
            for a in 0..ft {
                let mut o = vec![0.0f32; self.out * oh * ow];
                o.par_chunks_mut(oh * ow).enumerate().for_each(|(ch, plane)| {
                    for y in 0..oh {
                        for xx in 0..ow {
                            let e = ((ch * ft + a) * fs + y % fs) * fs + xx % fs;
                            plane[y * ow + xx] = f[(e / repeats) * h * w + (y / fs) * w + xx / fs];
                        }
                    }
                });
                frames.push(o);
            }
        }
        if first {
            frames.drain(..ft - 1);
        }
        Chunk { frames, c: self.out, h: oh, w: ow }
    }
}

/// Wan 2.2: space (and time) folded into channels and averaged as the shortcut of a downsampling block.
struct AvgDown {
    out: usize,
    ft: usize,
    fs: usize,
}

impl AvgDown {
    fn run(&self, x: &Chunk) -> Chunk {
        let (inp, h, w, ft, fs) = (x.c, x.h, x.w, self.ft, self.fs);
        let group = inp * ft * fs * fs / self.out;
        let (oh, ow) = (h / fs, w / fs);
        let zero = vec![0.0f32; inp * h * w];
        let pad = (ft - x.frames.len() % ft) % ft;
        let all: Vec<&[f32]> = (0..pad).map(|_| zero.as_slice()).chain(x.frames.iter().map(|f| f.as_slice())).collect();
        let frames = all
            .chunks(ft)
            .map(|group_frames| {
                let mut o = vec![0.0f32; self.out * oh * ow];
                o.par_chunks_mut(oh * ow).enumerate().for_each(|(ch, plane)| {
                    for y in 0..oh {
                        for xx in 0..ow {
                            let mut sum = 0.0;
                            for e in ch * group..(ch + 1) * group {
                                let (rest, d) = (e / fs, e % fs);
                                let (rest, b) = (rest / fs, rest % fs);
                                let (c, a) = (rest / ft, rest % ft);
                                sum += group_frames[a][c * h * w + (y * fs + b) * w + xx * fs + d];
                            }
                            plane[y * ow + xx] = sum / group as f32;
                        }
                    }
                });
                o
            })
            .collect();
        Chunk { frames, c: self.out, h: oh, w: ow }
    }
}

enum Stage {
    Residual(Residual),
    Attention(FrameAttention),
    Up(Upsample),
    Down(Downsample),
    UpBlock(Vec<Stage>, Option<DupUp>),
    DownBlock(Vec<Stage>, AvgDown),
}

impl Stage {
    fn run(&mut self, x: Chunk, first: bool) -> Result<Chunk> {
        Ok(match self {
            Stage::Residual(r) => r.run(x)?,
            Stage::Attention(a) => a.run(x)?,
            Stage::Up(u) => u.run(x)?,
            Stage::Down(d) => d.run(x)?,
            Stage::UpBlock(inner, dup) => {
                let shortcut = dup.as_ref().map(|d| d.run(&x, first));
                let mut y = x;
                for s in inner.iter_mut() {
                    y = s.run(y, first)?;
                }
                if let Some(s) = shortcut {
                    y.frames.iter_mut().zip(&s.frames).for_each(|(a, b)| ops::add(a, b));
                }
                y
            }
            Stage::DownBlock(inner, avg) => {
                let shortcut = avg.run(&x);
                let mut y = x;
                for s in inner.iter_mut() {
                    y = s.run(y, first)?;
                }
                y.frames.iter_mut().zip(&shortcut.frames).for_each(|(a, b)| ops::add(a, b));
                y
            }
        })
    }

    fn channels_in(&self) -> usize {
        match self {
            Stage::Residual(r) => r.norm1.len(),
            Stage::Attention(a) => a.norm.len(),
            Stage::Up(u) => u.conv.inp,
            Stage::Down(d) => d.conv.inp,
            Stage::UpBlock(inner, _) | Stage::DownBlock(inner, _) => inner.first().map_or(0, Stage::channels_in),
        }
    }

    fn channels_out(&self) -> usize {
        match self {
            Stage::Residual(r) => r.conv2.out,
            Stage::Attention(a) => a.norm.len(),
            Stage::Up(u) => u.conv.out,
            Stage::Down(d) => d.conv.out,
            Stage::UpBlock(inner, _) | Stage::DownBlock(inner, _) => inner.last().map_or(0, Stage::channels_out),
        }
    }
}

/// The numbered stages under `prefix` (`decoder.upsamples` or `encoder.downsamples`), Wan 2.1's flat list or
/// Wan 2.2's blocks with their own numbered stages and a parameter-free shortcut.
fn stages(v: &View<'_>, prefix: &str, up: bool) -> Result<Vec<Stage>> {
    let mut out = Vec::new();
    for i in 0..v.count(&format!("{prefix}.")) {
        let p = format!("{prefix}.{i}");
        let nested = format!("{p}.{}", if up { "upsamples" } else { "downsamples" });
        if v.count(&format!("{nested}.")) > 0 {
            let inner = stages(v, &nested, up)?;
            let temporal = inner.iter().any(|s| {
                matches!(s, Stage::Up(Upsample { time: Some(_), .. }) | Stage::Down(Downsample { time: Some(_), .. }))
            });
            let resampled = inner.iter().any(|s| matches!(s, Stage::Up(_) | Stage::Down(_)));
            let (cin, cout) =
                (inner.first().map_or(0, Stage::channels_in), inner.last().map_or(0, Stage::channels_out));
            let ft = if temporal { 2 } else { 1 };
            let fs = if resampled { 2 } else { 1 };
            out.push(if up {
                Stage::UpBlock(inner, resampled.then_some(DupUp { out: cout, ft, fs }))
            } else {
                ensure!(
                    cin * ft * fs * fs % cout.max(1) == 0,
                    "the autoencoder's block {p} has channels Cascade cannot average"
                );
                Stage::DownBlock(inner, AvgDown { out: cout, ft, fs })
            });
        } else if v.has(&format!("{p}.residual.0.gamma")) {
            out.push(Stage::Residual(Residual::load(v, &p)?));
        } else if v.has(&format!("{p}.to_qkv.weight")) {
            out.push(Stage::Attention(FrameAttention::load(v, &p)?));
        } else if v.has(&format!("{p}.resample.1.weight")) {
            let time = if v.has(&format!("{p}.time_conv.weight")) {
                Some(Conv3::load(v, &format!("{p}.time_conv"))?)
            } else {
                None
            };
            let conv = Conv3::load(v, &format!("{p}.resample.1"))?;
            out.push(if up {
                Stage::Up(Upsample { conv, time, started: false })
            } else {
                Stage::Down(Downsample { conv: conv.halving(), time, last: None })
            });
        }
    }
    Ok(out)
}

/// The autoencoder's latent statistics, from its latent channel count (16: Wan 2.1, 48: Wan 2.2).
pub fn latent_stats(channels: usize) -> Option<(&'static [f32], &'static [f32])> {
    match channels {
        16 => Some((&LATENT_MEAN, &LATENT_STD)),
        48 => Some((&LATENT_MEAN_22, &LATENT_STD_22)),
        _ => None,
    }
}

pub const LATENT_MEAN_22: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.157,
    -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322,
    0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.123, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.052,
    0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];
pub const LATENT_STD_22: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165,
    0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917,
    0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.06,
    0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

fn middle(v: &View<'_>, p: &str) -> Result<Vec<Stage>> {
    Ok(vec![
        Stage::Residual(Residual::load(v, &format!("{p}.middle.0"))?),
        Stage::Attention(FrameAttention::load(v, &format!("{p}.middle.1"))?),
        Stage::Residual(Residual::load(v, &format!("{p}.middle.2"))?),
    ])
}

/// The Wan autoencoder's decoder (2.1 or 2.2): one latent frame becomes one picture, every later one four.
pub struct Decoder {
    post: Conv3,
    conv_in: Conv3,
    stages: Vec<Stage>,
    norm_out: Vec<f32>,
    conv_out: Conv3,
    /// Pixels folded into channels at the output (2 for Wan 2.2).
    patch: usize,
}

pub fn decoder_present(v: &View<'_>) -> bool {
    v.has("decoder.middle.1.to_qkv.weight") && v.has("decoder.head.2.weight")
}

pub fn encoder_present(v: &View<'_>) -> bool {
    v.has("encoder.middle.1.to_qkv.weight") && v.has("encoder.head.2.weight")
}

impl Decoder {
    pub fn load(v: &View<'_>) -> Result<Self> {
        let mut all = middle(v, "decoder")?;
        all.extend(stages(v, "decoder.upsamples", true)?);
        let conv_out = Conv3::load(v, "decoder.head.2")?;
        Ok(Self {
            post: Conv3::load(v, "conv2")?,
            conv_in: Conv3::load(v, "decoder.conv1")?,
            stages: all,
            norm_out: v.vector("decoder.head.0.gamma")?,
            patch: if conv_out.out == 12 { 2 } else { 1 },
            conv_out,
        })
    }

    pub fn channels(&self) -> usize {
        self.post.inp
    }

    /// Pixels per latent position on a side.
    pub fn factor(&self) -> usize {
        let ups = |s: &Stage| -> usize {
            fn count(s: &Stage) -> usize {
                match s {
                    Stage::Up(_) => 1,
                    Stage::UpBlock(inner, _) => inner.iter().map(count).sum(),
                    _ => 0,
                }
            }
            count(s)
        };
        (1 << self.stages.iter().map(ups).sum::<usize>()) * self.patch
    }

    /// Latents (C, F, H, W), already un-normalized, to RGB pictures (3, H', W') in -1..1, one latent frame at a time.
    pub fn decode(
        &mut self,
        z: &[f32],
        (f, h, w): (usize, usize, usize),
        mut each: impl FnMut(usize, usize),
    ) -> Result<(Vec<Vec<f32>>, usize, usize)> {
        let c = self.post.inp;
        ensure!(z.len() == c * f * h * w, "the autoencoder got latents of the wrong size");
        let mut pictures = Vec::new();
        let (mut oh, mut ow) = (h, w);
        for t in 0..f {
            let frame: Vec<f32> =
                (0..c).flat_map(|ch| z[(ch * f + t) * h * w..(ch * f + t + 1) * h * w].iter().copied()).collect();
            let x = self.post.run(&[frame], h, w)?;
            let x = self.conv_in.run(&x, h, w)?;
            let mut x = Chunk { frames: x, c: self.conv_in.out, h, w };
            for stage in &mut self.stages {
                x = stage.run(x, t == 0)?;
            }
            x.frames.iter_mut().for_each(|p| channel_rms(p, &self.norm_out, true));
            let p = self.patch;
            for out in self.conv_out.run(&x.frames, x.h, x.w)? {
                let (hh, ww) = (x.h * p, x.w * p);
                let mut picture = vec![0.0f32; 3 * hh * ww];
                for ch in 0..3 {
                    for r in 0..p {
                        for q in 0..p {
                            let plane = &out[((ch * p + r) * p + q) * x.h * x.w..][..x.h * x.w];
                            for y in 0..x.h {
                                for xx in 0..x.w {
                                    picture[ch * hh * ww + (y * p + q) * ww + xx * p + r] =
                                        plane[y * x.w + xx].clamp(-1.0, 1.0);
                                }
                            }
                        }
                    }
                }
                pictures.push(picture);
                (oh, ow) = (hh, ww);
            }
            each(t + 1, f);
        }
        Ok((pictures, oh, ow))
    }
}

/// The Wan autoencoder's encoder (2.1 or 2.2), for the pictures a video starts (or ends) from.
pub struct Encoder {
    conv_in: Conv3,
    stages: Vec<Stage>,
    norm_out: Vec<f32>,
    conv_out: Conv3,
    quant: Conv3,
    patch: usize,
}

impl Encoder {
    pub fn load(v: &View<'_>) -> Result<Self> {
        let conv_in = Conv3::load(v, "encoder.conv1")?;
        let mut all = stages(v, "encoder.downsamples", false)?;
        all.extend(middle(v, "encoder")?);
        Ok(Self {
            patch: if conv_in.inp == 12 { 2 } else { 1 },
            conv_in,
            stages: all,
            norm_out: v.vector("encoder.head.0.gamma")?,
            conv_out: Conv3::load(v, "encoder.head.2")?,
            quant: Conv3::load(v, "conv1")?,
        })
    }

    /// RGB frames (3, H, W) in -1..1 to the latents' means (C, F, H/f, W/f), the first frame alone and then four at
    /// a time.
    pub fn encode(&mut self, frames: &[Vec<f32>], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize, usize)> {
        let p = self.patch;
        let (ph, pw) = (h / p, w / p);
        let folded: Vec<Vec<f32>> = frames
            .iter()
            .map(|f| {
                let mut o = vec![0.0f32; 3 * p * p * ph * pw];
                for ch in 0..3 {
                    for r in 0..p {
                        for q in 0..p {
                            for y in 0..ph {
                                for x in 0..pw {
                                    o[((ch * p + r) * p + q) * ph * pw + y * pw + x] =
                                        f[ch * h * w + (y * p + q) * w + x * p + r];
                                }
                            }
                        }
                    }
                }
                o
            })
            .collect();
        let mut chunks: Vec<&[Vec<f32>]> = vec![&folded[..1.min(folded.len())]];
        chunks.extend(folded[1.min(folded.len())..].chunks(4));
        let mut latent: Vec<Vec<f32>> = Vec::new();
        let (mut lh, mut lw, mut z) = (ph, pw, 0);
        for (i, chunk) in chunks.into_iter().enumerate() {
            let x = self.conv_in.run(chunk, ph, pw)?;
            let mut x = Chunk { frames: x, c: self.conv_in.out, h: ph, w: pw };
            for stage in &mut self.stages {
                x = stage.run(x, i == 0)?;
            }
            x.frames.iter_mut().for_each(|f| channel_rms(f, &self.norm_out, true));
            let y = self.conv_out.run(&x.frames, x.h, x.w)?;
            let y = self.quant.run(&y, x.h, x.w)?;
            z = self.quant.out / 2;
            (lh, lw) = (x.h, x.w);
            latent.extend(y.into_iter().map(|f| f[..z * x.h * x.w].to_vec()));
        }
        let lf = latent.len();
        let plane = lh * lw;
        let mut out = vec![0.0f32; z * lf * plane];
        for (t, f) in latent.iter().enumerate() {
            for ch in 0..z {
                out[(ch * lf + t) * plane..(ch * lf + t + 1) * plane].copy_from_slice(&f[ch * plane..(ch + 1) * plane]);
            }
        }
        Ok((out, lf, lh, lw))
    }
}
