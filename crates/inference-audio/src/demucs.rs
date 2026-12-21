//! Hybrid Transformer Demucs (htdemucs, htdemucs_ft, htdemucs_6s): splits a song into stems (drums, bass, other,
//! vocals, and guitar and piano for the six-stem model). A spectrogram branch and a waveform branch, each a U-Net,
//! meet in a cross-attention transformer at the bottom; their outputs are summed. Songs are cut into 7.8 s segments
//! that overlap by a quarter and are blended with triangular weights, as `demucs` does.

use super::nn::{self, Conv1d, ConvT1d, Dense, Weights};
use crate::imagegen::Watch;
use crate::imagegen::ops::{self, attention};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::path::Path;

const NFFT: usize = 4096;
const HOP: usize = 1024;
pub const RATE: u32 = 44_100;
/// 7.8 seconds, the length the model was trained on.
const SEGMENT: usize = 343_980;

/// Group norm (one group) parameters.
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self { w: w.vector(&format!("{p}.weight"))?, b: w.vector(&format!("{p}.bias"))? })
    }
}

struct DConvLayer {
    conv1: Conv1d,
    norm1: Norm,
    conv2: Conv1d,
    norm2: Norm,
    scale: Vec<f32>,
}

/// Residual branches of dilated convolutions on a (C, T) signal.
struct DConv(Vec<DConvLayer>);

impl DConv {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let mut layers = Vec::new();
        while w.has(&format!("{p}.layers.{}.0.weight", layers.len())) {
            let d = layers.len();
            let q = format!("{p}.layers.{d}");
            let dilation = 1 << d;
            layers.push(DConvLayer {
                conv1: Conv1d::load(w, &format!("{q}.0"), 1, dilation, dilation, 1)?,
                norm1: Norm::load(w, &format!("{q}.1"))?,
                conv2: Conv1d::load(w, &format!("{q}.3"), 1, 0, 1, 1)?,
                norm2: Norm::load(w, &format!("{q}.4"))?,
                scale: w.vector(&format!("{q}.6.scale"))?,
            });
        }
        Ok(Self(layers))
    }

    fn run(&self, x: &mut [f32], t: usize) {
        for l in &self.0 {
            let mut h = l.conv1.apply(x, t);
            nn::group_norm_one(&mut h, &l.norm1.w, &l.norm1.b, 1e-5);
            h.iter_mut().for_each(|v| *v = ops::gelu(*v));
            let mut h = l.conv2.apply(&h, t);
            nn::group_norm_one(&mut h, &l.norm2.w, &l.norm2.b, 1e-5);
            let h = nn::glu(&h, l.conv2.out);
            x.par_chunks_mut(t)
                .zip(h.par_chunks(t))
                .zip(l.scale.par_iter())
                .for_each(|((row, hr), s)| row.iter_mut().zip(hr).for_each(|(v, h)| *v += s * h));
        }
    }
}

/// A (C, F, T) spectrogram-branch tensor.
struct Spec {
    data: Vec<f32>,
    c: usize,
    f: usize,
    t: usize,
}

/// Applies `op` to each time step's (C, F) column and gathers the results.
fn per_column(x: &Spec, op: impl Fn(&[f32]) -> (Vec<f32>, usize, usize) + Sync) -> Spec {
    let columns: Vec<(Vec<f32>, usize, usize)> = (0..x.t)
        .into_par_iter()
        .map(|t| {
            let col: Vec<f32> = (0..x.c * x.f).map(|i| x.data[i * x.t + t]).collect();
            op(&col)
        })
        .collect();
    let (c, f) = (columns[0].1, columns[0].2);
    let mut data = vec![0.0f32; c * f * x.t];
    for (t, (col, _, _)) in columns.iter().enumerate() {
        for i in 0..c * f {
            data[i * x.t + t] = col[i];
        }
    }
    Spec { data, c, f, t: x.t }
}

/// Applies the residual branches to each frequency's (C, T) row.
fn dconv_rows(x: &mut Spec, d: &DConv) {
    let (c, f, t) = (x.c, x.f, x.t);
    let rows: Vec<Vec<f32>> = (0..f)
        .into_par_iter()
        .map(|fr| {
            let mut row: Vec<f32> =
                (0..c).flat_map(|ch| x.data[(ch * f + fr) * t..(ch * f + fr + 1) * t].iter().copied()).collect();
            d.run(&mut row, t);
            row
        })
        .collect();
    for (fr, row) in rows.iter().enumerate() {
        for ch in 0..c {
            x.data[(ch * f + fr) * t..(ch * f + fr + 1) * t].copy_from_slice(&row[ch * t..(ch + 1) * t]);
        }
    }
}

/// A 1-D convolution weight stored as 2-D (k, 1) or a 2-D 3×3 one, as plain f32 for the freq branch.
fn squeeze_conv(w: &Weights, p: &str, stride: usize, pad: usize) -> Result<Conv1d> {
    let (shape, data) = w.get(&format!("{p}.weight"))?.clone();
    ensure!(shape.len() == 4 && shape[3] == 1, "{p} is not a frequency convolution");
    Ok(Conv1d {
        w: data,
        b: Some(w.vector(&format!("{p}.bias"))?),
        inp: shape[1],
        out: shape[0],
        k: shape[2],
        stride,
        pad,
        dilation: 1,
        groups: 1,
    })
}

struct Conv2d3 {
    w: Vec<f32>,
    b: Vec<f32>,
    inp: usize,
    out: usize,
}

impl Conv2d3 {
    /// 3×3, stride 1, padding 1, on (C, F, T).
    fn apply(&self, x: &Spec) -> Spec {
        let (f, t) = (x.f, x.t);
        let mut data = vec![0.0f32; self.out * f * t];
        data.par_chunks_mut(f * t).enumerate().for_each(|(o, plane)| {
            plane.iter_mut().for_each(|v| *v = self.b[o]);
            for i in 0..self.inp {
                let src = &x.data[i * f * t..(i + 1) * f * t];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let wv = self.w[((o * self.inp + i) * 3 + ky) * 3 + kx];
                        for y in 0..f {
                            let sy = y as isize + ky as isize - 1;
                            if sy < 0 || sy as usize >= f {
                                continue;
                            }
                            let srow = &src[sy as usize * t..(sy as usize + 1) * t];
                            let drow = &mut plane[y * t..(y + 1) * t];
                            #[allow(clippy::needless_range_loop)]
                            for xx in 0..t {
                                let sx = xx as isize + kx as isize - 1;
                                if sx >= 0 && (sx as usize) < t {
                                    drow[xx] += wv * srow[sx as usize];
                                }
                            }
                        }
                    }
                }
            }
        });
        Spec { data, c: self.out, f, t }
    }
}

struct Encoder {
    conv: Conv1d,
    rewrite: Conv1d,
    dconv: DConv,
    stride: usize,
}

impl Encoder {
    fn load(w: &Weights, p: &str, freq: bool) -> Result<Self> {
        let conv = if freq {
            squeeze_conv(w, &format!("{p}.conv"), 4, 2)?
        } else {
            Conv1d::load(w, &format!("{p}.conv"), 4, 2, 1, 1)?
        };
        let rewrite = if freq {
            squeeze_conv(w, &format!("{p}.rewrite"), 1, 0)?
        } else {
            Conv1d::load(w, &format!("{p}.rewrite"), 1, 0, 1, 1)?
        };
        Ok(Self { conv, rewrite, dconv: DConv::load(w, &format!("{p}.dconv"))?, stride: 4 })
    }

    fn time(&self, x: &[f32], t: usize) -> (Vec<f32>, usize) {
        let c = x.len() / t;
        let padded = t.div_ceil(self.stride) * self.stride;
        let mut input = x.to_vec();
        if padded != t {
            input = (0..c)
                .flat_map(|ch| x[ch * t..(ch + 1) * t].iter().copied().chain(std::iter::repeat_n(0.0, padded - t)))
                .collect();
        }
        let lt = self.conv.out_len(padded);
        let mut y = self.conv.apply(&input, padded);
        y.iter_mut().for_each(|v| *v = ops::gelu(*v));
        self.dconv.run(&mut y, lt);
        let z = self.rewrite.apply(&y, lt);
        (nn::glu(&z, self.rewrite.out), lt)
    }

    fn spec(&self, x: &Spec) -> Spec {
        let fo = self.conv.out_len(x.f);
        let mut y = per_column(x, |col| (self.conv.apply(col, x.f), self.conv.out, fo));
        y.data.iter_mut().for_each(|v| *v = ops::gelu(*v));
        dconv_rows(&mut y, &self.dconv);
        let n = y.f * y.t;
        let z = self.rewrite.apply(&y.data, n);
        Spec { data: nn::glu(&z, self.rewrite.out), c: self.rewrite.out / 2, f: y.f, t: y.t }
    }
}

struct Decoder {
    rewrite_t: Option<Conv1d>,
    rewrite_f: Option<Conv2d3>,
    dconv: DConv,
    up: ConvT1d,
    last: bool,
}

impl Decoder {
    fn load(w: &Weights, p: &str, freq: bool, last: bool) -> Result<Self> {
        let (rewrite_t, rewrite_f) = if freq {
            let (shape, data) = w.get(&format!("{p}.rewrite.weight"))?.clone();
            (None, Some(Conv2d3 { w: data, b: w.vector(&format!("{p}.rewrite.bias"))?, inp: shape[1], out: shape[0] }))
        } else {
            (Some(Conv1d::load(w, &format!("{p}.rewrite"), 1, 1, 1, 1)?), None)
        };
        let (shape, data) = w.get(&format!("{p}.conv_tr.weight"))?.clone();
        let up = ConvT1d::from_parts(
            data,
            Some(w.vector(&format!("{p}.conv_tr.bias"))?),
            shape[0],
            shape[1],
            shape[2],
            4,
            0,
            0,
        );
        Ok(Self { rewrite_t, rewrite_f, dconv: DConv::load(w, &format!("{p}.dconv"))?, up, last })
    }

    fn time(&self, x: &[f32], skip: &[f32], t: usize, length: usize) -> Vec<f32> {
        let mut x = x.to_vec();
        nn::add(&mut x, skip);
        let r = self.rewrite_t.as_ref().unwrap();
        let mut y = nn::glu(&r.apply(&x, t), r.out);
        self.dconv.run(&mut y, t);
        let (z, lz) = self.up.apply(&y, t);
        let c = z.len() / lz;
        let mut out: Vec<f32> = (0..c).flat_map(|ch| z[ch * lz + 2..ch * lz + 2 + length].iter().copied()).collect();
        if !self.last {
            out.iter_mut().for_each(|v| *v = ops::gelu(*v));
        }
        out
    }

    fn spec(&self, x: &Spec, skip: &Spec) -> Spec {
        let mut x = Spec { data: x.data.clone(), c: x.c, f: x.f, t: x.t };
        nn::add(&mut x.data, &skip.data);
        let r = self.rewrite_f.as_ref().unwrap().apply(&x);
        let mut y = Spec { data: nn::glu(&r.data, r.c), c: r.c / 2, f: r.f, t: r.t };
        dconv_rows(&mut y, &self.dconv);
        let up = &self.up;
        let fo = (y.f - 1) * 4 + up.k() - 4;
        let mut z = per_column(&y, |col| {
            let (out, l) = up.apply(col, y.f);
            let c = out.len() / l;
            ((0..c).flat_map(|ch| out[ch * l + 2..ch * l + 2 + fo].iter().copied()).collect(), c, fo)
        });
        if !self.last {
            z.data.iter_mut().for_each(|v| *v = ops::gelu(*v));
        }
        z
    }
}

struct Attn {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
}

impl Attn {
    fn load(w: &Weights, p: &str, d: usize) -> Result<Self> {
        let (wn, bn) = (format!("{p}.in_proj_weight"), format!("{p}.in_proj_bias"));
        Ok(Self {
            q: Dense::rows(w, &wn, &bn, 0, d)?,
            k: Dense::rows(w, &wn, &bn, d, d)?,
            v: Dense::rows(w, &wn, &bn, 2 * d, d)?,
            o: Dense::load(w, &format!("{p}.out_proj"))?,
        })
    }

    fn run(&self, x: &[f32], n: usize, src: &[f32], m: usize, heads: usize) -> Result<Vec<f32>> {
        let (q, k, v) = (self.q.apply(x, n)?, self.k.apply(src, m)?, self.v.apply(src, m)?);
        self.o.apply(&attention(&q, n, &k, &v, m, heads, false, None), n)
    }
}

struct TLayer {
    attn: Attn,
    cross: bool,
    norms: Vec<(Vec<f32>, Vec<f32>)>,
    lin1: Dense,
    lin2: Dense,
    gamma1: Vec<f32>,
    gamma2: Vec<f32>,
    out_norm: Option<(Vec<f32>, Vec<f32>)>,
}

impl TLayer {
    fn load(w: &Weights, p: &str, d: usize) -> Result<Self> {
        let cross = w.has(&format!("{p}.cross_attn.in_proj_weight"));
        let attn = Attn::load(w, &format!("{p}.{}", if cross { "cross_attn" } else { "self_attn" }), d)?;
        let norm = |n: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((w.vector(&format!("{p}.{n}.weight"))?, w.vector(&format!("{p}.{n}.bias"))?))
        };
        let norms = if cross {
            vec![norm("norm1")?, norm("norm2")?, norm("norm3")?]
        } else {
            vec![norm("norm1")?, norm("norm2")?]
        };
        Ok(Self {
            attn,
            cross,
            norms,
            lin1: Dense::load(w, &format!("{p}.linear1"))?,
            lin2: Dense::load(w, &format!("{p}.linear2"))?,
            gamma1: w.vector(&format!("{p}.gamma_1.scale"))?,
            gamma2: w.vector(&format!("{p}.gamma_2.scale"))?,
            out_norm: if w.has(&format!("{p}.norm_out.weight")) { Some(norm("norm_out")?) } else { None },
        })
    }

    fn run(&self, x: &[f32], n: usize, other: Option<(&[f32], usize)>, d: usize, heads: usize) -> Result<Vec<f32>> {
        let ln = |v: &[f32], i: usize| nn::layer_norm(v, d, &self.norms[i].0, &self.norms[i].1, 1e-5);
        let gated = |x: &mut Vec<f32>, g: &[f32], v: &[f32]| {
            x.par_chunks_mut(d)
                .zip(v.par_chunks(d))
                .for_each(|(r, vr)| r.iter_mut().zip(vr).zip(g).for_each(|((a, b), g)| *a += g * b))
        };
        let mut out = x.to_vec();
        let h = ln(x, 0);
        let a = match (self.cross, other) {
            (true, Some((src, m))) => self.attn.run(&h, n, &ln(src, 1), m, heads)?,
            (true, None) => bail!("a cross-attention layer needs the other branch"),
            _ => self.attn.run(&h, n, &h, n, heads)?,
        };
        gated(&mut out, &self.gamma1, &a);
        let mut f = self.lin1.apply(&ln(&out, if self.cross { 2 } else { 1 }), n)?;
        f.iter_mut().for_each(|v| *v = ops::gelu(*v));
        gated(&mut out, &self.gamma2, &self.lin2.apply(&f, n)?);
        if let Some((wt, bs)) = &self.out_norm {
            // One group over every token and channel.
            let total = out.len() as f64;
            let mean = out.iter().map(|v| *v as f64).sum::<f64>() / total;
            let var = out.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / total;
            let inv = (1.0 / (var + 1e-5).sqrt()) as f32;
            let mean = mean as f32;
            out.par_chunks_mut(d)
                .for_each(|r| r.iter_mut().enumerate().for_each(|(c, v)| *v = (*v - mean) * inv * wt[c] + bs[c]));
        }
        Ok(out)
    }
}

pub struct HtDemucs {
    pub sources: Vec<String>,
    encoders: Vec<Encoder>,
    tencoders: Vec<Encoder>,
    decoders: Vec<Decoder>,
    tdecoders: Vec<Decoder>,
    freq_emb: Vec<f32>,
    up: Conv1d,
    down: Conv1d,
    up_t: Conv1d,
    down_t: Conv1d,
    norm_in: (Vec<f32>, Vec<f32>),
    norm_in_t: (Vec<f32>, Vec<f32>),
    layers: Vec<TLayer>,
    layers_t: Vec<TLayer>,
    width: usize,
    heads: usize,
}

/// The stem names, in the order the model writes them, from its number of outputs.
fn source_names(count: usize) -> Vec<String> {
    let names: &[&str] = if count == 6 {
        &["drums", "bass", "other", "vocals", "guitar", "piano"]
    } else {
        &["drums", "bass", "other", "vocals"]
    };
    names.iter().take(count).map(|s| s.to_string()).collect()
}

impl HtDemucs {
    pub fn load(path: &Path) -> Result<Self> {
        let mut w = Weights::open(path)?;
        w.strip_prefix("state.");
        let w = &w;
        ensure!(
            w.has("crosstransformer.norm_in.weight"),
            "{} is not a Hybrid Transformer Demucs model",
            path.display()
        );
        let depth = (0..).take_while(|i| w.has(&format!("encoder.{i}.conv.weight"))).count();
        let encoders =
            (0..depth).map(|i| Encoder::load(w, &format!("encoder.{i}"), true)).collect::<Result<Vec<_>>>()?;
        let tencoders =
            (0..depth).map(|i| Encoder::load(w, &format!("tencoder.{i}"), false)).collect::<Result<Vec<_>>>()?;
        let decoders = (0..depth)
            .map(|i| Decoder::load(w, &format!("decoder.{i}"), true, i == depth - 1))
            .collect::<Result<Vec<_>>>()?;
        let tdecoders = (0..depth)
            .map(|i| Decoder::load(w, &format!("tdecoder.{i}"), false, i == depth - 1))
            .collect::<Result<Vec<_>>>()?;
        let (shape, emb) = w.get("freq_emb.embedding.weight")?.clone();
        ensure!(shape.len() == 2, "the frequency embedding has the wrong shape");
        let width = w.get("crosstransformer.norm_in.weight")?.0[0];
        let layers_n = (0..).take_while(|i| w.has(&format!("crosstransformer.layers.{i}.linear1.weight"))).count();
        let layers = (0..layers_n)
            .map(|i| TLayer::load(w, &format!("crosstransformer.layers.{i}"), width))
            .collect::<Result<Vec<_>>>()?;
        let layers_t = (0..layers_n)
            .map(|i| TLayer::load(w, &format!("crosstransformer.layers_t.{i}"), width))
            .collect::<Result<Vec<_>>>()?;
        let outputs = tdecoders.last().map_or(8, |d| d.up.out);
        Ok(Self {
            sources: source_names(outputs / 2),
            encoders,
            tencoders,
            decoders,
            tdecoders,
            freq_emb: emb.iter().map(|v| v * 10.0).collect(),
            up: Conv1d::load(w, "channel_upsampler", 1, 0, 1, 1)?,
            down: Conv1d::load(w, "channel_downsampler", 1, 0, 1, 1)?,
            up_t: Conv1d::load(w, "channel_upsampler_t", 1, 0, 1, 1)?,
            down_t: Conv1d::load(w, "channel_downsampler_t", 1, 0, 1, 1)?,
            norm_in: (w.vector("crosstransformer.norm_in.weight")?, w.vector("crosstransformer.norm_in.bias")?),
            norm_in_t: (w.vector("crosstransformer.norm_in_t.weight")?, w.vector("crosstransformer.norm_in_t.bias")?),
            layers,
            layers_t,
            width,
            heads: 8,
        })
    }

    /// One segment (2 channels × `SEGMENT` samples, channel-major) to stems (S × 2 × `SEGMENT`).
    fn forward(&self, mix: &[f32]) -> Result<Vec<f32>> {
        let len = mix.len() / 2;
        // The spectrogram branch: complex values as channels (L re, L im, R re, R im).
        let le = len.div_ceil(HOP);
        let (z, frames) = spectrogram(mix, len, le);
        let bins = NFFT / 2;
        let mut x = Spec { data: z, c: 4, f: bins, t: frames };
        let (mean, std) = mean_std(&x.data);
        x.data.iter_mut().for_each(|v| *v = (*v - mean) / (1e-5 + std));
        let (meant, stdt) = mean_std(mix);
        let mut xt: Vec<f32> = mix.iter().map(|v| (v - meant) / (1e-5 + stdt)).collect();
        let mut tlen = len;
        let mut saved = Vec::new();
        let mut saved_t = Vec::new();
        let mut lengths_t = Vec::new();
        for (i, (enc, tenc)) in self.encoders.iter().zip(&self.tencoders).enumerate() {
            lengths_t.push(tlen);
            let (y, l) = tenc.time(&xt, tlen);
            xt = y;
            tlen = l;
            saved_t.push(xt.clone());
            x = enc.spec(&x);
            if i == 0 {
                let c = x.c;
                for ch in 0..c {
                    for fr in 0..x.f {
                        let e = 0.2 * self.freq_emb[fr * c + ch];
                        x.data[(ch * x.f + fr) * x.t..(ch * x.f + fr + 1) * x.t].iter_mut().for_each(|v| *v += e);
                    }
                }
            }
            saved.push(Spec { data: x.data.clone(), c: x.c, f: x.f, t: x.t });
        }
        // The transformer between the two branches.
        let (f, t1) = (x.f, x.t);
        let up = self.up.apply(&x.data, f * t1);
        let upt = self.up_t.apply(&xt, tlen);
        let (bx, bt) = self.transformer(&up, f, t1, &upt, tlen)?;
        x = Spec { data: self.down.apply(&bx, f * t1), c: self.down.out, f, t: t1 };
        xt = self.down_t.apply(&bt, tlen);
        for (dec, tdec) in self.decoders.iter().zip(&self.tdecoders) {
            let skip = saved.pop().context("missing skip")?;
            x = dec.spec(&x, &skip);
            let skip_t = saved_t.pop().context("missing skip")?;
            let length = lengths_t.pop().context("missing length")?;
            xt = tdec.time(&xt, &skip_t, tlen, length);
            tlen = length;
        }
        x.data.iter_mut().for_each(|v| *v = *v * std + mean);
        let mut out = inverse_spectrogram(&x.data, x.c, x.f, x.t, len);
        out.par_iter_mut().zip(xt.par_iter()).for_each(|(o, t)| *o += t * stdt + meant);
        Ok(out)
    }

    fn transformer(&self, x: &[f32], f: usize, t1: usize, xt: &[f32], t2: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.width;
        // Tokens time-major then frequency, with 2-D sine positions.
        let n = f * t1;
        let mut a = vec![0.0f32; n * d];
        for t in 0..t1 {
            for fr in 0..f {
                for c in 0..d {
                    a[(t * f + fr) * d + c] = x[c * n + fr * t1 + t];
                }
            }
        }
        let mut a = nn::layer_norm(&a, d, &self.norm_in.0, &self.norm_in.1, 1e-5);
        let half = d / 2;
        for t in 0..t1 {
            for fr in 0..f {
                let row = &mut a[(t * f + fr) * d..(t * f + fr + 1) * d];
                for (j, k) in (0..half).step_by(2).enumerate() {
                    let div = (-(k as f64) * (10000f64.ln() / half as f64)).exp();
                    let _ = j;
                    row[k] += (t as f64 * div).sin() as f32;
                    row[k + 1] += (t as f64 * div).cos() as f32;
                    row[half + k] += (fr as f64 * div).sin() as f32;
                    row[half + k + 1] += (fr as f64 * div).cos() as f32;
                }
            }
        }
        let mut b = vec![0.0f32; t2 * d];
        for t in 0..t2 {
            for c in 0..d {
                b[t * d + c] = xt[c * t2 + t];
            }
        }
        let mut b = nn::layer_norm(&b, d, &self.norm_in_t.0, &self.norm_in_t.1, 1e-5);
        for t in 0..t2 {
            for i in 0..half {
                let phase = t as f64 / 10000f64.powf(i as f64 / (half - 1) as f64);
                b[t * d + i] += phase.cos() as f32;
                b[t * d + half + i] += phase.sin() as f32;
            }
        }
        for (la, lb) in self.layers.iter().zip(&self.layers_t) {
            if la.cross {
                let old = a.clone();
                a = la.run(&a, n, Some((&b, t2)), d, self.heads)?;
                b = lb.run(&b, t2, Some((&old, n)), d, self.heads)?;
            } else {
                a = la.run(&a, n, None, d, self.heads)?;
                b = lb.run(&b, t2, None, d, self.heads)?;
            }
        }
        let mut xo = vec![0.0f32; n * d];
        for t in 0..t1 {
            for fr in 0..f {
                for c in 0..d {
                    xo[c * n + fr * t1 + t] = a[(t * f + fr) * d + c];
                }
            }
        }
        let mut to = vec![0.0f32; t2 * d];
        for t in 0..t2 {
            for c in 0..d {
                to[c * t2 + t] = b[t * d + c];
            }
        }
        Ok((xo, to))
    }

    /// Splits a stereo mix (left, right at 44.1 kHz) into the model's stems, each stereo.
    pub fn separate(&self, left: &[f32], right: &[f32], watch: &dyn Watch) -> Result<Vec<[Vec<f32>; 2]>> {
        let n = left.len();
        ensure!(n == right.len() && n > 0, "the two channels differ in length");
        let mono: Vec<f32> = left.iter().zip(right).map(|(a, b)| (a + b) / 2.0).collect();
        let (m, s) = mean_std(&mono);
        let s = s.max(1e-8);
        let norm = |x: &[f32]| x.iter().map(|v| (v - m) / s).collect::<Vec<f32>>();
        let (l, r) = (norm(left), norm(right));
        let stride = (0.75 * SEGMENT as f64) as usize;
        let weight: Vec<f32> = (1..=SEGMENT / 2)
            .chain((1..=SEGMENT - SEGMENT / 2).rev())
            .map(|v| v as f32 / (SEGMENT / 2) as f32)
            .collect();
        let stems = self.sources.len();
        let mut out = vec![0.0f32; stems * 2 * n];
        let mut total = vec![0.0f32; n];
        let offsets: Vec<usize> = (0..n).step_by(stride).collect();
        for (k, &offset) in offsets.iter().enumerate() {
            if watch.cancelled() {
                bail!("stopped");
            }
            watch.step(k, offsets.len());
            let chunk = SEGMENT.min(n - offset);
            let delta = SEGMENT - chunk;
            let start = offset as isize - (delta / 2) as isize;
            let mut seg = vec![0.0f32; 2 * SEGMENT];
            for i in 0..SEGMENT {
                let at = start + i as isize;
                if at >= 0 && (at as usize) < n {
                    seg[i] = l[at as usize];
                    seg[SEGMENT + i] = r[at as usize];
                }
            }
            let y = self.forward(&seg)?;
            for st in 0..stems * 2 {
                for i in 0..chunk {
                    out[st * n + offset + i] += weight[i] * y[st * SEGMENT + delta / 2 + i];
                }
            }
            for i in 0..chunk {
                total[offset + i] += weight[i];
            }
        }
        watch.step(offsets.len(), offsets.len());
        Ok((0..stems)
            .map(|st| {
                let ch = |c: usize| (0..n).map(|i| out[(st * 2 + c) * n + i] / total[i] * s + m).collect::<Vec<f32>>();
                [ch(0), ch(1)]
            })
            .collect())
    }
}

fn mean_std(x: &[f32]) -> (f32, f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = x.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean as f32, var.sqrt() as f32)
}

fn hann() -> Vec<f64> {
    (0..NFFT).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()).collect()
}

/// numpy-style reflection of index `i` into 0..n.
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let period = 2 * (n - 1);
    let mut i = i.rem_euclid(period.max(1));
    if i >= n {
        i = period - i;
    }
    i as usize
}

/// Demucs' padded, normalized STFT of both channels: (4 = channels × re/im, 2048 bins, `le` frames).
fn spectrogram(mix: &[f32], len: usize, le: usize) -> (Vec<f32>, usize) {
    let pad = HOP / 2 * 3;
    let padded_len = len + 2 * pad + le * HOP - len;
    let window = hann();
    let norm = 1.0 / (NFFT as f64).sqrt();
    let bins = NFFT / 2;
    let mut out = vec![0.0f32; 4 * bins * le];
    for c in 0..2 {
        let x = &mix[c * len..(c + 1) * len];
        // Demucs pads by reflection, then the STFT centers each frame (another reflection).
        let padded: Vec<f64> = (0..padded_len).map(|i| x[reflect(i as isize - pad as isize, len)] as f64).collect();
        let frames: Vec<(Vec<f64>, Vec<f64>)> = (2..2 + le)
            .into_par_iter()
            .map(|fr| {
                let start = fr as isize * HOP as isize - (NFFT / 2) as isize;
                let mut re: Vec<f64> =
                    (0..NFFT).map(|k| padded[reflect(start + k as isize, padded_len)] * window[k]).collect();
                let mut im = vec![0.0f64; NFFT];
                nn::fft(&mut re, &mut im, false);
                (re, im)
            })
            .collect();
        for (j, (re, im)) in frames.iter().enumerate() {
            for b in 0..bins {
                out[((2 * c) * bins + b) * le + j] = (re[b] * norm) as f32;
                out[((2 * c + 1) * bins + b) * le + j] = (im[b] * norm) as f32;
            }
        }
    }
    (out, le)
}

/// The inverse of [`spectrogram`] for `count` channels (re/im pairs): (`count`/2... ) signals of `len` samples.
fn inverse_spectrogram(z: &[f32], channels2: usize, bins: usize, le: usize, len: usize) -> Vec<f32> {
    let signals = channels2 / 2;
    let pad = HOP / 2 * 3;
    let out_len = HOP * len.div_ceil(HOP) + 2 * pad;
    let frames = le + 4;
    let window = hann();
    let scale = (NFFT as f64).sqrt() / NFFT as f64;
    let full = NFFT / 2 + (frames - 1) * HOP + NFFT / 2 + NFFT;
    let results: Vec<Vec<f32>> = (0..signals)
        .into_par_iter()
        .map(|s| {
            let mut y = vec![0.0f64; full];
            let mut env = vec![0.0f64; full];
            for fr in 0..frames {
                let mut re = vec![0.0f64; NFFT];
                let mut im = vec![0.0f64; NFFT];
                if (2..2 + le).contains(&fr) {
                    let j = fr - 2;
                    for b in 0..bins {
                        re[b] = z[((2 * s) * bins + b) * le + j] as f64;
                        im[b] = z[((2 * s + 1) * bins + b) * le + j] as f64;
                    }
                    for b in 1..NFFT / 2 {
                        re[NFFT - b] = re[b];
                        im[NFFT - b] = -im[b];
                    }
                    im[0] = 0.0;
                }
                nn::fft(&mut re, &mut im, true);
                for k in 0..NFFT {
                    y[fr * HOP + k] += re[k] * scale * window[k];
                    env[fr * HOP + k] += window[k] * window[k];
                }
            }
            // Remove the STFT's centering, then Demucs' own padding.
            (0..len)
                .map(|i| {
                    let at = NFFT / 2 + pad + i;
                    if env[at] > 1e-11 { (y[at] / env[at]) as f32 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let _ = out_len;
    results.concat()
}
