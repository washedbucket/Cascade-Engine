//! MusicGen (facebook/musicgen-small, -medium, -large and fine-tunes, Hugging Face layout): a T5 text encoder, a
//! decoder that writes four EnCodec codebooks with the delay pattern, and the EnCodec 32 kHz decoder (SEANet with an
//! LSTM). Guidance mixes each step's logits with an unconditioned pass, whose cross-attention reads nothing.

use super::nn::{self, Weights};
use crate::engine::sampler::{Sampler, SamplingParams};
use crate::imagegen::ops::{self, LayerNorm, Linear, attention};
use crate::imagegen::store::{Store, View};
use crate::imagegen::{Watch, t5};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::path::Path;

const FRAME_RATE: usize = 50;

struct Layer<'a> {
    ln_self: LayerNorm,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    ln_cross: LayerNorm,
    cq: Linear<'a>,
    ck: Linear<'a>,
    cv: Linear<'a>,
    co: Linear<'a>,
    ln_ffn: LayerNorm,
    fc1: Linear<'a>,
    fc2: Linear<'a>,
}

/// Keys and values seen so far by one pass (conditioned or not).
struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    cross: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

pub struct MusicGen<'a> {
    embeds: Vec<crate::engine::model::Tensor<'a>>,
    layers: Vec<Layer<'a>>,
    final_norm: LayerNorm,
    heads_out: Vec<Linear<'a>>,
    project: Option<Linear<'a>>,
    width: usize,
    heads: usize,
    pad: u32,
}

impl<'a> MusicGen<'a> {
    pub fn load(v: &View<'a>, heads: Option<usize>) -> Result<Self> {
        let d = v.at("decoder.model.decoder.");
        let codebooks = d.count("embed_tokens.");
        ensure!(codebooks > 0, "this file has no MusicGen decoder");
        let embeds =
            (0..codebooks).map(|k| d.tensor(&format!("embed_tokens.{k}.weight"))).collect::<Result<Vec<_>>>()?;
        let width = embeds[0].row_length();
        let lin = |n: &str| Linear::load(&d, n);
        let layers = (0..d.count("layers."))
            .map(|i| -> Result<Layer<'a>> {
                let p = format!("layers.{i}.");
                Ok(Layer {
                    ln_self: LayerNorm::load(&d, &format!("{p}self_attn_layer_norm"), 1e-5)?,
                    q: lin(&format!("{p}self_attn.q_proj"))?,
                    k: lin(&format!("{p}self_attn.k_proj"))?,
                    v: lin(&format!("{p}self_attn.v_proj"))?,
                    o: lin(&format!("{p}self_attn.out_proj"))?,
                    ln_cross: LayerNorm::load(&d, &format!("{p}encoder_attn_layer_norm"), 1e-5)?,
                    cq: lin(&format!("{p}encoder_attn.q_proj"))?,
                    ck: lin(&format!("{p}encoder_attn.k_proj"))?,
                    cv: lin(&format!("{p}encoder_attn.v_proj"))?,
                    co: lin(&format!("{p}encoder_attn.out_proj"))?,
                    ln_ffn: LayerNorm::load(&d, &format!("{p}final_layer_norm"), 1e-5)?,
                    fc1: lin(&format!("{p}fc1"))?,
                    fc2: lin(&format!("{p}fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let heads_out =
            (0..codebooks).map(|k| Linear::load(v, &format!("decoder.lm_heads.{k}"))).collect::<Result<Vec<_>>>()?;
        let pad = (embeds[0].rows() - 1) as u32;
        Ok(Self {
            embeds,
            layers,
            final_norm: LayerNorm::load(&d, "layer_norm", 1e-5)?,
            project: if v.has("enc_to_dec_proj.weight") { Some(Linear::load(v, "enc_to_dec_proj")?) } else { None },
            heads_out,
            heads: heads.unwrap_or(width / 64),
            width,
            pad,
        })
    }

    fn position(&self, p: usize) -> Vec<f32> {
        let half = self.width / 2;
        let step = (10000f64).ln() / (half - 1).max(1) as f64;
        let mut out = vec![0.0f32; self.width];
        for i in 0..half {
            let a = p as f64 * (-(i as f64) * step).exp();
            out[i] = a.cos() as f32;
            out[half + i] = a.sin() as f32;
        }
        out
    }

    /// One step for one or more streams (the guided and the unguided pass): the tokens at position `p` (one per
    /// codebook) to logits for the next position, per stream and codebook. The streams go through every projection
    /// together, so each weight row is read once per step rather than once per pass.
    fn step(
        &self,
        tokens: &[u32],
        p: usize,
        caches: &mut [&mut Cache],
        texts: &[Option<(&[f32], usize)>],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let (w, streams) = (self.width, caches.len());
        let mut first = self.position(p);
        for (k, &t) in tokens.iter().enumerate() {
            let e = &self.embeds[k];
            let stride = e.row_bytes()?;
            let mut row = vec![0.0f32; w];
            crate::engine::quant::dequantize(
                e.kind,
                &e.bytes[t as usize * stride..(t as usize + 1) * stride],
                &mut row,
            )?;
            ops::add(&mut first, &row);
        }
        let mut x: Vec<f32> = (0..streams).flat_map(|_| first.iter().copied()).collect();
        for (i, layer) in self.layers.iter().enumerate() {
            let h = layer.ln_self.apply(&x, w);
            let (q, k, v) = (layer.q.apply(&h, streams)?, layer.k.apply(&h, streams)?, layer.v.apply(&h, streams)?);
            let mut mixed = Vec::with_capacity(streams * w);
            for (s, cache) in caches.iter_mut().enumerate() {
                cache.keys[i].extend_from_slice(&k[s * w..(s + 1) * w]);
                cache.values[i].extend_from_slice(&v[s * w..(s + 1) * w]);
                let m = cache.keys[i].len() / w;
                mixed.extend(attention(
                    &q[s * w..(s + 1) * w],
                    1,
                    &cache.keys[i],
                    &cache.values[i],
                    m,
                    self.heads,
                    false,
                    None,
                ));
            }
            ops::add(&mut x, &layer.o.apply(&mixed, streams)?);
            if texts.iter().any(Option::is_some) {
                let h = layer.ln_cross.apply(&x, w);
                let cq = layer.cq.apply(&h, streams)?;
                let mut crossed = vec![0.0f32; streams * w];
                let mut any = false;
                for (s, cache) in caches.iter_mut().enumerate() {
                    let Some((states, n)) = texts[s] else { continue };
                    if cache.cross[i].is_none() {
                        cache.cross[i] = Some((layer.ck.apply(states, n)?, layer.cv.apply(states, n)?));
                    }
                    let (ck, cv) = cache.cross[i].as_ref().unwrap();
                    crossed[s * w..(s + 1) * w].copy_from_slice(&attention(
                        &cq[s * w..(s + 1) * w],
                        1,
                        ck,
                        cv,
                        n,
                        self.heads,
                        false,
                        None,
                    ));
                    any = true;
                }
                if any {
                    let mut out = layer.co.apply(&crossed, streams)?;
                    // A stream without text has no cross-attention at all, not the output layer's bias.
                    for (s, text) in texts.iter().enumerate() {
                        if text.is_none() {
                            out[s * w..(s + 1) * w].iter_mut().for_each(|v| *v = 0.0);
                        }
                    }
                    ops::add(&mut x, &out);
                }
            }
            let h = layer.ln_ffn.apply(&x, w);
            let mut f = layer.fc1.apply(&h, streams)?;
            ops::map(&mut f, ops::gelu);
            ops::add(&mut x, &layer.fc2.apply(&f, streams)?);
        }
        let x = self.final_norm.apply(&x, w);
        let per_head: Vec<Vec<f32>> = self.heads_out.iter().map(|l| l.apply(&x, streams)).collect::<Result<_>>()?;
        Ok((0..streams)
            .map(|s| {
                per_head
                    .iter()
                    .map(|y| {
                        let n = y.len() / streams;
                        y[s * n..(s + 1) * n].to_vec()
                    })
                    .collect()
            })
            .collect())
    }

    fn cache(&self) -> Cache {
        let n = self.layers.len();
        Cache { keys: vec![Vec::new(); n], values: vec![Vec::new(); n], cross: vec![None; n] }
    }

    /// Writes `frames` frames of codes (codebook-major) for the projected text, with guidance `cfg` (1 turns the
    /// unconditioned pass off) and the given sampling.
    pub fn generate(
        &self,
        text: &[f32],
        n: usize,
        frames: usize,
        cfg: f32,
        sampling: SamplingParams,
        watch: &dyn Watch,
    ) -> Result<Vec<Vec<u32>>> {
        let k = self.embeds.len();
        let total = frames + k;
        let mut cond = self.cache();
        let mut uncond = self.cache();
        let mut samplers: Vec<Sampler> = (0..k)
            .map(|i| {
                Sampler::new(SamplingParams { seed: sampling.seed.wrapping_add(i as u64 * 7919), ..sampling.clone() })
            })
            .collect();
        let mut seq: Vec<Vec<u32>> = vec![vec![self.pad; total]; k];
        for p in 0..total - 1 {
            if watch.cancelled() {
                bail!("stopped");
            }
            let tokens: Vec<u32> = (0..k).map(|c| seq[c][p]).collect();
            let logits = if cfg != 1.0 {
                let mut both = self.step(&tokens, p, &mut [&mut cond, &mut uncond], &[Some((text, n)), None])?;
                let free = both.pop().unwrap_or_default();
                let mut logits = both.pop().unwrap_or_default();
                for (l, u) in logits.iter_mut().zip(&free) {
                    l.iter_mut().zip(u).for_each(|(c, u)| *c = u + cfg * (*c - u));
                }
                logits
            } else {
                self.step(&tokens, p, &mut [&mut cond], &[Some((text, n))])?.pop().unwrap_or_default()
            };
            let next = p + 1;
            for c in 0..k {
                // Codebook c starts c + 1 positions in and stops c positions before the others.
                if next > c && next <= c + frames {
                    seq[c][next] = samplers[c].sample(&logits[c], &[]);
                }
            }
            if p % 25 == 0 {
                watch.step(p, total - 1);
            }
        }
        Ok((0..k).map(|c| seq[c][c + 1..c + 1 + frames].to_vec()).collect())
    }

    pub fn project(&self, states: &[f32], n: usize) -> Result<Vec<f32>> {
        match &self.project {
            Some(p) => p.apply(states, n),
            None => Ok(states.to_vec()),
        }
    }
}

/// EnCodec's SEANet decoder (Hugging Face names), non-causal with reflect padding as MusicGen's 32 kHz model.
pub struct Encodec {
    codebooks: Vec<Vec<f32>>,
    dim: usize,
    stages: Vec<Stage>,
}

enum Stage {
    Conv(nn::Conv1d),
    Lstm(Vec<LstmLayer>),
    Elu,
    Up(nn::ConvT1d, usize),
    Res { block: Vec<nn::Conv1d>, shortcut: Option<nn::Conv1d> },
}

struct LstmLayer {
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    bias: Vec<f32>,
    hidden: usize,
}

fn reflect_pad(x: &[f32], t: usize, left: usize, right: usize) -> (Vec<f32>, usize) {
    let c = x.len() / t;
    let n = t + left + right;
    let mut out = vec![0.0f32; c * n];
    // Zero-extend first when the signal is shorter than the reflection, as the original does.
    let extra = left.max(right).saturating_sub(t.saturating_sub(1));
    let tt = t + extra;
    for ch in 0..c {
        let src = |i: usize| if i < t { x[ch * t + i] } else { 0.0 };
        for j in 0..n {
            let i = j as isize - left as isize;
            let r = if i < 0 {
                (-i) as usize
            } else if i as usize >= tt {
                2 * (tt - 1) - i as usize
            } else {
                i as usize
            };
            out[ch * n + j] = src(r);
        }
    }
    (out, n)
}

fn conv_same(c: &nn::Conv1d, x: &[f32], t: usize) -> (Vec<f32>, usize) {
    let total = (c.k - 1) * c.dilation + 1 - c.stride;
    let right = total / 2;
    let (p, n) = reflect_pad(x, t, total - right, right);
    let y = c.apply(&p, n);
    (y, c.out_len(n))
}

impl Encodec {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let q = format!("{prefix}quantizer.layers.");
        let mut codebooks = Vec::new();
        let mut dim = 0;
        while w.has(&format!("{q}{}.codebook.embed", codebooks.len())) {
            let (shape, e) = w.get(&format!("{q}{}.codebook.embed", codebooks.len()))?.clone();
            dim = shape[1];
            codebooks.push(e);
        }
        ensure!(!codebooks.is_empty(), "this file has no EnCodec quantizer");
        let d = format!("{prefix}decoder.layers.");
        let last = w
            .names()
            .filter_map(|n| n.strip_prefix(&d)?.split('.').next()?.parse::<usize>().ok())
            .max()
            .context("this file has no EnCodec decoder")?;
        let has_conv = |p: &str| {
            ["weight", "weight_v", "parametrizations.weight.original1"].iter().any(|s| w.has(&format!("{p}.{s}")))
        };
        let mut stages = Vec::new();
        let mut unit = 0u32;
        for i in 0..=last {
            let p = format!("{d}{i}");
            if w.has(&format!("{p}.lstm.weight_ih_l0")) {
                let mut layers = Vec::new();
                while w.has(&format!("{p}.lstm.weight_ih_l{}", layers.len())) {
                    let l = layers.len();
                    let (shape, w_ih) = w.get(&format!("{p}.lstm.weight_ih_l{l}"))?.clone();
                    let mut bias = w.vector(&format!("{p}.lstm.bias_ih_l{l}"))?;
                    nn::add(&mut bias, &w.vector(&format!("{p}.lstm.bias_hh_l{l}"))?);
                    layers.push(LstmLayer {
                        w_ih,
                        w_hh: w.vector(&format!("{p}.lstm.weight_hh_l{l}"))?,
                        bias,
                        hidden: shape[0] / 4,
                    });
                }
                stages.push(Stage::Lstm(layers));
            } else if has_conv(&format!("{p}.block.1.conv")) {
                // Residual units after each upsampling grow their first dilation by two.
                let mut block = Vec::new();
                let mut j = 1;
                while has_conv(&format!("{p}.block.{j}.conv")) {
                    block.push(nn::Conv1d::load(
                        w,
                        &format!("{p}.block.{j}.conv"),
                        1,
                        0,
                        if j == 1 { 2usize.pow(unit) } else { 1 },
                        1,
                    )?);
                    j += 2;
                }
                unit += 1;
                let shortcut = if has_conv(&format!("{p}.shortcut.conv")) {
                    Some(nn::Conv1d::load(w, &format!("{p}.shortcut.conv"), 1, 0, 1, 1)?)
                } else {
                    None
                };
                stages.push(Stage::Res { block, shortcut });
            } else if has_conv(&format!("{p}.conv")) {
                let (shape, _) = w.normed(&format!("{p}.conv"))?;
                let bias = w.get(&format!("{p}.conv.bias")).map(|(s, _)| s[0]).unwrap_or(shape[0]);
                if bias != shape[0] {
                    // A transposed convolution: (in, out, k) with k = 2 × stride.
                    let stride = shape[2] / 2;
                    stages.push(Stage::Up(nn::ConvT1d::load(w, &format!("{p}.conv"), stride, 0, 0)?, stride));
                    unit = 0;
                } else {
                    stages.push(Stage::Conv(nn::Conv1d::load(w, &format!("{p}.conv"), 1, 0, 1, 1)?));
                }
            } else {
                stages.push(Stage::Elu);
            }
        }
        Ok(Self { codebooks, dim, stages })
    }

    /// Codes (codebook-major, `frames` each) to samples at 32 kHz.
    pub fn decode(&self, codes: &[Vec<u32>]) -> Result<Vec<f32>> {
        let t = codes[0].len();
        let mut x = vec![0.0f32; self.dim * t];
        for (book, level) in self.codebooks.iter().zip(codes) {
            for (j, &c) in level.iter().enumerate() {
                let row = book
                    .get(c as usize * self.dim..(c as usize + 1) * self.dim)
                    .context("an EnCodec code is outside its codebook")?;
                for d in 0..self.dim {
                    x[d * t + j] += row[d];
                }
            }
        }
        let mut len = t;
        for stage in &self.stages {
            match stage {
                Stage::Conv(c) => (x, len) = conv_same(c, &x, len),
                Stage::Elu => x.par_iter_mut().for_each(|v| {
                    if *v < 0.0 {
                        *v = v.exp_m1()
                    }
                }),
                Stage::Up(c, stride) => {
                    let (y, l) = c.apply(&x, len);
                    let total = 2 * stride - stride;
                    let right = total / 2;
                    let left = total - right;
                    let channels = y.len() / l;
                    let keep = l - left - right;
                    x = (0..channels).flat_map(|ch| y[ch * l + left..ch * l + left + keep].iter().copied()).collect();
                    len = keep;
                }
                Stage::Res { block, shortcut } => {
                    let mut h = x.clone();
                    for c in block {
                        h.par_iter_mut().for_each(|v| {
                            if *v < 0.0 {
                                *v = v.exp_m1()
                            }
                        });
                        h = conv_same(c, &h, len).0;
                    }
                    let skip = match shortcut {
                        Some(s) => conv_same(s, &x, len).0,
                        None => x.clone(),
                    };
                    nn::add(&mut h, &skip);
                    x = h;
                }
                Stage::Lstm(layers) => {
                    let c = x.len() / len;
                    let mut seq: Vec<Vec<f32>> = (0..len).map(|j| (0..c).map(|ch| x[ch * len + j]).collect()).collect();
                    let input = seq.clone();
                    for l in layers {
                        seq = l.run(&seq);
                    }
                    for (j, (o, i)) in seq.iter().zip(&input).enumerate() {
                        for ch in 0..c {
                            x[ch * len + j] = o[ch] + i[ch];
                        }
                    }
                }
            }
        }
        Ok(x)
    }
}

impl LstmLayer {
    fn run(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let h = self.hidden;
        let inp = self.w_ih.len() / (4 * h);
        let (mut state, mut cell) = (vec![0.0f32; h], vec![0.0f32; h]);
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let mut out = Vec::with_capacity(seq.len());
        for x in seq {
            let gates: Vec<f32> = (0..4 * h)
                .into_par_iter()
                .map(|r| {
                    let a: f32 = self.w_ih[r * inp..(r + 1) * inp].iter().zip(x).map(|(w, v)| w * v).sum();
                    let b: f32 = self.w_hh[r * h..(r + 1) * h].iter().zip(&state).map(|(w, v)| w * v).sum();
                    a + b + self.bias[r]
                })
                .collect();
            for j in 0..h {
                let (i, f, g, o) =
                    (sigmoid(gates[j]), sigmoid(gates[h + j]), gates[2 * h + j].tanh(), sigmoid(gates[3 * h + j]));
                cell[j] = f * cell[j] + i * g;
                state[j] = o * cell[j].tanh();
            }
            out.push(state.clone());
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
/// Makes `seconds` of music for `prompt` with the MusicGen checkpoint at `path`; 32 kHz samples.
/// `heads` and `t5_head_dim` override the usual 64-wide attention heads (for small test models).
pub fn compose(
    path: &Path,
    prompt: &str,
    seconds: f32,
    cfg: f32,
    temperature: f32,
    seed: u64,
    heads: Option<(usize, usize)>,
    stock: t5::Stock,
    watch: &dyn Watch,
) -> Result<(Vec<f32>, u32)> {
    watch.stage("Loading the music model");
    let store = Store::open(&[path])?;
    let root = store.view("");
    let model = MusicGen::load(&root, heads.map(|h| h.0))?;
    let encoder = t5::T5::load(&root.at("text_encoder."), Some(heads.map_or(64, |h| h.1)))?;
    let tokenizer = t5::Tokenizer::builtin(stock)?;
    watch.stage("Reading the prompt");
    let mut ids = tokenizer.encode(prompt);
    ids.truncate(255);
    ids.push(tokenizer.eos);
    let states = model.project(&encoder.encode(&ids)?, ids.len())?;
    drop(encoder);
    let frames = ((seconds.clamp(0.1, 60.0) * FRAME_RATE as f32).round() as usize).max(1);
    watch.stage("Writing the music");
    let codes = model.generate(
        &states,
        ids.len(),
        frames,
        cfg,
        SamplingParams {
            temperature,
            top_k: 250,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 0,
            seed,
            min_p: 0.0,
            presence_penalty: 0.0,
            ..Default::default()
        },
        watch,
    )?;
    watch.stage("Turning codes into sound");
    let weights = Weights::open(path)?;
    let codec = Encodec::load(&weights, "audio_encoder.")?;
    Ok((codec.decode(&codes)?, 32_000))
}
