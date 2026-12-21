//! LTX-2 and LTX-2.3 from Lightricks: one transformer that denoises a video and its soundtrack together. Two token
//! streams (video patches and audio frames) each run self-attention, read the prompt, then read each other (audio to
//! video and video to audio) before their feed-forwards. The prompt is Gemma 3's hidden states from every layer,
//! normalized, projected and refined by two small "connector" transformers (one per stream) that also fill the unused
//! prompt positions with learned registers. Weights use the official names (the single-file checkpoints, the
//! community GGUF quantizations and their side files), with or without the `model.diffusion_model.` prefix.

use super::ops::{self, Linear};
use super::store::View;
use anyhow::{Context as _, Result, ensure};
use rayon::prelude::*;

const EPS: f32 = 1e-6;

/// The tensor every LTX-2 transformer has.
pub fn present(v: &View<'_>) -> bool {
    v.has("audio_adaln_single.linear.weight") && v.has("transformer_blocks.0.audio_to_video_attn.to_q.weight")
}

/// `x / rms(x)` over each `width`-wide row, times `weight` when given.
fn rms_norm(x: &[f32], width: usize, weight: Option<&[f32]>) -> Vec<f32> {
    let mut out = x.to_vec();
    out.par_chunks_mut(width).for_each(|row| {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let inv = 1.0 / (mean + EPS).sqrt();
        match weight {
            Some(w) => row.iter_mut().zip(w).for_each(|(v, s)| *v *= inv * s),
            None => row.iter_mut().for_each(|v| *v *= inv),
        }
    });
    out
}

/// `x * (1 + scale) + shift`, the same shift and scale for every row.
fn modulate(x: &mut [f32], shift: &[f32], scale: &[f32]) {
    let width = shift.len();
    x.par_chunks_mut(width).for_each(|row| {
        for i in 0..width {
            row[i] = row[i] * (1.0 + scale[i]) + shift[i];
        }
    });
}

/// Row `k` of a (rows, width) modulation table plus the matching slice of a timestep embedding.
fn param(table: &[f32], emb: &[f32], k: usize, width: usize) -> Vec<f32> {
    table[k * width..(k + 1) * width].iter().zip(&emb[k * width..(k + 1) * width]).map(|(a, b)| a + b).collect()
}

/// Rotary angles in LTX's "split" layout: within each head the first half of the channels pairs with the second.
/// Positions are fractions of the model's largest position on each axis; the frequencies span `theta^0..theta^1`
/// times pi/2, and leading pairs left over when the width does not divide evenly stay unrotated.
pub struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    heads: usize,
    half: usize,
}

impl Rope {
    /// `grid` is (tokens, axes) row-major; `dim` the attention width the angles are for.
    pub fn new(grid: &[f32], axes: usize, dim: usize, heads: usize, theta: f64) -> Self {
        let n = dim / (2 * axes);
        let freqs = cascade_reach::spread_frequencies(n, theta);
        let pairs = dim / 2;
        let pad = pairs - n * axes;
        let tokens = grid.len() / axes;
        let mut cos = vec![1.0f32; tokens * pairs];
        let mut sin = vec![0.0f32; tokens * pairs];
        cos.par_chunks_mut(pairs).zip(sin.par_chunks_mut(pairs)).enumerate().for_each(|(t, (c, s))| {
            for (i, f) in freqs.iter().enumerate() {
                for a in 0..axes {
                    let angle = (grid[t * axes + a] * 2.0 - 1.0) * f;
                    c[pad + i * axes + a] = angle.cos();
                    s[pad + i * axes + a] = angle.sin();
                }
            }
        });
        Self { cos, sin, heads, half: pairs / heads }
    }

    fn apply(&self, x: &mut [f32]) {
        let (half, heads) = (self.half, self.heads);
        let width = heads * 2 * half;
        x.par_chunks_mut(width).enumerate().for_each(|(t, row)| {
            let (c, s) = (
                &self.cos[t * heads * half..(t + 1) * heads * half],
                &self.sin[t * heads * half..(t + 1) * heads * half],
            );
            for h in 0..heads {
                let (ch, sh) = (&c[h * half..(h + 1) * half], &s[h * half..(h + 1) * half]);
                cascade_reach::rotate(
                    &mut row[h * 2 * half..(h + 1) * 2 * half],
                    2 * half,
                    2 * half,
                    cascade_reach::Layout::Halves,
                    ch,
                    sh,
                    false,
                );
            }
        });
    }
}

struct Attention<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    out: Linear<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// LTX-2.3: a learned per-head gate, `2 * sigmoid`, on the attention output.
    gate: Option<Linear<'a>>,
    heads: usize,
}

impl<'a> Attention<'a> {
    fn load(v: &View<'a>, p: &str, heads: usize) -> Result<Self> {
        let gate = format!("{p}.to_gate_logits");
        Ok(Self {
            q: Linear::load(v, &format!("{p}.to_q"))?,
            k: Linear::load(v, &format!("{p}.to_k"))?,
            v: Linear::load(v, &format!("{p}.to_v"))?,
            out: Linear::load(v, &format!("{p}.to_out.0"))?,
            q_norm: v.vector(&format!("{p}.q_norm.weight"))?,
            k_norm: v.vector(&format!("{p}.k_norm.weight"))?,
            gate: if v.has(&format!("{gate}.weight")) { Some(Linear::load(v, &gate)?) } else { None },
            heads,
        })
    }

    /// `x` (n rows) attends to `context` (m rows), or to itself. A perturbed attention (spatio-temporal guidance)
    /// skips the scores and passes the values straight through.
    fn forward(
        &self,
        x: &[f32],
        n: usize,
        context: Option<(&[f32], usize)>,
        rope: Option<(&Rope, &Rope)>,
        perturbed: bool,
    ) -> Result<Vec<f32>> {
        let (c, m) = context.unwrap_or((x, n));
        let value = self.v.apply(c, m)?;
        let mut h = if perturbed {
            value
        } else {
            let inner = self.q.out();
            let mut q = rms_norm(&self.q.apply(x, n)?, inner, Some(&self.q_norm));
            let mut k = rms_norm(&self.k.apply(c, m)?, self.k.out(), Some(&self.k_norm));
            if let Some((rq, rk)) = rope {
                rq.apply(&mut q);
                rk.apply(&mut k);
            }
            ops::attention(&q, n, &k, &value, m, self.heads, false, None)
        };
        if let Some(gate) = &self.gate {
            let logits = gate.apply(x, n)?;
            let width = h.len() / n;
            let dim = width / self.heads;
            h.par_chunks_mut(width).zip(logits.par_chunks(self.heads)).for_each(|(row, g)| {
                for (head, l) in g.iter().enumerate() {
                    let s = 2.0 / (1.0 + (-l).exp());
                    row[head * dim..(head + 1) * dim].iter_mut().for_each(|v| *v *= s);
                }
            });
        }
        self.out.apply(&h, n)
    }
}

struct FeedForward<'a> {
    up: Linear<'a>,
    down: Linear<'a>,
}

impl<'a> FeedForward<'a> {
    fn load(v: &View<'a>, p: &str) -> Result<Self> {
        Ok(Self { up: Linear::load(v, &format!("{p}.net.0.proj"))?, down: Linear::load(v, &format!("{p}.net.2"))? })
    }

    fn forward(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let mut h = self.up.apply(x, n)?;
        ops::map(&mut h, ops::gelu_tanh);
        self.down.apply(&h, n)
    }
}

/// A timestep to modulation values: sinusoids, a two-layer MLP (the "embedded timestep"), then SiLU and a linear.
struct AdaSingle<'a> {
    first: Linear<'a>,
    second: Linear<'a>,
    linear: Linear<'a>,
}

impl<'a> AdaSingle<'a> {
    fn load(v: &View<'a>, p: &str) -> Result<Self> {
        Ok(Self {
            first: Linear::load(v, &format!("{p}.emb.timestep_embedder.linear_1"))?,
            second: Linear::load(v, &format!("{p}.emb.timestep_embedder.linear_2"))?,
            linear: Linear::load(v, &format!("{p}.linear"))?,
        })
    }

    fn optional(v: &View<'a>, p: &str) -> Result<Option<Self>> {
        if v.has(&format!("{p}.linear.weight")) { Ok(Some(Self::load(v, p)?)) } else { Ok(None) }
    }

    /// (modulation, embedded timestep).
    fn embed(&self, t: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut h = self.first.vec(&ops::timestep_embedding(t, 256, 10000.0))?;
        ops::map(&mut h, ops::silu);
        let embedded = self.second.vec(&h)?;
        let mut s = embedded.clone();
        ops::map(&mut s, ops::silu);
        Ok((self.linear.vec(&s)?, embedded))
    }
}

struct Block<'a> {
    attn1: Attention<'a>,
    audio_attn1: Attention<'a>,
    attn2: Attention<'a>,
    audio_attn2: Attention<'a>,
    a2v: Attention<'a>,
    v2a: Attention<'a>,
    ff: FeedForward<'a>,
    audio_ff: FeedForward<'a>,
    /// (6 or 9, width): shift, scale and gate for self-attention and the feed-forward, then (LTX-2.3) for the query of
    /// the prompt attention.
    table: Vec<f32>,
    audio_table: Vec<f32>,
    /// LTX-2.3: shift and scale for the prompt itself.
    prompt_table: Option<Vec<f32>>,
    audio_prompt_table: Option<Vec<f32>>,
    /// (5, width): a2v scale, a2v shift, v2a scale, v2a shift, gate.
    cross_table: Vec<f32>,
    audio_cross_table: Vec<f32>,
}

/// Which variant of the model a pass runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pass {
    Full,
    /// Spatio-temporal guidance: self-attention in the chosen blocks passes its values through.
    Perturbed,
    /// The streams do not read each other.
    Isolated,
}

/// Rotary angles for one video size and audio length.
pub struct Positions {
    video: Rope,
    audio: Rope,
    video_cross: Rope,
    audio_cross: Rope,
}

/// The per-step modulation values.
struct Embeds {
    video: Vec<f32>,
    audio: Vec<f32>,
    video_out: Vec<f32>,
    audio_out: Vec<f32>,
    video_cross: Vec<f32>,
    audio_cross: Vec<f32>,
    a2v_gate: Vec<f32>,
    v2a_gate: Vec<f32>,
    prompt: Option<Vec<f32>>,
    audio_prompt: Option<Vec<f32>>,
}

/// The prompt as both streams read it: (tokens, width) each, already through the caption projections.
pub struct Context {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    pub tokens: usize,
}

pub struct Ltx2<'a> {
    pub dim: usize,
    pub audio_dim: usize,
    pub channels: usize,
    pub audio_channels: usize,
    heads: usize,
    audio_heads: usize,
    proj_in: Linear<'a>,
    audio_proj_in: Linear<'a>,
    proj_out: Linear<'a>,
    audio_proj_out: Linear<'a>,
    time: AdaSingle<'a>,
    audio_time: AdaSingle<'a>,
    video_cross: AdaSingle<'a>,
    audio_cross: AdaSingle<'a>,
    a2v_gate: AdaSingle<'a>,
    v2a_gate: AdaSingle<'a>,
    prompt: Option<AdaSingle<'a>>,
    audio_prompt: Option<AdaSingle<'a>>,
    caption: Option<FeedForwardPair<'a>>,
    audio_caption: Option<FeedForwardPair<'a>>,
    table: Vec<f32>,
    audio_table: Vec<f32>,
    blocks: Vec<Block<'a>>,
    /// Blocks whose self-attention a perturbed pass skips.
    pub perturbed_blocks: Vec<usize>,
    pub theta: f64,
}

/// PixArt's caption projection: linear, tanh GELU, linear.
struct FeedForwardPair<'a> {
    first: Linear<'a>,
    second: Linear<'a>,
}

impl<'a> FeedForwardPair<'a> {
    fn optional(v: &View<'a>, p: &str) -> Result<Option<Self>> {
        if !v.has(&format!("{p}.linear_1.weight")) {
            return Ok(None);
        }
        Ok(Some(Self {
            first: Linear::load(v, &format!("{p}.linear_1"))?,
            second: Linear::load(v, &format!("{p}.linear_2"))?,
        }))
    }

    fn forward(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let mut h = self.first.apply(x, n)?;
        ops::map(&mut h, ops::gelu_tanh);
        self.second.apply(&h, n)
    }
}

impl<'a> Ltx2<'a> {
    /// `head_dim` and `audio_head_dim` default to LTX-2's 128 and 64.
    pub fn load(v: &View<'a>, head_dim: Option<usize>, audio_head_dim: Option<usize>) -> Result<Self> {
        let proj_in = Linear::load(v, "patchify_proj")?;
        let audio_proj_in = Linear::load(v, "audio_patchify_proj")?;
        let (dim, audio_dim) = (proj_in.out(), audio_proj_in.out());
        let config =
            |k: &str| v.config("transformer").and_then(|c| c.get(k)).and_then(|x| x.as_u64()).map(|x| x as usize);
        let heads = dim / head_dim.or(config("attention_head_dim")).unwrap_or(128);
        let audio_heads = audio_dim / audio_head_dim.or(config("audio_attention_head_dim")).unwrap_or(64);
        let layers = v.count("transformer_blocks.");
        ensure!(layers > 0, "the model has no transformer blocks");
        let blocks = (0..layers)
            .map(|i| -> Result<Block<'a>> {
                let p = format!("transformer_blocks.{i}");
                let opt = |name: &str| v.optional(&format!("{p}.{name}"));
                Ok(Block {
                    attn1: Attention::load(v, &format!("{p}.attn1"), heads)?,
                    audio_attn1: Attention::load(v, &format!("{p}.audio_attn1"), audio_heads)?,
                    attn2: Attention::load(v, &format!("{p}.attn2"), heads)?,
                    audio_attn2: Attention::load(v, &format!("{p}.audio_attn2"), audio_heads)?,
                    a2v: Attention::load(v, &format!("{p}.audio_to_video_attn"), audio_heads)?,
                    v2a: Attention::load(v, &format!("{p}.video_to_audio_attn"), audio_heads)?,
                    ff: FeedForward::load(v, &format!("{p}.ff"))?,
                    audio_ff: FeedForward::load(v, &format!("{p}.audio_ff"))?,
                    table: v.vector(&format!("{p}.scale_shift_table"))?,
                    audio_table: v.vector(&format!("{p}.audio_scale_shift_table"))?,
                    prompt_table: opt("prompt_scale_shift_table")?,
                    audio_prompt_table: opt("audio_prompt_scale_shift_table")?,
                    cross_table: v.vector(&format!("{p}.scale_shift_table_a2v_ca_video"))?,
                    audio_cross_table: v.vector(&format!("{p}.scale_shift_table_a2v_ca_audio"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dim,
            audio_dim,
            channels: proj_in.inp(),
            audio_channels: audio_proj_in.inp(),
            heads,
            audio_heads,
            proj_out: Linear::load(v, "proj_out")?,
            audio_proj_out: Linear::load(v, "audio_proj_out")?,
            proj_in,
            audio_proj_in,
            time: AdaSingle::load(v, "adaln_single")?,
            audio_time: AdaSingle::load(v, "audio_adaln_single")?,
            video_cross: AdaSingle::load(v, "av_ca_video_scale_shift_adaln_single")?,
            audio_cross: AdaSingle::load(v, "av_ca_audio_scale_shift_adaln_single")?,
            a2v_gate: AdaSingle::load(v, "av_ca_a2v_gate_adaln_single")?,
            v2a_gate: AdaSingle::load(v, "av_ca_v2a_gate_adaln_single")?,
            prompt: AdaSingle::optional(v, "prompt_adaln_single")?,
            audio_prompt: AdaSingle::optional(v, "audio_prompt_adaln_single")?,
            caption: FeedForwardPair::optional(v, "caption_projection")?,
            audio_caption: FeedForwardPair::optional(v, "audio_caption_projection")?,
            table: v.vector("scale_shift_table")?,
            audio_table: v.vector("audio_scale_shift_table")?,
            perturbed_blocks: if layers > 28 { vec![28] } else { Vec::new() },
            blocks,
            theta: 10000.0,
        })
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// The prompt width the transformer reads before its caption projections (the connectors' output).
    pub fn reads_projected_prompt(&self) -> bool {
        self.caption.is_none()
    }

    /// The connectors' output through the caption projections (LTX-2), or as it is (LTX-2.3 projects earlier).
    pub fn context(&self, video: &[f32], audio: &[f32], tokens: usize) -> Result<Context> {
        let video = match &self.caption {
            Some(c) => c.forward(video, tokens)?,
            None => video.to_vec(),
        };
        let audio = match &self.audio_caption {
            Some(c) => c.forward(audio, tokens)?,
            None => audio.to_vec(),
        };
        Ok(Context { video, audio, tokens })
    }

    /// Rotary angles for `frames` x `height` x `width` latent patches at `fps`, and `audio_frames` audio latents.
    /// Video positions are each patch's centre in seconds and pixels (scale factors 8, 32, 32, shifted so the first
    /// frame, which the autoencoder keeps on its own, starts at 0); audio positions are centres in seconds.
    pub fn positions(&self, frames: usize, height: usize, width: usize, fps: f32, audio_frames: usize) -> Positions {
        let time = |f: usize| -> f32 {
            let start = ((f * 8) as f32 + 1.0 - 8.0).max(0.0) / fps;
            let end = (((f + 1) * 8) as f32 + 1.0 - 8.0).max(0.0) / fps;
            (start + end) / 2.0
        };
        let mut grid = Vec::with_capacity(frames * height * width * 3);
        let mut times = Vec::with_capacity(frames * height * width);
        for f in 0..frames {
            let t = time(f);
            for h in 0..height {
                for w in 0..width {
                    let (y, x) = ((h * 32 + (h + 1) * 32) as f32 / 2.0, (w * 32 + (w + 1) * 32) as f32 / 2.0);
                    grid.extend([t / 20.0, y / 2048.0, x / 2048.0]);
                    times.push(t / 20.0);
                }
            }
        }
        let audio_time = |f: usize| -> f32 {
            let start = ((f * 4) as f32 + 1.0 - 4.0).max(0.0) * 160.0 / 16000.0;
            let end = (((f + 1) * 4) as f32 + 1.0 - 4.0).max(0.0) * 160.0 / 16000.0;
            (start + end) / 2.0 / 20.0
        };
        let audio: Vec<f32> = (0..audio_frames).map(audio_time).collect();
        let cross = self.blocks[0].a2v.q.out();
        Positions {
            video: Rope::new(&grid, 3, self.dim, self.heads, self.theta),
            audio: Rope::new(&audio, 1, self.audio_dim, self.audio_heads, self.theta),
            video_cross: Rope::new(&times, 1, cross, self.heads, self.theta),
            audio_cross: Rope::new(&audio, 1, cross, self.audio_heads, self.theta),
        }
    }

    fn embeds(&self, t: f32) -> Result<Embeds> {
        let (video, video_out) = self.time.embed(t)?;
        let (audio, audio_out) = self.audio_time.embed(t)?;
        Ok(Embeds {
            video,
            audio,
            video_out,
            audio_out,
            video_cross: self.video_cross.embed(t)?.0,
            audio_cross: self.audio_cross.embed(t)?.0,
            a2v_gate: self.a2v_gate.embed(t)?.0,
            v2a_gate: self.v2a_gate.embed(t)?.0,
            prompt: self.prompt.as_ref().map(|p| p.embed(t).map(|e| e.0)).transpose()?,
            audio_prompt: self.audio_prompt.as_ref().map(|p| p.embed(t).map(|e| e.0)).transpose()?,
        })
    }

    /// Velocities for the video latents (n, channels) and audio latents (m, audio channels) at timestep `t`
    /// (sigma times 1000).
    pub fn forward(
        &self,
        video: &[f32],
        audio: &[f32],
        context: &Context,
        positions: &Positions,
        t: f32,
        pass: Pass,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (nv, na) = (video.len() / self.channels, audio.len() / self.audio_channels);
        let e = self.embeds(t)?;
        let mut x = self.proj_in.apply(video, nv)?;
        let mut a = self.audio_proj_in.apply(audio, na)?;
        for (i, block) in self.blocks.iter().enumerate() {
            let perturbed = pass == Pass::Perturbed && self.perturbed_blocks.contains(&i);
            self.block(block, &mut x, nv, &mut a, na, context, positions, &e, perturbed, pass != Pass::Isolated)?;
        }
        let out = |h: &[f32],
                   width: usize,
                   table: &[f32],
                   embedded: &[f32],
                   proj: &Linear<'a>,
                   n: usize|
         -> Result<Vec<f32>> {
            let mut h = ops::LayerNorm::plain(1e-6).apply(h, width);
            modulate(
                &mut h,
                &param(table, &[embedded, embedded].concat(), 0, width),
                &param(table, &[embedded, embedded].concat(), 1, width),
            );
            proj.apply(&h, n)
        };
        Ok((
            out(&x, self.dim, &self.table, &e.video_out, &self.proj_out, nv)?,
            out(&a, self.audio_dim, &self.audio_table, &e.audio_out, &self.audio_proj_out, na)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        b: &Block<'a>,
        x: &mut Vec<f32>,
        nv: usize,
        a: &mut Vec<f32>,
        na: usize,
        ctx: &Context,
        pos: &Positions,
        e: &Embeds,
        perturbed: bool,
        cross: bool,
    ) -> Result<()> {
        let (d, ad) = (self.dim, self.audio_dim);
        let vp = |k: usize| param(&b.table, &e.video, k, d);
        let ap = |k: usize| param(&b.audio_table, &e.audio, k, ad);

        // Self-attention.
        let mut h = rms_norm(x, d, None);
        modulate(&mut h, &vp(0), &vp(1));
        let o = b.attn1.forward(&h, nv, None, Some((&pos.video, &pos.video)), perturbed)?;
        ops::add_gated(x, &vp(2), &o);
        let mut h = rms_norm(a, ad, None);
        modulate(&mut h, &ap(0), &ap(1));
        let o = b.audio_attn1.forward(&h, na, None, Some((&pos.audio, &pos.audio)), perturbed)?;
        ops::add_gated(a, &ap(2), &o);

        // The prompt.
        let prompt = |x: &mut Vec<f32>,
                      width: usize,
                      n: usize,
                      attn: &Attention<'a>,
                      text: &[f32],
                      q: Option<[Vec<f32>; 3]>,
                      kv: Option<(&Vec<f32>, &Vec<f32>)>|
         -> Result<()> {
            let mut h = rms_norm(x, width, None);
            if let Some([shift, scale, _]) = &q {
                modulate(&mut h, shift, scale);
            }
            let text = match kv {
                Some((table, emb)) => {
                    let mut t = text.to_vec();
                    modulate(&mut t, &param(table, emb, 0, width), &param(table, emb, 1, width));
                    t
                }
                None => text.to_vec(),
            };
            let o = attn.forward(&h, n, Some((&text, ctx.tokens)), None, false)?;
            match &q {
                Some([_, _, gate]) => ops::add_gated(x, gate, &o),
                None => ops::add(x, &o),
            }
            Ok(())
        };
        let video_q = (b.table.len() / d >= 9).then(|| [vp(6), vp(7), vp(8)]);
        let audio_q = (b.audio_table.len() / ad >= 9).then(|| [ap(6), ap(7), ap(8)]);
        let video_kv = b.prompt_table.as_ref().zip(e.prompt.as_ref());
        let audio_kv = b.audio_prompt_table.as_ref().zip(e.audio_prompt.as_ref());
        prompt(x, d, nv, &b.attn2, &ctx.video, video_q, video_kv)?;
        prompt(a, ad, na, &b.audio_attn2, &ctx.audio, audio_q, audio_kv)?;

        // The streams read each other.
        if cross {
            let nx = rms_norm(x, d, None);
            let naud = rms_norm(a, ad, None);
            let vc = |k: usize| param(&b.cross_table, &e.video_cross, k, d);
            let ac = |k: usize| param(&b.audio_cross_table, &e.audio_cross, k, ad);
            let gate = |table: &[f32], emb: &[f32], width: usize| -> Vec<f32> {
                table[4 * width..5 * width].iter().zip(emb).map(|(t, g)| t + g).collect()
            };
            let mut q = nx.clone();
            modulate(&mut q, &vc(1), &vc(0));
            let mut kv = naud.clone();
            modulate(&mut kv, &ac(1), &ac(0));
            let o = b.a2v.forward(&q, nv, Some((&kv, na)), Some((&pos.video_cross, &pos.audio_cross)), false)?;
            ops::add_gated(x, &gate(&b.cross_table, &e.a2v_gate, d), &o);
            let mut q = naud;
            modulate(&mut q, &ac(3), &ac(2));
            let mut kv = nx;
            modulate(&mut kv, &vc(3), &vc(2));
            let o = b.v2a.forward(&q, na, Some((&kv, nv)), Some((&pos.audio_cross, &pos.video_cross)), false)?;
            ops::add_gated(a, &gate(&b.audio_cross_table, &e.v2a_gate, ad), &o);
        }

        // Feed-forwards.
        let mut h = rms_norm(x, d, None);
        modulate(&mut h, &vp(3), &vp(4));
        let o = b.ff.forward(&h, nv)?;
        ops::add_gated(x, &vp(5), &o);
        let mut h = rms_norm(a, ad, None);
        modulate(&mut h, &ap(3), &ap(4));
        let o = b.audio_ff.forward(&h, na)?;
        ops::add_gated(a, &ap(5), &o);
        Ok(())
    }
}

struct ConnectorBlock<'a> {
    attn: Attention<'a>,
    ff: FeedForward<'a>,
}

/// A small transformer over the prompt: the prompt's tokens first, learned registers after them up to the full
/// length, rotary positions over the whole sequence, no mask.
pub struct Connector<'a> {
    blocks: Vec<ConnectorBlock<'a>>,
    registers: Vec<f32>,
    pub dim: usize,
    heads: usize,
    base_length: f32,
}

impl<'a> Connector<'a> {
    pub fn load(v: &View<'a>, p: &str, head_dim: usize) -> Result<Self> {
        let registers =
            v.vector(&format!("{p}.learnable_registers")).with_context(|| format!("the model has no {p}"))?;
        let layers = v.count(&format!("{p}.transformer_1d_blocks."));
        let first = Linear::load(v, &format!("{p}.transformer_1d_blocks.0.attn1.to_q"))?;
        let dim = first.out();
        let heads = dim / head_dim;
        let blocks = (0..layers)
            .map(|i| -> Result<ConnectorBlock<'a>> {
                let b = format!("{p}.transformer_1d_blocks.{i}");
                Ok(ConnectorBlock {
                    attn: Attention::load(v, &format!("{b}.attn1"), heads)?,
                    ff: FeedForward::load(v, &format!("{b}.ff"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { blocks, registers, dim, heads, base_length: 4096.0 })
    }

    /// `x` (n, dim) prompt rows to (length, dim).
    pub fn forward(&self, x: &[f32], n: usize, length: usize, theta: f64) -> Result<Vec<f32>> {
        let d = self.dim;
        let count = self.registers.len() / d;
        ensure!(
            count > 0 && length.is_multiple_of(count),
            "the prompt length {length} is not a multiple of the {count} registers"
        );
        let n = n.min(length);
        let mut h = x[..n * d].to_vec();
        for p in n..length {
            h.extend_from_slice(&self.registers[(p % count) * d..(p % count + 1) * d]);
        }
        let grid: Vec<f32> = (0..length).map(|p| p as f32 / self.base_length).collect();
        let rope = Rope::new(&grid, 1, d, self.heads, theta);
        for b in &self.blocks {
            let o = b.attn.forward(&rms_norm(&h, d, None), length, None, Some((&rope, &rope)), false)?;
            ops::add(&mut h, &o);
            let o = b.ff.forward(&rms_norm(&h, d, None), length)?;
            ops::add(&mut h, &o);
        }
        Ok(rms_norm(&h, d, None))
    }
}

/// From Gemma's hidden states to what the two connectors read.
enum Projection<'a> {
    /// LTX-2: every layer scaled into a fixed range over the prompt, then one shared projection.
    Shared(Linear<'a>),
    /// LTX-2.3: every token's layers RMS-normalized, then a projection per stream straight to its width.
    PerStream(Linear<'a>, Linear<'a>),
}

pub struct TextHead<'a> {
    projection: Projection<'a>,
    pub video: Connector<'a>,
    pub audio: Connector<'a>,
}

impl<'a> TextHead<'a> {
    pub fn present(v: &View<'_>) -> bool {
        v.has("video_embeddings_connector.learnable_registers")
            && (v.has("text_embedding_projection.aggregate_embed.weight")
                || v.has("text_embedding_projection.video_aggregate_embed.weight"))
    }

    /// `head_dim`s default to 128 for video and, for LTX-2.3's narrower audio connector, 64.
    pub fn load(v: &View<'a>, video_head_dim: Option<usize>, audio_head_dim: Option<usize>) -> Result<Self> {
        let projection = if v.has("text_embedding_projection.aggregate_embed.weight") {
            Projection::Shared(Linear::load(v, "text_embedding_projection.aggregate_embed")?)
        } else {
            Projection::PerStream(
                Linear::load(v, "text_embedding_projection.video_aggregate_embed")?,
                Linear::load(v, "text_embedding_projection.audio_aggregate_embed")?,
            )
        };
        let config =
            |k: &str| v.config("transformer").and_then(|c| c.get(k)).and_then(|x| x.as_u64()).map(|x| x as usize);
        let video_head_dim = video_head_dim.or(config("connector_attention_head_dim"));
        let audio_head_dim = audio_head_dim.or(config("audio_connector_attention_head_dim"));
        let video = Connector::load(v, "video_embeddings_connector", video_head_dim.unwrap_or(128))?;
        let audio_width = Linear::load(v, "audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q")?.out();
        let audio_head =
            audio_head_dim.unwrap_or(if audio_width == video.dim { video_head_dim.unwrap_or(128) } else { 64 });
        let audio = Connector::load(v, "audio_embeddings_connector", audio_head)?;
        Ok(Self { projection, video, audio })
    }

    /// The number of hidden states (embeddings plus layers) the projection expects, for a given encoder width.
    pub fn layers(&self, width: usize) -> usize {
        let inputs = match &self.projection {
            Projection::Shared(l) => l.inp(),
            Projection::PerStream(l, _) => l.inp(),
        };
        inputs / width.max(1)
    }

    /// `hidden` holds the encoder's states for the prompt's `n` tokens, one (n, width) list per layer; returns the
    /// video and audio prompts, `length` rows each.
    pub fn encode(
        &self,
        hidden: &[Vec<f32>],
        n: usize,
        width: usize,
        length: usize,
        theta: f64,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let layers = hidden.len();
        ensure!(
            layers == self.layers(width),
            "the text encoder gave {layers} hidden states but the model reads {}",
            self.layers(width)
        );
        ensure!(n > 0, "the prompt is empty");
        let n = n.min(length);
        let stacked = |scale: &(dyn Fn(usize, usize, f32) -> f32 + Sync)| -> Vec<f32> {
            let mut out = vec![0.0f32; n * width * layers];
            out.par_chunks_mut(width * layers).enumerate().for_each(|(t, row)| {
                for h in 0..width {
                    for (l, states) in hidden.iter().enumerate() {
                        row[h * layers + l] = scale(t, l, states[t * width + h]);
                    }
                }
            });
            out
        };
        let (video_in, audio_in) = match &self.projection {
            Projection::Shared(proj) => {
                // Per layer: subtract the mean over the prompt and divide by the range, times 8.
                let stats: Vec<(f32, f32)> = hidden
                    .par_iter()
                    .map(|states| {
                        let values = &states[..n * width];
                        let sum: f32 = values.iter().sum();
                        let mean = sum / ((n * width) as f32 + 1e-6);
                        let (lo, hi) = values
                            .iter()
                            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
                        (mean, 8.0 / (hi - lo + 1e-6))
                    })
                    .collect();
                let x = stacked(&|_, l, v| (v - stats[l].0) * stats[l].1);
                let p = proj.apply(&x, n)?;
                (p.clone(), p)
            }
            Projection::PerStream(video, audio) => {
                let inv: Vec<f32> = (0..n * layers)
                    .into_par_iter()
                    .map(|i| {
                        let (t, l) = (i / layers, i % layers);
                        let row = &hidden[l][t * width..(t + 1) * width];
                        1.0 / (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + 1e-6).sqrt()
                    })
                    .collect();
                let x = stacked(&|t, l, v| v * inv[t * layers + l]);
                let scaled = |s: f32| -> Vec<f32> { x.iter().map(|v| v * s).collect() };
                let vs = (video.out() as f32 / width as f32).sqrt();
                let as_ = (audio.out() as f32 / width as f32).sqrt();
                (video.apply(&scaled(vs), n)?, audio.apply(&scaled(as_), n)?)
            }
        };
        Ok((self.video.forward(&video_in, n, length, theta)?, self.audio.forward(&audio_in, n, length, theta)?))
    }
}

/// Guidance strengths. 1 (or 0 for the perturbed and isolated passes) turns a pass off.
#[derive(Clone, Copy, Debug)]
pub struct Guidance {
    pub cfg: f32,
    pub audio_cfg: f32,
    pub stg: f32,
    pub audio_stg: f32,
    pub modality: f32,
    pub audio_modality: f32,
    pub rescale: f32,
    pub audio_rescale: f32,
}

impl Guidance {
    pub fn off() -> Self {
        Self {
            cfg: 1.0,
            audio_cfg: 1.0,
            stg: 0.0,
            audio_stg: 0.0,
            modality: 1.0,
            audio_modality: 1.0,
            rescale: 0.0,
            audio_rescale: 0.0,
        }
    }

    pub fn dev() -> Self {
        Self {
            cfg: 3.0,
            audio_cfg: 7.0,
            stg: 1.0,
            audio_stg: 1.0,
            modality: 3.0,
            audio_modality: 3.0,
            rescale: 0.7,
            audio_rescale: 0.7,
        }
    }
}

/// The distilled models' fixed noise levels (then 0).
pub const DISTILLED_SIGMAS: [f64; 8] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875];

/// The full models' noise levels: evenly spaced, shifted by the number of video tokens and stretched so the last
/// one is 0.1, then 0.
pub fn sigmas(steps: usize, video_tokens: usize) -> Vec<f32> {
    let steps = steps.max(1);
    let mu = {
        let m = (2.05 - 0.95) / (4096.0 - 1024.0);
        video_tokens as f64 * m + (0.95 - m * 1024.0)
    };
    let raw: Vec<f32> =
        (0..steps)
            .map(|i| {
                if steps == 1 { 1.0 } else { (1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1) as f64) as f32 }
            })
            .collect();
    let e = mu.exp() as f32;
    let shifted: Vec<f32> = raw.iter().map(|&s| e / (e + (1.0 / s - 1.0))).collect();
    let last = 1.0 - shifted[steps - 1];
    let scale = last / (1.0 - 0.1);
    let mut out: Vec<f32> = shifted.iter().map(|s| 1.0 - (1.0 - s) / scale).collect();
    out.push(0.0);
    out
}

/// Diffusers' `rescale_noise_cfg`: scale the guided prediction back toward the plain one's spread.
fn rescale(guided: &mut [f32], plain: &[f32], amount: f32) {
    if amount <= 0.0 {
        return;
    }
    let std = |x: &[f32]| -> f32 {
        let n = x.len() as f64;
        let mean = x.iter().map(|v| *v as f64).sum::<f64>() / n;
        (x.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt() as f32
    };
    let factor = std(plain) / std(guided).max(1e-12);
    guided.iter_mut().for_each(|g| *g = amount * *g * factor + (1.0 - amount) * *g);
}

/// One sampling step's prediction with every guidance pass, combined in the clean-sample space; returns velocities.
#[allow(clippy::too_many_arguments)]
pub fn guided(
    model: &Ltx2<'_>,
    video: &[f32],
    audio: &[f32],
    cond: &Context,
    uncond: Option<&Context>,
    positions: &Positions,
    sigma: f32,
    g: &Guidance,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let t = sigma * 1000.0;
    let (cv, ca) = model.forward(video, audio, cond, positions, t, Pass::Full)?;
    let guide_cfg = uncond.is_some() && (g.cfg != 1.0 || g.audio_cfg != 1.0);
    let guide_stg = g.stg != 0.0 || g.audio_stg != 0.0;
    let guide_modality = g.modality != 1.0 || g.audio_modality != 1.0;
    if !guide_cfg && !guide_stg && !guide_modality {
        return Ok((cv, ca));
    }
    let x0 = |x: &[f32], v: &[f32]| -> Vec<f32> { x.iter().zip(v).map(|(x, v)| x - v * sigma).collect() };
    let (pv, pa) = (x0(video, &cv), x0(audio, &ca));
    let (mut gv, mut ga) = (pv.clone(), pa.clone());
    let mut push = |pass: (Vec<f32>, Vec<f32>), sv: f32, sa: f32| {
        let (ov, oa) = (x0(video, &pass.0), x0(audio, &pass.1));
        gv.iter_mut().zip(pv.iter().zip(&ov)).for_each(|(g, (p, o))| *g += sv * (p - o));
        ga.iter_mut().zip(pa.iter().zip(&oa)).for_each(|(g, (p, o))| *g += sa * (p - o));
    };
    if guide_cfg && let Some(u) = uncond {
        push(model.forward(video, audio, u, positions, t, Pass::Full)?, g.cfg - 1.0, g.audio_cfg - 1.0);
    }
    if guide_stg {
        push(model.forward(video, audio, cond, positions, t, Pass::Perturbed)?, g.stg, g.audio_stg);
    }
    if guide_modality {
        push(
            model.forward(video, audio, cond, positions, t, Pass::Isolated)?,
            g.modality - 1.0,
            g.audio_modality - 1.0,
        );
    }
    rescale(&mut gv, &pv, g.rescale);
    rescale(&mut ga, &pa, g.audio_rescale);
    let velocity = |x: &[f32], g: &[f32]| -> Vec<f32> { x.iter().zip(g).map(|(x, g)| (x - g) / sigma).collect() };
    Ok((velocity(video, &gv), velocity(audio, &ga)))
}

/// Video latents (channels, frames, height, width) as patch tokens (frames*height*width, channels), and back.
pub fn pack(z: &[f32], channels: usize) -> Vec<f32> {
    ops::to_tokens(z, channels)
}

pub fn unpack(tokens: &[f32], channels: usize) -> Vec<f32> {
    ops::to_channels(tokens, channels)
}

/// Gemma's hidden states for one prompt: one (tokens, width) list per state.
pub struct Prompt {
    pub hidden: Vec<Vec<f32>>,
    pub tokens: usize,
    pub width: usize,
}

/// Reads prompts with Gemma 3 through the engine (any format it loads), keeping every layer's states.
pub fn read_prompts(path: &std::path::Path, texts: &[&str], length: usize) -> Result<Vec<Prompt>> {
    let model = crate::engine::model::LoadedModel::open(path)
        .with_context(|| format!("could not load the text encoder {}", path.display()))?;
    let mut out = Vec::new();
    for text in texts {
        let mut ids = model.tokenizer.encode(text.trim(), true);
        ids.truncate(length);
        ensure!(!ids.is_empty(), "the prompt is empty");
        let mut runtime = crate::engine::forward::Runtime::new(&model, ids.len() + 8)?;
        let hidden = runtime.hidden_states(&ids)?;
        out.push(Prompt { hidden, tokens: ids.len(), width: model.config.embedding });
    }
    Ok(out)
}

/// What to make, after the prompt is read.
pub struct Plan {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: f32,
    /// Noise levels from 1 down to 0, one more than the steps.
    pub sigmas: Vec<f32>,
    pub guidance: Guidance,
    /// Prompt positions the connectors fill (1024 for the released models).
    pub text_length: usize,
    pub seed: u64,
    /// Starting noise: video (channels, frames, h, w) then audio (frames, channels * bins), for exact comparisons.
    pub noise: Option<Vec<f32>>,
    /// Blocks spatio-temporal guidance perturbs, when not the released models' block 28.
    pub perturbed_blocks: Option<Vec<usize>>,
}

/// RGB frames in [-1, 1] (3, h, w) and the sound, one list per channel.
pub struct Rendered {
    pub frames: Vec<Vec<f32>>,
    pub width: usize,
    pub height: usize,
    pub audio: Vec<Vec<f32>>,
    pub rate: u32,
}

/// Opens the model's files as one name space without the checkpoint's `model.diffusion_model.` prefix.
pub fn open(paths: &[&std::path::Path]) -> Result<super::store::Store> {
    let mut store = super::store::Store::open(paths)?;
    store.strip("model.diffusion_model.");
    Ok(store)
}

/// Denoises, then decodes the video and the sound.
pub fn render(
    store: &super::store::Store,
    prompt: &Prompt,
    negative: Option<&Prompt>,
    plan: &Plan,
    watch: &dyn super::Watch,
) -> Result<Rendered> {
    let root = store.view("");
    ensure!(present(&root), "this file holds no LTX-2 transformer");
    ensure!(TextHead::present(&root), "the LTX-2 prompt connectors are missing; add the embeddings connectors file");
    watch.stage("Reading the prompt");
    let mut model = Ltx2::load(&root, None, None)?;
    if let Some(blocks) = &plan.perturbed_blocks {
        model.perturbed_blocks = blocks.clone();
    }
    let head = TextHead::load(&root, None, None)?;
    let encode = |p: &Prompt| -> Result<Context> {
        let (v, a) = head.encode(&p.hidden, p.tokens, p.width, plan.text_length, model.theta)?;
        model.context(&v, &a, plan.text_length)
    };
    let cond = encode(prompt)?;
    let uncond = negative.map(encode).transpose()?;
    drop(head);

    let vae_view = if store.any_prefix("vae.decoder.") { store.view("vae.") } else { store.view("") };
    ensure!(super::ltx2_vae::video_decoder_present(&vae_view), "the LTX-2 video autoencoder is missing");
    let audio_view = store.view("audio_vae.");
    ensure!(super::ltx2_vae::audio_decoder_present(&audio_view), "the LTX-2 audio autoencoder is missing");
    let audio_decoder = super::ltx2_vae::AudioDecoder::load(&audio_view)?;
    let (lf, lh, lw) = ((plan.frames.max(1) - 1) / 8 + 1, plan.height / 32, plan.width / 32);
    ensure!(lh > 0 && lw > 0, "LTX-2 videos are at least 32 pixels on a side");
    let nv = lf * lh * lw;
    let audio_width = audio_decoder.mean.len();
    let duration = plan.frames as f64 / plan.fps as f64;
    let la = ((duration * 16000.0 / 160.0 / 4.0).round_ties_even() as usize).max(1);
    let (video_count, audio_count) = (model.channels * nv, audio_width * la);
    let noise = match &plan.noise {
        Some(n) => {
            ensure!(
                n.len() == video_count + audio_count,
                "the starting noise has {} values instead of {}",
                n.len(),
                video_count + audio_count
            );
            n.clone()
        }
        None => super::Noise::new(plan.seed).fill(video_count + audio_count),
    };
    let mut x = pack(&noise[..video_count], model.channels);
    let mut a = noise[video_count..].to_vec();
    let positions = model.positions(lf, lh, lw, plan.fps, la);
    let steps = plan.sigmas.len() - 1;
    for i in 0..steps {
        ensure!(!watch.cancelled(), "stopped");
        let (s, next) = (plan.sigmas[i], plan.sigmas[i + 1]);
        let (v, va) = guided(&model, &x, &a, &cond, uncond.as_ref(), &positions, s, &plan.guidance)?;
        let dt = next - s;
        x.iter_mut().zip(&v).for_each(|(x, v)| *x += dt * v);
        a.iter_mut().zip(&va).for_each(|(a, v)| *a += dt * v);
        watch.step(i + 1, steps);
    }
    drop(model);

    watch.stage("Drawing the video");
    let decoder = super::ltx2_vae::VideoDecoder::load(&vae_view)?;
    let (frames, height, width) =
        decoder.decode(&unpack(&x, decoder.channels()), lf, lh, lw, |d, t| watch.step(d, t))?;
    drop(decoder);
    watch.stage("Making the sound");
    let (mel, time) = audio_decoder.decode(&a, la, 64)?;
    let vocoder = super::ltx2_vae::Vocoder::load(&store.view("vocoder."))?;
    let audio = vocoder.run(&mel, mel.len() / (time * 64), time, 64)?;
    Ok(Rendered { frames, width, height, audio, rate: vocoder.rate })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(path: &std::path::Path) -> Vec<f32> {
        std::fs::read(path).unwrap().chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    /// Diffusers' LTX2Pipeline on tiny random models in the LTX-2 and LTX-2.3 layouts (see the reference script):
    /// the same noise and prompt states must give the same video and sound.
    #[test]
    fn matches_diffusers() {
        let Ok(root) = std::env::var("LTX2_REF") else { return };
        for variant in ["a", "b"] {
            let dir = std::path::Path::new(&root).join(variant);
            let info: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.join("info.json")).unwrap()).unwrap();
            let get = |k: &str| info[k].as_f64().unwrap();
            let (layers, width) = (get("layers") as usize, get("width_text") as usize);
            let prompt = |name: &str, n: usize| Prompt {
                hidden: (0..layers).map(|l| read(&dir.join(format!("{name}{l}.f32")))).collect(),
                tokens: n,
                width,
            };
            let (p, n) = (prompt("prompt", get("valid") as usize), prompt("negative", get("nvalid") as usize));
            let (w, h, frames) = (get("width") as usize, get("height") as usize, get("frames") as usize);
            let sig = sigmas(get("steps") as usize, ((frames - 1) / 8 + 1) * (h / 32) * (w / 32));
            let want = read(&dir.join("sigmas.f32"));
            assert!(sig.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "sigmas {sig:?} vs {want:?}");
            let plan = Plan {
                width: w,
                height: h,
                frames,
                fps: get("fps") as f32,
                sigmas: sig,
                guidance: Guidance::dev(),
                text_length: get("text_length") as usize,
                seed: 0,
                noise: Some(read(&dir.join("noise.f32"))),
                perturbed_blocks: Some(vec![1]),
            };
            let store = open(&[&dir.join("model.safetensors")]).unwrap();
            let out = render(&store, &p, Some(&n), &plan, &super::super::Silent).unwrap();
            assert_eq!(out.rate, get("rate") as u32);
            let video = read(&dir.join("video.f32"));
            let plane = out.width * out.height;
            let mut worst = 0.0f32;
            for (f, frame) in out.frames.iter().enumerate() {
                for j in 0..plane {
                    for c in 0..3 {
                        let ours = ((frame[c * plane + j] + 1.0) / 2.0).clamp(0.0, 1.0);
                        worst = worst.max((ours - video[(f * plane + j) * 3 + c]).abs());
                    }
                }
            }
            assert_eq!(out.frames.len() * plane * 3, video.len(), "{variant}: video size");
            assert!(worst < 2e-3, "{variant}: video differs by {worst}");
            let audio = read(&dir.join("audio.f32"));
            let ours: Vec<f32> = out.audio.concat();
            assert_eq!(ours.len(), audio.len(), "{variant}: audio length");
            let diff = ours.iter().zip(&audio).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 2e-3, "{variant}: audio differs by {diff}");
            eprintln!("{variant}: video {worst:e}, audio {diff:e}");
        }
    }
}
