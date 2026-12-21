//! Z-Image (Turbo and Base), Tongyi's single-stream DiT, as stable-diffusion.cpp runs it: the prompt (Qwen3's
//! second-to-last hidden states) and the 2x2 latent patches each pass two refiner blocks, then go through the main
//! blocks as one sequence padded to a multiple of 32, with 3-axis rotary positions (theta 256) and tanh-gated
//! adaptive norms from the timestep.

use super::ops::{self, Linear};
use super::store::View;
use anyhow::{Context, Result};

const SEQ_MULTIPLE: usize = 32;
const AXES: [usize; 3] = [32, 48, 48];
const THETA: f64 = 256.0;

struct Attention<'a> {
    qkv: Option<Linear<'a>>,
    q: Option<Linear<'a>>,
    k: Option<Linear<'a>>,
    v: Option<Linear<'a>>,
    out: Linear<'a>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

struct Block<'a> {
    attention: Attention<'a>,
    w1: Linear<'a>,
    w2: Linear<'a>,
    w3: Linear<'a>,
    norms: [Vec<f32>; 4],
    /// adaLN from the timestep: scale and gate for attention and the feed-forward (absent in context refiners).
    modulation: Option<Linear<'a>>,
}

pub struct ZImage<'a> {
    x_embedder: Linear<'a>,
    t_mlp: (Linear<'a>, Linear<'a>),
    cap_norm: Vec<f32>,
    cap_embedder: Linear<'a>,
    x_pad: Vec<f32>,
    cap_pad: Vec<f32>,
    noise_refiner: Vec<Block<'a>>,
    context_refiner: Vec<Block<'a>>,
    layers: Vec<Block<'a>>,
    final_linear: Linear<'a>,
    final_modulation: Linear<'a>,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    pub in_channels: usize,
    pub cap_dim: usize,
}

pub fn present(v: &View<'_>) -> bool {
    v.has("cap_embedder.1.weight")
        && (v.has("noise_refiner.0.attention.qkv.weight") || v.has("noise_refiner.0.attention.to_q.weight"))
}

impl<'a> Block<'a> {
    fn load(v: &View<'a>, modulated: bool) -> Result<Self> {
        let a = v.at("attention.");
        let fused = a.has("qkv.weight");
        let attention = Attention {
            qkv: if fused { Some(Linear::load(&a, "qkv")?) } else { None },
            q: if fused { None } else { Some(Linear::load(&a, "to_q")?) },
            k: if fused { None } else { Some(Linear::load(&a, "to_k")?) },
            v: if fused { None } else { Some(Linear::load(&a, "to_v")?) },
            out: if a.has("out.weight") { Linear::load(&a, "out")? } else { Linear::load(&a, "to_out.0")? },
            q_norm: a.optional("q_norm.weight")?.or(a.optional("norm_q.weight")?),
            k_norm: a.optional("k_norm.weight")?.or(a.optional("norm_k.weight")?),
        };
        let f = v.at("feed_forward.");
        Ok(Self {
            attention,
            w1: Linear::load(&f, "w1")?,
            w2: Linear::load(&f, "w2")?,
            w3: Linear::load(&f, "w3")?,
            norms: [
                v.vector("attention_norm1.weight")?,
                v.vector("attention_norm2.weight")?,
                v.vector("ffn_norm1.weight")?,
                v.vector("ffn_norm2.weight")?,
            ],
            modulation: if modulated { Some(Linear::load(v, "adaLN_modulation.0")?) } else { None },
        })
    }
}

fn rms_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    ops::rms(&mut out, weight, eps);
    out
}

/// `x * (1 + scale)` row by row.
fn scaled(x: &[f32], scale: &[f32]) -> Vec<f32> {
    let width = scale.len();
    x.chunks(width).flat_map(|row| row.iter().zip(scale).map(|(v, s)| v * (1.0 + s))).collect()
}

/// Rotary angles for 3-axis positions with Z-Image's theta, pairs interleaved (Reach's grid angles).
fn angles(ids: &[[f32; 3]]) -> Vec<(f32, f32)> {
    super::flux::angle_pairs(ids, &AXES, THETA as f32)
}

impl<'a> ZImage<'a> {
    pub fn load(v: &View<'a>) -> Result<Self> {
        let count = |p: &str| v.count(p);
        let blocks = |p: &str, modulated: bool| -> Result<Vec<Block<'a>>> {
            (0..count(p)).map(|i| Block::load(&v.at(&format!("{p}{i}.")), modulated)).collect()
        };
        let x_embedder = Linear::load(v, "x_embedder")
            .or_else(|_| Linear::load(v, "all_x_embedder.2-1"))
            .context("Z-Image has no x_embedder")?;
        let cap_embedder = Linear::load(v, "cap_embedder.1")?;
        let head_dim = v
            .shape("layers.0.attention.q_norm.weight")
            .or(v.shape("layers.0.attention.norm_q.weight"))
            .map(|s| s[0])
            .unwrap_or(128);
        let hidden = x_embedder.out();
        let heads = hidden / head_dim;
        let qkv_rows = v.shape("layers.0.attention.qkv.weight").map(|s| s[0]);
        let kv_heads = match qkv_rows {
            Some(rows) => ((rows / head_dim).saturating_sub(heads) / 2).max(1),
            None => v.shape("layers.0.attention.to_k.weight").map(|s| s[0] / head_dim).unwrap_or(heads),
        };
        let final_v = v.at("final_layer.");
        Ok(Self {
            in_channels: x_embedder.inp() / 4,
            cap_dim: cap_embedder.inp(),
            x_embedder,
            t_mlp: (Linear::load(v, "t_embedder.mlp.0")?, Linear::load(v, "t_embedder.mlp.2")?),
            cap_norm: v.vector("cap_embedder.0.weight")?,
            cap_embedder,
            x_pad: v.vector("x_pad_token")?,
            cap_pad: v.vector("cap_pad_token")?,
            noise_refiner: blocks("noise_refiner.", true)?,
            context_refiner: blocks("context_refiner.", false)?,
            layers: blocks("layers.", true)?,
            final_linear: Linear::load(&final_v, "linear")?,
            final_modulation: Linear::load(&final_v, "adaLN_modulation.1")?,
            hidden,
            heads,
            kv_heads,
            head_dim,
        })
    }

    fn attend(&self, a: &Attention<'_>, x: &[f32], n: usize, pe: &[(f32, f32)]) -> Result<Vec<f32>> {
        let (hd, d) = (self.heads * self.head_dim, self.head_dim);
        let kvd = self.kv_heads * d;
        let (mut q, mut k, v) = match &a.qkv {
            Some(qkv) => {
                let all = qkv.apply(x, n)?;
                let width = hd + 2 * kvd;
                (
                    ops::columns(&all, width, 0, hd),
                    ops::columns(&all, width, hd, kvd),
                    ops::columns(&all, width, hd + kvd, kvd),
                )
            }
            None => (
                a.q.as_ref().context("no to_q")?.apply(x, n)?,
                a.k.as_ref().context("no to_k")?.apply(x, n)?,
                a.v.as_ref().context("no to_v")?.apply(x, n)?,
            ),
        };
        if let Some(w) = &a.q_norm {
            ops::rms(&mut q, w, 1e-6);
        }
        if let Some(w) = &a.k_norm {
            ops::rms(&mut k, w, 1e-6);
        }
        super::flux::apply_rope(&mut q, n, self.heads, d, pe);
        super::flux::apply_rope(&mut k, n, self.kv_heads, d, pe);
        // Grouped keys and values repeat over the query heads that share them.
        let (k, v) = if self.kv_heads == self.heads {
            (k, v)
        } else {
            let group = self.heads / self.kv_heads;
            let widen = |x: &[f32]| -> Vec<f32> {
                x.chunks(kvd)
                    .flat_map(|row| {
                        (0..self.heads).flat_map(move |h| row[(h / group) * d..(h / group + 1) * d].to_vec())
                    })
                    .collect()
            };
            (widen(&k), widen(&v))
        };
        let mixed = ops::attention(&q, n, &k, &v, n, self.heads, false, None);
        a.out.apply(&mixed, n)
    }

    #[allow(clippy::ptr_arg)]
    fn block(&self, b: &Block<'_>, x: &mut Vec<f32>, n: usize, pe: &[(f32, f32)], t_emb: &[f32]) -> Result<()> {
        let hd = self.hidden;
        let eps = 1e-5;
        let mods = match &b.modulation {
            Some(m) => Some(m.vec(t_emb)?),
            None => None,
        };
        let chunk = |i: usize| mods.as_ref().map(|m| m[i * hd..(i + 1) * hd].to_vec());
        let gate = |values: &mut Vec<f32>, g: Option<Vec<f32>>| {
            if let Some(g) = g {
                let g: Vec<f32> = g.iter().map(|v| v.tanh()).collect();
                values.chunks_mut(hd).for_each(|row| row.iter_mut().zip(&g).for_each(|(v, g)| *v *= g));
            }
        };
        let mut h = rms_rows(x, &b.norms[0], eps);
        if let Some(s) = chunk(0) {
            h = scaled(&h, &s);
        }
        let mut a = rms_rows(&self.attend(&b.attention, &h, n, pe)?, &b.norms[1], eps);
        gate(&mut a, chunk(1));
        ops::add(x, &a);
        let mut h = rms_rows(x, &b.norms[2], eps);
        if let Some(s) = chunk(2) {
            h = scaled(&h, &s);
        }
        let mut g = b.w1.apply(&h, n)?;
        let u = b.w3.apply(&h, n)?;
        g.iter_mut().zip(&u).for_each(|(g, u)| *g = ops::silu(*g) * u);
        let mut f = rms_rows(&b.w2.apply(&g, n)?, &b.norms[3], eps);
        gate(&mut f, chunk(3));
        ops::add(x, &f);
        Ok(())
    }

    /// Velocity for latents (C, h, w) at flow level `sigma`, given the prompt's Qwen3 states `cap` (m, cap_dim).
    pub fn forward(&self, latents: &[f32], c: usize, h: usize, w: usize, sigma: f32, cap: &[f32]) -> Result<Vec<f32>> {
        let hd = self.hidden;
        let (ph, pw) = (h / 2, w / 2);
        let n_img = ph * pw;
        // Patches with features in (dy, dx, channel) order.
        let mut patches = vec![0.0f32; n_img * 4 * c];
        for y in 0..ph {
            for x in 0..pw {
                let t = y * pw + x;
                for dy in 0..2 {
                    for dx in 0..2 {
                        for ch in 0..c {
                            patches[t * 4 * c + (dy * 2 + dx) * c + ch] =
                                latents[ch * h * w + (2 * y + dy) * w + 2 * x + dx];
                        }
                    }
                }
            }
        }
        let m = cap.len() / self.cap_dim;
        let t_freq = ops::timestep_embedding((1.0 - sigma) * 1000.0, 256, 10000.0);
        let mut t_emb = self.t_mlp.0.vec(&t_freq)?;
        ops::map(&mut t_emb, ops::silu);
        let t_emb = self.t_mlp.1.vec(&t_emb)?;
        let mut txt = self.cap_embedder.apply(&rms_rows(cap, &self.cap_norm, 1e-5), m)?;
        let mut img = self.x_embedder.apply(&patches, n_img)?;
        let pad = |n: usize| (SEQ_MULTIPLE - n % SEQ_MULTIPLE) % SEQ_MULTIPLE;
        let (m_pad, img_pad) = (pad(m), pad(n_img));
        (0..m_pad).for_each(|_| txt.extend_from_slice(&self.cap_pad));
        (0..img_pad).for_each(|_| img.extend_from_slice(&self.x_pad));
        let (mt, it) = (m + m_pad, n_img + img_pad);
        // Positions: text along the first axis from 1, the picture at the next index by row and column, pads at 0.
        let mut ids: Vec<[f32; 3]> = (0..mt).map(|i| [(i + 1) as f32, 0.0, 0.0]).collect();
        let index = (mt + 1) as f32;
        for y in 0..ph {
            for x in 0..pw {
                ids.push([index, y as f32, x as f32]);
            }
        }
        ids.extend(std::iter::repeat_n([0.0f32; 3], img_pad));
        let pe = angles(&ids);
        let pairs = AXES.iter().sum::<usize>() / 2;
        let (txt_pe, img_pe) = pe.split_at(mt * pairs);
        for b in &self.context_refiner {
            self.block(b, &mut txt, mt, txt_pe, &t_emb)?;
        }
        for b in &self.noise_refiner {
            self.block(b, &mut img, it, img_pe, &t_emb)?;
        }
        let mut joint = [txt, img].concat();
        for b in &self.layers {
            self.block(b, &mut joint, mt + it, &pe, &t_emb)?;
        }
        let mut silu_t = t_emb.clone();
        ops::map(&mut silu_t, ops::silu);
        let scale = self.final_modulation.vec(&silu_t)?;
        let normed = ops::LayerNorm::plain(1e-6).apply(&joint[mt * hd..(mt + n_img) * hd], hd);
        let out = self.final_linear.apply(&scaled(&normed, &scale), n_img)?;
        // Unpatchify and flip the sign, as stable-diffusion.cpp does, to get the flow velocity.
        let mut v = vec![0.0f32; c * h * w];
        for y in 0..ph {
            for x in 0..pw {
                let t = y * pw + x;
                for dy in 0..2 {
                    for dx in 0..2 {
                        for ch in 0..c {
                            v[ch * h * w + (2 * y + dy) * w + 2 * x + dx] = -out[t * 4 * c + (dy * 2 + dx) * c + ch];
                        }
                    }
                }
            }
        }
        Ok(v)
    }
}

/// The prompt as Z-Image reads it: Qwen3's chat template, every token's state from the second-to-last layer.
pub fn read_prompt(path: &std::path::Path, text: &str) -> Result<(Vec<f32>, usize)> {
    let model = crate::engine::model::LoadedModel::open(path)
        .with_context(|| format!("could not load the text encoder {}", path.display()))?;
    let prompt = format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n");
    let ids = model.tokenizer.encode(&prompt, false);
    let mut runtime = crate::engine::forward::Runtime::new(&model, ids.len() + 8)?;
    let hidden = runtime.hidden_states(&ids)?;
    anyhow::ensure!(hidden.len() >= 3, "the text encoder reported no layers");
    Ok((hidden[hidden.len() - 2].clone(), model.config.embedding))
}
