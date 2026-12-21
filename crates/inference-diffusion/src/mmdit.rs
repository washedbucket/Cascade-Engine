//! The MMDiT of Stable Diffusion 3 and 3.5 (Medium, Large, Large Turbo), read from the original tensor names.
//! 3.5 Medium's extra image self-attention (MMDiT-X) and the query/key norms of 3.5 are taken when present.

use super::ops::{self, Conv2d, Linear, attention};
use super::store::View;
use anyhow::Result;

struct Side<'a> {
    modulation: Linear<'a>,
    qkv: Linear<'a>,
    ln_q: Option<Vec<f32>>,
    ln_k: Option<Vec<f32>>,
    proj: Option<Linear<'a>>,
    fc1: Option<Linear<'a>>,
    fc2: Option<Linear<'a>>,
    second: Option<(Linear<'a>, Option<Vec<f32>>, Option<Vec<f32>>, Linear<'a>)>,
}

impl<'a> Side<'a> {
    fn load(v: &View<'a>) -> Result<Self> {
        let opt = |n: &str| -> Result<Option<Linear<'a>>> {
            if v.has(&format!("{n}.weight")) { Ok(Some(Linear::load(v, n)?)) } else { Ok(None) }
        };
        Ok(Self {
            modulation: Linear::load(v, "adaLN_modulation.1")?,
            qkv: Linear::load(v, "attn.qkv")?,
            ln_q: v.optional("attn.ln_q.weight")?,
            ln_k: v.optional("attn.ln_k.weight")?,
            proj: opt("attn.proj")?,
            fc1: opt("mlp.fc1")?,
            fc2: opt("mlp.fc2")?,
            second: if v.has("attn2.qkv.weight") {
                Some((
                    Linear::load(v, "attn2.qkv")?,
                    v.optional("attn2.ln_q.weight")?,
                    v.optional("attn2.ln_k.weight")?,
                    Linear::load(v, "attn2.proj")?,
                ))
            } else {
                None
            },
        })
    }
}

pub struct Mmdit<'a> {
    patch: Conv2d<'a>,
    pos: Vec<f32>,
    pos_side: usize,
    t1: Linear<'a>,
    t2: Linear<'a>,
    y1: Linear<'a>,
    y2: Linear<'a>,
    context_in: Linear<'a>,
    blocks: Vec<(Side<'a>, Side<'a>)>,
    final_mod: Linear<'a>,
    final_linear: Linear<'a>,
    pub hidden: usize,
    pub heads: usize,
    pub in_channels: usize,
    pub context: usize,
    pub pooled: usize,
}

pub fn present(v: &View<'_>) -> bool {
    v.has("joint_blocks.0.x_block.attn.qkv.weight") && v.has("x_embedder.proj.weight")
}

fn qkv(
    side_qkv: &Linear<'_>,
    x: &[f32],
    n: usize,
    hd: usize,
    heads: usize,
    lq: &Option<Vec<f32>>,
    lk: &Option<Vec<f32>>,
) -> Result<[Vec<f32>; 3]> {
    let h = side_qkv.apply(x, n)?;
    let mut q = ops::columns(&h, 3 * hd, 0, hd);
    let mut k = ops::columns(&h, 3 * hd, hd, hd);
    let v = ops::columns(&h, 3 * hd, 2 * hd, hd);
    let _ = heads;
    if let Some(s) = lq {
        ops::rms(&mut q, s, 1e-6);
    }
    if let Some(s) = lk {
        ops::rms(&mut k, s, 1e-6);
    }
    Ok([q, k, v])
}

impl<'a> Mmdit<'a> {
    pub fn load(v: &View<'a>) -> Result<Self> {
        let k = v.shape("x_embedder.proj.weight").map_or(2, |s| s[2]);
        let patch = Conv2d::load(v, "x_embedder.proj", k, 0)?;
        let hidden = patch.out;
        let pos = v.vector("pos_embed")?;
        let pos_side = ((pos.len() / hidden) as f64).sqrt().round() as usize;
        let blocks = (0..v.count("joint_blocks."))
            .map(|i| {
                let b = v.at(&format!("joint_blocks.{i}."));
                Ok((Side::load(&b.at("context_block."))?, Side::load(&b.at("x_block."))?))
            })
            .collect::<Result<Vec<_>>>()?;
        let context_in = Linear::load(v, "context_embedder")?;
        let y1 = Linear::load(v, "y_embedder.mlp.0")?;
        Ok(Self {
            in_channels: patch.inp,
            heads: hidden / 64,
            context: context_in.inp(),
            pooled: y1.inp(),
            patch,
            pos,
            pos_side,
            t1: Linear::load(v, "t_embedder.mlp.0")?,
            t2: Linear::load(v, "t_embedder.mlp.2")?,
            y1,
            y2: Linear::load(v, "y_embedder.mlp.2")?,
            context_in,
            blocks,
            final_mod: Linear::load(v, "final_layer.adaLN_modulation.1")?,
            final_linear: Linear::load(v, "final_layer.linear")?,
            hidden,
        })
    }

    pub fn set_heads(&mut self, heads: usize) {
        self.heads = heads;
    }

    /// Velocity for latents (C, H, W) at flow time `t` (0..1), given the joint text tokens and pooled vector.
    pub fn forward(
        &self,
        latents: &[f32],
        h: usize,
        w: usize,
        t: f32,
        context: &[f32],
        pooled: &[f32],
    ) -> Result<Vec<f32>> {
        let hd = self.hidden;
        let p = self.patch.k;
        let (ph, pw) = (h / p, w / p);
        let n = ph * pw;
        let m = context.len() / self.context;
        let mut x = ops::to_tokens(&self.patch.apply(latents, h, w)?.0, hd);
        let (top, left) = ((self.pos_side - ph) / 2, (self.pos_side - pw) / 2);
        for y in 0..ph {
            for xx in 0..pw {
                let src = ((top + y) * self.pos_side + left + xx) * hd;
                let dst = (y * pw + xx) * hd;
                for i in 0..hd {
                    x[dst + i] += self.pos[src + i];
                }
            }
        }
        let mut te = self.t1.vec(&ops::timestep_embedding(t * 1000.0, self.t1.inp(), 10000.0))?;
        ops::map(&mut te, ops::silu);
        let mut c = self.t2.vec(&te)?;
        let mut ye = self.y1.vec(pooled)?;
        ops::map(&mut ye, ops::silu);
        ops::add(&mut c, &self.y2.vec(&ye)?);
        ops::map(&mut c, ops::silu);
        let mut ctx = self.context_in.apply(context, m)?;
        let heads = self.heads;
        let chunk = |v: &[f32], i: usize| v[i * hd..(i + 1) * hd].to_vec();
        for (cb, xb) in &self.blocks {
            let cm = cb.modulation.vec(&c)?;
            let xm = xb.modulation.vec(&c)?;
            let [cq, ck, cv] = qkv(
                &cb.qkv,
                &ops::modulate(&ctx, hd, &chunk(&cm, 0), &chunk(&cm, 1)),
                m,
                hd,
                heads,
                &cb.ln_q,
                &cb.ln_k,
            )?;
            let x_norm_in = x.clone();
            let [xq, xk, xv] =
                qkv(&xb.qkv, &ops::modulate(&x, hd, &chunk(&xm, 0), &chunk(&xm, 1)), n, hd, heads, &xb.ln_q, &xb.ln_k)?;
            let q = [cq, xq].concat();
            let k = [ck, xk].concat();
            let v = [cv, xv].concat();
            let a = attention(&q, m + n, &k, &v, m + n, heads, false, None);
            let (ca, xa) = a.split_at(m * hd);
            let second = match &xb.second {
                Some((qkv2, lq, lk, proj2)) => {
                    let [q2, k2, v2] = qkv(
                        qkv2,
                        &ops::modulate(&x_norm_in, hd, &chunk(&xm, 6), &chunk(&xm, 7)),
                        n,
                        hd,
                        heads,
                        lq,
                        lk,
                    )?;
                    Some(proj2.apply(&attention(&q2, n, &k2, &v2, n, heads, false, None), n)?)
                }
                None => None,
            };
            if let Some(proj) = &xb.proj {
                ops::add_gated(&mut x, &chunk(&xm, 2), &proj.apply(xa, n)?);
            }
            if let Some(s) = second {
                ops::add_gated(&mut x, &chunk(&xm, 8), &s);
            }
            if let (Some(f1), Some(f2)) = (&xb.fc1, &xb.fc2) {
                let mut hdn = f1.apply(&ops::modulate(&x, hd, &chunk(&xm, 3), &chunk(&xm, 4)), n)?;
                ops::map(&mut hdn, ops::gelu_tanh);
                ops::add_gated(&mut x, &chunk(&xm, 5), &f2.apply(&hdn, n)?);
            }
            if let (Some(proj), Some(f1), Some(f2)) = (&cb.proj, &cb.fc1, &cb.fc2) {
                ops::add_gated(&mut ctx, &chunk(&cm, 2), &proj.apply(ca, m)?);
                let mut hdn = f1.apply(&ops::modulate(&ctx, hd, &chunk(&cm, 3), &chunk(&cm, 4)), m)?;
                ops::map(&mut hdn, ops::gelu_tanh);
                ops::add_gated(&mut ctx, &chunk(&cm, 5), &f2.apply(&hdn, m)?);
            }
        }
        let fm = self.final_mod.vec(&c)?;
        let x = ops::modulate(&x, hd, &fm[..hd], &fm[hd..]);
        let out = self.final_linear.apply(&x, n)?;
        let ch = out.len() / n / (p * p);
        let mut img = vec![0.0f32; ch * h * w];
        for y in 0..ph {
            for xx in 0..pw {
                let t = y * pw + xx;
                for py in 0..p {
                    for px in 0..p {
                        for c2 in 0..ch {
                            img[c2 * h * w + (p * y + py) * w + p * xx + px] =
                                out[t * p * p * ch + (py * p + px) * ch + c2];
                        }
                    }
                }
            }
        }
        Ok(img)
    }
}
