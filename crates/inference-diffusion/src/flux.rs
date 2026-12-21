//! The FLUX.1 rectified-flow transformer (dev, schnell, Kontext and fine-tunes), read from the original Black Forest
//! Labs tensor names that single-file and GGUF releases use.

use super::ops::{self, Linear, attention};
use super::store::View;
use anyhow::Result;

struct Mlp<'a> {
    a: Linear<'a>,
    b: Linear<'a>,
}

impl<'a> Mlp<'a> {
    fn load(v: &View<'a>, a: &str, b: &str) -> Result<Self> {
        Ok(Self { a: Linear::load(v, a)?, b: Linear::load(v, b)? })
    }
    fn embed(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut h = self.a.vec(x)?;
        ops::map(&mut h, ops::silu);
        self.b.vec(&h)
    }
}

struct Stream<'a> {
    modulation: Linear<'a>,
    qkv: Linear<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    proj: Linear<'a>,
    mlp: Mlp<'a>,
}

impl<'a> Stream<'a> {
    fn load(v: &View<'a>, side: &str) -> Result<Self> {
        Ok(Self {
            modulation: Linear::load(v, &format!("{side}_mod.lin"))?,
            qkv: Linear::load(v, &format!("{side}_attn.qkv"))?,
            q_norm: v.vector(&format!("{side}_attn.norm.query_norm.scale"))?,
            k_norm: v.vector(&format!("{side}_attn.norm.key_norm.scale"))?,
            proj: Linear::load(v, &format!("{side}_attn.proj"))?,
            mlp: Mlp::load(v, &format!("{side}_mlp.0"), &format!("{side}_mlp.2"))?,
        })
    }
}

struct Single<'a> {
    modulation: Linear<'a>,
    linear1: Linear<'a>,
    linear2: Linear<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

pub struct Flux<'a> {
    img_in: Linear<'a>,
    txt_in: Linear<'a>,
    time_in: Mlp<'a>,
    vector_in: Mlp<'a>,
    guidance_in: Option<Mlp<'a>>,
    double: Vec<(Stream<'a>, Stream<'a>)>,
    single: Vec<Single<'a>>,
    final_mod: Linear<'a>,
    final_linear: Linear<'a>,
    pub hidden: usize,
    pub heads: usize,
    pub in_channels: usize,
    pub context: usize,
    axes: [usize; 3],
}

pub fn present(v: &View<'_>) -> bool {
    v.has("double_blocks.0.img_attn.qkv.weight") && v.has("img_in.weight")
}

/// Rotary angles for every position from Reach: (cos, sin) for each pair of each axis.
pub(super) fn rope(ids: &[[f32; 3]], axes: [usize; 3]) -> Vec<(f32, f32)> {
    angle_pairs(ids, &axes, 10000.0)
}

/// Reach's grid angles for 3-axis positions, as (cos, sin) pairs.
pub(super) fn angle_pairs(ids: &[[f32; 3]], axes: &[usize], base: f32) -> Vec<(f32, f32)> {
    let flat: Vec<f32> = ids.iter().flatten().copied().collect();
    let (cos, sin) = cascade_reach::grid_angles(&flat, axes, base);
    cos.into_iter().zip(sin).collect()
}

/// Turns every head of each token by its angles (pairs interleaved), through Reach.
pub(super) fn apply_rope(x: &mut [f32], n: usize, heads: usize, dim: usize, pe: &[(f32, f32)]) {
    let pairs = dim / 2;
    for t in 0..n {
        let (cos, sin): (Vec<f32>, Vec<f32>) = pe[t * pairs..(t + 1) * pairs].iter().copied().unzip();
        cascade_reach::rotate(
            &mut x[t * heads * dim..(t + 1) * heads * dim],
            dim,
            dim,
            cascade_reach::Layout::Pairs,
            &cos,
            &sin,
            false,
        );
    }
}

fn split_qkv(qkv: &[f32], hidden: usize, stride: usize) -> [Vec<f32>; 3] {
    let part = |p: usize| ops::columns(qkv, stride, p * hidden, hidden);
    [part(0), part(1), part(2)]
}

impl<'a> Flux<'a> {
    pub fn load(v: &View<'a>) -> Result<Self> {
        let img_in = Linear::load(v, "img_in")?;
        let hidden = img_in.out();
        let heads = (hidden / 128).max(1);
        let double = (0..v.count("double_blocks."))
            .map(|i| {
                let b = v.at(&format!("double_blocks.{i}."));
                Ok((Stream::load(&b, "img")?, Stream::load(&b, "txt")?))
            })
            .collect::<Result<Vec<_>>>()?;
        let single = (0..v.count("single_blocks."))
            .map(|i| {
                let b = v.at(&format!("single_blocks.{i}."));
                Ok(Single {
                    modulation: Linear::load(&b, "modulation.lin")?,
                    linear1: Linear::load(&b, "linear1")?,
                    linear2: Linear::load(&b, "linear2")?,
                    q_norm: b.vector("norm.query_norm.scale")?,
                    k_norm: b.vector("norm.key_norm.scale")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let dim = hidden / heads;
        let axes = if dim == 128 {
            [16, 56, 56]
        } else {
            [dim - 2 * (dim * 7 / 16 / 2 * 2), dim * 7 / 16 / 2 * 2, dim * 7 / 16 / 2 * 2]
        };
        let txt_in = Linear::load(v, "txt_in")?;
        Ok(Self {
            in_channels: img_in.inp(),
            context: txt_in.inp(),
            img_in,
            txt_in,
            time_in: Mlp::load(v, "time_in.in_layer", "time_in.out_layer")?,
            vector_in: Mlp::load(v, "vector_in.in_layer", "vector_in.out_layer")?,
            guidance_in: if v.has("guidance_in.in_layer.weight") {
                Some(Mlp::load(v, "guidance_in.in_layer", "guidance_in.out_layer")?)
            } else {
                None
            },
            double,
            single,
            final_mod: Linear::load(v, "final_layer.adaLN_modulation.1")?,
            final_linear: Linear::load(v, "final_layer.linear")?,
            hidden,
            heads,
            axes,
        })
    }

    pub fn set_axes(&mut self, axes: [usize; 3]) {
        self.axes = axes;
    }

    pub fn guided(&self) -> bool {
        self.guidance_in.is_some()
    }

    /// Velocity for the image tokens `img` (n, in_channels) with positions `img_ids`, given T5 tokens `txt`
    /// (m, context), the pooled CLIP vector, the flow time `t` in 0..1 and the distilled guidance.
    pub fn forward(
        &self,
        img: &[f32],
        img_ids: &[[f32; 3]],
        txt: &[f32],
        pooled: &[f32],
        t: f32,
        guidance: f32,
    ) -> Result<Vec<f32>> {
        let (n, m, hd) = (img_ids.len(), txt.len() / self.context, self.hidden);
        let dim = hd / self.heads;
        let mut vec = self.time_in.embed(&ops::timestep_embedding(t * 1000.0, 256, 10000.0))?;
        if let Some(g) = &self.guidance_in {
            ops::add(&mut vec, &g.embed(&ops::timestep_embedding(guidance * 1000.0, 256, 10000.0))?);
        }
        ops::add(&mut vec, &self.vector_in.embed(pooled)?);
        let mut silu_vec = vec.clone();
        ops::map(&mut silu_vec, ops::silu);
        let mut ids: Vec<[f32; 3]> = vec![[0.0; 3]; m];
        ids.extend_from_slice(img_ids);
        let pe = rope(&ids, self.axes);
        let mut x = self.img_in.apply(img, n)?;
        let mut c = self.txt_in.apply(txt, m)?;
        for (img_s, txt_s) in &self.double {
            let im = img_s.modulation.vec(&silu_vec)?;
            let tm = txt_s.modulation.vec(&silu_vec)?;
            let chunk = |v: &[f32], i: usize| v[i * hd..(i + 1) * hd].to_vec();
            let xi = ops::modulate(&x, hd, &chunk(&im, 0), &chunk(&im, 1));
            let ci = ops::modulate(&c, hd, &chunk(&tm, 0), &chunk(&tm, 1));
            let [mut iq, mut ik, iv] = split_qkv(&img_s.qkv.apply(&xi, n)?, hd, 3 * hd);
            let [mut tq, mut tk, tv] = split_qkv(&txt_s.qkv.apply(&ci, m)?, hd, 3 * hd);
            ops::rms(&mut iq, &img_s.q_norm, 1e-6);
            ops::rms(&mut ik, &img_s.k_norm, 1e-6);
            ops::rms(&mut tq, &txt_s.q_norm, 1e-6);
            ops::rms(&mut tk, &txt_s.k_norm, 1e-6);
            let mut q = [tq, iq].concat();
            let mut k = [tk, ik].concat();
            let v = [tv, iv].concat();
            apply_rope(&mut q, m + n, self.heads, dim, &pe);
            apply_rope(&mut k, m + n, self.heads, dim, &pe);
            let a = attention(&q, m + n, &k, &v, m + n, self.heads, false, None);
            let (ta, ia) = a.split_at(m * hd);
            ops::add_gated(&mut x, &chunk(&im, 2), &img_s.proj.apply(ia, n)?);
            ops::add_gated(&mut c, &chunk(&tm, 2), &txt_s.proj.apply(ta, m)?);
            let mut h = img_s.mlp.a.apply(&ops::modulate(&x, hd, &chunk(&im, 3), &chunk(&im, 4)), n)?;
            ops::map(&mut h, ops::gelu_tanh);
            ops::add_gated(&mut x, &chunk(&im, 5), &img_s.mlp.b.apply(&h, n)?);
            let mut h = txt_s.mlp.a.apply(&ops::modulate(&c, hd, &chunk(&tm, 3), &chunk(&tm, 4)), m)?;
            ops::map(&mut h, ops::gelu_tanh);
            ops::add_gated(&mut c, &chunk(&tm, 5), &txt_s.mlp.b.apply(&h, m)?);
        }
        let total = m + n;
        let mut s = [c, x].concat();
        for block in &self.single {
            let md = block.modulation.vec(&silu_vec)?;
            let xm = ops::modulate(&s, hd, &md[..hd], &md[hd..2 * hd]);
            let h = block.linear1.apply(&xm, total)?;
            let width = h.len() / total;
            let [mut q, mut k, v] = split_qkv(&h, hd, width);
            ops::rms(&mut q, &block.q_norm, 1e-6);
            ops::rms(&mut k, &block.k_norm, 1e-6);
            apply_rope(&mut q, total, self.heads, dim, &pe);
            apply_rope(&mut k, total, self.heads, dim, &pe);
            let a = attention(&q, total, &k, &v, total, self.heads, false, None);
            let mut mlp = ops::columns(&h, width, 3 * hd, width - 3 * hd);
            ops::map(&mut mlp, ops::gelu_tanh);
            let joined = ops::concat_columns(&a, hd, &mlp, width - 3 * hd);
            ops::add_gated(&mut s, &md[2 * hd..3 * hd], &block.linear2.apply(&joined, total)?);
        }
        let x = &s[m * hd..];
        let fm = self.final_mod.vec(&silu_vec)?;
        let x = ops::modulate(x, hd, &fm[..hd], &fm[hd..]);
        self.final_linear.apply(&x, n)
    }
}

/// Latents (C, H, W) to 2x2 patch tokens (H/2 * W/2, C*4) in (c, ph, pw) order, and their positions.
pub fn pack(latents: &[f32], c: usize, h: usize, w: usize, index: f32) -> (Vec<f32>, Vec<[f32; 3]>) {
    let (ph, pw) = (h / 2, w / 2);
    let mut out = vec![0.0f32; ph * pw * c * 4];
    let mut ids = Vec::with_capacity(ph * pw);
    for y in 0..ph {
        for x in 0..pw {
            let t = y * pw + x;
            ids.push([index, y as f32, x as f32]);
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[t * c * 4 + ch * 4 + dy * 2 + dx] = latents[ch * h * w + (2 * y + dy) * w + 2 * x + dx];
                    }
                }
            }
        }
    }
    (out, ids)
}

pub fn unpack(tokens: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let (ph, pw) = (h / 2, w / 2);
    let mut out = vec![0.0f32; c * h * w];
    for y in 0..ph {
        for x in 0..pw {
            let t = y * pw + x;
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[ch * h * w + (2 * y + dy) * w + 2 * x + dx] = tokens[t * c * 4 + ch * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    out
}
