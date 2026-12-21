//! The latent-diffusion UNet of Stable Diffusion 1.x, 2.x and XL (and their fine-tunes, Turbo, Lightning and
//! inpainting variants), read from original (LDM) tensor names. The block layout is taken from the weights.

use super::ops::{self, Conv2d, GroupNorm, LayerNorm, Linear, attention};
use super::store::View;
use anyhow::{Result, bail};

struct Res<'a> {
    norm1: GroupNorm,
    conv1: Conv2d<'a>,
    emb: Linear<'a>,
    norm2: GroupNorm,
    conv2: Conv2d<'a>,
    skip: Option<Conv2d<'a>>,
    out: usize,
}

impl<'a> Res<'a> {
    fn load(v: &View<'a>) -> Result<Self> {
        let conv1 = Conv2d::load(v, "in_layers.2", 1, 1)?;
        Ok(Self {
            norm1: GroupNorm::load(v, "in_layers.0", 32, 1e-5)?,
            out: conv1.out,
            conv1,
            emb: Linear::load(v, "emb_layers.1")?,
            norm2: GroupNorm::load(v, "out_layers.0", 32, 1e-5)?,
            conv2: Conv2d::load(v, "out_layers.3", 1, 1)?,
            skip: if v.has("skip_connection.weight") { Some(Conv2d::load(v, "skip_connection", 1, 0)?) } else { None },
        })
    }

    fn apply(&self, x: &[f32], c: usize, h: usize, w: usize, emb: &[f32]) -> Result<Vec<f32>> {
        let a = self.norm1.apply(x, c, true);
        let (mut a, _, _) = self.conv1.apply(&a, h, w)?;
        let e = self.emb.vec(emb)?;
        let plane = h * w;
        for (o, add) in e.iter().enumerate() {
            a[o * plane..(o + 1) * plane].iter_mut().for_each(|v| *v += add);
        }
        let a = self.norm2.apply(&a, self.out, true);
        let (mut a, _, _) = self.conv2.apply(&a, h, w)?;
        match &self.skip {
            Some(s) => ops::add(&mut a, &s.apply(x, h, w)?.0),
            None => ops::add(&mut a, x),
        }
        Ok(a)
    }
}

struct Attn<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
}

impl<'a> Attn<'a> {
    fn load(v: &View<'a>) -> Result<Self> {
        Ok(Self {
            q: Linear::load(v, "to_q")?,
            k: Linear::load(v, "to_k")?,
            v: Linear::load(v, "to_v")?,
            o: Linear::load(v, "to_out.0")?,
        })
    }

    fn apply(&self, x: &[f32], n: usize, context: Option<(&[f32], usize)>, heads: usize) -> Result<Vec<f32>> {
        let q = self.q.apply(x, n)?;
        let (ctx, m) = context.unwrap_or((x, n));
        let (k, v) = (self.k.apply(ctx, m)?, self.v.apply(ctx, m)?);
        self.o.apply(&attention(&q, n, &k, &v, m, heads, false, None), n)
    }
}

struct Block<'a> {
    norm1: LayerNorm,
    attn1: Attn<'a>,
    norm2: LayerNorm,
    attn2: Attn<'a>,
    norm3: LayerNorm,
    ff_in: Linear<'a>,
    ff_out: Linear<'a>,
}

enum Proj<'a> {
    Conv(Conv2d<'a>),
    Linear(Linear<'a>),
}

struct Transformer<'a> {
    norm: GroupNorm,
    proj_in: Proj<'a>,
    blocks: Vec<Block<'a>>,
    proj_out: Proj<'a>,
    inner: usize,
    heads: usize,
}

impl<'a> Transformer<'a> {
    fn load(v: &View<'a>, heads: Heads) -> Result<Self> {
        let proj = |name: &str| -> Result<Proj<'a>> {
            Ok(if v.shape(&format!("{name}.weight")).is_some_and(|s| s.len() == 4) {
                Proj::Conv(Conv2d::load(v, name, 1, 0)?)
            } else {
                Proj::Linear(Linear::load(v, name)?)
            })
        };
        let proj_in = proj("proj_in")?;
        let inner = match &proj_in {
            Proj::Conv(c) => c.out,
            Proj::Linear(l) => l.out(),
        };
        let count = v.count("transformer_blocks.");
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            let b = v.at(&format!("transformer_blocks.{i}."));
            blocks.push(Block {
                norm1: LayerNorm::load(&b, "norm1", 1e-5)?,
                attn1: Attn::load(&b.at("attn1."))?,
                norm2: LayerNorm::load(&b, "norm2", 1e-5)?,
                attn2: Attn::load(&b.at("attn2."))?,
                norm3: LayerNorm::load(&b, "norm3", 1e-5)?,
                ff_in: Linear::load(&b, "ff.net.0.proj")?,
                ff_out: Linear::load(&b, "ff.net.2")?,
            });
        }
        Ok(Self {
            norm: GroupNorm::load(v, "norm", 32, 1e-6)?,
            proj_in,
            blocks,
            proj_out: proj("proj_out")?,
            inner,
            heads: match heads {
                Heads::Count(n) => n,
                Heads::Width(d) => inner / d,
            },
        })
    }

    fn apply(&self, x: &[f32], c: usize, h: usize, w: usize, context: &[f32], ctx_tokens: usize) -> Result<Vec<f32>> {
        let n = h * w;
        let normed = self.norm.apply(x, c, false);
        let mut t = match &self.proj_in {
            Proj::Conv(conv) => ops::to_tokens(&conv.apply(&normed, h, w)?.0, self.inner),
            Proj::Linear(l) => l.apply(&ops::to_tokens(&normed, c), n)?,
        };
        let d = self.inner;
        for b in &self.blocks {
            let a = b.attn1.apply(&b.norm1.apply(&t, d), n, None, self.heads)?;
            ops::add(&mut t, &a);
            let a = b.attn2.apply(&b.norm2.apply(&t, d), n, Some((context, ctx_tokens)), self.heads)?;
            ops::add(&mut t, &a);
            let proj = b.ff_in.apply(&b.norm3.apply(&t, d), n)?;
            let half = proj.len() / n / 2;
            let mut g = vec![0.0f32; n * half];
            for i in 0..n {
                for j in 0..half {
                    g[i * half + j] = proj[i * 2 * half + j] * ops::gelu(proj[i * 2 * half + half + j]);
                }
            }
            ops::add(&mut t, &b.ff_out.apply(&g, n)?);
        }
        let mut out = match &self.proj_out {
            Proj::Conv(conv) => conv.apply(&ops::to_channels(&t, d), h, w)?.0,
            Proj::Linear(l) => ops::to_channels(&l.apply(&t, n)?, c),
        };
        ops::add(&mut out, x);
        Ok(out)
    }
}

#[allow(clippy::large_enum_variant)]
enum Layer<'a> {
    Res(Res<'a>),
    Transformer(Transformer<'a>),
    Down(Conv2d<'a>),
    Up(Conv2d<'a>),
}

#[derive(Clone, Copy, Debug)]
pub enum Heads {
    /// A fixed number of heads in every block (SD 1.x: 8).
    Count(usize),
    /// Heads of a fixed width (SD 2.x and XL: 64).
    Width(usize),
}

pub struct Unet<'a> {
    conv_in: Conv2d<'a>,
    time1: Linear<'a>,
    time2: Linear<'a>,
    label: Option<(Linear<'a>, Linear<'a>)>,
    input: Vec<Vec<Layer<'a>>>,
    middle: Vec<Layer<'a>>,
    output: Vec<Vec<Layer<'a>>>,
    out_norm: GroupNorm,
    out_conv: Conv2d<'a>,
    pub channels: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub context_dim: usize,
    pub adm: usize,
}

fn layers<'a>(v: &View<'a>, heads: Heads) -> Result<Vec<Layer<'a>>> {
    let mut out = Vec::new();
    for j in 0..v.count("") {
        let l = v.at(&format!("{j}."));
        out.push(if l.has("in_layers.0.weight") {
            Layer::Res(Res::load(&l)?)
        } else if l.has("norm.weight") && l.has("proj_in.weight") {
            Layer::Transformer(Transformer::load(&l, heads)?)
        } else if l.has("op.weight") {
            Layer::Down(Conv2d::load(&l, "op", 2, 1)?)
        } else if l.has("conv.weight") {
            Layer::Up(Conv2d::load(&l, "conv", 1, 1)?)
        } else {
            bail!("the UNet has an unknown layer at {}", l.prefix)
        });
    }
    Ok(out)
}

impl<'a> Unet<'a> {
    pub fn present(v: &View<'_>) -> bool {
        v.has("input_blocks.0.0.weight") && v.has("time_embed.0.weight")
    }

    pub fn load(v: &View<'a>, heads: Option<Heads>) -> Result<Self> {
        let conv_in = Conv2d::load(v, "input_blocks.0.0", 1, 1)?;
        let context_dim = (0..v.count("input_blocks."))
            .find_map(|i| v.shape(&format!("input_blocks.{i}.1.transformer_blocks.0.attn2.to_k.weight")).map(|s| s[1]))
            .or_else(|| v.shape("middle_block.1.transformer_blocks.0.attn2.to_k.weight").map(|s| s[1]))
            .unwrap_or(768);
        let heads = heads.unwrap_or(if context_dim == 768 { Heads::Count(8) } else { Heads::Width(64) });
        let mut input = vec![Vec::new()];
        for i in 1..v.count("input_blocks.") {
            input.push(layers(&v.at(&format!("input_blocks.{i}.")), heads)?);
        }
        let mut output = Vec::new();
        for i in 0..v.count("output_blocks.") {
            output.push(layers(&v.at(&format!("output_blocks.{i}.")), heads)?);
        }
        let label = if v.has("label_emb.0.0.weight") {
            Some((Linear::load(v, "label_emb.0.0")?, Linear::load(v, "label_emb.0.2")?))
        } else {
            None
        };
        let out_conv = Conv2d::load(v, "out.2", 1, 1)?;
        Ok(Self {
            channels: conv_in.out,
            in_channels: conv_in.inp,
            out_channels: out_conv.out,
            adm: label.as_ref().map_or(0, |l| l.0.inp()),
            conv_in,
            time1: Linear::load(v, "time_embed.0")?,
            time2: Linear::load(v, "time_embed.2")?,
            label,
            input,
            middle: layers(&v.at("middle_block."), heads)?,
            output,
            out_norm: GroupNorm::load(v, "out.0", 32, 1e-5)?,
            out_conv,
            context_dim,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        list: &[Layer<'a>],
        x: Vec<f32>,
        c: &mut usize,
        h: &mut usize,
        w: &mut usize,
        emb: &[f32],
        context: &[f32],
        ctx_tokens: usize,
    ) -> Result<Vec<f32>> {
        let mut x = x;
        for layer in list {
            x = match layer {
                Layer::Res(r) => {
                    let y = r.apply(&x, *c, *h, *w, emb)?;
                    *c = r.out;
                    y
                }
                Layer::Transformer(t) => t.apply(&x, *c, *h, *w, context, ctx_tokens)?,
                Layer::Down(conv) => {
                    let (y, nh, nw) = conv.apply(&x, *h, *w)?;
                    (*h, *w) = (nh, nw);
                    y
                }
                Layer::Up(conv) => {
                    let up = ops::upsample2(&x, *c, *h, *w);
                    (*h, *w) = (*h * 2, *w * 2);
                    conv.apply(&up, *h, *w)?.0
                }
            };
        }
        Ok(x)
    }

    /// Predicts the noise (or velocity) for latents `x` (C, H, W) at `timestep`, given the text `context`
    /// (tokens, context_dim) and, for SDXL, the `adm` vector (pooled text and size embeddings).
    pub fn forward(
        &self,
        x: &[f32],
        h: usize,
        w: usize,
        timestep: f32,
        context: &[f32],
        adm: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let ctx_tokens = context.len() / self.context_dim;
        let t = ops::timestep_embedding(timestep, self.channels, 10000.0);
        let mut emb = self.time1.vec(&t)?;
        ops::map(&mut emb, ops::silu);
        let mut emb = self.time2.vec(&emb)?;
        if let (Some((l1, l2)), Some(y)) = (&self.label, adm) {
            let mut e = l1.vec(y)?;
            ops::map(&mut e, ops::silu);
            ops::add(&mut emb, &l2.vec(&e)?);
        }
        let mut silu_emb = emb.clone();
        ops::map(&mut silu_emb, ops::silu);
        let (mut c, mut hh, mut ww) = (self.channels, h, w);
        let mut x = self.conv_in.apply(x, h, w)?.0;
        let mut skips = vec![(x.clone(), c, hh, ww)];
        for block in &self.input[1..] {
            x = self.run(block, x, &mut c, &mut hh, &mut ww, &silu_emb, context, ctx_tokens)?;
            skips.push((x.clone(), c, hh, ww));
        }
        x = self.run(&self.middle, x, &mut c, &mut hh, &mut ww, &silu_emb, context, ctx_tokens)?;
        for block in &self.output {
            let (s, sc, _, _) =
                skips.pop().ok_or_else(|| anyhow::anyhow!("the UNet has more up blocks than down blocks"))?;
            x = ops::concat_channels(&x, &s);
            c += sc;
            x = self.run(block, x, &mut c, &mut hh, &mut ww, &silu_emb, context, ctx_tokens)?;
        }
        let a = self.out_norm.apply(&x, c, true);
        Ok(self.out_conv.apply(&a, hh, ww)?.0)
    }
}
