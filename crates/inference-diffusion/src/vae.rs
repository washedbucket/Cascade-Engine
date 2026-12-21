//! The KL autoencoder that turns latents into pictures and back (SD 1.x/2.x/XL with 4 channels, SD3 and FLUX with
//! 16), read from original (LDM) tensor names.

use super::ops::{self, Conv2d, GroupNorm, Linear, attention};
use super::store::View;
use anyhow::Result;

struct Res<'a> {
    norm1: GroupNorm,
    conv1: Conv2d<'a>,
    norm2: GroupNorm,
    conv2: Conv2d<'a>,
    skip: Option<Conv2d<'a>>,
    out: usize,
}

impl<'a> Res<'a> {
    fn load(v: &View<'a>, g: usize) -> Result<Self> {
        let conv1 = Conv2d::load(v, "conv1", 1, 1)?;
        Ok(Self {
            norm1: GroupNorm::load(v, "norm1", g, 1e-6)?,
            out: conv1.out,
            conv1,
            norm2: GroupNorm::load(v, "norm2", g, 1e-6)?,
            conv2: Conv2d::load(v, "conv2", 1, 1)?,
            skip: if v.has("nin_shortcut.weight") { Some(Conv2d::load(v, "nin_shortcut", 1, 0)?) } else { None },
        })
    }

    fn apply(&self, x: &[f32], c: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        let a = self.norm1.apply(x, c, true);
        let a = self.conv1.apply(&a, h, w)?.0;
        let a = self.norm2.apply(&a, self.out, true);
        let mut a = self.conv2.apply(&a, h, w)?.0;
        match &self.skip {
            Some(s) => ops::add(&mut a, &s.apply(x, h, w)?.0),
            None => ops::add(&mut a, x),
        }
        Ok(a)
    }
}

struct Attn<'a> {
    norm: GroupNorm,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
}

impl<'a> Attn<'a> {
    fn load(v: &View<'a>, g: usize) -> Result<Self> {
        Ok(Self {
            norm: GroupNorm::load(v, "norm", g, 1e-6)?,
            q: Linear::load(v, "q")?,
            k: Linear::load(v, "k")?,
            v: Linear::load(v, "v")?,
            o: Linear::load(v, "proj_out")?,
        })
    }

    fn apply(&self, x: &[f32], c: usize) -> Result<Vec<f32>> {
        let n = x.len() / c;
        let t = ops::to_tokens(&self.norm.apply(x, c, false), c);
        let (q, k, v) = (self.q.apply(&t, n)?, self.k.apply(&t, n)?, self.v.apply(&t, n)?);
        let a = self.o.apply(&attention(&q, n, &k, &v, n, 1, false, None), n)?;
        let mut out = ops::to_channels(&a, c);
        ops::add(&mut out, x);
        Ok(out)
    }
}

struct Mid<'a> {
    block1: Res<'a>,
    attn: Attn<'a>,
    block2: Res<'a>,
}

impl<'a> Mid<'a> {
    fn load(v: &View<'a>, g: usize) -> Result<Self> {
        Ok(Self {
            block1: Res::load(&v.at("block_1."), g)?,
            attn: Attn::load(&v.at("attn_1."), g)?,
            block2: Res::load(&v.at("block_2."), g)?,
        })
    }

    fn apply(&self, x: &[f32], c: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        let x = self.block1.apply(x, c, h, w)?;
        let x = self.attn.apply(&x, c)?;
        self.block2.apply(&x, c, h, w)
    }
}

pub struct Decoder<'a> {
    post_quant: Option<Conv2d<'a>>,
    conv_in: Conv2d<'a>,
    mid: Mid<'a>,
    /// From the deepest level up: (resnets, upsample).
    up: Vec<(Vec<Res<'a>>, Option<Conv2d<'a>>)>,
    norm_out: GroupNorm,
    conv_out: Conv2d<'a>,
    pub latent: usize,
}

pub struct Encoder<'a> {
    conv_in: Conv2d<'a>,
    down: Vec<(Vec<Res<'a>>, Option<Conv2d<'a>>)>,
    mid: Mid<'a>,
    norm_out: GroupNorm,
    conv_out: Conv2d<'a>,
    quant: Option<Conv2d<'a>>,
}

pub fn present(v: &View<'_>) -> bool {
    v.has("decoder.conv_in.weight") && v.has("decoder.mid.attn_1.q.weight")
}

/// Latent channels of the autoencoder under `v`.
pub fn latent_channels(v: &View<'_>) -> Option<usize> {
    v.shape("decoder.conv_in.weight").map(|s| s[1])
}

impl<'a> Decoder<'a> {
    /// How many pixels one latent covers on a side.
    pub fn factor(&self) -> usize {
        1 << self.up.iter().filter(|u| u.1.is_some()).count()
    }

    pub fn load(v: &View<'a>, g: usize) -> Result<Self> {
        let d = v.at("decoder.");
        let conv_in = Conv2d::load(&d, "conv_in", 1, 1)?;
        let levels = d.count("up.");
        let mut up = Vec::with_capacity(levels);
        for i in (0..levels).rev() {
            let l = d.at(&format!("up.{i}."));
            let blocks = (0..l.count("block."))
                .map(|j| Res::load(&l.at(&format!("block.{j}.")), g))
                .collect::<Result<Vec<_>>>()?;
            let upsample =
                if l.has("upsample.conv.weight") { Some(Conv2d::load(&l, "upsample.conv", 1, 1)?) } else { None };
            up.push((blocks, upsample));
        }
        Ok(Self {
            post_quant: if v.has("post_quant_conv.weight") {
                Some(Conv2d::load(v, "post_quant_conv", 1, 0)?)
            } else {
                None
            },
            latent: conv_in.inp,
            conv_in,
            mid: Mid::load(&d.at("mid."), g)?,
            up,
            norm_out: GroupNorm::load(&d, "norm_out", g, 1e-6)?,
            conv_out: Conv2d::load(&d, "conv_out", 1, 1)?,
        })
    }

    /// Latents (C, h, w), already unscaled, to RGB in -1..1 (3, 8h, 8w).
    pub fn decode(&self, z: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let z = match &self.post_quant {
            Some(p) => p.apply(z, h, w)?.0,
            None => z.to_vec(),
        };
        let (mut h, mut w) = (h, w);
        let mut x = self.conv_in.apply(&z, h, w)?.0;
        let mut c = self.conv_in.out;
        x = self.mid.apply(&x, c, h, w)?;
        for (blocks, upsample) in &self.up {
            for b in blocks {
                x = b.apply(&x, c, h, w)?;
                c = b.out;
            }
            if let Some(conv) = upsample {
                let up = ops::upsample2(&x, c, h, w);
                (h, w) = (h * 2, w * 2);
                x = conv.apply(&up, h, w)?.0;
            }
        }
        let a = self.norm_out.apply(&x, c, true);
        Ok((self.conv_out.apply(&a, h, w)?.0, h, w))
    }
}

impl<'a> Encoder<'a> {
    pub fn present(v: &View<'_>) -> bool {
        v.has("encoder.conv_in.weight")
    }

    pub fn load(v: &View<'a>, g: usize) -> Result<Self> {
        let e = v.at("encoder.");
        let levels = e.count("down.");
        let mut down = Vec::with_capacity(levels);
        for i in 0..levels {
            let l = e.at(&format!("down.{i}."));
            let blocks = (0..l.count("block."))
                .map(|j| Res::load(&l.at(&format!("block.{j}.")), g))
                .collect::<Result<Vec<_>>>()?;
            let downsample = if l.has("downsample.conv.weight") {
                let mut conv = Conv2d::load(&l, "downsample.conv", 2, 0)?;
                conv.pad = [0, 0, 1, 1];
                Some(conv)
            } else {
                None
            };
            down.push((blocks, downsample));
        }
        Ok(Self {
            conv_in: Conv2d::load(&e, "conv_in", 1, 1)?,
            down,
            mid: Mid::load(&e.at("mid."), g)?,
            norm_out: GroupNorm::load(&e, "norm_out", g, 1e-6)?,
            conv_out: Conv2d::load(&e, "conv_out", 1, 1)?,
            quant: if v.has("quant_conv.weight") { Some(Conv2d::load(v, "quant_conv", 1, 0)?) } else { None },
        })
    }

    /// RGB in -1..1 (3, H, W) to the mean of the latent distribution (C, H/8, W/8), not yet scaled.
    pub fn encode(&self, image: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let (mut h, mut w) = (h, w);
        let mut x = self.conv_in.apply(image, h, w)?.0;
        let mut c = self.conv_in.out;
        for (blocks, downsample) in &self.down {
            for b in blocks {
                x = b.apply(&x, c, h, w)?;
                c = b.out;
            }
            if let Some(conv) = downsample {
                let (y, nh, nw) = conv.apply(&x, h, w)?;
                (x, h, w) = (y, nh, nw);
            }
        }
        x = self.mid.apply(&x, c, h, w)?;
        let a = self.norm_out.apply(&x, c, true);
        let mut m = self.conv_out.apply(&a, h, w)?.0;
        if let Some(q) = &self.quant {
            m = q.apply(&m, h, w)?.0;
        }
        let half = m.len() / 2;
        m.truncate(half);
        Ok((m, h, w))
    }
}
