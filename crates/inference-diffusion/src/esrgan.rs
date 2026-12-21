//! ESRGAN upscaling (RRDBNet, as Real-ESRGAN x4plus and x2plus ship it, the upscaler stable-diffusion.cpp offers):
//! a first convolution, residual-in-residual dense blocks, then nearest-neighbour doubling with convolutions. Big
//! pictures go through in overlapping tiles so memory stays bounded.

use super::ops::{self, Conv2d};
use super::store::{Store, View};
use anyhow::{Context, Result, bail};
use std::path::Path;

struct Dense<'a> {
    convs: [Conv2d<'a>; 5],
}

pub struct Upscaler<'a> {
    first: Conv2d<'a>,
    blocks: Vec<[Dense<'a>; 3]>,
    trunk: Conv2d<'a>,
    ups: Vec<Conv2d<'a>>,
    hr: Conv2d<'a>,
    last: Conv2d<'a>,
    /// 2 or 4.
    pub scale: usize,
    /// Real-ESRGAN x2 folds pixels into channels first (pixel unshuffle by 2).
    unshuffle: bool,
}

/// Renames the original ESRGAN layout (`model.0`, `model.1.sub.N.RDBk.convj.0`, ...) to BasicSR's names.
fn normalize(store: &mut Store) {
    let names: Vec<String> = store.names().map(str::to_string).collect();
    if !names.iter().any(|n| n.starts_with("model.0.")) {
        return;
    }
    let blocks = store.count("model.1.sub.").saturating_sub(1);
    for name in names {
        let Some(rest) = name.strip_prefix("model.") else { continue };
        let mut parts = rest.splitn(2, '.');
        let (index, tail) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        let renamed = match index {
            "0" => format!("conv_first.{tail}"),
            "1" => {
                // model.1.sub.N.RDBk.convj.0.weight → body.N.rdbk.convj.weight; the last sub is the trunk conv.
                let rest = tail.strip_prefix("sub.").unwrap_or(tail);
                let mut p = rest.splitn(2, '.');
                let (n, more) = (p.next().unwrap_or(""), p.next().unwrap_or(""));
                if n.parse::<usize>().ok() == Some(blocks) {
                    format!("conv_body.{more}")
                } else {
                    format!(
                        "body.{n}.{}",
                        more.replace("RDB", "rdb").replace(".0.weight", ".weight").replace(".0.bias", ".bias")
                    )
                }
            }
            "3" => format!("conv_up1.{tail}"),
            "6" => format!("conv_up2.{tail}"),
            "8" => format!("conv_hr.{tail}"),
            "10" => format!("conv_last.{tail}"),
            _ => continue,
        };
        store.rename(&name, &renamed);
    }
}

pub fn open(path: &Path) -> Result<Store> {
    let mut store = Store::open(&[path])?;
    normalize(&mut store);
    Ok(store)
}

impl<'a> Upscaler<'a> {
    pub fn load(v: &View<'a>) -> Result<Self> {
        let conv = |n: &str| Conv2d::load(v, n, 1, 1);
        let first = conv("conv_first").context("this is not an ESRGAN (RRDBNet) model")?;
        let count = v.count("body.");
        let mut blocks = Vec::with_capacity(count);
        for b in 0..count {
            let rdb = |k: usize| -> Result<Dense<'a>> {
                let c: Vec<Conv2d<'a>> =
                    (1..=5).map(|j| conv(&format!("body.{b}.rdb{k}.conv{j}"))).collect::<Result<_>>()?;
                Ok(Dense { convs: c.try_into().map_err(|_| anyhow::anyhow!("dense block"))? })
            };
            blocks.push([rdb(1)?, rdb(2)?, rdb(3)?]);
        }
        let mut ups = vec![conv("conv_up1")?];
        if v.has("conv_up2.weight") {
            ups.push(conv("conv_up2")?);
        }
        // x4 models take 3 channels; Real-ESRGAN x2 takes 12 (pixel-unshuffled) and doubles twice.
        let unshuffle = first.inp == 12;
        let scale = if unshuffle { 2 } else { 1 << ups.len() };
        if !(scale == 2 || scale == 4) {
            bail!("this upscaler scales by {scale}, which is not supported");
        }
        Ok(Self {
            first,
            blocks,
            trunk: conv("conv_body")?,
            ups,
            hr: conv("conv_hr")?,
            last: conv("conv_last")?,
            scale,
            unshuffle,
        })
    }

    fn run(&self, rgb: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let lrelu = |v: &mut [f32]| {
            v.iter_mut().for_each(|x| {
                if *x < 0.0 {
                    *x *= 0.2
                }
            })
        };
        let (input, h, w) = if self.unshuffle {
            let (hh, ww) = (h / 2, w / 2);
            let mut out = vec![0.0f32; 12 * hh * ww];
            for c in 0..3 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let oc = c * 4 + dy * 2 + dx;
                        for y in 0..hh {
                            for x in 0..ww {
                                out[oc * hh * ww + y * ww + x] = rgb[c * h * w + (2 * y + dy) * w + 2 * x + dx];
                            }
                        }
                    }
                }
            }
            (out, hh, ww)
        } else {
            (rgb.to_vec(), h, w)
        };
        let (feat, _, _) = self.first.apply(&input, h, w)?;
        let mut x = feat.clone();
        for block in &self.blocks {
            let entry = x.clone();
            for rdb in block {
                // Each dense layer reads every earlier output (concatenated by channels).
                let mut cat = x.clone();
                let mut last = Vec::new();
                for (j, conv) in rdb.convs.iter().enumerate() {
                    let (mut y, _, _) = conv.apply(&cat, h, w)?;
                    if j < 4 {
                        lrelu(&mut y);
                        cat = ops::concat_channels(&cat, &y);
                    } else {
                        last = y;
                    }
                }
                x.iter_mut().zip(&last).for_each(|(a, b)| *a += 0.2 * b);
            }
            x.iter_mut().zip(&entry).for_each(|(a, b)| *a = *a * 0.2 + b);
        }
        let (trunk, _, _) = self.trunk.apply(&x, h, w)?;
        let mut x: Vec<f32> = feat.iter().zip(&trunk).map(|(a, b)| a + b).collect();
        let (mut h, mut w) = (h, w);
        for up in &self.ups {
            let doubled = ops::upsample2(&x, up.inp, h, w);
            (h, w) = (h * 2, w * 2);
            x = up.apply(&doubled, h, w)?.0;
            lrelu(&mut x);
        }
        let (mut y, _, _) = self.hr.apply(&x, h, w)?;
        lrelu(&mut y);
        Ok(self.last.apply(&y, h, w)?.0)
    }

    /// RGB in [0, 1], channel-major, to `scale` times the size, in overlapping tiles of `tile` pixels.
    pub fn upscale(&self, rgb: &[f32], h: usize, w: usize, tile: usize) -> Result<(Vec<f32>, usize, usize)> {
        let s = self.scale;
        let (oh, ow) = (h * s, w * s);
        let mut out = vec![0.0f32; 3 * oh * ow];
        let pad = 16usize;
        let tile = tile.max(64) & !1;
        let mut y0 = 0;
        while y0 < h {
            let mut x0 = 0;
            while x0 < w {
                let (ty, tx) = (y0.saturating_sub(pad), x0.saturating_sub(pad));
                let (by, bx) = ((y0 + tile + pad).min(h), (x0 + tile + pad).min(w));
                // Keep tile sizes even for the x2 model's pixel unshuffle.
                let (by, bx) = (ty + (by - ty) / 2 * 2, tx + (bx - tx) / 2 * 2);
                let (th, tw) = (by - ty, bx - tx);
                let mut patch = vec![0.0f32; 3 * th * tw];
                for c in 0..3 {
                    for y in 0..th {
                        patch[c * th * tw + y * tw..c * th * tw + (y + 1) * tw]
                            .copy_from_slice(&rgb[c * h * w + (ty + y) * w + tx..c * h * w + (ty + y) * w + tx + tw]);
                    }
                }
                let up = self.run(&patch, th, tw)?;
                let (uh, uw) = (th * s, tw * s);
                // Copy back only the tile's own area, dropping the padding that overlaps neighbours.
                let (cy0, cy1) = ((y0 - ty) * s, ((y0 + tile).min(by) - ty) * s);
                let (cx0, cx1) = ((x0 - tx) * s, ((x0 + tile).min(bx) - tx) * s);
                for c in 0..3 {
                    for y in cy0..cy1 {
                        let dst = c * oh * ow + (ty * s + y) * ow + tx * s;
                        out[dst + cx0..dst + cx1]
                            .copy_from_slice(&up[c * uh * uw + y * uw + cx0..c * uh * uw + y * uw + cx1]);
                    }
                }
                x0 += tile;
            }
            y0 += tile;
        }
        out.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        Ok((out, oh, ow))
    }
}

/// Upscales a PNG or JPEG with the ESRGAN model at `model`, returning a PNG.
pub fn upscale_file(model: &Path, picture: &[u8], tile: usize) -> Result<Vec<u8>> {
    let store = open(model)?;
    let up = Upscaler::load(&store.view(""))?;
    let img = image::load_from_memory(picture).context("the picture could not be read")?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (w, h) = if up.unshuffle { (w / 2 * 2, h / 2 * 2) } else { (w, h) };
    let mut rgb = vec![0.0f32; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                rgb[c * w * h + y * w + x] = p[c] as f32 / 255.0;
            }
        }
    }
    let (out, oh, ow) = up.upscale(&rgb, h, w, tile)?;
    let signed: Vec<f32> = out.iter().map(|v| v * 2.0 - 1.0).collect();
    super::encode_png(&signed, ow, oh)
}
