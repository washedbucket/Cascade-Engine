//! TAESD, the tiny autoencoder decoder (madebyollin's TAESD, TAESDXL, TAESD3 and TAEF1, as stable-diffusion.cpp
//! offers): a few 64-channel convolution blocks that turn latents into a picture far faster than the full VAE, at
//! some cost in fine detail. Used when a TAESD file is given.

use super::ops::{self, Conv2d};
use super::store::View;
use anyhow::{Context, Result};

/// The decoder's sequential layers, numbered as in the reference `nn.Sequential`.
pub struct Decoder<'a> {
    first: Conv2d<'a>,
    stages: Vec<Stage<'a>>,
    last: Conv2d<'a>,
}

#[allow(clippy::large_enum_variant)]
enum Stage<'a> {
    Block([Conv2d<'a>; 3]),
    /// Nearest-neighbour upsampling by two, then a convolution.
    Up(Conv2d<'a>),
}

/// Whether `view` holds a TAESD decoder (its first convolution is layer 1 with 64 outputs).
pub fn present(view: &View<'_>) -> bool {
    view.shape("1.weight").is_some_and(|s| s.len() == 4 && s[0] == 64) && view.shape("19.weight").is_some()
}

impl<'a> Decoder<'a> {
    pub fn load(view: &View<'a>) -> Result<Self> {
        let block = |i: usize| -> Result<Stage<'a>> {
            Ok(Stage::Block(
                [0, 2, 4]
                    .map(|j| Conv2d::load(view, &format!("{i}.conv.{j}"), 1, 1))
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("block {i}"))?,
            ))
        };
        // 0 clamp, 1 conv, 2 relu, 3-5 blocks, 6 up, 7 conv, 8-10 blocks, 11 up, 12 conv, 13-15 blocks, 16 up,
        // 17 conv, 18 block, 19 conv.
        let mut stages = Vec::new();
        for i in [3, 4, 5] {
            stages.push(block(i)?);
        }
        for (up, blocks) in [(7, vec![8, 9, 10]), (12, vec![13, 14, 15]), (17, vec![18])] {
            stages.push(Stage::Up(Conv2d::load(view, &up.to_string(), 1, 1)?));
            for i in blocks {
                stages.push(block(i)?);
            }
        }
        Ok(Self {
            first: Conv2d::load(view, "1", 1, 1).context("this is not a TAESD decoder")?,
            stages,
            last: Conv2d::load(view, "19", 1, 1)?,
        })
    }

    pub fn channels(&self) -> usize {
        self.first.inp
    }

    /// Latents (C, h, w) as the diffusion model sees them to RGB in [-1, 1] at eight times the size.
    pub fn decode(&self, z: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let relu = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x = x.max(0.0));
        let clamped: Vec<f32> = z.iter().map(|v| (v / 3.0).tanh() * 3.0).collect();
        let (mut x, mut h, mut w) = self.first.apply(&clamped, h, w)?;
        relu(&mut x);
        for stage in &self.stages {
            match stage {
                Stage::Block(convs) => {
                    let (mut y, _, _) = convs[0].apply(&x, h, w)?;
                    relu(&mut y);
                    let (mut y2, _, _) = convs[1].apply(&y, h, w)?;
                    relu(&mut y2);
                    let (mut y3, _, _) = convs[2].apply(&y2, h, w)?;
                    y3.iter_mut().zip(&x).for_each(|(a, b)| *a = (*a + b).max(0.0));
                    x = y3;
                }
                Stage::Up(conv) => {
                    let up = ops::upsample2(&x, conv.inp, h, w);
                    (h, w) = (h * 2, w * 2);
                    x = conv.apply(&up, h, w)?.0;
                }
            }
        }
        let (rgb, h, w) = self.last.apply(&x, h, w)?;
        // TAESD draws in [0, 1]; the pipeline works in [-1, 1].
        Ok((rgb.into_iter().map(|v| v.clamp(0.0, 1.0) * 2.0 - 1.0).collect(), h, w))
    }
}
