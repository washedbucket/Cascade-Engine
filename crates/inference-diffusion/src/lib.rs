//! Picture and video diffusion models: UNet, MMDiT, Flux, Z-Image, Wan, LTX-2, ESRGAN and their VAEs.
#![allow(clippy::type_complexity)]

pub(crate) use inference_engine::engine;
#[cfg(test)]
pub(crate) use inference_ops::Silent;
pub(crate) use inference_ops::{Noise, Watch, ops, store, t5};
pub(crate) mod audiogen {
    pub use inference_audio::nn;
}

pub mod clip;
pub mod esrgan;
pub mod flux;
pub mod ltx2;
pub mod ltx2_vae;
pub mod mmdit;
pub mod taesd;
pub mod unet;
pub mod vae;
pub mod wan;
pub mod zimage;

use anyhow::Result;

pub fn encode_png(rgb: &[f32], w: usize, h: usize) -> Result<Vec<u8>> {
    let mut img = image::RgbImage::new(w as u32, h as u32);
    for (i, p) in img.pixels_mut().enumerate() {
        for c in 0..3 {
            p[c] = ((rgb[c * w * h + i] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
        }
    }
    let mut out = Vec::new();
    image::DynamicImage::ImageRgb8(img).write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)?;
    Ok(out)
}
