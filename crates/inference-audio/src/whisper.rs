//! Speech to text with Whisper (tiny to large-v3 and fine-tunes in the same layout, such as CrisperWhisper), from a
//! Hugging Face folder (model.safetensors, config.json, tokenizer.json): 80- or 128-bin log-mel features of 30 s
//! windows, the convolution-and-transformer encoder, and the decoder with cross-attention, read greedily.

use crate::imagegen::ops::{self, LayerNorm, Linear};
use crate::imagegen::store::{Store, View};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::path::Path;

const RATE: usize = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const WINDOW: usize = 30 * RATE;
const FRAMES: usize = WINDOW / HOP;

struct Attn<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    out: Linear<'a>,
}

struct Layer<'a> {
    self_attn: Attn<'a>,
    self_norm: LayerNorm,
    cross: Option<(Attn<'a>, LayerNorm)>,
    fc1: Linear<'a>,
    fc2: Linear<'a>,
    final_norm: LayerNorm,
}

pub struct Whisper<'a> {
    conv1: (crate::engine::model::Tensor<'a>, Vec<f32>),
    conv2: (crate::engine::model::Tensor<'a>, Vec<f32>),
    enc_pos: Vec<f32>,
    encoder: Vec<Layer<'a>>,
    enc_norm: LayerNorm,
    embed: crate::engine::model::Tensor<'a>,
    dec_pos: Vec<f32>,
    decoder: Vec<Layer<'a>>,
    dec_norm: LayerNorm,
    width: usize,
    heads: usize,
    pub mels: usize,
}

impl<'a> Attn<'a> {
    fn load(v: &View<'a>) -> Result<Self> {
        Ok(Self {
            q: Linear::load(v, "q_proj")?,
            k: Linear::load(v, "k_proj")?,
            v: Linear::load(v, "v_proj")?,
            out: Linear::load(v, "out_proj")?,
        })
    }
}

impl<'a> Layer<'a> {
    fn load(v: &View<'a>, cross: bool) -> Result<Self> {
        Ok(Self {
            self_attn: Attn::load(&v.at("self_attn."))?,
            self_norm: LayerNorm::load(v, "self_attn_layer_norm", 1e-5)?,
            cross: if cross {
                Some((Attn::load(&v.at("encoder_attn."))?, LayerNorm::load(v, "encoder_attn_layer_norm", 1e-5)?))
            } else {
                None
            },
            fc1: Linear::load(v, "fc1")?,
            fc2: Linear::load(v, "fc2")?,
            final_norm: LayerNorm::load(v, "final_layer_norm", 1e-5)?,
        })
    }

    #[allow(clippy::ptr_arg)]
    fn mlp(&self, x: &mut Vec<f32>, n: usize, width: usize) -> Result<()> {
        let mut h = self.fc1.apply(&self.final_norm.apply(x, width), n)?;
        ops::map(&mut h, ops::gelu);
        ops::add(x, &self.fc2.apply(&h, n)?);
        Ok(())
    }
}

/// A 1-D convolution with kernel 3 and padding 1 over (channels, time), as unfolded windows times the weights.
fn conv1d(
    weight: &crate::engine::model::Tensor<'_>,
    bias: &[f32],
    x: &[f32],
    channels: usize,
    t: usize,
    stride: usize,
) -> Result<(Vec<f32>, usize)> {
    let to = (t + 2 - 3) / stride + 1;
    let cols = channels * 3;
    let mut patches = vec![0.0f32; to * cols];
    patches.par_chunks_mut(cols).enumerate().for_each(|(j, row)| {
        for c in 0..channels {
            for k in 0..3 {
                let at = (j * stride + k) as isize - 1;
                row[c * 3 + k] = if at >= 0 && (at as usize) < t { x[c * t + at as usize] } else { 0.0 };
            }
        }
    });
    let mut y = ops::matmul(&patches, to, weight)?;
    let out = bias.len();
    y.par_chunks_mut(out).for_each(|row| row.iter_mut().zip(bias).for_each(|(v, b)| *v = ops::gelu(*v + b)));
    Ok((y, to))
}

/// librosa's Slaney mel filter bank (htk = false, norm = "slaney") for the 201 STFT bins.
fn mel_filters(mels: usize) -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let hz_to_mel =
        |f: f64| if f < 1000.0 { f / (200.0 / 3.0) } else { 15.0 + (f / 1000.0).ln() / (6.4f64.ln() / 27.0) };
    let mel_to_hz =
        |m: f64| if m < 15.0 { m * (200.0 / 3.0) } else { 1000.0 * ((m - 15.0) * (6.4f64.ln() / 27.0)).exp() };
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(RATE as f64 / 2.0));
    let points: Vec<f64> = (0..mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (mels + 1) as f64)).collect();
    let freqs: Vec<f64> = (0..bins).map(|i| i as f64 * RATE as f64 / N_FFT as f64).collect();
    let mut out = vec![0.0f32; mels * bins];
    for m in 0..mels {
        let (left, center, right) = (points[m], points[m + 1], points[m + 2]);
        let norm = 2.0 / (right - left);
        for (b, &f) in freqs.iter().enumerate() {
            let up = (f - left) / (center - left);
            let down = (right - f) / (right - center);
            out[m * bins + b] = (up.min(down).max(0.0) * norm) as f32;
        }
    }
    out
}

/// Whisper's log-mel features for one 30 s window of 16 kHz audio (padded with silence): (mels, 3000).
pub fn log_mel(audio: &[f32], mels: usize) -> Vec<f32> {
    let mut padded = vec![0.0f32; WINDOW];
    padded[..audio.len().min(WINDOW)].copy_from_slice(&audio[..audio.len().min(WINDOW)]);
    // Centered frames with reflect padding, a periodic Hann window, and the power of each bin (the last frame dropped).
    let half = N_FFT / 2;
    let reflected: Vec<f32> = (0..WINDOW + N_FFT)
        .map(|i| {
            let j = i as isize - half as isize;
            let j = if j < 0 {
                -j
            } else if j >= WINDOW as isize {
                2 * (WINDOW as isize - 1) - j
            } else {
                j
            };
            padded[j as usize]
        })
        .collect();
    let window: Vec<f32> =
        (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
    let bins = half + 1;
    let (cos, sin): (Vec<f32>, Vec<f32>) = (0..bins * N_FFT)
        .map(|k| {
            let (b, n) = (k / N_FFT, k % N_FFT);
            let a = -2.0 * std::f64::consts::PI * (b * n) as f64 / N_FFT as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .unzip();
    let filters = mel_filters(mels);
    let mut out = vec![0.0f32; mels * FRAMES];
    let frames: Vec<Vec<f32>> = (0..FRAMES)
        .into_par_iter()
        .map(|f| {
            let frame: Vec<f32> = (0..N_FFT).map(|n| reflected[f * HOP + n] * window[n]).collect();
            let power: Vec<f32> = (0..bins)
                .map(|b| {
                    let (c, s) = (&cos[b * N_FFT..(b + 1) * N_FFT], &sin[b * N_FFT..(b + 1) * N_FFT]);
                    let re: f32 = frame.iter().zip(c).map(|(x, c)| x * c).sum();
                    let im: f32 = frame.iter().zip(s).map(|(x, s)| x * s).sum();
                    re * re + im * im
                })
                .collect();
            (0..mels)
                .map(|m| {
                    filters[m * bins..(m + 1) * bins]
                        .iter()
                        .zip(&power)
                        .map(|(w, p)| w * p)
                        .sum::<f32>()
                        .max(1e-10)
                        .log10()
                })
                .collect()
        })
        .collect();
    for (f, values) in frames.iter().enumerate() {
        for m in 0..mels {
            out[m * FRAMES + f] = values[m];
        }
    }
    let top = out.iter().copied().fold(f32::MIN, f32::max);
    out.iter_mut().for_each(|v| *v = (v.max(top - 8.0) + 4.0) / 4.0);
    out
}

pub fn present(v: &View<'_>) -> bool {
    v.has("model.encoder.conv1.weight") && v.has("model.decoder.embed_tokens.weight")
}

impl<'a> Whisper<'a> {
    pub fn load(store: &'a Store) -> Result<Self> {
        let v = store.view("model.");
        ensure!(present(&store.view("")), "this is not a Whisper checkpoint");
        let count = |p: &str| v.count(p);
        let conv = |n: &str| -> Result<_> { Ok((v.tensor(&format!("{n}.weight"))?, v.vector(&format!("{n}.bias"))?)) };
        let embed = v.tensor("decoder.embed_tokens.weight")?;
        let width = embed.row_length();
        let head_dim = 64;
        Ok(Self {
            mels: v.shape("encoder.conv1.weight").map(|s| s[1]).unwrap_or(80),
            conv1: conv("encoder.conv1")?,
            conv2: conv("encoder.conv2")?,
            enc_pos: v.vector("encoder.embed_positions.weight")?,
            encoder: (0..count("encoder.layers."))
                .map(|i| Layer::load(&v.at(&format!("encoder.layers.{i}.")), false))
                .collect::<Result<_>>()?,
            enc_norm: LayerNorm::load(&v, "encoder.layer_norm", 1e-5)?,
            embed,
            dec_pos: v.vector("decoder.embed_positions.weight")?,
            decoder: (0..count("decoder.layers."))
                .map(|i| Layer::load(&v.at(&format!("decoder.layers.{i}.")), true))
                .collect::<Result<_>>()?,
            dec_norm: LayerNorm::load(&v, "decoder.layer_norm", 1e-5)?,
            width,
            heads: width / head_dim,
        })
    }

    /// The encoder's states for one window of features: (1500, width).
    pub fn encode(&self, mel: &[f32]) -> Result<Vec<f32>> {
        let (h1, t1) = conv1d(&self.conv1.0, &self.conv1.1, mel, self.mels, FRAMES, 1)?;
        let h1 = ops::to_channels(&h1, self.width);
        let (h2, t2) = conv1d(&self.conv2.0, &self.conv2.1, &h1, self.width, t1, 2)?;
        let mut x = h2;
        ops::add(&mut x, &self.enc_pos[..t2 * self.width]);
        for layer in &self.encoder {
            let h = layer.self_norm.apply(&x, self.width);
            let (q, k, vv) =
                (layer.self_attn.q.apply(&h, t2)?, layer.self_attn.k.apply(&h, t2)?, layer.self_attn.v.apply(&h, t2)?);
            ops::add(
                &mut x,
                &layer.self_attn.out.apply(&ops::attention(&q, t2, &k, &vv, t2, self.heads, false, None), t2)?,
            );
            layer.mlp(&mut x, t2, self.width)?;
        }
        Ok(self.enc_norm.apply(&x, self.width))
    }

    /// Greedy decoding from `prompt` until end-of-text: the decoder reruns over the growing sequence, with the
    /// encoder's keys and values computed once per layer.
    pub fn decode(&self, states: &[f32], prompt: &[u32], end: u32, limit: usize, suppress: &[u32]) -> Result<Vec<u32>> {
        let n_audio = states.len() / self.width;
        let cross: Vec<(Vec<f32>, Vec<f32>)> = self
            .decoder
            .iter()
            .map(|l| {
                let (a, _) = l.cross.as_ref().context("decoder layer without cross-attention")?;
                Ok((a.k.apply(states, n_audio)?, a.v.apply(states, n_audio)?))
            })
            .collect::<Result<_>>()?;
        let mut tokens = prompt.to_vec();
        let mut out = Vec::new();
        let max_positions = self.dec_pos.len() / self.width;
        while out.len() < limit && tokens.len() < max_positions {
            let logits = self.logits(&tokens, &cross, n_audio)?;
            let next = logits
                .iter()
                .enumerate()
                .filter(|(i, _)| !suppress.contains(&(*i as u32)))
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(end);
            if next == end {
                break;
            }
            tokens.push(next);
            out.push(next);
        }
        Ok(out)
    }

    /// Logits for the token after `tokens`.
    fn logits(&self, tokens: &[u32], cross: &[(Vec<f32>, Vec<f32>)], n_audio: usize) -> Result<Vec<f32>> {
        let (n, w) = (tokens.len(), self.width);
        let stride = self.embed.row_bytes()?;
        let mut x = vec![0.0f32; n * w];
        for (i, &t) in tokens.iter().enumerate() {
            crate::engine::quant::dequantize(
                self.embed.kind,
                &self.embed.bytes[t as usize * stride..(t as usize + 1) * stride],
                &mut x[i * w..(i + 1) * w],
            )?;
            x[i * w..(i + 1) * w].iter_mut().zip(&self.dec_pos[i * w..(i + 1) * w]).for_each(|(a, p)| *a += p);
        }
        for (layer, (ck, cv)) in self.decoder.iter().zip(cross) {
            let h = layer.self_norm.apply(&x, w);
            let (q, k, vv) =
                (layer.self_attn.q.apply(&h, n)?, layer.self_attn.k.apply(&h, n)?, layer.self_attn.v.apply(&h, n)?);
            ops::add(
                &mut x,
                &layer.self_attn.out.apply(&ops::attention(&q, n, &k, &vv, n, self.heads, true, None), n)?,
            );
            let (attn, norm) = layer.cross.as_ref().context("decoder layer without cross-attention")?;
            let h = norm.apply(&x, w);
            let q = attn.q.apply(&h, n)?;
            ops::add(&mut x, &attn.out.apply(&ops::attention(&q, n, ck, cv, n_audio, self.heads, false, None), n)?);
            layer.mlp(&mut x, n, w)?;
        }
        let last = self.dec_norm.apply(&x[(n - 1) * w..], w);
        ops::matmul(&last, 1, &self.embed)
    }
}

/// Transcribes 16 kHz-or-other mono audio with the Whisper folder at `dir`; `language` is a code such as "en" or
/// "tr", or None to detect it from the first window.
pub fn transcribe(dir: &Path, audio: &[f32], rate: u32, language: Option<&str>) -> Result<String> {
    let weights = ["model.safetensors", "model.fp16.safetensors"]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.exists())
        .with_context(|| format!("{} has no model.safetensors", dir.display()))?;
    let store = Store::open(&[weights.as_path()])?;
    let model = Whisper::load(&store)?;
    let keys = crate::engine::hf::tokenizer_keys(dir, model.embed.rows(), "whisper")?;
    let gguf = crate::engine::gguf::Gguf {
        version: 3,
        alignment: 32,
        metadata: keys.into_iter().collect(),
        tensors: Vec::new(),
        data_offset: 0,
        file_bytes: 0,
    };
    let tokenizer = crate::engine::tokenizer::Tokenizer::from_gguf(&gguf)?;
    let id = |t: &str| tokenizer.token_id(t).with_context(|| format!("the tokenizer has no {t}"));
    let (sot, end, transcribe, no_ts) =
        (id("<|startoftranscript|>")?, id("<|endoftext|>")?, id("<|transcribe|>")?, id("<|notimestamps|>")?);
    let audio = if rate as usize == RATE { audio.to_vec() } else { super::nn::resample(audio, rate, RATE as u32) };
    if audio.is_empty() {
        bail!("the recording is empty");
    }
    // Everything from <|endoftext|> up (the special tokens) is kept out of the text.
    let specials: Vec<u32> = (end..model.embed.rows() as u32).filter(|t| *t != end).collect();
    let mut text = String::new();
    let mut lang_token: Option<u32> = language.map(|l| id(&format!("<|{l}|>"))).transpose()?;
    for window in audio.chunks(WINDOW) {
        let mel = log_mel(window, model.mels);
        let states = model.encode(&mel)?;
        let lang = match lang_token {
            Some(t) => t,
            None => {
                // The language token Whisper finds most likely after <|startoftranscript|>.
                let n_audio = states.len() / model.width;
                let cross: Vec<(Vec<f32>, Vec<f32>)> = model
                    .decoder
                    .iter()
                    .map(|l| {
                        let (a, _) = l.cross.as_ref().context("no cross-attention")?;
                        Ok((a.k.apply(&states, n_audio)?, a.v.apply(&states, n_audio)?))
                    })
                    .collect::<Result<_>>()?;
                let logits = model.logits(&[sot], &cross, n_audio)?;
                let first = sot + 1;
                let best = (first..transcribe.min(first + 100))
                    .filter(|t| tokenizer.decode(&[*t]).starts_with("<|"))
                    .max_by(|a, b| logits[*a as usize].total_cmp(&logits[*b as usize]))
                    .unwrap_or(first);
                lang_token = Some(best);
                best
            }
        };
        let ids = model.decode(&states, &[sot, lang, transcribe, no_ts], end, 224, &specials)?;
        let piece = tokenizer.decode(&ids);
        if !text.is_empty() && !piece.starts_with(' ') {
            text.push(' ');
        }
        text.push_str(piece.trim_end());
    }
    Ok(text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_filters_cover_the_spectrum_with_slaney_weights() {
        let f = mel_filters(80);
        assert_eq!(f.len(), 80 * 201);
        // Every filter has some weight and none is negative.
        for m in 0..80 {
            let row = &f[m * 201..(m + 1) * 201];
            assert!(row.iter().all(|v| *v >= 0.0) && row.iter().any(|v| *v > 0.0), "filter {m}");
        }
    }

    #[test]
    fn silence_gives_the_floor_value() {
        let mel = log_mel(&[0.0; 16000], 80);
        assert_eq!(mel.len(), 80 * FRAMES);
        // All bins sit at the 1e-10 floor: log10 = -10, which (x + 4) / 4 maps to -1.5.
        assert!(mel.iter().all(|v| (v + 1.5).abs() < 1e-4));
    }
}
