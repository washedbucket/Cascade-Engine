//! CLIP text encoders (OpenAI CLIP-L, OpenCLIP ViT-H and bigG) and their byte-pair tokenizer.
//! Weights may use Hugging Face names (`text_model.encoder.layers.0...`) or OpenCLIP names (`transformer.resblocks.0...`).

use super::ops::{self, LayerNorm, Linear, attention};
use super::store::View;
use crate::engine::model::Tensor;
use anyhow::{Context, Result, bail};
use regex::Regex;
use std::collections::HashMap;
use std::path::Path;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    bytes: [char; 256],
    pattern: Regex,
    pub bos: u32,
    pub eos: u32,
}

fn byte_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    table
}

impl Tokenizer {
    pub fn builtin(stock: super::t5::Stock) -> Result<Self> {
        let merges = String::from_utf8(stock("clip-merges.txt")?)?;
        Self::from_parts(serde_json::from_slice(&stock("clip-vocab.json")?)?, &merges)
    }

    /// `vocab.json` and `merges.txt` in a folder (a diffusers `tokenizer/`), else the stock CLIP vocabulary.
    pub fn from_dir(dir: Option<&Path>, stock: super::t5::Stock) -> Result<Self> {
        if let Some(dir) = dir {
            let (v, m) = (dir.join("vocab.json"), dir.join("merges.txt"));
            if v.is_file() && m.is_file() {
                return Self::from_parts(serde_json::from_slice(&std::fs::read(v)?)?, &std::fs::read_to_string(m)?);
            }
        }
        Self::builtin(stock)
    }

    fn from_parts(vocab: HashMap<String, u32>, merges: &str) -> Result<Self> {
        let ranks = merges
            .lines()
            .filter(|l| !l.starts_with("#version") && !l.trim().is_empty())
            .enumerate()
            .filter_map(|(i, l)| {
                let mut parts = l.split(' ');
                Some(((parts.next()?.to_string(), parts.next()?.to_string()), i))
            })
            .collect();
        let bos = *vocab.get("<|startoftext|>").context("the CLIP vocabulary has no start token")?;
        let eos = *vocab.get("<|endoftext|>").context("the CLIP vocabulary has no end token")?;
        let pattern = Regex::new(
            r"(?i)<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
        )?;
        Ok(Self { vocab, ranks, bytes: byte_table(), pattern, bos, eos })
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(String::from).collect();
        if let Some(last) = parts.last_mut() {
            last.push_str("</w>");
        }
        loop {
            let best = parts
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.ranks.get(&(w[0].clone(), w[1].clone())).map(|r| (*r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let (a, b) = (parts[i].clone(), parts[i + 1].clone());
            let mut merged = Vec::with_capacity(parts.len());
            let mut j = 0;
            while j < parts.len() {
                if j + 1 < parts.len() && parts[j] == a && parts[j + 1] == b {
                    merged.push(format!("{a}{b}"));
                    j += 2;
                } else {
                    merged.push(parts[j].clone());
                    j += 1;
                }
            }
            parts = merged;
        }
        parts
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let clean = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let mut out = Vec::new();
        for m in self.pattern.find_iter(&clean) {
            let word: String = m.as_str().bytes().map(|b| self.bytes[b as usize]).collect();
            for piece in self.bpe(&word) {
                if let Some(id) = self.vocab.get(&piece) {
                    out.push(*id);
                }
            }
        }
        out
    }

    /// Start token, up to `length - 2` text tokens, end token, then `pad` to `length`.
    pub fn ids(&self, text: &str, length: usize, pad: u32) -> Vec<u32> {
        let mut ids = vec![self.bos];
        ids.extend(self.encode(text).into_iter().take(length - 2));
        ids.push(self.eos);
        ids.resize(length, pad);
        ids
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
    Quick,
    Gelu,
}

struct Layer<'a> {
    ln1: LayerNorm,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    ln2: LayerNorm,
    fc1: Linear<'a>,
    fc2: Linear<'a>,
}

pub struct Clip<'a> {
    token: Tensor<'a>,
    position: Vec<f32>,
    layers: Vec<Layer<'a>>,
    final_norm: LayerNorm,
    projection: Option<Projection<'a>>,
    pub width: usize,
    heads: usize,
    act: Act,
}

enum Projection<'a> {
    /// Hugging Face: a linear layer (out, in).
    Linear(Linear<'a>),
    /// OpenCLIP: a matrix (in, out) multiplied from the right.
    Matrix(Vec<f32>, usize),
}

pub struct Encoded {
    /// Every layer's output, before the final norm; `hidden[layers]` is the last.
    pub hidden: Vec<Vec<f32>>,
    pub pooled: Vec<f32>,
    pub projected: Option<Vec<f32>>,
    pub tokens: usize,
    pub width: usize,
    final_norm: Vec<f32>,
}

impl Encoded {
    /// The last layer after the final norm (SD 1.x).
    pub fn last(&self) -> Vec<f32> {
        self.final_norm.clone()
    }
    /// The output `skip` layers before the last, without the final norm (SDXL, SD3).
    pub fn skipped(&self, skip: usize) -> Vec<f32> {
        self.hidden[self.hidden.len() - 1 - skip].clone()
    }
}

/// Whether a set of tensors holds a CLIP text encoder under `prefix`, in either naming.
pub fn present(v: &View<'_>) -> bool {
    v.has("text_model.embeddings.token_embedding.weight")
        || v.has("embeddings.token_embedding.weight")
        || v.has("token_embedding.weight") && v.has("transformer.resblocks.0.ln_1.weight")
}

/// The width of the CLIP text encoder under `v`.
pub fn width(v: &View<'_>) -> usize {
    ["text_model.embeddings.token_embedding.weight", "embeddings.token_embedding.weight", "token_embedding.weight"]
        .iter()
        .find_map(|n| v.shape(n))
        .map_or(0, |s| s[1])
}

impl<'a> Clip<'a> {
    pub fn load(v: &View<'a>, act: Option<Act>, heads: Option<usize>) -> Result<Self> {
        if v.has("text_model.embeddings.token_embedding.weight") {
            Self::load_hf(&v.at("text_model."), v, act, heads)
        } else if v.has("embeddings.token_embedding.weight") {
            Self::load_hf(v, v, act, heads)
        } else if v.has("token_embedding.weight") {
            Self::load_open(v, act, heads)
        } else {
            bail!("no CLIP text encoder under {}", v.prefix)
        }
    }

    fn load_hf(t: &View<'a>, root: &View<'a>, act: Option<Act>, heads: Option<usize>) -> Result<Self> {
        let token = t.tensor("embeddings.token_embedding.weight")?;
        let width = token.row_length();
        let count = t.count("encoder.layers.");
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let l = t.at(&format!("encoder.layers.{i}."));
            layers.push(Layer {
                ln1: LayerNorm::load(&l, "layer_norm1", 1e-5)?,
                q: Linear::load(&l, "self_attn.q_proj")?,
                k: Linear::load(&l, "self_attn.k_proj")?,
                v: Linear::load(&l, "self_attn.v_proj")?,
                o: Linear::load(&l, "self_attn.out_proj")?,
                ln2: LayerNorm::load(&l, "layer_norm2", 1e-5)?,
                fc1: Linear::load(&l, "mlp.fc1")?,
                fc2: Linear::load(&l, "mlp.fc2")?,
            });
        }
        let projection = if root.has("text_projection.weight") {
            Some(Projection::Linear(Linear::load(root, "text_projection")?))
        } else {
            None
        };
        Ok(Self {
            token,
            position: t.vector("embeddings.position_embedding.weight")?,
            layers,
            final_norm: LayerNorm::load(t, "final_layer_norm", 1e-5)?,
            projection,
            width,
            heads: heads.unwrap_or(width / 64),
            act: act.unwrap_or(if width == 768 { Act::Quick } else { Act::Gelu }),
        })
    }

    fn load_open(v: &View<'a>, act: Option<Act>, heads: Option<usize>) -> Result<Self> {
        let token = v.tensor("token_embedding.weight")?;
        let width = token.row_length();
        let count = v.count("transformer.resblocks.");
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let l = v.at(&format!("transformer.resblocks.{i}."));
            let bias = l.vector("attn.in_proj_bias")?;
            let part = |p: usize| -> Result<Linear<'a>> {
                Ok(Linear::from(
                    l.rows("attn.in_proj_weight", p * width, width)?,
                    Some(bias[p * width..(p + 1) * width].to_vec()),
                ))
            };
            layers.push(Layer {
                ln1: LayerNorm::load(&l, "ln_1", 1e-5)?,
                q: part(0)?,
                k: part(1)?,
                v: part(2)?,
                o: Linear::load(&l, "attn.out_proj")?,
                ln2: LayerNorm::load(&l, "ln_2", 1e-5)?,
                fc1: Linear::load(&l, "mlp.c_fc")?,
                fc2: Linear::load(&l, "mlp.c_proj")?,
            });
        }
        let projection = match v.shape("text_projection") {
            Some(s) if s.len() == 2 => Some(Projection::Matrix(v.vector("text_projection")?, s[1])),
            _ => None,
        };
        Ok(Self {
            token,
            position: v.vector("positional_embedding")?,
            layers,
            final_norm: LayerNorm::load(v, "ln_final", 1e-5)?,
            projection,
            width,
            heads: heads.unwrap_or(width / 64),
            act: act.unwrap_or(Act::Gelu),
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Runs the encoder; `stop` layers at the end are skipped (an SD 2.x or clip-skip encoder).
    pub fn encode(&self, ids: &[u32], stop: usize) -> Result<Encoded> {
        let n = ids.len();
        let w = self.width;
        let mut x = vec![0.0f32; n * w];
        let stride = self.token.row_bytes()?;
        for (t, &id) in ids.iter().enumerate() {
            let row = self
                .token
                .bytes
                .get(id as usize * stride..(id as usize + 1) * stride)
                .context("a token is outside the CLIP vocabulary")?;
            crate::engine::quant::dequantize(self.token.kind, row, &mut x[t * w..(t + 1) * w])?;
            for i in 0..w {
                x[t * w + i] += self.position[t * w + i];
            }
        }
        let mut hidden = vec![x.clone()];
        for layer in &self.layers[..self.layers.len() - stop] {
            let h = layer.ln1.apply(&x, w);
            let (q, k, v) = (layer.q.apply(&h, n)?, layer.k.apply(&h, n)?, layer.v.apply(&h, n)?);
            let a = attention(&q, n, &k, &v, n, self.heads, true, None);
            ops::add(&mut x, &layer.o.apply(&a, n)?);
            let h = layer.ln2.apply(&x, w);
            let mut m = layer.fc1.apply(&h, n)?;
            ops::map(&mut m, if self.act == Act::Quick { ops::quick_gelu } else { ops::gelu });
            ops::add(&mut x, &layer.fc2.apply(&m, n)?);
            hidden.push(x.clone());
        }
        let final_norm = self.final_norm.apply(&x, w);
        let eos = ids.iter().enumerate().fold((0, 0u32), |best, (i, &id)| if id > best.1 { (i, id) } else { best }).0;
        let pooled = final_norm[eos * w..(eos + 1) * w].to_vec();
        let projected = match &self.projection {
            Some(Projection::Linear(l)) => Some(l.vec(&pooled)?),
            Some(Projection::Matrix(m, out)) => {
                Some((0..*out).map(|j| (0..w).map(|i| pooled[i] * m[i * out + j]).sum()).collect())
            }
            None => None,
        };
        Ok(Encoded { hidden, pooled, projected, tokens: n, width: w, final_norm })
    }
}

/// A CLIP vision tower with Hugging Face names (`vision_model.…`), for pictures a video starts from (Wan 2.1 I2V uses
/// ViT-H/14 and reads its next-to-last layer).
pub struct Vision<'a> {
    patch: Linear<'a>,
    patch_size: usize,
    class: Vec<f32>,
    position: Vec<f32>,
    pre: LayerNorm,
    layers: Vec<Layer<'a>>,
    width: usize,
    heads: usize,
    act: Act,
    pub image_size: usize,
}

pub fn vision_present(v: &View<'_>) -> bool {
    v.has("vision_model.embeddings.patch_embedding.weight")
        || (v.has("embeddings.patch_embedding.weight") && v.has("pre_layrnorm.weight"))
}

impl<'a> Vision<'a> {
    pub fn load(root: &View<'a>, act: Option<Act>, heads: Option<usize>) -> Result<Self> {
        let v = if root.has("vision_model.embeddings.patch_embedding.weight") {
            root.at("vision_model.")
        } else {
            root.at("")
        };
        let shape = v.shape("embeddings.patch_embedding.weight").context("no CLIP vision tower")?.to_vec();
        let (width, patch_size) = (shape[0], shape[2]);
        let position = v.vector("embeddings.position_embedding.weight")?;
        let tokens = position.len() / width;
        let side = ((tokens - 1) as f64).sqrt().round() as usize;
        let count = v.count("encoder.layers.");
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let l = v.at(&format!("encoder.layers.{i}."));
            layers.push(Layer {
                ln1: LayerNorm::load(&l, "layer_norm1", 1e-5)?,
                q: Linear::load(&l, "self_attn.q_proj")?,
                k: Linear::load(&l, "self_attn.k_proj")?,
                v: Linear::load(&l, "self_attn.v_proj")?,
                o: Linear::load(&l, "self_attn.out_proj")?,
                ln2: LayerNorm::load(&l, "layer_norm2", 1e-5)?,
                fc1: Linear::load(&l, "mlp.fc1")?,
                fc2: Linear::load(&l, "mlp.fc2")?,
            });
        }
        Ok(Self {
            patch: Linear::from(v.tensor("embeddings.patch_embedding.weight")?, None),
            patch_size,
            class: v.vector("embeddings.class_embedding")?,
            position,
            pre: LayerNorm::load(&v, "pre_layrnorm", 1e-5)?,
            layers,
            width,
            heads: heads.unwrap_or(if width == 1280 { 16 } else { width / 64 }).max(1),
            act: act.unwrap_or(Act::Gelu),
            image_size: side * patch_size,
        })
    }

    /// A picture (3, size, size), already normalized with CLIP's mean and deviation, to the hidden states after all
    /// but the last `skip` layers: (1 + patches, width).
    pub fn encode(&self, pixels: &[f32], skip: usize) -> Result<(Vec<f32>, usize)> {
        let (s, p, w) = (self.image_size, self.patch_size, self.width);
        let side = s / p;
        let n = 1 + side * side;
        let cols = 3 * p * p;
        let mut patches = vec![0.0f32; side * side * cols];
        for (i, row) in patches.chunks_mut(cols).enumerate() {
            let (py, px) = (i / side, i % side);
            let mut j = 0;
            for c in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        row[j] = pixels[c * s * s + (py * p + y) * s + px * p + x];
                        j += 1;
                    }
                }
            }
        }
        let embedded = self.patch.apply(&patches, side * side)?;
        let mut x = self.class.clone();
        x.extend_from_slice(&embedded);
        ops::add(&mut x, &self.position);
        let mut x = self.pre.apply(&x, w);
        for layer in &self.layers[..self.layers.len() - skip.min(self.layers.len())] {
            let h = layer.ln1.apply(&x, w);
            let (q, k, v) = (layer.q.apply(&h, n)?, layer.k.apply(&h, n)?, layer.v.apply(&h, n)?);
            let a = attention(&q, n, &k, &v, n, self.heads, false, None);
            ops::add(&mut x, &layer.o.apply(&a, n)?);
            let h = layer.ln2.apply(&x, w);
            let mut m = layer.fc1.apply(&h, n)?;
            ops::map(&mut m, if self.act == Act::Quick { ops::quick_gelu } else { ops::gelu });
            ops::add(&mut x, &layer.fc2.apply(&m, n)?);
        }
        Ok((x, n))
    }
}

/// A picture as CLIP sees it: the short side scaled to `size`, the middle cut out, normalized.
pub fn vision_pixels(picture: &image::RgbImage, size: usize) -> Vec<f32> {
    let (w, h) = picture.dimensions();
    let scale = size as f64 / w.min(h) as f64;
    let (nw, nh) =
        (((w as f64 * scale).round() as u32).max(size as u32), ((h as f64 * scale).round() as u32).max(size as u32));
    let resized = if (nw, nh) == (w, h) {
        picture.clone()
    } else {
        image::imageops::resize(picture, nw, nh, image::imageops::FilterType::CatmullRom)
    };
    let (x0, y0) = ((nw - size as u32) / 2, (nh - size as u32) / 2);
    const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
    let mut out = vec![0.0f32; 3 * size * size];
    for y in 0..size {
        for x in 0..size {
            let px = resized.get_pixel(x0 + x as u32, y0 + y as u32);
            for c in 0..3 {
                out[c * size * size + y * size + x] = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    out
}
