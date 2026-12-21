//! The T5 v1.1 text encoder (FLUX, SD3), umT5 (Wan) and their SentencePiece unigram tokenizers.
//! Weights may use Hugging Face names (`encoder.block.0.layer.0.SelfAttention.q`) or GGUF names (`enc.blk.0.attn_q`).

use super::ops::{self, Linear, attention};
use super::store::View;
use crate::engine::model::Tensor;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;

pub struct Tokenizer {
    pieces: HashMap<String, (u32, f32)>,
    longest: usize,
    unk: u32,
    pub eos: u32,
    pub pad: u32,
}

fn varint(data: &[u8], at: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *data.get(*at).context("the SentencePiece model is truncated")?;
        *at += 1;
        value |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("the SentencePiece model has a bad number")
}

/// Reads one of the stock tokenizer files by name. The caller downloads and checks them.
pub type Stock = fn(&str) -> Result<Vec<u8>>;

impl Tokenizer {
    pub fn builtin(stock: Stock) -> Result<Self> {
        Self::from_spiece(&stock("t5-spiece.model")?)
    }

    /// The umT5 vocabulary (Wan).
    pub fn umt5(stock: Stock) -> Result<Self> {
        Self::from_spiece(&stock("umt5-spiece.model")?)
    }

    /// `tokenizer.json` or `spiece.model` in a folder, else the stock T5 vocabulary.
    pub fn from_dir(dir: Option<&Path>, stock: Stock) -> Result<Self> {
        if let Some(dir) = dir {
            if dir.join("tokenizer.json").is_file() {
                return Self::from_json(&std::fs::read(dir.join("tokenizer.json"))?);
            }
            if dir.join("spiece.model").is_file() {
                return Self::from_spiece(&std::fs::read(dir.join("spiece.model"))?);
            }
        }
        Self::builtin(stock)
    }

    fn build(list: Vec<(String, f32, u32)>) -> Result<Self> {
        let mut pieces = HashMap::new();
        let (mut unk, mut eos, mut pad) = (2, 1, 0);
        for (i, (piece, score, kind)) in list.into_iter().enumerate() {
            let id = i as u32;
            match piece.as_str() {
                "<unk>" => unk = id,
                "</s>" => eos = id,
                "<pad>" => pad = id,
                _ => {}
            }
            if kind == 1 || kind == 4 {
                pieces.insert(piece, (id, score));
            }
        }
        let longest = pieces.keys().map(|p| p.chars().count()).max().unwrap_or(1);
        Ok(Self { pieces, longest, unk, eos, pad })
    }

    fn from_spiece(data: &[u8]) -> Result<Self> {
        let mut list = Vec::new();
        let mut at = 0;
        while at < data.len() {
            let key = varint(data, &mut at)?;
            let (field, wire) = (key >> 3, key & 7);
            match wire {
                2 => {
                    let len = varint(data, &mut at)? as usize;
                    let body = data.get(at..at + len).context("the SentencePiece model is truncated")?;
                    at += len;
                    if field == 1 {
                        let (mut piece, mut score, mut kind, mut p) = (String::new(), 0.0f32, 1u32, 0);
                        while p < body.len() {
                            let k = varint(body, &mut p)?;
                            match (k >> 3, k & 7) {
                                (1, 2) => {
                                    let l = varint(body, &mut p)? as usize;
                                    piece = String::from_utf8_lossy(&body[p..p + l]).into_owned();
                                    p += l;
                                }
                                (2, 5) => {
                                    score = f32::from_le_bytes(body[p..p + 4].try_into()?);
                                    p += 4;
                                }
                                (3, 0) => kind = varint(body, &mut p)? as u32,
                                (_, 0) => {
                                    varint(body, &mut p)?;
                                }
                                (_, 2) => {
                                    let l = varint(body, &mut p)? as usize;
                                    p += l;
                                }
                                (_, 5) => p += 4,
                                (_, 1) => p += 8,
                                _ => bail!("the SentencePiece model has an unknown field"),
                            }
                        }
                        list.push((piece, score, kind));
                    }
                }
                0 => {
                    varint(data, &mut at)?;
                }
                5 => at += 4,
                1 => at += 8,
                _ => bail!("the SentencePiece model has an unknown field"),
            }
        }
        Self::build(list)
    }

    fn from_json(data: &[u8]) -> Result<Self> {
        let json: serde_json::Value = serde_json::from_slice(data)?;
        let vocab = json["model"]["vocab"].as_array().context("tokenizer.json has no unigram vocabulary")?;
        let special: Vec<&str> = json["added_tokens"]
            .as_array()
            .map(|a| a.iter().filter_map(|t| t["content"].as_str()).collect())
            .unwrap_or_default();
        let list = vocab
            .iter()
            .map(|e| {
                let piece = e[0].as_str().unwrap_or_default().to_string();
                let kind = if special.contains(&piece.as_str()) { 3 } else { 1 };
                (piece, e[1].as_f64().unwrap_or(0.0) as f32, kind)
            })
            .collect();
        Self::build(list)
    }

    fn word(&self, word: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut best = vec![(f32::NEG_INFINITY, 0usize, u32::MAX); n + 1];
        best[0].0 = 0.0;
        for end in 1..=n {
            for start in end.saturating_sub(self.longest)..end {
                if best[start].0 == f32::NEG_INFINITY {
                    continue;
                }
                let piece: String = chars[start..end].iter().collect();
                let (id, score) = match self.pieces.get(&piece) {
                    Some(&(id, score)) => (id, score),
                    None if end - start == 1 => (self.unk, -10.0 - 10.0),
                    None => continue,
                };
                if best[start].0 + score > best[end].0 {
                    best[end] = (best[start].0 + score, start, id);
                }
            }
        }
        let mut ids = Vec::new();
        let mut at = n;
        while at > 0 {
            ids.push(best[at].2);
            at = best[at].1;
        }
        ids.reverse();
        let mut last_unk = false;
        for id in ids {
            if id == self.unk && last_unk {
                continue;
            }
            last_unk = id == self.unk;
            out.push(id);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in text.split_whitespace() {
            self.word(&format!("\u{2581}{word}"), &mut out);
        }
        out
    }

    /// Text tokens, the end token, then padding to `length`.
    pub fn ids(&self, text: &str, length: usize) -> Vec<u32> {
        let mut ids: Vec<u32> = self.encode(text).into_iter().take(length - 1).collect();
        ids.push(self.eos);
        ids.resize(length, self.pad);
        ids
    }
}

struct Block<'a> {
    attn_norm: Vec<f32>,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    ffn_norm: Vec<f32>,
    gate: Option<Linear<'a>>,
    up: Linear<'a>,
    down: Linear<'a>,
}

pub struct T5<'a> {
    embed: Tensor<'a>,
    blocks: Vec<Block<'a>>,
    /// One position table shared by every layer (T5), or one per layer (umT5).
    relative: Vec<Vec<f32>>,
    buckets: usize,
    max_distance: usize,
    final_norm: Vec<f32>,
    heads: usize,
    pub width: usize,
}

pub fn present(v: &View<'_>) -> bool {
    v.has("encoder.block.0.layer.0.SelfAttention.q.weight") || v.has("enc.blk.0.attn_q.weight")
}

impl<'a> T5<'a> {
    pub fn load(v: &View<'a>, head_dim: Option<usize>) -> Result<Self> {
        let gguf = v.has("enc.blk.0.attn_q.weight");
        let lin = |n: &str| Linear::load(v, n);
        let embed = if gguf {
            v.tensor("token_embd.weight")?
        } else if v.has("shared.weight") {
            v.tensor("shared.weight")?
        } else {
            v.tensor("encoder.embed_tokens.weight")?
        };
        let count = if gguf { v.count("enc.blk.") } else { v.count("encoder.block.") };
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            blocks.push(if gguf {
                let p = format!("enc.blk.{i}.");
                Block {
                    attn_norm: v.vector(&format!("{p}attn_norm.weight"))?,
                    q: lin(&format!("{p}attn_q"))?,
                    k: lin(&format!("{p}attn_k"))?,
                    v: lin(&format!("{p}attn_v"))?,
                    o: lin(&format!("{p}attn_o"))?,
                    ffn_norm: v.vector(&format!("{p}ffn_norm.weight"))?,
                    gate: if v.has(&format!("{p}ffn_gate.weight")) {
                        Some(lin(&format!("{p}ffn_gate"))?)
                    } else {
                        None
                    },
                    up: lin(&format!("{p}ffn_up"))?,
                    down: lin(&format!("{p}ffn_down"))?,
                }
            } else {
                let p = format!("encoder.block.{i}.layer.");
                let f = format!("{p}1.DenseReluDense.");
                let gated = v.has(&format!("{f}wi_0.weight"));
                Block {
                    attn_norm: v.vector(&format!("{p}0.layer_norm.weight"))?,
                    q: lin(&format!("{p}0.SelfAttention.q"))?,
                    k: lin(&format!("{p}0.SelfAttention.k"))?,
                    v: lin(&format!("{p}0.SelfAttention.v"))?,
                    o: lin(&format!("{p}0.SelfAttention.o"))?,
                    ffn_norm: v.vector(&format!("{p}1.layer_norm.weight"))?,
                    gate: if gated { Some(lin(&format!("{f}wi_0"))?) } else { None },
                    up: lin(&format!("{f}{}", if gated { "wi_1" } else { "wi" }))?,
                    down: lin(&format!("{f}wo"))?,
                }
            });
        }
        let rel = |i: usize| {
            if gguf {
                format!("enc.blk.{i}.attn_rel_b.weight")
            } else {
                format!("encoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight")
            }
        };
        let rel_name = &rel(0);
        let shape = v.shape(rel_name).context("the T5 encoder has no relative position table")?.to_vec();
        let inner = blocks.first().context("the T5 encoder has no blocks")?.q.out();
        let heads = inner / head_dim.unwrap_or(64);
        let (buckets, h) = (shape[0], shape[1]);
        if h != heads {
            bail!("the T5 position table has {h} heads but the attention has {heads}");
        }
        Ok(Self {
            embed,
            blocks,
            relative: if count > 1 && v.has(&rel(1)) {
                (0..count).map(|i| v.vector(&rel(i))).collect::<Result<_>>()?
            } else {
                vec![v.vector(rel_name)?]
            },
            buckets,
            max_distance: 128,
            final_norm: v.vector(if gguf { "enc.output_norm.weight" } else { "encoder.final_layer_norm.weight" })?,
            heads,
            width: embed_width(v, gguf)?,
        })
    }

    fn bucket(&self, relative: isize) -> usize {
        let half = self.buckets / 2;
        let mut out = if relative > 0 { half } else { 0 };
        let n = relative.unsigned_abs();
        let exact = half / 2;
        out += if n < exact {
            n
        } else {
            let large = exact
                + ((n as f32 / exact as f32).ln() / (self.max_distance as f32 / exact as f32).ln()
                    * (half - exact) as f32) as usize;
            large.min(half - 1)
        };
        out
    }

    pub fn encode(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let n = ids.len();
        let w = self.width;
        let mut x = vec![0.0f32; n * w];
        let stride = self.embed.row_bytes()?;
        for (t, &id) in ids.iter().enumerate() {
            let row = self
                .embed
                .bytes
                .get(id as usize * stride..(id as usize + 1) * stride)
                .context("a token is outside the T5 vocabulary")?;
            crate::engine::quant::dequantize(self.embed.kind, row, &mut x[t * w..(t + 1) * w])?;
        }
        let heads = self.heads;
        let buckets: Vec<usize> = (0..n * n).map(|ij| self.bucket((ij % n) as isize - (ij / n) as isize)).collect();
        let table = |relative: &[f32]| {
            let mut bias = vec![0.0f32; heads * n * n];
            for (ij, &b) in buckets.iter().enumerate() {
                for h in 0..heads {
                    bias[h * n * n + ij] = relative[b * heads + h];
                }
            }
            bias
        };
        let shared = (self.relative.len() == 1).then(|| table(&self.relative[0]));
        for (layer, block) in self.blocks.iter().enumerate() {
            let own;
            let bias = match &shared {
                Some(b) => b,
                None => {
                    own = table(&self.relative[layer]);
                    &own
                }
            };
            let mut h = x.clone();
            ops::rms(&mut h, &block.attn_norm, 1e-6);
            let mut q = block.q.apply(&h, n)?;
            let dim = q.len() / n / heads;
            let undo = (dim as f32).sqrt();
            q.iter_mut().for_each(|v| *v *= undo);
            let (k, v) = (block.k.apply(&h, n)?, block.v.apply(&h, n)?);
            let a = attention(&q, n, &k, &v, n, heads, false, Some(bias));
            ops::add(&mut x, &block.o.apply(&a, n)?);
            let mut h = x.clone();
            ops::rms(&mut h, &block.ffn_norm, 1e-6);
            let mut up = block.up.apply(&h, n)?;
            match &block.gate {
                Some(gate) => {
                    let mut g = gate.apply(&h, n)?;
                    ops::map(&mut g, ops::gelu_tanh);
                    up.iter_mut().zip(&g).for_each(|(u, g)| *u *= g);
                }
                None => up.iter_mut().for_each(|u| *u = u.max(0.0)),
            }
            ops::add(&mut x, &block.down.apply(&up, n)?);
        }
        ops::rms(&mut x, &self.final_norm, 1e-6);
        Ok(x)
    }
}

fn embed_width(v: &View<'_>, gguf: bool) -> Result<usize> {
    let name = if gguf {
        "token_embd.weight"
    } else if v.has("shared.weight") {
        "shared.weight"
    } else {
        "encoder.embed_tokens.weight"
    };
    Ok(*v.shape(name).context("the T5 encoder has no embedding")?.last().unwrap())
}
