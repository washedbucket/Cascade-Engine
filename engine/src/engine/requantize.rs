//! `cascade engine quantize`: a GGUF model to another quantization, like llama.cpp's `llama-quantize`. The named
//! mixes (Q4_K_M, Q5_K_S, Q3_K_L and the rest) give the tensors that matter most (attention values, the feed-forward
//! down projection in the first and last layers, the output) more bits, by llama.cpp's rules. An importance matrix
//! (llama.cpp's `imatrix.dat` or GGUF imatrix files) guides the scale search.

use super::gguf::{GgmlType, Gguf, Value};
use super::quantize;
use super::writer::{Pending, Source, Writer};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

/// A named target: its base type, llama.cpp's file-type number, and how it treats the sensitive tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mix {
    pub name: &'static str,
    pub base: GgmlType,
    pub file_type: u32,
}

pub const MIXES: &[Mix] = &[
    Mix { name: "F32", base: GgmlType::F32, file_type: 0 },
    Mix { name: "F16", base: GgmlType::F16, file_type: 1 },
    Mix { name: "BF16", base: GgmlType::Bf16, file_type: 32 },
    Mix { name: "Q8_0", base: GgmlType::Q8_0, file_type: 7 },
    Mix { name: "Q6_K", base: GgmlType::Q6K, file_type: 18 },
    Mix { name: "Q5_K_M", base: GgmlType::Q5K, file_type: 17 },
    Mix { name: "Q5_K_S", base: GgmlType::Q5K, file_type: 16 },
    Mix { name: "Q5_1", base: GgmlType::Q5_1, file_type: 9 },
    Mix { name: "Q5_0", base: GgmlType::Q5_0, file_type: 8 },
    Mix { name: "Q4_K_M", base: GgmlType::Q4K, file_type: 15 },
    Mix { name: "Q4_K_S", base: GgmlType::Q4K, file_type: 14 },
    Mix { name: "Q4_1", base: GgmlType::Q4_1, file_type: 3 },
    Mix { name: "Q4_0", base: GgmlType::Q4_0, file_type: 2 },
    Mix { name: "IQ4_XS", base: GgmlType::Iq4Xs, file_type: 30 },
    Mix { name: "IQ4_NL", base: GgmlType::Iq4Nl, file_type: 25 },
    Mix { name: "Q3_K_L", base: GgmlType::Q3K, file_type: 13 },
    Mix { name: "Q3_K_M", base: GgmlType::Q3K, file_type: 12 },
    Mix { name: "Q3_K_S", base: GgmlType::Q3K, file_type: 11 },
    Mix { name: "Q2_K", base: GgmlType::Q2K, file_type: 10 },
    // The grid types (llama.cpp's file type numbers); they do best with an importance matrix, as llama.cpp says.
    Mix { name: "IQ3_S", base: GgmlType::Iq3S, file_type: 26 },
    Mix { name: "IQ3_XXS", base: GgmlType::Iq3Xxs, file_type: 23 },
    Mix { name: "IQ2_S", base: GgmlType::Iq2S, file_type: 28 },
    Mix { name: "IQ2_XS", base: GgmlType::Iq2Xs, file_type: 20 },
    Mix { name: "IQ2_XXS", base: GgmlType::Iq2Xxs, file_type: 19 },
    Mix { name: "IQ1_M", base: GgmlType::Iq1M, file_type: 31 },
    Mix { name: "IQ1_S", base: GgmlType::Iq1S, file_type: 24 },
    // Ternary formats, for models trained with ternary weights (BitNet b1.58 and the like).
    Mix { name: "TQ2_0", base: GgmlType::Tq2_0, file_type: 37 },
    Mix { name: "TQ1_0", base: GgmlType::Tq1_0, file_type: 36 },
    // FP4 formats: MXFP4 (power-of-two scale per 32, as gpt-oss ships) and NVIDIA's NVFP4 (E4M3 scale per 16).
    Mix { name: "MXFP4", base: GgmlType::Mxfp4, file_type: 38 },
    Mix { name: "NVFP4", base: GgmlType::Nvfp4, file_type: 39 },
    // One and two bits per weight, for models trained for them (binary and ternary-like weights).
    Mix { name: "Q1_0", base: GgmlType::Q1_0, file_type: 40 },
    Mix { name: "Q2_0", base: GgmlType::Q2_0, file_type: 41 },
    Mix { name: "F8_E4M3", base: GgmlType::F8E4m3, file_type: 42 },
];

/// A dynamic mix (`dynamic-3.5`): each tensor gets the type that buys the most accuracy per byte until the average
/// reaches the given bits per weight, measured on the tensor's own values (and the imatrix, when given).
pub const DYNAMIC: Mix = Mix { name: "DYNAMIC", base: GgmlType::Q4K, file_type: 15 };

fn dynamic_bits(name: &str) -> Option<f64> {
    let lower = name.trim().to_ascii_lowercase();
    let rest = lower.strip_prefix("dynamic")?.trim_start_matches(['-', '_', ':']);
    if rest.is_empty() { Some(4.5) } else { rest.parse().ok().filter(|b: &f64| (2.5..=8.5).contains(b)) }
}

/// LittleBit (`littlebit-0.55`, `lb-0.1`; plain `littlebit` is 1 bit): the transformer blocks' matrices as binary
/// low-rank factors at the given bits per weight; embeddings and the output stay at Q8_0, as the paper keeps them in
/// full precision. The file type number is Cascade's own.
pub const LITTLEBIT: Mix = Mix { name: "LITTLEBIT", base: GgmlType::LittleBit, file_type: 1024 };

pub fn littlebit_bits(name: &str) -> Option<f64> {
    let lower = name.trim().to_ascii_lowercase();
    let rest =
        lower.strip_prefix("littlebit").or_else(|| lower.strip_prefix("lb"))?.trim_start_matches(['-', '_', ':']);
    if rest.is_empty() { Some(1.0) } else { rest.parse().ok().filter(|b: &f64| (0.05..=4.0).contains(b)) }
}

pub fn mix(name: &str) -> Result<Mix> {
    if dynamic_bits(name).is_some() {
        return Ok(DYNAMIC);
    }
    if littlebit_bits(name).is_some() {
        return Ok(LITTLEBIT);
    }
    let upper = name.trim().to_ascii_uppercase().replace('-', "_");
    MIXES.iter().find(|m| m.name == upper).copied().with_context(|| {
        format!(
            "{name} is not a known quantization; choose one of {}",
            MIXES.iter().map(|m| m.name).collect::<Vec<_>>().join(", ")
        )
    })
}

/// llama.cpp's choice of which layers get extra bits: the first and last eighth, and every third in between.
fn more_bits(layer: usize, layers: usize) -> bool {
    layer < layers / 8 || layer >= 7 * layers / 8 || (layer >= layers / 8 && (layer - layers / 8) % 3 == 2)
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// The type a tensor gets in `mix`, before checking that its rows divide into the type's blocks.
pub fn choose(mix: Mix, name: &str, layers: usize, has_output: bool) -> GgmlType {
    use GgmlType::*;
    let base = mix.base;
    if matches!(base, F32 | F16 | Bf16 | F8E4m3) {
        return base;
    }
    let output = name == "output.weight" || (!has_output && name == "token_embd.weight");
    if base == LittleBit {
        return if output || !name.starts_with("blk.") { Q8_0 } else { LittleBit };
    }
    if output {
        return match mix.name {
            "Q8_0" => Q8_0,
            // llama.cpp keeps the output and embeddings of ternary models at Q4_K.
            "TQ1_0" | "TQ2_0" | "Q1_0" | "Q2_0" => Q4K,
            // llama.cpp gives the output of the low-bit grid mixes Q5_K.
            "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ3_XXS" | "IQ1_S" | "IQ1_M" => Q5K,
            "Q2_K" | "Q3_K_S" => Q6K,
            _ => Q6K,
        };
    }
    let grid = matches!(base, Iq1S | Iq1M | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S);
    if grid && name == "token_embd.weight" {
        // Embeddings are looked up, not multiplied; llama.cpp stores them at Q2_K (one and two bits) or IQ3_S.
        return if matches!(base, Iq3Xxs | Iq3S) { Iq3S } else { Q2K };
    }
    let layer = layer_of(name).unwrap_or(0);
    let k_mix = mix.name.contains("_K");
    if name.contains("attn_v.weight") || name.contains("attn_qkv.weight") {
        return match mix.name {
            "Q2_K" => Q4K,
            "Q3_K_S" => Q3K,
            "Q3_K_M" => {
                if layer < 2 {
                    Q5K
                } else {
                    Q4K
                }
            }
            "Q3_K_L" => Q5K,
            "Q4_K_S" => {
                if layer < 4 {
                    Q5K
                } else {
                    Q4K
                }
            }
            "Q4_K_M" | "Q5_K_M" if more_bits(layer, layers) => Q6K,
            "IQ4_XS" | "IQ4_NL" if more_bits(layer, layers) => Q5K,
            // The value projection is small and sensitive: llama.cpp lifts it well above the grid mixes' base.
            "IQ1_S" | "IQ1_M" | "IQ2_XXS" | "IQ2_XS" | "IQ3_S" => Q4K,
            "IQ2_S" | "IQ3_XXS" => Iq3S,
            _ => base,
        };
    }
    if name.contains("ffn_down") {
        return match mix.name {
            "Q2_K" => Q3K,
            // llama.cpp keeps Q3_K for ffn_down only on Falcon; every other architecture gets Q4_K past the first layers.
            "Q3_K_M" => {
                if layer < layers / 16 {
                    Q5K
                } else {
                    Q4K
                }
            }
            "Q3_K_L" => Q5K,
            "Q4_K_S" => {
                if layer < layers / 8 {
                    Q5K
                } else {
                    Q4K
                }
            }
            "Q4_K_M" | "Q5_K_M" if more_bits(layer, layers) => Q6K,
            // One-bit mixes keep the first eighth of ffn_down at two bits.
            "IQ1_S" | "IQ1_M" if layer < layers / 8 => Iq2Xxs,
            _ => base,
        };
    }
    if name.contains("attn_output.weight") && k_mix {
        return match mix.name {
            "Q2_K" => Q3K,
            "Q3_K_M" => Q4K,
            "Q3_K_L" => Q5K,
            _ => base,
        };
    }
    base
}

/// When rows do not divide into 256-value super-blocks, llama.cpp falls back to a 32-value format of similar size.
fn fallback(kind: GgmlType) -> GgmlType {
    match kind {
        GgmlType::Q2K | GgmlType::Q3K => GgmlType::Iq4Nl,
        GgmlType::Q4K => GgmlType::Q5_0,
        GgmlType::Q5K => GgmlType::Q5_1,
        GgmlType::Q6K => GgmlType::Q8_0,
        GgmlType::Iq4Xs => GgmlType::Iq4Nl,
        // The grid types need 256-value rows; llama.cpp falls back to IQ4_NL.
        GgmlType::Iq1S
        | GgmlType::Iq1M
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq2S
        | GgmlType::Iq3Xxs
        | GgmlType::Iq3S => GgmlType::Iq4Nl,
        // NVFP4 needs rows of 64 and Q1_0 rows of 128; their 32-value neighbours are MXFP4 and Q4_0.
        GgmlType::Nvfp4 => GgmlType::Mxfp4,
        GgmlType::Q1_0 | GgmlType::Q2_0 => GgmlType::Q4_0,
        other => other,
    }
}

/// Whether a tensor is quantized at all: 2-D weight matrices are; norms, biases and routers stay as they are.
fn quantizable(name: &str, dims: &[u64]) -> bool {
    dims.len() >= 2
        && name.ends_with(".weight")
        && !name.contains("norm")
        && !name.contains("ffn_gate_inp")
        && !name.contains("pos_embd")
        && !name.contains("token_types")
}

/// Per-column importance for each weight tensor, from llama.cpp's imatrix files.
#[derive(Debug, Default, Clone)]
pub struct Imatrix {
    pub entries: BTreeMap<String, Vec<f32>>,
    pub datasets: Vec<String>,
    pub chunks: u64,
}

impl Imatrix {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("could not read {}", path.display()))?;
        if bytes.starts_with(b"GGUF") { Self::from_gguf(&bytes) } else { Self::from_dat(&bytes) }
    }

    /// The legacy `imatrix.dat`: count, then per entry its name, call count and averaged squared activations.
    pub fn from_dat(bytes: &[u8]) -> Result<Self> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            ensure!(at + n <= bytes.len(), "the imatrix file ends early");
            at += n;
            Ok(&bytes[at - n..at])
        };
        let int = |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap_or_default());
        let count = int(take(4)?);
        ensure!((0..1_000_000).contains(&count), "the imatrix file is not valid");
        let mut out = Self::default();
        for _ in 0..count {
            let len = int(take(4)?) as usize;
            ensure!(len < 4096, "the imatrix file is not valid");
            let name = String::from_utf8_lossy(take(len)?).into_owned();
            let calls = int(take(4)?).max(1) as f32;
            let n = int(take(4)?) as usize;
            ensure!(n < 1 << 28, "the imatrix file is not valid");
            let raw = take(n * 4)?;
            // Stored multiplied by the call count, as llama-quantize reads them back.
            let values = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c) / calls).collect();
            out.entries.insert(name, values);
        }
        if let Ok(chunks) = take(4) {
            out.chunks = int(chunks).max(0) as u64;
            if let Ok(len) = take(4) {
                let len = int(len) as usize;
                if len < 4096
                    && let Ok(name) = take(len)
                {
                    out.datasets.push(String::from_utf8_lossy(name).into_owned());
                }
            }
        }
        Ok(out)
    }

    /// GGUF imatrix files: `<tensor>.in_sum2` divided by `<tensor>.counts`.
    pub fn from_gguf(bytes: &[u8]) -> Result<Self> {
        let file = Gguf::parse(bytes)?;
        let mut out = Self::default();
        let data = |t: &super::gguf::TensorInfo| -> Result<Vec<f32>> {
            let start = (file.data_offset + t.offset) as usize;
            let raw = bytes.get(start..start + t.bytes as usize).context("an imatrix tensor is outside the file")?;
            ensure!(t.kind == GgmlType::F32, "imatrix tensors must be F32");
            Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
        };
        for tensor in &file.tensors {
            if let Some(name) = tensor.name.strip_suffix(".in_sum2") {
                let sums = data(tensor)?;
                let counts = file.tensor(&format!("{name}.counts")).map(data).transpose()?.unwrap_or_else(|| vec![1.0]);
                // One count per expert (or one in all); each covers an equal share of the columns.
                let per = sums.len() / counts.len().max(1);
                let values = sums
                    .iter()
                    .enumerate()
                    .map(|(i, s)| s / counts.get(i / per.max(1)).copied().unwrap_or(1.0).max(1.0))
                    .collect();
                out.entries.insert(name.to_string(), values);
            }
        }
        if let Some(Value::Array(sets)) = file.metadata.get("imatrix.datasets") {
            out.datasets = sets.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
        }
        if let Some(chunks) = file.metadata.get("imatrix.chunk_count").and_then(Value::as_u64) {
            out.chunks = chunks;
        }
        Ok(out)
    }
}

const LADDER: [GgmlType; 6] =
    [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0];

fn bits_of(kind: GgmlType) -> f64 {
    kind.block_bytes() as f64 * 8.0 / kind.block_elements() as f64
}

/// Chooses a type per tensor for a dynamic mix: every tensor starts at the cheapest rung it may use, then the
/// upgrade with the largest error drop per added byte is taken, again and again, while the budget allows.
fn plan_dynamic(
    source: &Gguf,
    bytes: &[u8],
    target_bits: f64,
    importance: Option<&Imatrix>,
) -> Result<BTreeMap<String, GgmlType>> {
    struct Candidate {
        name: String,
        elements: u64,
        errors: Vec<f64>,
        level: usize,
    }
    let mut candidates = Vec::new();
    let mut fixed_bits = 0.0f64;
    let mut total = 0u64;
    let has_output = source.tensor("output.weight").is_some();
    for tensor in &source.tensors {
        total += tensor.elements();
        let row_len = tensor.dimensions[0] as usize;
        if !quantizable(&tensor.name, &tensor.dimensions) || !row_len.is_multiple_of(256) {
            fixed_bits += tensor.elements() as f64 * bits_of(tensor.kind).min(16.0);
            continue;
        }
        // The error of each rung, measured on up to 32 rows spread through the tensor.
        let start = (source.data_offset + tensor.offset) as usize;
        let raw = bytes
            .get(start..start + tensor.bytes as usize)
            .with_context(|| format!("{} is outside the file", tensor.name))?;
        let rows = (tensor.elements() / row_len as u64) as usize;
        let row_bytes = tensor.bytes as usize / rows;
        let step = (rows / 32).max(1);
        let mut sample = Vec::new();
        for r in (0..rows).step_by(step).take(32) {
            let mut row = vec![0f32; row_len];
            super::quant::dequantize(tensor.kind, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row)?;
            sample.extend(row);
        }
        let weights = importance.and_then(|m| m.entries.get(&tensor.name)).filter(|w| w.len() == row_len);
        let mut errors = Vec::new();
        for kind in LADDER {
            let packed = quantize::quantize(kind, &sample, row_len, weights.map(Vec::as_slice))?;
            let mut back = vec![0f32; sample.len()];
            super::quant::dequantize(kind, &packed, &mut back)?;
            let err: f64 = sample
                .iter()
                .zip(&back)
                .enumerate()
                .map(|(i, (a, b))| weights.map_or(1.0, |w| w[i % row_len] as f64) * ((a - b) as f64).powi(2))
                .sum();
            errors.push(err / sample.len() as f64 * tensor.elements() as f64);
        }
        // The output and embedding never drop below Q5_K, as every quantizer keeps them high.
        let output = tensor.name == "output.weight" || (!has_output && tensor.name == "token_embd.weight");
        let level = if output { 3 } else { 0 };
        candidates.push(Candidate { name: tensor.name.clone(), elements: tensor.elements(), errors, level });
    }
    let budget = target_bits * total as f64 - fixed_bits;
    let mut used: f64 = candidates.iter().map(|c| c.elements as f64 * bits_of(LADDER[c.level])).sum();
    loop {
        let mut best: Option<(usize, f64)> = None;
        for (i, c) in candidates.iter().enumerate() {
            if c.level + 1 >= LADDER.len() {
                continue;
            }
            let cost = c.elements as f64 * (bits_of(LADDER[c.level + 1]) - bits_of(LADDER[c.level]));
            if used + cost > budget {
                continue;
            }
            let gain = (c.errors[c.level] - c.errors[c.level + 1]) / cost;
            if best.is_none_or(|(_, g)| gain > g) {
                best = Some((i, gain));
            }
        }
        let Some((i, _)) = best else { break };
        let c = &mut candidates[i];
        used += c.elements as f64 * (bits_of(LADDER[c.level + 1]) - bits_of(LADDER[c.level]));
        c.level += 1;
    }
    Ok(candidates.into_iter().map(|c| (c.name, LADDER[c.level])).collect())
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub output: String,
    pub mix: String,
    pub tensors: usize,
    pub with_imatrix: usize,
    pub types: BTreeMap<String, usize>,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub bits_per_weight: f64,
}

/// Re-quantizes `input` into `output` as `mix_name`, optionally guided by an imatrix.
pub fn run(input: &Path, output: &Path, mix_name: &str, imatrix: Option<&Path>) -> Result<Report> {
    ensure!(input != output, "write the quantized model to a new file");
    let mix = mix(mix_name)?;
    let importance = imatrix.map(Imatrix::open).transpose()?;
    let (map, source) = Gguf::open(input)?;
    let bytes = map.as_slice();
    let layers = source.block_count().unwrap_or(0) as usize;
    let has_output = source.tensor("output.weight").is_some();
    let dynamic = match dynamic_bits(mix_name) {
        Some(bits) => Some(plan_dynamic(&source, bytes, bits, importance.as_ref())?),
        None => None,
    };
    let mut writer = Writer::default();
    for (key, value) in &source.metadata {
        writer.set(key, value.clone());
    }
    writer.set("general.file_type", Value::U32(mix.file_type));
    writer.set("general.quantized_by", Value::String("Cascade".into()));
    if let Some(imatrix) = &importance {
        writer.set("quantize.imatrix.entries_count", Value::I32(imatrix.entries.len() as i32));
        writer.set("quantize.imatrix.chunks_count", Value::I32(imatrix.chunks as i32));
        if let Some(name) = imatrix.datasets.first() {
            writer.set("quantize.imatrix.dataset", Value::String(name.clone()));
        }
    }
    let mut report = Report {
        output: output.display().to_string(),
        mix: mix.name.into(),
        tensors: 0,
        with_imatrix: 0,
        types: BTreeMap::new(),
        bytes_before: 0,
        bytes_after: 0,
        bits_per_weight: 0.0,
    };
    let mut elements = 0u64;
    for tensor in &source.tensors {
        let start = (source.data_offset + tensor.offset) as usize;
        let raw: &[u8] = bytes
            .get(start..start + tensor.bytes as usize)
            .with_context(|| format!("{} is outside the file", tensor.name))?;
        report.bytes_before += tensor.bytes;
        report.tensors += 1;
        elements += tensor.elements();
        let row_len = tensor.dimensions[0] as usize;
        let mut target = match &dynamic {
            Some(plan) => plan.get(&tensor.name).copied().unwrap_or(tensor.kind),
            None if quantizable(&tensor.name, &tensor.dimensions) => choose(mix, &tensor.name, layers, has_output),
            None => tensor.kind,
        };
        let little = littlebit_bits(mix_name);
        if target == GgmlType::LittleBit && (tensor.dimensions.len() != 2 || tensor.dimensions.iter().any(|d| *d < 64))
        {
            target = GgmlType::Q8_0;
        }
        if target != tensor.kind && !row_len.is_multiple_of(target.block_elements() as usize) {
            target = fallback(target);
            if !row_len.is_multiple_of(target.block_elements() as usize) {
                target = GgmlType::F16;
            }
        }
        *report.types.entry(target.name().to_string()).or_default() += 1;
        let rows = (tensor.elements() / row_len as u64) as usize;
        let size = match (target, little) {
            (GgmlType::LittleBit, Some(bits)) => {
                let paths = super::littlebit::paths_for(bits);
                super::littlebit::Shape {
                    columns: row_len,
                    rows,
                    rank: super::littlebit::rank_for(row_len, rows, bits, paths),
                    paths,
                }
                .bytes() as u64
            }
            _ => (tensor.elements() / target.block_elements()) * target.block_bytes(),
        };
        report.bytes_after += size;
        if target == tensor.kind {
            // Each tensor is converted while it is written, so only one is held in memory at a time.
            writer.add(Pending {
                name: tensor.name.clone(),
                dimensions: tensor.dimensions.clone(),
                kind: target,
                source: Source::Borrowed(raw),
            });
            continue;
        }
        ensure!(
            quantize::supports(target) || target == GgmlType::LittleBit,
            "quantizing to {} is not supported",
            target.name()
        );
        let column_weights = importance.as_ref().and_then(|m| m.entries.get(&tensor.name)).cloned();
        if column_weights.is_some() {
            report.with_imatrix += 1;
        }
        let (kind, name) = (tensor.kind, tensor.name.clone());
        writer.add(Pending {
            name: tensor.name.clone(),
            dimensions: tensor.dimensions.clone(),
            kind: target,
            source: Source::Lazy(
                size,
                Box::new(move || {
                    let mut values = vec![0f32; rows * row_len];
                    super::quant::dequantize(kind, raw, &mut values)
                        .with_context(|| format!("could not read {name} ({})", kind.name()))?;
                    if let (GgmlType::LittleBit, Some(bits)) = (target, little) {
                        return super::littlebit::quantize(
                            &values,
                            row_len,
                            bits,
                            column_weights.as_deref().filter(|w| w.len() == row_len),
                        );
                    }
                    match &column_weights {
                        // An imatrix row per expert for 3-D expert tensors; the same row for every row of a matrix.
                        Some(weights) if weights.len() > row_len && weights.len().is_multiple_of(row_len) => {
                            let experts = weights.len() / row_len;
                            let per = rows / experts.max(1);
                            let mut out = Vec::new();
                            for (e, chunk) in values.chunks(per.max(1) * row_len).enumerate() {
                                let w = &weights[(e.min(experts - 1)) * row_len..(e.min(experts - 1) + 1) * row_len];
                                out.extend(quantize::quantize(target, chunk, row_len, Some(w))?);
                            }
                            Ok(out)
                        }
                        Some(weights) if weights.len() == row_len => {
                            quantize::quantize(target, &values, row_len, Some(weights))
                        }
                        _ => quantize::quantize(target, &values, row_len, None),
                    }
                }),
            ),
        });
    }
    report.bits_per_weight = if elements == 0 { 0.0 } else { report.bytes_after as f64 * 8.0 / elements as f64 };
    if let Some(imatrix) = &importance
        && report.with_imatrix == 0
    {
        bail!("the importance matrix names none of this model's tensors ({} entries)", imatrix.entries.len());
    }
    writer.save(output)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_follow_llama_cpp_rules() {
        let q4km = mix("q4_k_m").unwrap();
        assert_eq!(choose(q4km, "output.weight", 16, true), GgmlType::Q6K);
        assert_eq!(choose(q4km, "blk.0.attn_v.weight", 16, true), GgmlType::Q6K);
        assert_eq!(choose(q4km, "blk.3.attn_v.weight", 16, true), GgmlType::Q4K);
        assert_eq!(choose(q4km, "blk.4.ffn_down.weight", 16, true), GgmlType::Q6K);
        assert_eq!(choose(q4km, "blk.5.ffn_up.weight", 16, true), GgmlType::Q4K);
        assert_eq!(choose(q4km, "token_embd.weight", 16, false), GgmlType::Q6K);
        assert_eq!(choose(mix("Q3_K_M").unwrap(), "blk.0.attn_v.weight", 16, true), GgmlType::Q5K);
        assert_eq!(choose(mix("Q2_K").unwrap(), "blk.7.ffn_down.weight", 16, true), GgmlType::Q3K);
        assert_eq!(choose(mix("Q8_0").unwrap(), "blk.7.ffn_down.weight", 16, true), GgmlType::Q8_0);
        assert!(mix("Q9_X").is_err());
        assert!(quantizable("blk.0.attn_q.weight", &[2048, 2048]));
        assert!(!quantizable("blk.0.attn_norm.weight", &[2048]));
        assert!(!quantizable("blk.0.ffn_gate_inp.weight", &[2048, 8]));
        assert_eq!(fallback(GgmlType::Q4K), GgmlType::Q5_0);
        assert_eq!(dynamic_bits("dynamic-3.5"), Some(3.5));
        assert_eq!(dynamic_bits("Dynamic"), Some(4.5));
        assert_eq!(dynamic_bits("dynamic-12"), None);
        assert_eq!(mix("dynamic_4").unwrap().name, "DYNAMIC");
    }

    #[test]
    fn reads_legacy_imatrix_files() {
        let mut dat = Vec::new();
        dat.extend_from_slice(&1i32.to_le_bytes());
        let name = b"blk.0.attn_q.weight";
        dat.extend_from_slice(&(name.len() as i32).to_le_bytes());
        dat.extend_from_slice(name);
        dat.extend_from_slice(&4i32.to_le_bytes());
        dat.extend_from_slice(&3i32.to_le_bytes());
        for v in [1.0f32, 2.0, 3.0] {
            dat.extend_from_slice(&v.to_le_bytes());
        }
        dat.extend_from_slice(&10i32.to_le_bytes());
        dat.extend_from_slice(&(4i32).to_le_bytes());
        dat.extend_from_slice(b"wiki");
        let imatrix = Imatrix::from_dat(&dat).unwrap();
        assert_eq!(imatrix.entries["blk.0.attn_q.weight"].len(), 3);
        assert_eq!((imatrix.chunks, imatrix.datasets.clone()), (10, vec!["wiki".to_string()]));
        assert!(Imatrix::from_dat(&dat[..10]).is_err());
    }
}
