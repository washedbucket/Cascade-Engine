//! Hugging Face checkpoints (safetensors shards or PyTorch files with config.json and tokenizer.json) opened as engine models.
//!
//! Safetensors tensors are mapped where they lie, so a dense model needs no copy at all. Only tensors whose layout differs
//! from the engine's are written once to a converted side file: Llama-family query and key rows (rotary pairs), experts
//! stacked into one tensor per layer, Llama 3 rotary factors, and every tensor of a PyTorch file.

use super::gguf::{GgmlType, Gguf, TensorInfo, Value};
use super::loader::{MappedModel, map_read_only};
use super::model::Weights;
use super::writer::{Pending, Source, Writer};
use anyhow::{Context, Result, bail, ensure};
use extras::sha2::{Digest, Sha256};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

const MAX_JSON: u64 = 64 << 20;
#[cfg(feature = "native")]
const MAX_TORCH: u64 = 256 << 30;
const SIDE_VERSION: &str = "cascade-hf-side-1";

pub fn recognizes(path: &Path) -> bool {
    if path.is_dir() {
        return path.join("config.json").is_file();
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_ascii_lowercase();
    name.ends_with(".safetensors")
        || name.ends_with(".safetensors.index.json")
        || name.ends_with(".bin")
        || name.ends_with(".pt")
        || name.ends_with(".pth")
        || name.ends_with(".bin.index.json")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Safetensors,
    Torch,
}

struct Located {
    dir: PathBuf,
    files: Vec<PathBuf>,
    container: Container,
}

fn read_json(path: &Path) -> Result<Json> {
    let meta = std::fs::metadata(path).with_context(|| format!("{} is missing", path.display()))?;
    ensure!(meta.len() <= MAX_JSON, "{} is too large", path.display());
    serde_json::from_slice(&std::fs::read(path)?).with_context(|| format!("{} is not valid JSON", path.display()))
}

fn index_files(dir: &Path, index: &Path) -> Result<Vec<PathBuf>> {
    let value = read_json(index)?;
    let map = value.get("weight_map").and_then(Json::as_object).context("the index has no weight_map")?;
    let mut files: Vec<String> = map.values().filter_map(Json::as_str).map(str::to_string).collect();
    files.sort();
    files.dedup();
    files.iter().map(|f| safe_child(dir, f)).collect()
}

fn safe_child(dir: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        !name.contains("..") && !name.starts_with('/') && !name.contains('\\') && !name.contains(':'),
        "the index names a file outside the model folder: {name}"
    );
    Ok(dir.join(name))
}

fn locate(path: &Path) -> Result<Located> {
    let (dir, given) = if path.is_dir() {
        (path.to_path_buf(), None)
    } else {
        (path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from(".")), Some(path.to_path_buf()))
    };
    let name =
        given.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or_default().to_ascii_lowercase();
    if name.ends_with(".index.json") {
        let container =
            if name.ends_with(".safetensors.index.json") { Container::Safetensors } else { Container::Torch };
        return Ok(Located { files: index_files(&dir, path)?, dir, container });
    }
    if let Some(file) = given {
        let container = if name.ends_with(".safetensors") { Container::Safetensors } else { Container::Torch };
        // One shard of a split checkpoint brings its siblings along.
        for index in ["model.safetensors.index.json", "pytorch_model.bin.index.json"] {
            let candidate = dir.join(index);
            if candidate.is_file() {
                let files = index_files(&dir, &candidate)?;
                if files.iter().any(|f| f.file_name() == file.file_name()) {
                    let container =
                        if index.contains("safetensors") { Container::Safetensors } else { Container::Torch };
                    return Ok(Located { files, dir, container });
                }
            }
        }
        return Ok(Located { files: vec![file], dir, container });
    }
    for (index, container) in
        [("model.safetensors.index.json", Container::Safetensors), ("pytorch_model.bin.index.json", Container::Torch)]
    {
        let candidate = dir.join(index);
        if candidate.is_file() {
            return Ok(Located { files: index_files(&dir, &candidate)?, dir, container });
        }
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors")))
        .collect();
    found.sort();
    if !found.is_empty() {
        return Ok(Located { files: found, dir, container: Container::Safetensors });
    }
    for name in ["pytorch_model.bin", "model.bin", "model.pt", "model.pth"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Ok(Located { files: vec![candidate], dir, container: Container::Torch });
        }
    }
    bail!("{} holds no .safetensors or PyTorch weights", dir.display())
}

#[derive(Debug, Clone)]
pub struct Shape {
    pub arch: &'static str,
    pub blocks: usize,
    pub embedding: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head_dim: usize,
    pub feed_forward: usize,
    pub context: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub experts: usize,
    pub experts_used: usize,
    pub tied: bool,
    pub rotary_pairs: bool,
    pub sliding_window: Option<usize>,
    pub rope_scaling: Option<Json>,
    pub name: String,
}

fn number(config: &Json, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| config.get(*k).and_then(Json::as_f64))
}

/// Whether a safetensors checkpoint with this config `model_type` opens directly (see `shape_of`).
pub fn runs_safetensors(model_type: &str) -> bool {
    matches!(model_type, "llama" | "mistral" | "mixtral" | "qwen2" | "qwen3" | "qwen3_moe")
}

pub fn shape_of(config: &Json) -> Result<Shape> {
    let kind = config.get("model_type").and_then(Json::as_str).context("config.json has no model_type")?;
    let (arch, rotary_pairs) = match kind {
        "llama" | "mistral" | "mixtral" => ("llama", true),
        "qwen2" => ("qwen2", false),
        "qwen3" => ("qwen3", false),
        "qwen3_moe" => ("qwen3moe", false),
        other => bail!(
            "{other} checkpoints cannot be opened from safetensors yet; Llama, Mistral, Mixtral, Qwen2, Qwen3 and Qwen3-MoE can, and a GGUF version of this model works too"
        ),
    };
    let int = |keys: &[&str]| number(config, keys).map(|v| v as usize);
    let embedding = int(&["hidden_size"]).context("config.json has no hidden_size")?;
    let heads = int(&["num_attention_heads"]).context("config.json has no num_attention_heads")?;
    let heads_kv = int(&["num_key_value_heads"]).unwrap_or(heads);
    let head_dim = int(&["head_dim"]).filter(|d| *d > 0).unwrap_or(embedding / heads.max(1));
    let experts = int(&["num_local_experts", "num_experts"]).unwrap_or(0);
    let feed_forward = if kind == "qwen3_moe" {
        int(&["moe_intermediate_size"]).context("config.json has no moe_intermediate_size")?
    } else {
        int(&["intermediate_size"]).context("config.json has no intermediate_size")?
    };
    if kind == "qwen3_moe" {
        let step = int(&["decoder_sparse_step"]).unwrap_or(1);
        let dense = config.get("mlp_only_layers").and_then(Json::as_array).is_some_and(|a| !a.is_empty());
        ensure!(
            step == 1 && !dense,
            "this Qwen3-MoE checkpoint mixes dense and expert layers, which the engine does not open from safetensors"
        );
    }
    let sliding_window = int(&["sliding_window"])
        .filter(|w| *w > 0 && config.get("use_sliding_window").and_then(Json::as_bool) != Some(false));
    let context = int(&["max_position_embeddings"]).unwrap_or(4096);
    let shape = Shape {
        arch,
        blocks: int(&["num_hidden_layers"]).context("config.json has no num_hidden_layers")?,
        embedding,
        heads,
        heads_kv,
        head_dim,
        feed_forward,
        context,
        vocab: int(&["vocab_size"]).context("config.json has no vocab_size")?,
        eps: number(config, &["rms_norm_eps"]).unwrap_or(1e-5) as f32,
        rope_base: number(config, &["rope_theta"]).unwrap_or(10000.0) as f32,
        experts,
        experts_used: int(&["num_experts_per_tok"]).unwrap_or(if experts > 0 { 2 } else { 0 }),
        tied: config.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false),
        rotary_pairs,
        sliding_window: sliding_window.filter(|w| *w < context),
        rope_scaling: config.get("rope_scaling").filter(|v| !v.is_null()).cloned(),
        name: config
            .get("_name_or_path")
            .and_then(Json::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| kind.to_string()),
    };
    ensure!(
        shape.blocks > 0
            && shape.embedding > 0
            && shape.heads > 0
            && shape.heads_kv > 0
            && shape.head_dim > 0
            && shape.heads.is_multiple_of(shape.heads_kv),
        "config.json describes an invalid model shape"
    );
    Ok(shape)
}

/// Llama 3 rotary scaling as the reference converter computes it; the engine divides each frequency by its factor.
pub fn llama3_factors(scaling: &Json, head_dim: usize, base: f32) -> Option<Vec<f32>> {
    let kind = scaling.get("rope_type").or_else(|| scaling.get("type")).and_then(Json::as_str)?;
    if kind != "llama3" {
        return None;
    }
    let factor = scaling.get("factor").and_then(Json::as_f64).unwrap_or(8.0);
    let low = scaling.get("low_freq_factor").and_then(Json::as_f64).unwrap_or(1.0);
    let high = scaling.get("high_freq_factor").and_then(Json::as_f64).unwrap_or(4.0);
    let old = scaling.get("original_max_position_embeddings").and_then(Json::as_f64).unwrap_or(8192.0);
    let (low_wave, high_wave) = (old / low, old / high);
    Some(
        (0..head_dim / 2)
            .map(|i| {
                let freq = 1.0 / f64::from(base).powf((2 * i) as f64 / head_dim as f64);
                let wave = 2.0 * std::f64::consts::PI / freq;
                (if wave < high_wave {
                    1.0
                } else if wave > low_wave {
                    factor
                } else {
                    let smooth = (old / wave - low) / (high - low);
                    1.0 / ((1.0 - smooth) / factor + smooth)
                }) as f32
            })
            .collect(),
    )
}

fn token_text(value: &Json) -> Option<String> {
    value.as_str().map(str::to_string).or_else(|| value.get("content").and_then(Json::as_str).map(str::to_string))
}

/// tokenizer.json (and tokenizer_config.json) rewritten as the GGUF tokenizer keys the engine reads.
pub fn tokenizer_keys(dir: &Path, vocab_rows: usize, name: &str) -> Result<Vec<(String, Value)>> {
    let tokenizer = read_json(&dir.join("tokenizer.json")).context("the model folder needs tokenizer.json")?;
    let settings = read_json(&dir.join("tokenizer_config.json")).unwrap_or(Json::Null);
    let model = tokenizer.get("model").context("tokenizer.json has no model")?;
    ensure!(
        model.get("type").and_then(Json::as_str) == Some("BPE"),
        "only BPE tokenizers can be read from tokenizer.json"
    );
    let vocab = model.get("vocab").and_then(Json::as_object).context("tokenizer.json has no vocabulary")?;
    let mut tokens: Vec<Option<String>> = Vec::new();
    let put = |tokens: &mut Vec<Option<String>>, id: usize, text: String| {
        if id >= tokens.len() {
            tokens.resize(id + 1, None);
        }
        tokens[id] = Some(text);
    };
    for (text, id) in vocab {
        put(&mut tokens, id.as_u64().context("a vocabulary id is not a number")? as usize, text.clone());
    }
    let mut special: HashMap<usize, bool> = HashMap::new();
    for added in tokenizer.get("added_tokens").and_then(Json::as_array).into_iter().flatten() {
        let (Some(id), Some(text)) =
            (added.get("id").and_then(Json::as_u64), added.get("content").and_then(Json::as_str))
        else {
            continue;
        };
        put(&mut tokens, id as usize, text.to_string());
        special.insert(id as usize, added.get("special").and_then(Json::as_bool).unwrap_or(true));
    }
    let total = tokens.len().max(vocab_rows);
    ensure!(total <= 4 << 20, "the vocabulary is implausibly large");
    let text = |v: &Json| v.to_string();
    let byte_level = text(tokenizer.get("pre_tokenizer").unwrap_or(&Json::Null)).contains("ByteLevel")
        || text(tokenizer.get("decoder").unwrap_or(&Json::Null)).contains("ByteLevel");
    let merges: Vec<String> = model
        .get("merges")
        .and_then(Json::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|m| match m {
                    Json::String(s) => Some(s.clone()),
                    Json::Array(pair) if pair.len() == 2 => {
                        Some(format!("{} {}", pair[0].as_str()?, pair[1].as_str()?))
                    }
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let unk = model.get("unk_token").and_then(Json::as_str);
    let mut list = Vec::with_capacity(total);
    let mut kinds = Vec::with_capacity(total);
    for id in 0..total {
        let entry = tokens.get(id).cloned().flatten();
        let (token, kind) = match entry {
            None => (format!("[PAD{id}]"), 5u32),
            Some(t) => {
                let kind = match special.get(&id) {
                    Some(true) => 3,
                    Some(false) => 4,
                    None if unk == Some(t.as_str()) => 2,
                    None if !byte_level && t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') => 6,
                    None => 1,
                };
                (t, kind)
            }
        };
        list.push(token);
        kinds.push(kind);
    }
    let id_of = |t: &str| list.iter().position(|x| x == t).map(|i| i as u64);
    let bos = settings.get("bos_token").and_then(token_text).and_then(|t| id_of(&t));
    let eos = settings.get("eos_token").and_then(token_text).and_then(|t| id_of(&t)).or_else(|| {
        read_json(&dir.join("generation_config.json"))
            .ok()
            .and_then(|g| g.get("eos_token_id").and_then(|e| e.as_u64().or_else(|| e.as_array()?.first()?.as_u64())))
    });
    let post = text(tokenizer.get("post_processor").unwrap_or(&Json::Null));
    let bos_text = bos.and_then(|b| list.get(b as usize)).cloned();
    let add_bos = settings
        .get("add_bos_token")
        .and_then(Json::as_bool)
        .unwrap_or_else(|| bos_text.as_ref().is_some_and(|b| post.contains(&format!("\"{b}\""))));
    let mut keys: Vec<(String, Value)> = Vec::new();
    if byte_level {
        let pre = text(tokenizer.get("pre_tokenizer").unwrap_or(&Json::Null));
        let named = if pre.contains("\\\\p{N}{1,3}") {
            "llama-bpe"
        } else if pre.contains("[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+") && pre.contains("\\\\p{N}") {
            "qwen2"
        } else if !pre.contains("Split") {
            "gpt-2"
        } else {
            super::extend::guess_pretokenizer(name, &list)
        };
        keys.push(("tokenizer.ggml.model".into(), Value::String("gpt2".into())));
        keys.push(("tokenizer.ggml.pre".into(), Value::String(named.into())));
        keys.push(("tokenizer.ggml.merges".into(), Value::Array(merges.into_iter().map(Value::String).collect())));
    } else {
        // SentencePiece-style BPE: a token's score is minus the rank of the merge that makes it, so picking the highest score merges in rank order.
        let mut scores = vec![-1.0e9f32; total];
        let index: HashMap<&str, usize> = list.iter().enumerate().map(|(i, t)| (t.as_str(), i)).collect();
        for (rank, merge) in merges.iter().enumerate() {
            if let Some((a, b)) = merge.split_once(' ')
                && let Some(id) = index.get(format!("{a}{b}").as_str())
            {
                scores[*id] = scores[*id].max(-(rank as f32));
            }
        }
        let normalizer = text(tokenizer.get("normalizer").unwrap_or(&Json::Null));
        let pre = text(tokenizer.get("pre_tokenizer").unwrap_or(&Json::Null));
        let prefix = normalizer.contains("Prepend") || (pre.contains("Metaspace") && !pre.contains("\"never\""));
        keys.push(("tokenizer.ggml.model".into(), Value::String("llama".into())));
        keys.push(("tokenizer.ggml.scores".into(), Value::Array(scores.into_iter().map(Value::F32).collect())));
        keys.push(("tokenizer.ggml.add_space_prefix".into(), Value::Bool(prefix)));
        if let Some(u) = unk.and_then(id_of) {
            keys.push(("tokenizer.ggml.unknown_token_id".into(), Value::U32(u as u32)));
        }
    }
    keys.push(("tokenizer.ggml.tokens".into(), Value::Array(list.into_iter().map(Value::String).collect())));
    keys.push((
        "tokenizer.ggml.token_type".into(),
        Value::Array(kinds.into_iter().map(|k| Value::I32(k as i32)).collect()),
    ));
    if let Some(b) = bos {
        keys.push(("tokenizer.ggml.bos_token_id".into(), Value::U32(b as u32)));
    }
    if let Some(e) = eos {
        keys.push(("tokenizer.ggml.eos_token_id".into(), Value::U32(e as u32)));
    }
    keys.push(("tokenizer.ggml.add_bos_token".into(), Value::Bool(add_bos)));
    let template = match settings.get("chat_template") {
        Some(Json::String(t)) => Some(t.clone()),
        Some(Json::Array(items)) => items
            .iter()
            .find(|i| i.get("name").and_then(Json::as_str) == Some("default"))
            .or(items.first())
            .and_then(|i| i.get("template"))
            .and_then(Json::as_str)
            .map(str::to_string),
        _ => std::fs::read_to_string(dir.join("chat_template.jinja")).ok(),
    };
    if let Some(t) = template {
        keys.push(("tokenizer.chat_template".into(), Value::String(t)));
    }
    Ok(keys)
}

#[derive(Debug, Clone)]
struct Raw {
    dtype: String,
    shape: Vec<usize>,
    file: usize,
    start: usize,
    bytes: usize,
}

fn read_header(map: &MappedModel, file: usize, out: &mut HashMap<String, Raw>) -> Result<()> {
    for tensor in super::safetensors::parse(map.as_slice())?.tensors {
        let bytes = tensor.bytes();
        out.insert(tensor.name, Raw { dtype: tensor.dtype, shape: tensor.shape, file, start: tensor.start, bytes });
    }
    Ok(())
}

/// One FP8 value: E4M3FN (bias 7, largest 448) or E5M2 (the top byte of an f16).
fn fp8(dtype: &str, byte: u8) -> f32 {
    if dtype == "F8_E5M2" { super::quant::f16_to_f32(u16::from(byte) << 8) } else { super::lowbit::e4m3(byte) }
}

/// FP8 weights of `shape` (rows, columns) to BF16 bytes. With a scale grid of shape (row blocks, column blocks),
/// each block of the weight is multiplied by its entry; a single scale multiplies everything.
fn fp8_to_bf16(dtype: &str, bytes: &[u8], shape: &[usize], scales: Option<(&[f32], &[usize])>) -> Result<Vec<u8>> {
    ensure!(matches!(dtype, "F8_E4M3" | "F8_E5M2"), "{dtype} tensors cannot be read");
    let columns = shape.last().copied().unwrap_or(1).max(1);
    let rows = bytes.len() / columns;
    let table: Vec<f32> = (0..=255u8).map(|b| fp8(dtype, b)).collect();
    let scale_at: Box<dyn Fn(usize, usize) -> f32> = match scales {
        None => Box::new(|_, _| 1.0),
        Some((values, _)) if values.len() == 1 => {
            let s = values[0];
            Box::new(move |_, _| s)
        }
        Some((values, grid)) => {
            let (grid_rows, grid_columns) =
                (grid.first().copied().unwrap_or(1).max(1), grid.get(1).copied().unwrap_or(1).max(1));
            let (block_rows, block_columns) = (rows.div_ceil(grid_rows), columns.div_ceil(grid_columns));
            ensure!(
                values.len() == grid_rows * grid_columns,
                "the FP8 scale grid has {} values for {grid_rows}x{grid_columns}",
                values.len()
            );
            Box::new(move |r, c| values[(r / block_rows) * grid_columns + c / block_columns])
        }
    };
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for (index, byte) in bytes.iter().enumerate() {
        let value = table[*byte as usize] * scale_at(index / columns, index % columns);
        let bits = value.to_bits();
        let rounded = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        out.extend_from_slice(&rounded.to_le_bytes());
    }
    Ok(out)
}

fn ggml_of(dtype: &str) -> Option<GgmlType> {
    match dtype {
        "F32" => Some(GgmlType::F32),
        "F16" => Some(GgmlType::F16),
        "BF16" => Some(GgmlType::Bf16),
        _ => None,
    }
}

fn to_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        "F16" => bytes.as_chunks::<2>().0.iter().map(|b| super::quant::f16_to_f32(u16::from_le_bytes(*b))).collect(),
        "BF16" => bytes.as_chunks::<2>().0.iter().map(|b| super::quant::bf16_to_f32(u16::from_le_bytes(*b))).collect(),
        "F64" => bytes.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b) as f32).collect(),
        other => bail!("{other} tensors cannot be read; FP8 and integer checkpoints need a BF16, F16 or GGUF version"),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Target {
    Plain(String),
    Expert { layer: usize, part: &'static str, index: usize },
    Skip,
}

fn target(name: &str) -> Target {
    let name =
        name.strip_prefix("model.language_model.").map(|r| format!("model.{r}")).unwrap_or_else(|| name.to_string());
    match name.as_str() {
        "model.embed_tokens.weight" => return Target::Plain("token_embd.weight".into()),
        "model.norm.weight" => return Target::Plain("output_norm.weight".into()),
        "lm_head.weight" => return Target::Plain("output.weight".into()),
        _ => {}
    }
    let Some(rest) = name.strip_prefix("model.layers.") else { return Target::Skip };
    let Some((layer, rest)) = rest.split_once('.') else { return Target::Skip };
    let Ok(layer) = layer.parse::<usize>() else { return Target::Skip };
    let plain = |s: &str| Target::Plain(format!("blk.{layer}.{s}"));
    match rest {
        "input_layernorm.weight" => plain("attn_norm.weight"),
        "post_attention_layernorm.weight" => plain("ffn_norm.weight"),
        "self_attn.q_proj.weight" => plain("attn_q.weight"),
        "self_attn.k_proj.weight" => plain("attn_k.weight"),
        "self_attn.v_proj.weight" => plain("attn_v.weight"),
        "self_attn.o_proj.weight" => plain("attn_output.weight"),
        "self_attn.q_proj.bias" => plain("attn_q.bias"),
        "self_attn.k_proj.bias" => plain("attn_k.bias"),
        "self_attn.v_proj.bias" => plain("attn_v.bias"),
        "self_attn.q_norm.weight" => plain("attn_q_norm.weight"),
        "self_attn.k_norm.weight" => plain("attn_k_norm.weight"),
        "mlp.gate_proj.weight" => plain("ffn_gate.weight"),
        "mlp.up_proj.weight" => plain("ffn_up.weight"),
        "mlp.down_proj.weight" => plain("ffn_down.weight"),
        "mlp.gate.weight" | "block_sparse_moe.gate.weight" => plain("ffn_gate_inp.weight"),
        _ => {
            let expert = rest.strip_prefix("mlp.experts.").or_else(|| rest.strip_prefix("block_sparse_moe.experts."));
            let Some((index, part)) = expert.and_then(|e| e.split_once('.')) else { return Target::Skip };
            let Ok(index) = index.parse::<usize>() else { return Target::Skip };
            let part = match part {
                "gate_proj.weight" | "w1.weight" => "gate",
                "up_proj.weight" | "w3.weight" => "up",
                "down_proj.weight" | "w2.weight" => "down",
                _ => return Target::Skip,
            };
            Target::Expert { layer, part, index }
        }
    }
}

/// Reorders query or key rows from the split-halves rotary layout to the interleaved pairs Llama GGUF files use.
pub fn permute_rows(bytes: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    let row = bytes.len() / rows.max(1);
    let per = rows / heads.max(1);
    let half = per / 2;
    let mut out = vec![0u8; bytes.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let to = h * per + i * 2 + j;
                let from = h * per + j * half + i;
                out[to * row..(to + 1) * row].copy_from_slice(&bytes[from * row..(from + 1) * row]);
            }
        }
    }
    out
}

fn dims_of(shape: &[usize]) -> Vec<u64> {
    shape.iter().rev().map(|d| *d as u64).collect()
}

fn side_path(files: &[PathBuf], extra: &str) -> Result<PathBuf> {
    let mut hash = Sha256::new();
    hash.update(SIDE_VERSION.as_bytes());
    hash.update(extra.as_bytes());
    for f in files {
        let meta = std::fs::metadata(f)?;
        hash.update(std::fs::canonicalize(f)?.to_string_lossy().as_bytes());
        hash.update(meta.len().to_le_bytes());
        if let Ok(t) =
            meta.modified().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).map_err(std::io::Error::other))
        {
            hash.update(t.as_nanos().to_le_bytes());
        }
    }
    let digest: String = hash.finalize().iter().take(16).map(|b| format!("{b:02x}")).collect();
    let root = std::env::var_os("CASCADE_CONVERTED_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| extras::fs::root().join("converted"));
    Ok(root.join(format!("{digest}.gguf")))
}

pub fn metadata(shape: &Shape, mut tokenizer: Vec<(String, Value)>) -> BTreeMap<String, Value> {
    let arch = shape.arch;
    let mut m = BTreeMap::new();
    let key = |s: &str| format!("{arch}.{s}");
    m.insert("general.architecture".into(), Value::String(arch.into()));
    m.insert("general.name".into(), Value::String(shape.name.clone()));
    m.insert(key("block_count"), Value::U32(shape.blocks as u32));
    m.insert(key("context_length"), Value::U32(shape.context.min(u32::MAX as usize) as u32));
    m.insert(key("embedding_length"), Value::U32(shape.embedding as u32));
    m.insert(key("feed_forward_length"), Value::U32(shape.feed_forward as u32));
    m.insert(key("attention.head_count"), Value::U32(shape.heads as u32));
    m.insert(key("attention.head_count_kv"), Value::U32(shape.heads_kv as u32));
    m.insert(key("attention.key_length"), Value::U32(shape.head_dim as u32));
    m.insert(key("attention.value_length"), Value::U32(shape.head_dim as u32));
    m.insert(key("rope.dimension_count"), Value::U32(shape.head_dim as u32));
    m.insert(key("rope.freq_base"), Value::F32(shape.rope_base));
    m.insert(key("attention.layer_norm_rms_epsilon"), Value::F32(shape.eps));
    m.insert(key("vocab_size"), Value::U32(shape.vocab as u32));
    if shape.experts > 0 {
        m.insert(key("expert_count"), Value::U32(shape.experts as u32));
        m.insert(key("expert_used_count"), Value::U32(shape.experts_used as u32));
        m.insert(key("expert_feed_forward_length"), Value::U32(shape.feed_forward as u32));
    }
    if let Some(window) = shape.sliding_window {
        m.insert(key("attention.sliding_window"), Value::U32(window as u32));
    }
    if let Some(scaling) = &shape.rope_scaling {
        let kind = scaling.get("rope_type").or_else(|| scaling.get("type")).and_then(Json::as_str).unwrap_or("none");
        let factor = scaling.get("factor").and_then(Json::as_f64).unwrap_or(1.0) as f32;
        match kind {
            "llama3" | "default" => {}
            "linear" => {
                m.insert(key("rope.scaling.type"), Value::String("linear".into()));
                m.insert(key("rope.scaling.factor"), Value::F32(factor));
            }
            other => {
                m.insert(key("rope.scaling.type"), Value::String(other.into()));
                m.insert(key("rope.scaling.factor"), Value::F32(factor));
                if let Some(original) = scaling.get("original_max_position_embeddings").and_then(Json::as_u64) {
                    m.insert(key("rope.scaling.original_context_length"), Value::U32(original as u32));
                }
            }
        }
    }
    for (k, v) in tokenizer.drain(..) {
        m.insert(k, v);
    }
    m
}

struct Plan {
    /// Engine name, dimensions, type, and where the bytes are: a source file and offset, or the side file.
    direct: Vec<(String, Vec<u64>, GgmlType, usize, usize, usize)>,
    side: Vec<SideTensor>,
}

enum SideTensor {
    Permuted {
        name: String,
        raw: Raw,
        heads: usize,
        kind: GgmlType,
    },
    Stacked {
        name: String,
        parts: Vec<Raw>,
        kind: GgmlType,
    },
    Floats {
        name: String,
        dims: Vec<u64>,
        values: Vec<f32>,
    },
    Converted {
        name: String,
        raw: Raw,
    },
    /// FP8 weights (E4M3 or E5M2) widened to BF16, times their scales: a `weight_scale_inv` grid of blocks
    /// (DeepSeek and Qwen FP8 releases, 128x128 blocks) or one `weight_scale` (compressed-tensors releases).
    Fp8 {
        name: String,
        raw: Raw,
        scale: Option<Raw>,
        permute: Option<usize>,
    },
}

impl SideTensor {
    fn name(&self) -> &str {
        match self {
            Self::Permuted { name, .. }
            | Self::Stacked { name, .. }
            | Self::Floats { name, .. }
            | Self::Converted { name, .. }
            | Self::Fp8 { name, .. } => name,
        }
    }
}

fn plan(shape: &Shape, raws: &HashMap<String, Raw>) -> Result<Plan> {
    let mut direct = Vec::new();
    let mut side = Vec::new();
    let mut experts: BTreeMap<(usize, &'static str), Vec<(usize, Raw)>> = BTreeMap::new();
    let mut names: Vec<&String> = raws.keys().collect();
    names.sort();
    for hf in names {
        let raw = raws[hf].clone();
        match target(hf) {
            Target::Skip => {}
            Target::Expert { layer, part, index } => experts.entry((layer, part)).or_default().push((index, raw)),
            Target::Plain(name) => {
                let dims = dims_of(&raw.shape);
                let permute = shape.rotary_pairs
                    && (name.ends_with("attn_q.weight")
                        || name.ends_with("attn_k.weight")
                        || name.ends_with("attn_q.bias")
                        || name.ends_with("attn_k.bias"));
                if raw.dtype.starts_with("F8_") {
                    let scale = [
                        format!("{hf}_scale_inv"),
                        format!("{hf}_scale"),
                        hf.trim_end_matches(".weight").to_string() + ".weight_scale",
                    ]
                    .iter()
                    .find_map(|n| raws.get(n))
                    .cloned();
                    let heads = if name.contains("attn_q.") { shape.heads } else { shape.heads_kv };
                    side.push(SideTensor::Fp8 { name, raw, scale, permute: permute.then_some(heads) });
                    continue;
                }
                match ggml_of(&raw.dtype) {
                    Some(kind) if permute => {
                        let heads = if name.contains("attn_q.") { shape.heads } else { shape.heads_kv };
                        side.push(SideTensor::Permuted { name, raw, heads, kind });
                    }
                    Some(kind) => direct.push((name, dims, kind, raw.file, raw.start, raw.bytes)),
                    None => side.push(SideTensor::Converted { name, raw }),
                }
            }
        }
    }
    for ((layer, part), mut list) in experts {
        list.sort_by_key(|(i, _)| *i);
        ensure!(
            list.len() == shape.experts && list.iter().enumerate().all(|(i, (j, _))| i == *j),
            "layer {layer} has {} {part} experts instead of {}",
            list.len(),
            shape.experts
        );
        let first = list[0].1.clone();
        ensure!(
            list.iter().all(|(_, r)| r.shape == first.shape && r.dtype == first.dtype),
            "layer {layer} {part} experts differ in shape or type"
        );
        let kind = ggml_of(&first.dtype).with_context(|| format!("{} experts cannot be read", first.dtype))?;
        side.push(SideTensor::Stacked {
            name: format!("blk.{layer}.ffn_{part}_exps.weight"),
            parts: list.into_iter().map(|(_, r)| r).collect(),
            kind,
        });
    }
    if shape.arch == "llama"
        && let Some(factors) =
            shape.rope_scaling.as_ref().and_then(|s| llama3_factors(s, shape.head_dim, shape.rope_base))
    {
        side.push(SideTensor::Floats {
            name: "rope_freqs.weight".into(),
            dims: vec![factors.len() as u64],
            values: factors,
        });
    }
    Ok(Plan { direct, side })
}

fn side_bytes(t: &SideTensor, maps: &[MappedModel]) -> Result<(Vec<u64>, GgmlType, Vec<u8>)> {
    let slice = |r: &Raw| &maps[r.file].as_slice()[r.start..r.start + r.bytes];
    Ok(match t {
        SideTensor::Permuted { raw, heads, kind, .. } => {
            (dims_of(&raw.shape), *kind, permute_rows(slice(raw), raw.shape[0], *heads))
        }
        SideTensor::Stacked { parts, kind, .. } => {
            let mut dims = dims_of(&parts[0].shape);
            dims.push(parts.len() as u64);
            let mut out = Vec::with_capacity(parts.iter().map(|p| p.bytes).sum());
            for p in parts {
                out.extend_from_slice(slice(p));
            }
            (dims, *kind, out)
        }
        SideTensor::Floats { dims, values, .. } => {
            (dims.clone(), GgmlType::F32, values.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        SideTensor::Converted { raw, .. } => (
            dims_of(&raw.shape),
            GgmlType::F32,
            to_f32(&raw.dtype, slice(raw))?.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        SideTensor::Fp8 { raw, scale, permute, .. } => {
            let scales =
                scale.as_ref().map(|s| to_f32(&s.dtype, slice(s)).map(|v| (v, s.shape.clone()))).transpose()?;
            let bytes = fp8_to_bf16(
                &raw.dtype,
                slice(raw),
                &raw.shape,
                scales.as_ref().map(|(v, shape)| (v.as_slice(), shape.as_slice())),
            )?;
            let bytes = match permute {
                Some(heads) => permute_rows(&bytes, raw.shape[0], *heads),
                None => bytes,
            };
            (dims_of(&raw.shape), GgmlType::Bf16, bytes)
        }
    })
}

fn side_size(t: &SideTensor) -> Result<(Vec<u64>, GgmlType, u64)> {
    Ok(match t {
        SideTensor::Permuted { raw, kind, .. } => (dims_of(&raw.shape), *kind, raw.bytes as u64),
        SideTensor::Stacked { parts, kind, .. } => {
            let mut dims = dims_of(&parts[0].shape);
            dims.push(parts.len() as u64);
            (dims, *kind, parts.iter().map(|p| p.bytes as u64).sum())
        }
        SideTensor::Floats { dims, values, .. } => (dims.clone(), GgmlType::F32, values.len() as u64 * 4),
        SideTensor::Converted { raw, .. } => {
            (dims_of(&raw.shape), GgmlType::F32, raw.shape.iter().product::<usize>() as u64 * 4)
        }
        SideTensor::Fp8 { raw, .. } => {
            (dims_of(&raw.shape), GgmlType::Bf16, raw.shape.iter().product::<usize>() as u64 * 2)
        }
    })
}

fn write_side(path: &Path, side: &[SideTensor], maps: &[MappedModel]) -> Result<()> {
    let mut writer = Writer::default();
    writer.set("general.architecture", Value::String("cascade-side".into()));
    writer.set("general.name", Value::String(SIDE_VERSION.into()));
    for t in side {
        let (dims, kind, size) = side_size(t)?;
        writer.add(Pending {
            name: t.name().to_string(),
            dimensions: dims,
            kind,
            source: Source::Lazy(size, Box::new(move || Ok(side_bytes(t, maps)?.2))),
        });
    }
    writer.save(path)
}

fn open_side(path: &Path, expected: &[SideTensor]) -> Option<(MappedModel, Gguf)> {
    let (map, gguf) = Gguf::open(path).ok()?;
    let complete = expected.iter().all(|t| {
        gguf.tensor(t.name()).is_some_and(|info| {
            side_size(t)
                .is_ok_and(|(dims, kind, size)| info.dimensions == dims && info.kind == kind && info.bytes == size)
        })
    });
    complete.then_some((map, gguf))
}

fn assemble(
    shape: &Shape,
    tokenizer: Vec<(String, Value)>,
    mut maps: Vec<MappedModel>,
    plan: Plan,
    files: &[PathBuf],
) -> Result<(Gguf, Weights)> {
    let mut parts: Vec<(TensorInfo, usize, usize)> = Vec::new();
    for (name, dims, kind, file, start, bytes) in plan.direct {
        parts.push((TensorInfo { name, dimensions: dims, kind, offset: 0, bytes: bytes as u64 }, file, start));
    }
    if !plan.side.is_empty() {
        let path = side_path(files, &format!("{shape:?}"))?;
        let opened = match open_side(&path, &plan.side) {
            Some(found) => found,
            None => {
                write_side(&path, &plan.side, &maps)
                    .with_context(|| format!("could not write the converted tensors to {}", path.display()))?;
                open_side(&path, &plan.side).context("the converted tensors could not be read back")?
            }
        };
        let (side_map, side) = opened;
        let index = maps.len();
        for t in &plan.side {
            let info = side.tensor(t.name()).context("a converted tensor is missing")?.clone();
            let start = (side.data_offset + info.offset) as usize;
            parts.push((info, index, start));
        }
        maps.push(side_map);
    }
    let rows = parts
        .iter()
        .find(|(i, _, _)| i.name == "token_embd.weight")
        .map(|(i, _, _)| i.dimensions.get(1).copied().unwrap_or(0) as usize)
        .context("the checkpoint has no token embedding")?;
    let mut shape = shape.clone();
    shape.vocab = rows;
    let metadata = metadata(&shape, tokenizer);
    let tensors: Vec<TensorInfo> = parts.iter().map(|(i, _, _)| i.clone()).collect();
    let file_bytes = maps.iter().map(|m| m.bytes).sum();
    let gguf =
        Gguf { version: 3, alignment: super::gguf::DEFAULT_ALIGNMENT, metadata, tensors, data_offset: 0, file_bytes };
    Ok((gguf, Weights::from_parts(maps, parts)?))
}

/// Every checkpoint, and each tensor name with the index of the checkpoint holding it.
#[cfg(feature = "native")]
type TorchFiles = (Vec<crate::torchfile::Checkpoint>, Vec<(String, usize)>);

/// Expert tensors grouped by layer and projection: (expert index, checkpoint name, checkpoint index).
#[cfg(feature = "native")]
type TorchExperts = BTreeMap<(usize, &'static str), Vec<(usize, String, usize)>>;

#[cfg(feature = "native")]
fn torch_raws(files: &[PathBuf]) -> Result<TorchFiles> {
    let mut checkpoints = Vec::new();
    let mut names = Vec::new();
    for (i, f) in files.iter().enumerate() {
        let c = crate::torchfile::Checkpoint::open(f, MAX_TORCH)?;
        names.extend(c.tensors.keys().map(|n| (n.clone(), i)));
        checkpoints.push(c);
    }
    Ok((checkpoints, names))
}

/// PyTorch checkpoints are zip files; the browser build has no zip reader and asks for safetensors or GGUF instead.
#[cfg(not(feature = "native"))]
fn open_torch(_located: &Located, _shape: &Shape, _tokenizer: Vec<(String, Value)>) -> Result<(Gguf, Weights)> {
    anyhow::bail!("PyTorch checkpoints are not supported in the browser; use safetensors or GGUF")
}

#[cfg(feature = "native")]
fn open_torch(located: &Located, shape: &Shape, tokenizer: Vec<(String, Value)>) -> Result<(Gguf, Weights)> {
    let path = side_path(&located.files, &format!("torch {shape:?}"))?;
    if !path.is_file() {
        let (checkpoints, names) = torch_raws(&located.files)?;
        let mut experts: TorchExperts = BTreeMap::new();
        let mut writer = Writer::default();
        writer.set("general.architecture", Value::String("cascade-side".into()));
        let mut sorted = names.clone();
        sorted.sort();
        for (hf, file) in &sorted {
            match target(hf) {
                Target::Skip => {}
                Target::Expert { layer, part, index } => {
                    experts.entry((layer, part)).or_default().push((index, hf.clone(), *file))
                }
                Target::Plain(name) => {
                    let (dims, mut values) = checkpoints[*file].f32(hf)?;
                    if shape.rotary_pairs && (name.ends_with("attn_q.weight") || name.ends_with("attn_k.weight")) {
                        let heads = if name.contains("attn_q.") { shape.heads } else { shape.heads_kv };
                        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                        values = permute_rows(&bytes, dims[0], heads)
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b))
                            .collect();
                    }
                    writer.add_f32(&name, &dims_of(&dims), &values)?;
                }
            }
        }
        for ((layer, part), mut list) in experts {
            list.sort_by_key(|(i, _, _)| *i);
            ensure!(
                list.len() == shape.experts,
                "layer {layer} has {} {part} experts instead of {}",
                list.len(),
                shape.experts
            );
            let mut all = Vec::new();
            let mut dims = Vec::new();
            for (_, hf, file) in &list {
                let (d, values) = checkpoints[*file].f32(hf)?;
                dims = d;
                all.extend(values);
            }
            let mut gguf_dims = dims_of(&dims);
            gguf_dims.push(list.len() as u64);
            writer.add_f32(&format!("blk.{layer}.ffn_{part}_exps.weight"), &gguf_dims, &all)?;
        }
        if shape.arch == "llama"
            && let Some(factors) =
                shape.rope_scaling.as_ref().and_then(|s| llama3_factors(s, shape.head_dim, shape.rope_base))
        {
            writer.add_f32("rope_freqs.weight", &[factors.len() as u64], &factors)?;
        }
        writer.save(&path).with_context(|| format!("could not write the converted model to {}", path.display()))?;
    }
    let (map, side) = Gguf::open(&path)?;
    let parts: Vec<(TensorInfo, usize, usize)> =
        side.tensors.iter().map(|i| (i.clone(), 0, (side.data_offset + i.offset) as usize)).collect();
    let rows = side
        .tensor("token_embd.weight")
        .context("the checkpoint has no token embedding")?
        .dimensions
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    let mut shape = shape.clone();
    shape.vocab = rows;
    let metadata = metadata(&shape, tokenizer);
    let gguf = Gguf {
        version: 3,
        alignment: side.alignment,
        metadata,
        tensors: side.tensors.clone(),
        data_offset: 0,
        file_bytes: map.bytes,
    };
    Ok((gguf, Weights::from_parts(vec![map], parts)?))
}

/// Opens a Hugging Face model folder, shard, index or PyTorch file as a model the engine runs.
pub fn open(path: &Path) -> Result<(Gguf, Weights)> {
    let located = locate(path)?;
    let config = read_json(&located.dir.join("config.json"))
        .context("Hugging Face weights need the config.json that came with them")?;
    let shape = shape_of(&config)?;
    if located.container == Container::Torch {
        let tokenizer = tokenizer_keys(&located.dir, shape.vocab, &shape.name)?;
        return open_torch(&located, &shape, tokenizer);
    }
    let mut maps = Vec::with_capacity(located.files.len());
    let mut raws = HashMap::new();
    for (i, f) in located.files.iter().enumerate() {
        let map = map_read_only(f).with_context(|| format!("could not open {}", f.display()))?;
        read_header(&map, i, &mut raws).with_context(|| format!("{} is not a valid safetensors file", f.display()))?;
        maps.push(map);
    }
    let rows = raws
        .get("model.embed_tokens.weight")
        .or_else(|| raws.get("model.language_model.embed_tokens.weight"))
        .and_then(|r| r.shape.first().copied())
        .unwrap_or(shape.vocab);
    let tokenizer = tokenizer_keys(&located.dir, rows, &shape.name)?;
    let plan = plan(&shape, &raws)?;
    assemble(&shape, tokenizer, maps, plan, &located.files)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Store {
    F16,
    #[value(name = "q8_0")]
    Q8_0,
    #[value(name = "q4_0")]
    Q4_0,
}

/// Writes any model the engine opens (GGUF or Hugging Face) to one GGUF file, optionally quantizing the large matrices.
pub fn convert(input: &Path, output: &Path, store: Store) -> Result<PathBuf> {
    let (gguf, weights) = super::model::open_source(input)?;
    let mut writer = Writer::default();
    for (k, v) in &gguf.metadata {
        writer.set(k, v.clone());
    }
    writer.set(
        "general.file_type",
        Value::U32(match store {
            Store::F16 => 1,
            Store::Q8_0 => 7,
            Store::Q4_0 => 2,
        }),
    );
    let mut names: Vec<&str> = weights.names().collect();
    names.sort();
    for name in names {
        let tensor = weights.get(name)?;
        let dims = tensor.dimensions.clone();
        let matrix = dims.len() >= 2 && !name.ends_with("_norm.weight");
        let cols = tensor.row_length();
        let kind = match store {
            _ if !matrix || tensor.kind == GgmlType::F16 => None,
            // F16 can hold any source; quantized sources are not quantized a second time.
            Store::F16 => Some(GgmlType::F16),
            _ if !matches!(tensor.kind, GgmlType::F32 | GgmlType::Bf16) => None,
            Store::Q8_0 if cols.is_multiple_of(32) => Some(GgmlType::Q8_0),
            Store::Q4_0 if cols.is_multiple_of(32) && !name.starts_with("token_embd") && name != "output.weight" => {
                Some(GgmlType::Q4_0)
            }
            Store::Q4_0 if cols.is_multiple_of(32) => Some(GgmlType::Q8_0),
            _ => None,
        };
        match kind {
            None => writer.add(Pending {
                name: name.to_string(),
                dimensions: dims,
                kind: tensor.kind,
                source: Source::Borrowed(tensor.bytes),
            }),
            Some(kind) => {
                let elements: u64 = dims.iter().product();
                let size = kind.bytes_for(elements)?;
                let tensor = tensor.clone();
                writer.add(Pending {
                    name: name.to_string(),
                    dimensions: dims,
                    kind,
                    source: Source::Lazy(
                        size,
                        Box::new(move || {
                            let values = tensor.to_vec()?;
                            let mut out = Vec::with_capacity(size as usize);
                            match kind {
                                GgmlType::F16 => out.extend(
                                    values.iter().flat_map(|v| super::quant::f32_to_f16_bits(*v).to_le_bytes()),
                                ),
                                GgmlType::Q8_0 => super::quant::quantize_q8_0(&values, &mut out),
                                _ => super::quant::quantize_q4_0(&values, &mut out),
                            }
                            Ok(out)
                        }),
                    ),
                });
            }
        }
    }
    writer.save(output)?;
    Ok(output.to_path_buf())
}

/// Undoes `permute_rows`: interleaved rotary pairs back to the split halves Hugging Face checkpoints use.
pub fn unpermute_rows(bytes: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    let row = bytes.len() / rows.max(1);
    let per = rows / heads.max(1);
    let half = per / 2;
    let mut out = vec![0u8; bytes.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let from = h * per + i * 2 + j;
                let to = h * per + j * half + i;
                out[to * row..(to + 1) * row].copy_from_slice(&bytes[from * row..(from + 1) * row]);
            }
        }
    }
    out
}

fn hf_name(name: &str) -> Option<String> {
    let simple = match name {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        _ => None,
    };
    if let Some(s) = simple {
        return Some(s.to_string());
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, part) = rest.split_once('.')?;
    let mapped = match part {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{mapped}"))
}

/// The GGUF tokenizer keys as a tokenizer.json for byte-level BPE vocabularies (GPT-2, Llama 3, Qwen and Cascade's own).
fn tokenizer_json(g: &Gguf) -> Result<(Json, Json)> {
    let strings = |key: &str| -> Vec<String> {
        g.get(key)
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect())
            .unwrap_or_default()
    };
    ensure!(
        matches!(g.get("tokenizer.ggml.model").and_then(Value::as_str), Some("gpt2") | Some("bpe")),
        "only byte-level BPE vocabularies can be exported as tokenizer.json; SentencePiece models keep their GGUF form"
    );
    let tokens = strings("tokenizer.ggml.tokens");
    let kinds: Vec<u64> = g
        .get("tokenizer.ggml.token_type")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
        .unwrap_or_default();
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (id, t) in tokens.iter().enumerate() {
        match kinds.get(id).copied().unwrap_or(1) {
            3 | 4 => added.push(serde_json::json!({"id": id, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": kinds[id] == 3})),
            _ => {}
        }
        vocab.insert(t.clone(), serde_json::json!(id));
    }
    let pre = g.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("gpt-2");
    let pattern = match pre {
        "llama-bpe" | "llama3" | "llama-v3" => Some(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        "qwen2" => Some(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        _ => None,
    };
    let pre_tokenizer = match pattern {
        Some(p) => {
            serde_json::json!({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]})
        }
        None => {
            serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true})
        }
    };
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": pattern.is_some() && pre != "qwen2", "vocab": vocab, "merges": strings("tokenizer.ggml.merges")}
    });
    let token = |key: &str| g.get(key).and_then(Value::as_u64).and_then(|i| tokens.get(i as usize)).cloned();
    let mut config = serde_json::json!({"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": false, "model_max_length": 1_000_000});
    if let Some(e) = token("tokenizer.ggml.eos_token_id") {
        config["eos_token"] = Json::String(e);
    }
    if let Some(b) = token("tokenizer.ggml.bos_token_id") {
        config["bos_token"] = Json::String(b);
    }
    if let Some(p) = token("tokenizer.ggml.padding_token_id") {
        config["pad_token"] = Json::String(p);
    }
    if let Some(t) = g.get("tokenizer.chat_template").and_then(Value::as_str) {
        config["chat_template"] = Json::String(t.to_string());
    }
    Ok((tokenizer, config))
}

/// Writes a model the engine opens as a Hugging Face folder (config.json, model.safetensors, tokenizer.json and
/// tokenizer_config.json) that `transformers` loads directly. Matrices are written in `dtype` (F32, F16 or BF16).
pub fn export_hf(input: &Path, dir: &Path, dtype: &str) -> Result<PathBuf> {
    let (g, weights) = super::model::open_source(input)?;
    let arch = g.architecture().unwrap_or_default().to_string();
    let model_type = match arch.as_str() {
        "llama" => "llama",
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        other => bail!("{other} models cannot be exported to Hugging Face format yet; Llama, Qwen2 and Qwen3 can"),
    };
    ensure!(
        g.expert_count().unwrap_or(0) == 0,
        "mixture-of-experts models cannot be exported to Hugging Face format yet"
    );
    ensure!(matches!(dtype, "F32" | "F16" | "BF16"), "the export type must be F32, F16 or BF16");
    let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
    let heads = u("attention.head_count").context("the model has no head count")? as usize;
    let heads_kv = u("attention.head_count_kv").unwrap_or(heads as u64) as usize;
    let embedding = u("embedding_length").context("the model has no width")? as usize;
    let head_dim = u("attention.key_length").map_or(embedding / heads, |v| v as usize);
    let tied = !weights.contains("output.weight");
    let vocab = weights.get("token_embd.weight")?.rows();
    let (tokenizer, tokenizer_config) = tokenizer_json(&g)?;
    let token_id = |key: &str| g.get(key).and_then(Value::as_u64);
    let mut config = serde_json::json!({
        "architectures": [match model_type { "llama" => "LlamaForCausalLM", "qwen2" => "Qwen2ForCausalLM", _ => "Qwen3ForCausalLM" }],
        "model_type": model_type,
        "hidden_size": embedding,
        "intermediate_size": u("feed_forward_length").unwrap_or(0),
        "num_hidden_layers": u("block_count").unwrap_or(0),
        "num_attention_heads": heads,
        "num_key_value_heads": heads_kv,
        "head_dim": head_dim,
        "max_position_embeddings": u("context_length").unwrap_or(4096),
        "rms_norm_eps": g.rms_norm_epsilon().unwrap_or(1e-5),
        "rope_theta": g.rope_freq_base().unwrap_or(10000.0),
        "vocab_size": vocab,
        "tie_word_embeddings": tied,
        "hidden_act": "silu",
        "torch_dtype": match dtype { "F32" => "float32", "F16" => "float16", _ => "bfloat16" },
        "attention_bias": weights.contains("blk.0.attn_q.bias"),
        "use_cache": true,
    });
    if let Some(b) = token_id("tokenizer.ggml.bos_token_id") {
        config["bos_token_id"] = serde_json::json!(b);
    }
    if let Some(e) = token_id("tokenizer.ggml.eos_token_id") {
        config["eos_token_id"] = serde_json::json!(e);
    }
    ensure!(
        !weights.contains("rope_freqs.weight"),
        "models with rotary scaling factors cannot be exported to Hugging Face format yet"
    );
    std::fs::create_dir_all(dir)?;
    let mut names: Vec<&str> = weights.names().collect();
    names.sort();
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut plan = Vec::new();
    let width = if dtype == "F32" { 4 } else { 2 };
    for name in names {
        let Some(target) = hf_name(name) else { continue };
        let tensor = weights.get(name)?;
        let shape: Vec<usize> = tensor.dimensions.iter().rev().map(|d| *d as usize).collect();
        let bytes = shape.iter().product::<usize>() * width;
        header.insert(
            target.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]}),
        );
        offset += bytes;
        plan.push((name, tensor));
    }
    let mut head = serde_json::to_vec(&Json::Object(header))?;
    while (head.len() + 8) % 8 != 0 {
        head.push(b' ');
    }
    let path = dir.join("model.safetensors");
    let partial = path.with_extension("safetensors.partial");
    {
        use std::io::Write;
        let mut file = std::io::BufWriter::new(std::fs::File::create(&partial)?);
        file.write_all(&(head.len() as u64).to_le_bytes())?;
        file.write_all(&head)?;
        for (name, tensor) in plan {
            let rows = tensor.rows();
            let values = tensor.to_vec()?;
            let mut bytes: Vec<u8> = match dtype {
                "F32" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "F16" => values.iter().flat_map(|v| super::quant::f32_to_f16_bits(*v).to_le_bytes()).collect(),
                _ => values
                    .iter()
                    .flat_map(|v| {
                        (((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16).to_le_bytes()
                    })
                    .collect(),
            };
            if model_type == "llama"
                && (name.ends_with("attn_q.weight")
                    || name.ends_with("attn_k.weight")
                    || name.ends_with("attn_q.bias")
                    || name.ends_with("attn_k.bias"))
            {
                let h = if name.contains("attn_q.") { heads } else { heads_kv };
                bytes = unpermute_rows(&bytes, rows, h);
            }
            file.write_all(&bytes)?;
        }
        file.flush()?;
    }
    std::fs::rename(&partial, &path)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer)?)?;
    std::fs::write(dir.join("tokenizer_config.json"), serde_json::to_vec_pretty(&tokenizer_config)?)?;
    Ok(dir.to_path_buf())
}

#[cfg(test)]
mod fp8_tests {
    use super::*;

    #[test]
    fn fp8_weights_widen_with_their_block_scales() {
        // 4 rows of 4: E4M3 1.0 is 0x38, -2.0 is 0xc0; a 2x2 grid of 2x2 blocks.
        let bytes = [0x38u8, 0x38, 0xc0, 0x38, 0x38, 0x38, 0x38, 0x38, 0xc0, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38];
        let scales = [1.0f32, 0.5, 2.0, 4.0];
        let out = fp8_to_bf16("F8_E4M3", &bytes, &[4, 4], Some((&scales, &[2, 2]))).unwrap();
        let values: Vec<f32> =
            out.as_chunks::<2>().0.iter().map(|b| super::super::quant::bf16_to_f32(u16::from_le_bytes(*b))).collect();
        assert_eq!(values, [1.0, 1.0, -1.0, 0.5, 1.0, 1.0, 0.5, 0.5, -4.0, 2.0, 4.0, 4.0, 2.0, 2.0, 4.0, 4.0]);
        assert_eq!(fp8("F8_E5M2", 0x3c), 1.0);
        assert_eq!(fp8("F8_E4M3", 0x7e), 448.0);
    }
}
