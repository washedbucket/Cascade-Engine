//! A model's configuration and tensors: the architecture and shapes from GGUF metadata or a recipe, and tensor views
//! with their types and scales.

use super::gguf::{GgmlType, Gguf, TensorInfo};
use super::loader::MappedModel;
use super::quant;
use super::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen3,
    Mixtral,
    Qwen3Moe,
    Generic,
}

impl Architecture {
    fn parse(value: &str) -> Result<Self> {
        Ok(match value {
            "llama" => Self::Llama,
            "qwen2" => Self::Qwen2,
            "qwen3" => Self::Qwen3,
            "qwen3moe" => Self::Qwen3Moe,
            _ => Self::Generic,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub blocks: usize,
    pub embedding: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head_dim: usize,
    pub feed_forward: usize,
    pub context: usize,
    pub vocab: usize,
    pub rms_epsilon: f32,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub experts: usize,
    pub experts_used: usize,
    /// What a Gemma-style model changes on the fast path; empty for Llama and Qwen.
    pub variant: Variant,
}

/// The parts of Gemma 2 and Gemma 3 the fast path (CPU, wgpu, WebGPU) runs itself instead of handing the model to
/// the generic graph: scaled embeddings, GELU, norms after attention and after the feed-forward, softcaps, and
/// sliding-window layers with their own rotary base. The values come from the model's recipe, which already reads
/// them the way llama.cpp does.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Variant {
    pub embed_scale: f32,
    pub gelu: bool,
    pub post_norms: bool,
    pub attn_softcap: f32,
    pub final_softcap: f32,
    /// The sliding-window layers' rotary base and position divisor when they differ from the global ones.
    pub local_rope: Option<(f32, f32)>,
    /// One entry per layer, or none for a plain model.
    pub layers: Vec<LayerVariant>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerVariant {
    /// Positions a query sees, counting itself; 0 for the whole context.
    pub window: usize,
    /// Whether this layer uses the second (local) rotary table.
    pub local_rope: bool,
    pub scale: f32,
}

impl Variant {
    pub fn is_plain(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn layer(&self, index: usize) -> Option<&LayerVariant> {
        self.layers.get(index)
    }

    /// The fast-path description of any architecture whose recipe only uses what the native path runs: RMS norms,
    /// SiLU or GELU gated feed-forwards, full rotary positions in either layout, optional query/key/value biases and
    /// per-head query/key norms, Gemma-style scaled embeddings, post norms, softcaps and sliding windows. Every other
    /// recipe field must hold its neutral value and every tensor in the file must be one the native graph binds, so
    /// a model admitted here computes exactly what its generic graph would; anything else stays generic.
    /// Returns the variant, the global rotary base and position divisor, and whether rotation is in adjacent pairs.
    pub fn from_recipe(model: &Gguf, recipe: &super::recipe::Recipe) -> Option<(Self, (f32, f32), bool)> {
        use super::recipe::{Act, Norm, Residual, RopeKind};
        let off = |key: &str| std::env::var(key).is_ok_and(|v| v.trim() == "off");
        if off("CASCADE_NATIVE_FAST")
            || (matches!(recipe.arch.as_str(), "gemma2" | "gemma3") && off("CASCADE_GEMMA_FAST"))
        {
            return None;
        }
        let first = recipe.layers.first()?;
        let scaling = model.arch_key("rope.scaling.type").and_then(super::gguf::Value::as_str).unwrap_or("linear");
        let neutral = recipe.norm == Norm::Rms
            && recipe.head_norm == Norm::Rms
            && matches!(recipe.act, Act::Silu | Act::Gelu)
            && matches!(recipe.rope_kind, RopeKind::Halves | RopeKind::Pairs)
            && matches!(scaling, "linear" | "none")
            && recipe.residual == Residual::Sequential
            && recipe.residual_scale == 1.0
            && recipe.logit_scale == 1.0
            && recipe.attn_factor == 1.0
            && recipe.declared.is_none()
            && recipe.reach.is_none()
            && recipe.experts == 0
            && recipe.per_layer_width == 0
            && !recipe.gemma4
            && recipe.mla.is_none()
            && !recipe.ffn_norm_is_post_attention
            && !recipe.full_qk_norm
            && recipe.attn_temp.is_none()
            && recipe.delta.is_none()
            && recipe.kda.is_none()
            && !recipe.gated_query
            && recipe.attn_res_block == 0
            && recipe.mamba.is_none()
            && recipe.shortconv == 0
            && !recipe.single_op
            && !recipe.qk_rms
            && !recipe.weight_before_ffn
            && recipe.alibi == 0.0
            && recipe.clamp_kqv == 0.0
            && !recipe.bare_norm
            && !recipe.embed_norm
            && !recipe.attn_out_norm_ffn
            && recipe.mrope.is_none()
            && recipe.query_scale == 1.0
            && recipe.dense_moe_scale.is_none()
            && !recipe.output_norms
            && !recipe.attn_gate
            && !recipe.qk_norm_after_rope
            && !recipe.k_bare_norm
            && !recipe.embed_skip
            && recipe.hrm.is_none()
            && recipe.shared_mix_scale.is_none()
            && recipe.value_scale == 1.0
            && !recipe.lightning
            && !recipe.normed_residual
            && !recipe.mla_rope_norm
            && recipe.swiglu_clamp.iter().all(|c| *c == 0.0)
            && recipe.swiglu_clamp_shexp.iter().all(|c| *c == 0.0)
            && recipe.hyper.is_none()
            && !recipe.bidirectional
            && recipe.diffusion.is_none()
            && recipe.dsv4.is_none()
            && recipe.gated_hyper.is_none()
            && recipe.ngram.is_none()
            && recipe.post_norm_eps.is_none_or(|e| e == recipe.eps)
            && !recipe.embed_rms
            && recipe.xielu.is_empty()
            && recipe.index_heads == 0
            && recipe.altup == 0
            && recipe.rwkv.is_none()
            && !recipe.swin_norm
            && recipe.suppress_logits.is_none()
            && recipe.loops == 1
            && recipe.nextn == 0
            && recipe.block_base == 0;
        if !neutral
            || first.heads == 0
            || first.heads_kv == 0
            || !first.heads.is_multiple_of(first.heads_kv)
            || first.feed_forward == 0
        {
            return None;
        }
        // The native graph binds these names and nothing else; a file with any other weight (a fused projection,
        // a shared expert, an extra norm) would have it ignored, so such a file stays on the generic path.
        let blocks = recipe.layers.len();
        let names: std::collections::HashSet<&str> = model.tensors.iter().map(|t| t.name.as_str()).collect();
        let per_block = [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ];
        let known = |name: &str| -> bool {
            if matches!(name, "token_embd.weight" | "output_norm.weight" | "output.weight")
                || (name == "rope_freqs.weight" && recipe.rope_factor_tensors)
            {
                return true;
            }
            let Some(rest) = name.strip_prefix("blk.") else { return false };
            let Some((block, tail)) = rest.split_once('.') else { return false };
            block.parse::<usize>().is_ok_and(|b| b < blocks) && per_block.contains(&tail)
        };
        if !names.iter().all(|n| known(n))
            || !names.contains("token_embd.weight")
            || !names.contains("output_norm.weight")
        {
            return None;
        }
        let has = |b: usize, tail: &str| names.contains(format!("blk.{b}.{tail}").as_str());
        for b in 0..blocks {
            let required = [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ];
            if !required.iter().all(|t| has(b, t)) {
                return None;
            }
            // Query/key/value biases the recipe leaves out would be added by the native graph.
            if !recipe.qkv_bias && ["attn_q.bias", "attn_k.bias", "attn_v.bias"].iter().any(|t| has(b, t)) {
                return None;
            }
        }
        // Post norms on every layer or on none: the GPU program does not mix layouts.
        let post_layers =
            (0..blocks).filter(|b| has(*b, "post_attention_norm.weight") && has(*b, "post_ffw_norm.weight")).count();
        let any_post = (0..blocks).any(|b| has(b, "post_attention_norm.weight") || has(b, "post_ffw_norm.weight"));
        let post_norms = post_layers == blocks;
        if any_post && !post_norms {
            return None;
        }
        let (mut global, mut local) = (None, None);
        let mut layers = Vec::with_capacity(blocks);
        for (il, layer) in recipe.layers.iter().enumerate() {
            let same = layer.heads == first.heads
                && layer.heads_kv == first.heads_kv
                && layer.head_k == first.head_k
                && layer.head_v == first.head_k
                && layer.rope_dims == first.head_k
                && layer.feed_forward == first.feed_forward
                && layer.rope_factors == first.rope_factors
                && layer.kv_source == il
                && !layer.chunked
                && !layer.recurrent;
            if !same {
                return None;
            }
            let rope = (layer.rope_base, layer.freq_scale);
            let slot = if layer.swa { &mut local } else { &mut global };
            match slot {
                None => *slot = Some(rope),
                Some(seen) if *seen != rope => return None,
                _ => {}
            }
            layers.push(LayerVariant { window: layer.sliding.unwrap_or(0), local_rope: layer.swa, scale: layer.scale });
        }
        let global = global.or(local)?;
        let rope = match local {
            Some(l) if l != global => Some(l),
            _ => None,
        };
        let layers: Vec<LayerVariant> = layers
            .into_iter()
            .map(|mut l| {
                l.local_rope &= rope.is_some();
                l
            })
            .collect();
        // Recipes keep llama.cpp's frequency scale (1 / factor); the fast path divides positions by the factor.
        let divisor = |scale: f32| if scale > 0.0 { 1.0 / scale } else { 1.0 };
        let interleaved = recipe.rope_kind == RopeKind::Pairs;
        let default_scale = 1.0 / (first.head_k as f32).sqrt();
        let plain = recipe.embed_scale == 1.0
            && recipe.act == Act::Silu
            && !post_norms
            && recipe.attn_softcap == 0.0
            && recipe.final_softcap == 0.0
            && rope.is_none()
            && layers.iter().all(|l| l.window == 0 && l.scale == default_scale);
        // A model with nothing Gemma-like runs as a plain Llama or Qwen layout, which also takes the fused CUDA stream.
        let variant = if plain {
            Self::default()
        } else {
            Self {
                embed_scale: recipe.embed_scale,
                gelu: recipe.act == Act::Gelu,
                post_norms,
                attn_softcap: recipe.attn_softcap,
                final_softcap: recipe.final_softcap,
                local_rope: rope.map(|(base, scale)| (base, divisor(scale))),
                layers,
            }
        };
        Some((variant, (global.0, divisor(global.1)), interleaved))
    }
}

impl ModelConfig {
    pub fn from_recipe(model: &Gguf, recipe: &super::recipe::Recipe) -> Result<Self> {
        let first = recipe.layers.first().context("model has no layers")?;
        Ok(Self {
            architecture: Architecture::Generic,
            blocks: recipe.layers.len(),
            embedding: model.embedding_length().context("model has no embedding length")? as usize,
            heads: first.heads,
            heads_kv: first.heads_kv,
            head_dim: first.head_k,
            feed_forward: recipe.layers.iter().map(|l| l.feed_forward).max().unwrap_or(0),
            context: model.context_length().unwrap_or(4096) as usize,
            vocab: model.vocab_size().context("model has no vocabulary size")? as usize,
            rms_epsilon: recipe.eps,
            rope_base: first.rope_base,
            rope_scale: 1.0,
            experts: recipe.experts,
            experts_used: recipe.experts_used,
            variant: Variant::default(),
        })
    }

    pub fn from_gguf(model: &Gguf) -> Result<Self> {
        let architecture = Architecture::parse(model.architecture().context("model has no architecture metadata")?)?;
        let blocks = model.block_count().context("model has no block count")? as usize;
        let embedding = model.embedding_length().context("model has no embedding length")? as usize;
        let heads = model.head_count().context("model has no head count")? as usize;
        let heads_kv = model.head_count_kv().unwrap_or(heads as u64) as usize;
        let head_dim = model.key_length().context("model has no head dimension")? as usize;
        let experts = model.expert_count().unwrap_or(0) as usize;
        // Mixture models give each expert its own width; the dense feed-forward length describes a different layer.
        let expert_width = (experts > 0)
            .then(|| model.arch_key("expert_feed_forward_length").and_then(super::gguf::Value::as_u64))
            .flatten();
        let feed_forward = expert_width.or(model.feed_forward_length()).unwrap_or(0) as usize;
        let context = model.context_length().unwrap_or(4096) as usize;
        let vocab = model.vocab_size().context("model has no vocabulary size")? as usize;
        ensure!(
            blocks > 0 && embedding > 0 && heads > 0 && heads_kv > 0 && head_dim > 0,
            "model shape metadata is incomplete"
        );
        ensure!(
            heads.is_multiple_of(heads_kv),
            "head count {heads} is not a multiple of the key/value head count {heads_kv}"
        );
        Ok(Self {
            architecture,
            blocks,
            embedding,
            heads,
            heads_kv,
            head_dim,
            feed_forward,
            context,
            vocab,
            rms_epsilon: model.rms_norm_epsilon().unwrap_or(1e-5),
            rope_base: model.rope_freq_base().unwrap_or(10000.0),
            rope_scale: model
                .arch_key("rope.scaling.factor")
                .and_then(super::gguf::Value::as_f32)
                .filter(|x| *x > 0.0)
                .unwrap_or(1.0),
            experts,
            experts_used: model.expert_used_count().unwrap_or(0) as usize,
            variant: Variant::default(),
        })
    }

    pub fn is_mixture(&self) -> bool {
        self.experts > 0
    }
    pub fn attention_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.heads_kv * self.head_dim
    }
    pub fn group_size(&self) -> usize {
        self.heads / self.heads_kv
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.blocks * 2 * self.kv_dim() * std::mem::size_of::<u16>()
    }
}

fn native_fits(model: &Gguf) -> bool {
    let arch = model.architecture().unwrap_or("");
    if !super::recipe::NATIVE.contains(&arch) {
        return false;
    }
    let scaling = model.arch_key("rope.scaling.type").and_then(super::gguf::Value::as_str).unwrap_or("linear");
    if !matches!(scaling, "linear" | "none") {
        return false;
    }
    for key in [
        "attention.sliding_window",
        "attention.scale",
        "embedding_scale",
        "residual_scale",
        "logit_scale",
        "attention.temperature_scale",
        "expert_shared_count",
        "nextn_predict_layers",
    ] {
        if model.arch_key(key).is_some() {
            return false;
        }
    }
    if model.arch_key("attention.head_count").and_then(super::gguf::Value::as_array).is_some()
        || model.arch_key("attention.head_count_kv").and_then(super::gguf::Value::as_array).is_some()
    {
        return false;
    }
    if model.tensors.iter().any(|t| t.name.ends_with(".scale")) {
        return false;
    }
    let foreign = [
        "attn_output.bias",
        "_shexp",
        "ffn_up.bias",
        "ffn_down.bias",
        "ffn_gate.bias",
        "attn_qkv",
        "attn_sinks",
        "post_attention_norm",
        "post_ffw_norm",
        "attn_norm.bias",
        "ffn_norm.bias",
        "output.bias",
        "exps.bias",
        "gate_up_exps",
        "exp_probs_b",
    ];
    !model.tensors.iter().any(|t| foreign.iter().any(|f| t.name.contains(f)))
}

#[derive(Clone)]
pub struct Tensor<'a> {
    pub kind: GgmlType,
    pub dimensions: Vec<u64>,
    pub bytes: &'a [u8],
    /// A per-tensor output scale (`<name>.scale`, as FP8 and NVFP4 conversions carry); products are multiplied by it.
    pub scale: f32,
}

impl<'a> Tensor<'a> {
    pub fn row_length(&self) -> usize {
        self.dimensions.first().copied().unwrap_or(0) as usize
    }

    pub fn rows(&self) -> usize {
        self.dimensions.iter().skip(1).product::<u64>().max(1) as usize
    }

    pub fn row_bytes(&self) -> Result<usize> {
        Ok(self.kind.bytes_for(self.row_length() as u64)? as usize)
    }

    pub fn row(&self, index: usize) -> Result<&'a [u8]> {
        let stride = self.row_bytes()?;
        let start = index.checked_mul(stride).context("row index overflow")?;
        let end = start.checked_add(stride).context("row index overflow")?;
        self.bytes.get(start..end).with_context(|| format!("row {index} is out of range"))
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.row_length() * self.rows()];
        quant::dequantize(self.kind, self.bytes, &mut out)?;
        Ok(out)
    }
}

#[derive(Clone)]
struct Slot {
    info: TensorInfo,
    map: usize,
    start: usize,
}

pub struct Weights {
    maps: Vec<MappedModel>,
    tensors: HashMap<String, Slot>,
}

impl Weights {
    pub fn from_gguf(map: MappedModel, model: &Gguf) -> Self {
        let base = model.data_offset as usize;
        let tensors = model
            .tensors
            .iter()
            .map(|info| (info.name.clone(), Slot { info: info.clone(), map: 0, start: base + info.offset as usize }))
            .collect();
        Self { maps: vec![map], tensors }
    }

    pub fn from_parts(maps: Vec<MappedModel>, parts: Vec<(TensorInfo, usize, usize)>) -> Result<Self> {
        let mut tensors = HashMap::with_capacity(parts.len());
        for (info, map, start) in parts {
            let len =
                maps.get(map).with_context(|| format!("tensor {} names a missing file", info.name))?.as_slice().len();
            ensure!(
                start.checked_add(info.bytes as usize).is_some_and(|end| end <= len),
                "tensor {} is outside its file",
                info.name
            );
            tensors.insert(info.name.clone(), Slot { info, map, start });
        }
        Ok(Self { maps, tensors })
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let slot = self.tensors.get(name).with_context(|| format!("model is missing tensor {name}"))?;
        let info = &slot.info;
        let end = slot.start + info.bytes as usize;
        let bytes = self.maps[slot.map]
            .as_slice()
            .get(slot.start..end)
            .with_context(|| format!("tensor {name} is outside the mapped file"))?;
        ensure!(quant::is_supported(info.kind), "tensor {name} uses unsupported type {}", info.kind.name());
        let scale = match name.strip_suffix(".weight") {
            Some(base) => self.scalar(&format!("{base}.scale")).unwrap_or(1.0),
            None => 1.0,
        };
        Ok(Tensor { kind: info.kind, dimensions: info.dimensions.clone(), bytes, scale })
    }

    /// A one-element tensor's value.
    fn scalar(&self, name: &str) -> Option<f32> {
        let slot = self.tensors.get(name)?;
        if slot.info.dimensions.iter().product::<u64>() != 1 {
            return None;
        }
        let end = slot.start + slot.info.bytes as usize;
        let bytes = self.maps[slot.map].as_slice().get(slot.start..end)?;
        let mut out = [0.0f32];
        quant::dequantize(slot.info.kind, bytes, &mut out).ok()?;
        Some(out[0])
    }

    pub fn optional(&self, name: &str) -> Option<Tensor<'_>> {
        self.get(name).ok()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn total_bytes(&self) -> u64 {
        self.tensors.values().map(|x| x.info.bytes).sum()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    fn locate(&self, bytes: &[u8]) -> Option<(&MappedModel, usize)> {
        let at = bytes.as_ptr() as usize;
        self.maps.iter().find_map(|map| {
            let base = map.as_slice().as_ptr() as usize;
            (at >= base && at + bytes.len() <= base + map.as_slice().len()).then(|| (map, at - base))
        })
    }

    pub fn prefetch(&self, bytes: &[u8]) {
        if let Some((map, offset)) = self.locate(bytes) {
            let _ = map.will_need(offset, bytes.len());
        }
    }

    pub fn release(&self, bytes: &[u8]) {
        if let Some((map, offset)) = self.locate(bytes) {
            map.release(offset, bytes.len());
        }
    }
}

/// The metadata and weights behind a model path: a GGUF file, or a Hugging Face folder, shard or PyTorch file.
pub fn open_source(path: &Path) -> Result<(Gguf, Weights)> {
    if super::hf::recognizes(path) {
        return super::hf::open(path);
    }
    let (map, model) = Gguf::open(path)?;
    let weights = Weights::from_gguf(map, &model);
    Ok((model, weights))
}

pub struct LoadedModel {
    pub config: ModelConfig,
    pub recipe: Option<super::recipe::Recipe>,
    pub tokenizer: Tokenizer,
    pub weights: Weights,
    pub metadata_name: Option<String>,
    pub quantization: Option<String>,
    pub chat_template: Option<super::chat::Template>,
    pub architecture_name: String,
    /// The system prompt an agent model was trained with (Cascade Mini stores it in the file).
    pub agent_system: Option<String>,
}

pub const LONG_CONTEXT_LIMIT: usize = 1 << 20;
pub const LONG_CONTEXT_STRETCH: usize = 32;

impl LoadedModel {
    pub fn context_limit(&self) -> usize {
        let trained = self.config.context.max(1);
        // Both paths read past the trained length with Reach.
        if super::resources::long_context() {
            trained.max((trained * LONG_CONTEXT_STRETCH).min(LONG_CONTEXT_LIMIT))
        } else {
            trained
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let (model, weights) = open_source(path)?;
        Self::assemble(model, weights)
    }

    /// A GGUF file already in memory: the browser build reads it from its own storage, as it has no file system.
    #[cfg(not(feature = "native"))]
    pub fn from_gguf_bytes(name: &str, bytes: Vec<u8>) -> Result<Self> {
        let map = super::loader::MappedModel::from_bytes(Path::new(name).to_path_buf(), bytes);
        let model = Gguf::parse(map.as_slice())?;
        let weights = Weights::from_gguf(map, &model);
        Self::assemble(model, weights)
    }

    fn assemble(mut model: Gguf, weights: Weights) -> Result<Self> {
        super::extend::adapt(&mut model);
        let tokenizer = Tokenizer::from_gguf(&model)?;
        let (config, recipe) = if native_fits(&model) {
            (ModelConfig::from_gguf(&model)?, None)
        } else {
            let recipe = super::recipe::Recipe::from_gguf(&model)?;
            match Variant::from_recipe(&model, &recipe) {
                Some((variant, (base, divisor), interleaved)) => {
                    // The shapes come from the recipe, which reads per-layer keys the plain GGUF reader does not.
                    let mut config = ModelConfig::from_recipe(&model, &recipe)?;
                    config.feed_forward = recipe.layers[0].feed_forward;
                    config.rope_base = base;
                    config.rope_scale = divisor;
                    config.variant = variant;
                    // Only the rotary layout depends on the architecture on the native path.
                    config.architecture = if interleaved { Architecture::Llama } else { Architecture::Generic };
                    (config, None)
                }
                None => (ModelConfig::from_recipe(&model, &recipe)?, Some(recipe)),
            }
        };
        let loaded = Self {
            config,
            recipe,
            tokenizer,
            weights,
            chat_template: super::extend::template(&model),
            architecture_name: model.architecture().unwrap_or_default().to_string(),
            agent_system: model.get("cascade.agent.system").and_then(super::gguf::Value::as_str).map(str::to_string),
            metadata_name: model.name().map(str::to_string),
            quantization: model.quantization().map(str::to_string),
        };
        loaded.validate()?;
        Ok(loaded)
    }

    fn validate(&self) -> Result<()> {
        let config = &self.config;
        if self.recipe.is_some() {
            ensure!(self.weights.contains("token_embd.weight"), "model is missing tensor token_embd.weight");
            if !self.weights.contains("token_embd_norm.weight")
                && !self.recipe.as_ref().is_some_and(|r| r.bare_norm || r.gated_hyper.is_some())
            {
                self.weights.get("output_norm.weight")?;
            }
            return Ok(());
        }
        let embedding = self.weights.get("token_embd.weight")?;
        ensure!(
            embedding.row_length() == config.embedding,
            "token embedding row length {} does not match the embedding length {}",
            embedding.row_length(),
            config.embedding
        );
        for block in 0..config.blocks {
            for name in [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
            ] {
                self.weights.get(&format!("blk.{block}.{name}"))?;
            }
            if config.is_mixture() {
                for name in
                    ["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                {
                    self.weights.get(&format!("blk.{block}.{name}"))?;
                }
            } else {
                for name in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    self.weights.get(&format!("blk.{block}.{name}"))?;
                }
            }
        }
        self.weights.get("output_norm.weight")?;
        ensure!(
            self.weights.contains("output.weight") || self.weights.contains("token_embd.weight"),
            "model has no output projection"
        );
        Ok(())
    }

    pub fn output_weight(&self) -> Result<Tensor<'_>> {
        if self.weights.contains("output.weight") {
            return self.weights.get("output.weight");
        }
        self.weights.get("token_embd.weight")
    }

    pub fn describe(&self) -> String {
        let config = &self.config;
        format!(
            "{} {:?} blocks={} embedding={} heads={}/{} head_dim={} ff={} context={} vocab={} quant={} experts={}",
            self.metadata_name.as_deref().unwrap_or("model"),
            config.architecture,
            config.blocks,
            config.embedding,
            config.heads,
            config.heads_kv,
            config.head_dim,
            config.feed_forward,
            config.context,
            config.vocab,
            self.quantization.as_deref().unwrap_or("unknown"),
            config.experts
        )
    }
}
