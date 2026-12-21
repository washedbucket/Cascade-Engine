//! Model layouts from mods: overrides of rotary, norm, activation and gating, profiles for unknown architectures, and
//! the tokenizer splitting and chat template they use.

use super::gguf::{Gguf, Value};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::RwLock;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Overrides {
    pub rope: Option<String>,
    pub norm: Option<String>,
    pub act: Option<String>,
    pub residual: Option<String>,
    pub gating: Option<String>,
    pub embed_scale: Option<f32>,
    pub residual_scale: Option<f32>,
    pub logit_scale: Option<f32>,
    pub final_softcap: Option<f32>,
    pub attn_softcap: Option<f32>,
    pub attention_scale: Option<f32>,
    pub expert_scale: Option<f32>,
    pub norm_weights: Option<bool>,
    pub ffn_norm_is_post_attention: Option<bool>,
    pub full_qk_norm: Option<bool>,
    pub gated_query: Option<bool>,
    pub sliding_pattern: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ArchProfile {
    pub name: String,
    pub like: Option<String>,
    pub keys: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, String>,
    pub set: Overrides,
    pub template: Option<String>,
}

#[derive(Default)]
struct Registry {
    archs: Vec<ArchProfile>,
    pretokenizers: BTreeMap<String, String>,
}

static REGISTRY: RwLock<Registry> = RwLock::new(Registry { archs: Vec::new(), pretokenizers: BTreeMap::new() });

pub fn install(archs: Vec<ArchProfile>, pretokenizers: BTreeMap<String, String>) {
    let mut registry = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    registry.archs = archs;
    registry.pretokenizers = pretokenizers;
}

pub fn arch(name: &str) -> Option<ArchProfile> {
    REGISTRY.read().unwrap_or_else(|e| e.into_inner()).archs.iter().find(|p| p.name == name).cloned()
}

pub fn pretokenizer(name: &str) -> Option<String> {
    REGISTRY.read().unwrap_or_else(|e| e.into_inner()).pretokenizers.get(name).cloned()
}

fn rename(name: &str, from: &str, to: &str) -> Option<String> {
    match from.split_once("{n}") {
        None => (name == from).then(|| to.to_string()),
        Some((head, tail)) => {
            let middle = name.strip_prefix(head)?.strip_suffix(tail)?;
            (!middle.is_empty() && middle.bytes().all(|b| b.is_ascii_digit())).then(|| to.replace("{n}", middle))
        }
    }
}

pub fn adapt(g: &mut Gguf) {
    let Some(arch) = g.architecture().map(str::to_string) else { return };
    let Some(profile) = self::arch(&arch) else { return };
    for (ours, theirs) in &profile.keys {
        let target = format!("{arch}.{ours}");
        if g.metadata.contains_key(&target) {
            continue;
        }
        let source = if theirs.contains('.') && g.metadata.contains_key(theirs) {
            theirs.clone()
        } else {
            format!("{arch}.{theirs}")
        };
        if let Some(value) = g.metadata.get(&source).cloned() {
            g.metadata.insert(target, value);
        }
    }
    if profile.tensors.is_empty() {
        return;
    }
    for tensor in &mut g.tensors {
        if let Some(next) = profile.tensors.iter().find_map(|(from, to)| rename(&tensor.name, from, to)) {
            tensor.name = next;
        }
    }
}

pub fn template(g: &Gguf) -> Option<super::chat::Template> {
    let chosen = g.architecture().and_then(arch).and_then(|p| p.template).and_then(|name| super::chat::named(&name));
    chosen.or_else(|| g.get("tokenizer.chat_template").and_then(Value::as_str).and_then(super::chat::detect))
}

fn has(g: &Gguf, suffix: &str) -> bool {
    g.tensors.iter().any(|t| {
        t.name.starts_with("blk.")
            && t.name
                .split_once('.')
                .and_then(|(_, rest)| rest.split_once('.'))
                .is_some_and(|(_, name)| name == suffix || name.starts_with(&format!("{suffix}.")))
    })
}

fn layer_has(g: &Gguf, il: usize, name: &str) -> bool {
    let prefix = format!("blk.{il}.{name}.");
    g.tensors.iter().any(|t| t.name.starts_with(&prefix))
}

pub fn infer_family(g: &Gguf) -> Option<&'static str> {
    g.tensor("token_embd.weight")?;
    let moe = has(g, "ffn_gate_inp");
    Some(if has(g, "ssm_g_a") || has(g, "ssm_conv1d_q") {
        if has(g, "attn_res_score") { "kimi-k3" } else { "kimi-linear" }
    } else if has(g, "ssm_ba") {
        "qwen3next"
    } else if has(g, "ssm_beta") && has(g, "ssm_alpha") {
        if moe { "qwen35moe" } else { "qwen35" }
    } else if has(g, "shortconv.in_proj") {
        if moe { "lfm2moe" } else { "lfm2" }
    } else if has(g, "ssm_in") && has(g, "ssm_d") {
        let blocks = g.block_count().unwrap_or(0) as usize;
        let mixed = (0..blocks).any(|il| layer_has(g, il, "ssm_in") && layer_has(g, il, "attn_output"));
        let bare = (0..blocks).any(|il| {
            layer_has(g, il, "ssm_in") && !layer_has(g, il, "ffn_down") && !layer_has(g, il, "ffn_down_exps")
        });
        if mixed {
            "falcon-h1"
        } else if !has(g, "attn_output") {
            "mamba2"
        } else if bare {
            if moe { "nemotron_h_moe" } else { "nemotron_h" }
        } else {
            "granitehybrid"
        }
    } else if has(g, "attn_kv_a_mqa") {
        "deepseek2"
    } else if has(g, "attn_sinks") {
        "gpt-oss"
    } else if g.tensor("per_layer_model_proj.weight").is_some() {
        "gemma4"
    } else if has(g, "attn_norm") && has(g, "post_attention_norm") && has(g, "post_ffw_norm") {
        if has(g, "attn_q_norm") { "gemma3" } else { "gemma2" }
    } else if !has(g, "attn_norm") && has(g, "post_attention_norm") {
        if moe { "olmoe" } else { "olmo2" }
    } else if moe {
        if has(g, "exp_probs_b") {
            "dots1"
        } else if has(g, "attn_q_norm") {
            "qwen3moe"
        } else {
            "qwen2moe"
        }
    } else if has(g, "attn_norm.bias") || g.tensor("output_norm.bias").is_some() {
        if has(g, "ffn_gate") { "stablelm" } else { "starcoder2" }
    } else if !has(g, "ffn_norm") && !has(g, "post_attention_norm") {
        "command-r"
    } else if has(g, "attn_q_norm") {
        "qwen3"
    } else if has(g, "attn_q.bias") || has(g, "attn_qkv.bias") {
        "qwen2"
    } else {
        "llama"
    })
}

pub fn structural(g: &Gguf) -> Overrides {
    let mut out = Overrides::default();
    if has(g, "attn_norm.bias") {
        out.norm = Some("layer".into());
    }
    if has(g, "exp_probs_b") && g.arch_key("expert_gating_func").is_none() {
        out.gating = Some("sigmoid".into());
    }
    if !has(g, "ffn_norm") && has(g, "post_attention_norm") && has(g, "attn_norm") && !has(g, "post_ffw_norm") {
        out.ffn_norm_is_post_attention = Some(true);
    }
    if has(g, "attn_gate") {
        out.gated_query = Some(true);
    }
    let width = g.embedding_length().unwrap_or(0);
    if width > 0 && g.tensor("blk.0.attn_q_norm.weight").is_some_and(|t| t.dimensions.first().copied() == Some(width)) {
        out.full_qk_norm = Some(true);
    }
    if let Some(kind) = g.arch_key("rope.kind").and_then(Value::as_str) {
        out.rope = Some(kind.to_string());
    }
    out
}

pub fn guess_pretokenizer(name: &str, tokens: &[String]) -> &'static str {
    let lower = name.to_ascii_lowercase();
    for (prefix, known) in [
        ("qwen3.5", "qwen35"),
        ("qwen35", "qwen35"),
        ("qwen", "qwen2"),
        ("llama", "llama3"),
        ("falcon", "llama3"),
        ("deepseek", "deepseek-v3"),
        ("glm", "glm4"),
        ("gemma", "gemma4"),
        ("gpt", "gpt-4o"),
        ("minimax", "gpt-4o"),
        ("kimi", "gpt-4o"),
        ("tekken", "tekken"),
        ("mistral", "tekken"),
    ] {
        if lower.starts_with(prefix) {
            return known;
        }
    }
    let digits = |n: usize| tokens.iter().any(|t| t.len() == n && t.bytes().all(|b| b.is_ascii_digit()));
    if digits(3) && !digits(4) {
        "llama3"
    } else if !digits(2) {
        "qwen2"
    } else {
        "default"
    }
}
