//! Architecture recipes: norms, activations, gating, rotary kinds, residual styles and context extension, described per
//! architecture so `generic.rs` can run it.

use super::extend::{self, Overrides};
use super::gguf::{Gguf, Value};
use anyhow::{Result, bail, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    Rms,
    Layer,
    /// RMS norm over this many equal groups of the channels (K2 Horizon).
    GroupRms(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    Gelu,
    Relu,
    ReluSquared,
    SwigluOai,
    Situ,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gating {
    Softmax,
    Sigmoid,
    SoftmaxWeight,
    SqrtSoftplus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    None,
    Pairs,
    Halves,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residual {
    Sequential,
    Parallel,
}

/// The ramp a file declares for itself (GGUF `rope.scaling.type = yarn`), reproduced by Reach up to the length it
/// declares; Reach stretches past it.
pub use cascade_reach::Declared;

/// Reach, Cascade's position system (rotary angles, declared scaling and reading past the trained length), lives in
/// its own separate crate (`reach/`); the engine has no rotary code of its own.
pub use cascade_reach::Reach;

/// Qwen4-exp's n-gram embeddings: each token and the n-grams ending at it hash into rows of one table, which a
/// gated, dilated causal conv folds into the hyper-connection streams before the listed layers.
#[derive(Debug, Clone, PartialEq)]
pub struct NgramSpec {
    pub layers: Vec<usize>,
    pub ngram: usize,
    pub per_gram: usize,
    pub kernel: usize,
    pub eos: u32,
    pub image: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

/// Hyper-connections: parallel residual streams mixed by learned weights (Hunyuan V4, DeepSeek V4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperSpec {
    pub count: usize,
    pub eps: f32,
    /// Scale on the write-back weights (`hyper_connection.magnitude`; DeepSeek V4 fixes 2).
    pub magnitude: f32,
    /// Added to the write-back weights (Hunyuan V4) or not (DeepSeek V4).
    pub post_eps: f32,
    /// Sinkhorn iterations for the stream-to-stream residual mix; 0 keeps each stream's own residual.
    pub sinkhorn: usize,
}

/// DeepSeek V4's attention: a sliding window over raw keys plus compressed blocks of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Dsv4Spec {
    /// Per layer: 0 (window only), 4 (overlapping blocks picked by the lightning indexer) or 128 (all blocks).
    pub ratios: Vec<usize>,
    pub compress_base: f32,
    pub out_groups: usize,
    pub out_rank: usize,
    pub window: usize,
    /// Leading layers route by a token-to-expert table instead of scores.
    pub hash_layers: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub top_k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerPlan {
    pub heads: usize,
    pub heads_kv: usize,
    pub head_k: usize,
    pub head_v: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub freq_scale: f32,
    pub sliding: Option<usize>,
    pub swa: bool,
    pub scale: f32,
    pub kv_source: usize,
    pub feed_forward: usize,
    pub leading_dense: bool,
    pub rope_factors: bool,
    pub recurrent: bool,
    pub chunked: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    pub conv: usize,
    pub inner: usize,
    pub head_k: usize,
    pub heads_v: usize,
    pub heads_k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Kda {
    pub head_dim: usize,
    pub heads: usize,
    pub conv: usize,
    pub lower_bound: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mamba {
    pub conv: usize,
    pub inner: usize,
    pub state: usize,
    pub heads: usize,
    pub groups: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mla {
    pub q_rank: usize,
    pub kv_rank: usize,
    pub head_k: usize,
    pub head_v: usize,
    pub rope_dims: usize,
}

/// RWKV's settings: version 6 or 7, the WKV head size, whether the feed-forward is the Qwen hybrids' SwiGLU,
/// halving the stream every so many layers (RWKV 6), and grouped key/value heads (RWKV6-Qwen2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RwkvSpec {
    pub version: u8,
    pub head_size: usize,
    pub hybrid: bool,
    pub rescale_every: usize,
    pub heads_kv: usize,
}

/// Inkling 2's settings (llama.cpp's inkling2 and inkling2_loop): the physical layers, the looped core
/// [start, end) run `passes` times, the controllers' rank, the attention-residual block, the sliding window and
/// relative-bias extent, the clips, the log-scaled positions and the short-convolution length.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingSpec {
    pub phys: usize,
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub block: usize,
    pub window: usize,
    pub extent: usize,
    pub rel: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor: f32,
    pub alpha: f32,
    pub conv: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionSpec {
    pub mask: u32,
    pub shift_logits: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    pub arch: String,
    pub name: String,
    pub origin: &'static str,
    pub norm: Norm,
    pub eps: f32,
    pub head_norm: Norm,
    pub act: Act,
    pub rope_kind: RopeKind,
    pub residual: Residual,
    pub embed_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub final_softcap: f32,
    pub attn_softcap: f32,
    pub attn_factor: f32,
    pub declared: Option<Declared>,
    pub reach: Option<Reach>,
    pub gating: Gating,
    pub norm_weights: bool,
    pub expert_scale: f32,
    pub groups: usize,
    pub group_used: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub per_layer_width: usize,
    pub gemma4: bool,
    pub mla: Option<Mla>,
    pub long_factors: bool,
    /// The graph divides rotary frequencies by `rope_freqs` / `rope_factors_*` (llama.cpp's `get_rope_factors` users).
    pub rope_factor_tensors: bool,
    pub ffn_norm_is_post_attention: bool,
    pub full_qk_norm: bool,
    pub attn_temp: Option<(f32, f32, f32)>,
    pub delta: Option<Delta>,
    pub kda: Option<Kda>,
    pub gated_query: bool,
    pub situ: (f32, f32),
    pub attn_res_block: usize,
    pub mamba: Option<Mamba>,
    pub shortconv: usize,
    pub single_op: bool,
    pub qk_rms: bool,
    pub temp_nope_only: bool,
    pub weight_before_ffn: bool,
    /// ALiBi's maximum bias (Bloom, MPT, Refact, Jais, Baichuan 13B); 0 keeps it off.
    pub alibi: f32,
    /// Clamp of the query, key and value projections (MPT, OLMo, DBRX); 0 keeps it off.
    pub clamp_kqv: f32,
    /// Norms without weights normalize anyway (OLMo's non-parametric layer norm).
    pub bare_norm: bool,
    /// A norm on the token embeddings before the first layer (Bloom).
    pub embed_norm: bool,
    /// `attn_output_norm` is the feed-forward's input norm (DBRX).
    pub attn_out_norm_ffn: bool,
    /// Biases the llama.cpp graph leaves out even when the file has them: dense feed-forward, attention output, logits.
    pub ffn_bias: bool,
    pub out_bias: bool,
    pub output_bias: bool,
    /// The router reads the layer's input rather than the feed-forward norm's output (SmallThinker).
    pub router_from_input: bool,
    /// Queries are multiplied by this before the attention softcap (Grok's attention output multiplier).
    pub query_scale: f32,
    /// Layers with both a dense feed-forward and experts add them and scale the sum (Grok 2's 1/sqrt 2).
    pub dense_moe_scale: Option<f32>,
    /// `attn_output_norm` and `layer_output_norm` are the post-attention and post-feed-forward norms (Grok).
    pub output_norms: bool,
    /// A sigmoid gate from `attn_gate` on the attention input scales the heads before the output projection.
    pub attn_gate: bool,
    /// The attention gate goes through softplus instead of a sigmoid (Laguna).
    pub gate_softplus: bool,
    /// Query/key norms run after the rotary embedding (Talkie, Hunyuan).
    pub qk_norm_after_rope: bool,
    /// Keys are RMS-normalized per head even without weights (Talkie).
    pub k_bare_norm: bool,
    /// Queries are RMS-normalized per head without weights (Domyn Edge).
    pub q_bare_norm: bool,
    /// Every layer adds the normalized embeddings times `layer_output_scale` (Talkie).
    pub embed_skip: bool,
    /// HRM-Text's looped stacks: layers per stack, H cycles and L cycles. Each pass has its own cache slot while
    /// the weights are shared, the low stack in blocks [0, lps) and the high stack in [lps, 2 lps).
    pub hrm: Option<(usize, usize, usize)>,
    /// The routed and shared experts' sum is scaled (Command A MoE's 0.5).
    pub shared_mix_scale: Option<f32>,
    /// Query/key/value biases the graph leaves out (MiMo 2).
    pub qkv_bias: bool,
    /// The attention output is scaled (MiMo 2's `attention.value_scale`).
    pub value_scale: f32,
    /// MiniMax-01's recurrent layers are lightning attention.
    pub lightning: bool,
    /// Residuals carry the scaled norm outputs instead of the stream (MiniMax-01).
    pub normed_residual: bool,
    /// The latent attention's rotary key is RMS-normed with `attn_k_norm` before rotation (dots.llm3).
    pub mla_rope_norm: bool,
    /// Per-layer SwiGLU clamps for the routed and shared experts (Ling 3); 0 leaves a layer unclamped.
    pub swiglu_clamp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    /// The SwiGLU clamp limits the gate before the activation (`ggml_swiglu_clamp`) instead of after it.
    pub clamp_gate_input: bool,
    pub hyper: Option<HyperSpec>,
    /// Attention looks ahead over the whole batch: diffusion language models (Dream, LLaDA, RND1).
    pub bidirectional: bool,
    /// How a diffusion language model generates: its mask token and whether logits predict the next position.
    pub diffusion: Option<DiffusionSpec>,
    pub dsv4: Option<Dsv4Spec>,
    /// Qwen4-exp's hyper-connections (this many streams): each block reads a gated mean of the normed streams
    /// and writes back into every stream through a learned injection weight.
    pub gated_hyper: Option<usize>,
    pub ngram: Option<NgramSpec>,
    /// The post-attention and post-feed-forward norms use their own epsilon (Muse Glimmer's 1e-8).
    pub post_norm_eps: Option<f32>,
    /// Token embeddings are RMS-normalized without weights before the first layer.
    pub embed_rms: bool,
    /// DSA's lightning indexer (DeepSeek V3.2, GLM-5): heads, key width and how many keys each query keeps; 0 when
    /// the model has none.
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_top_k: usize,
    /// How the indexer rotates its heads (NEOX for DeepSeek V3.2, NORM for GLM-5), and per layer whether it runs
    /// its own indexer or reuses the previous indexer layer's choice (GLM-5.2's shared layers).
    pub index_rope: RopeKind,
    pub index_full: Vec<bool>,
    /// Gemma 3n's AltUp stream count; 0 for every other model.
    pub altup: usize,
    pub rwkv: Option<RwkvSpec>,
    pub inkling: Option<InklingSpec>,
    /// Limite's `scale * sigmoid((x + shift) / temperature)` on the logits.
    pub final_sigmoid: Option<[f32; 3]>,
    /// Limite's exclusive self attention: epsilon of the value L2 norm.
    pub xsa_eps: f32,
    /// Limite's dense cross-layer connections: per layer, the earlier layer inputs it mixes (empty for none).
    pub mudd_taps: Vec<Vec<usize>>,
    /// Per-layer clamp of the dense SwiGLU (`ggml_swiglu_clamp`: gate input and up limited); 0 leaves a layer unclamped.
    pub ffn_clamp: Vec<f32>,
    /// Value residual (Ricursive): the value projection reads a learned mix of the layer input and the embeddings.
    pub value_residual: bool,
    /// Muse Spark: each head's attention output gets an unweighted RMS norm before the gate.
    pub head_out_norm: bool,
    /// The attention temperature is `(1 + (pos + offset) / length) ^ scale` instead of the log-floor form (Beam).
    pub attn_temp_pow: bool,
    /// Epsilon of the per-head query/key norms when it differs from the model's (Zonos 3: 1e-6).
    pub head_eps: Option<f32>,
    /// Full attention residuals (Zonos 3): every block reads a softmax-routed mix of the embeddings and all earlier
    /// block outputs.
    pub attn_res_full: bool,
    /// The output gate is a base-2 softplus, `log2(1 + 2^x)` (K2 Horizon).
    pub gate_softplus2: bool,
    /// Value experts (MoVA): how many value projections there are and how many each token mixes.
    pub value_experts: (usize, usize),
    /// Logits past this many are padding (`vocab_size_unpadded`); 0 keeps every output row.
    pub vocab_unpadded: usize,
    /// Chameleon's swin norm: the attention and feed-forward norms move after their blocks.
    pub swin_norm: bool,
    /// Logits forced to the lowest value (Chameleon's image tokens 4..8196 in text generation).
    pub suppress_logits: Option<(usize, usize)>,
    /// Nanbeige's looped stack: the physical layers run this many times (each pass with its own cache), with
    /// the output norm between passes unless `skip_loop_final_norm`.
    pub loops: usize,
    pub loop_norm: bool,
    /// Experts are picked by router logits plus the selection bias, before the gating function (Kolibri).
    pub select_on_logits: bool,
    /// Apertus's per-layer xIELU parameters (alpha_n, alpha_p, beta, eps); empty for every other model.
    pub xielu: Vec<[f32; 4]>,
    /// M-RoPE sections in rotary pairs; text positions are [p, p, p, 0], so the fourth section stays unrotated.
    pub mrope: Option<[usize; 4]>,
    pub layers: Vec<LayerPlan>,
    /// Multi-token prediction blocks after the last layer (`nextn_predict_layers`), which only draft guesses.
    pub nextn: usize,
    /// The GGUF block number of `layers[0]`: 0 for the model itself, the first nextn block for its MTP head.
    pub block_base: usize,
}

fn f32_key(g: &Gguf, key: &str) -> Option<f32> {
    g.arch_key(key).and_then(Value::as_f32)
}

fn u64_key(g: &Gguf, key: &str) -> Option<u64> {
    g.arch_key(key).and_then(|v| v.as_u64().or_else(|| v.as_array().and_then(|a| a.first()).and_then(Value::as_u64)))
}

fn per_layer(g: &Gguf, key: &str, count: usize) -> Option<Vec<usize>> {
    let value = g.arch_key(key)?;
    match value.as_array() {
        Some(items) => {
            let out: Vec<usize> = items.iter().filter_map(Value::as_u64).map(|x| x as usize).collect();
            (out.len() >= count).then(|| out[..count].to_vec())
        }
        None => value.as_u64().map(|x| vec![x as usize; count]),
    }
}

fn per_layer_f32(g: &Gguf, key: &str, count: usize) -> Option<Vec<f32>> {
    let value = g.arch_key(key)?;
    match value.as_array() {
        Some(items) => {
            let out: Vec<f32> = items.iter().filter_map(Value::as_f32).collect();
            (out.len() >= count).then(|| out[..count].to_vec())
        }
        None => value.as_f32().map(|x| vec![x; count]),
    }
}

fn swa_flags(g: &Gguf, count: usize, default_pattern: usize, dense_first: bool) -> Vec<bool> {
    if let Some(items) = g.arch_key("attention.sliding_window_pattern").and_then(Value::as_array) {
        let flags: Vec<bool> =
            items.iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect();
        if flags.len() >= count {
            return flags[..count].to_vec();
        }
    }
    let pattern = u64_key(g, "attention.sliding_window_pattern").map(|x| x as usize).unwrap_or(default_pattern);
    (0..count)
        .map(
            |il| {
                if dense_first { pattern == 0 || il % pattern != 0 } else { pattern == 0 || il % pattern < pattern - 1 }
            },
        )
        .collect()
}

/// A per-layer flag array (bools or 0/1 numbers) with at least `count` entries.
fn bool_list(g: &Gguf, key: &str, count: usize) -> Option<Vec<bool>> {
    let items = g.arch_key(key).and_then(Value::as_array)?;
    (items.len() >= count)
        .then(|| items[..count].iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect())
}

fn mscale(scale: f32, m: f32) -> f32 {
    if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 }
}

/// Architectures whose llama.cpp graph takes its expert gating function from the file.
const GATING_KEY_ARCHS: &[&str] = &[
    "afmoe",
    "muse-spark",
    "beam",
    "k2-horizon",
    "bailingmoe2",
    "bailingmoe3",
    "cohere2moe",
    "deepseek2",
    "deepseek32",
    "deepseek4",
    "dots1",
    "dots3note",
    "exaone-moe",
    "glm-dsa",
    "glm4moe",
    "glm5-next",
    "hy_v3",
    "hy_v4",
    "kimi-k3",
    "kimi-linear",
    "laguna",
    "lfm2",
    "lfm2moe",
    "minimax-m2",
    "minimax-m3",
    "smallthinker",
    "step35",
    "cascade",
    "flint",
    "kolibri1",
];

/// Architectures whose llama.cpp graph applies rotary frequency factor tensors.
const ROPE_FACTOR_ARCHS: &[&str] = &[
    "apertus",
    "arcee",
    "bailingmoe",
    "cogvlm",
    "cohere2",
    "cohere2moe",
    "deci",
    "deepseek",
    "exaone-moe",
    "exaone",
    "exaone4",
    "falcon-h1",
    "gemma4",
    "granitehybrid",
    "granitemoe",
    "granite_swa",
    "granite",
    "hunyuan-moe",
    "hunyuan_vl",
    "hy_v3",
    "llada",
    "llama",
    "llama4",
    "minicpm",
    "minicpm3",
    "mistral3",
    "nanbeige",
    "pangu-embedded",
    "phi3",
    "phimoe",
    "refact",
    "step35",
    "cascade",
];

pub const NATIVE: &[&str] = &["llama", "qwen2", "qwen3", "qwen3moe"];

pub const SUPPORTED: &[&str] = &[
    "llama",
    "mistral3",
    "qwen2",
    "qwen3",
    "qwen2moe",
    "qwen3moe",
    "qwen3vl",
    "qwen3vlmoe",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma4",
    "phi3",
    "granite",
    "granitemoe",
    "olmo2",
    "olmoe",
    "smollm3",
    "exaone",
    "exaone4",
    "cohere2",
    "command-r",
    "starcoder2",
    "stablelm",
    "glm4",
    "openai-moe",
    "gpt-oss",
    "deepseek",
    "deepseek2",
    "internlm2",
    "minicpm",
    "ernie4_5",
    "ernie4_5-moe",
    "seed_oss",
    "arcee",
    "xverse",
    "orion",
    "nemotron",
    "glm4moe",
    "dots1",
    "bailingmoe2",
    "qwen35",
    "qwen35moe",
    "qwen3next",
    "kimi-linear",
    "kimi-k3",
    "llama4",
    "granitehybrid",
    "falcon-h1",
    "nemotron_h",
    "nemotron_h_moe",
    "mamba2",
    "lfm2",
    "lfm2moe",
    "cascade",
    "qwen",
    "qwen2vl",
    "codeshell",
    "plamo",
    "openelm",
    "phi2",
    "falcon",
    "gptneox",
    "gpt2",
    "starcoder",
    "bloom",
    "mpt",
    "jais",
    "refact",
    "baichuan",
    "olmo",
    "dbrx",
    "chatglm",
    "phimoe",
    "arctic",
    "bailingmoe",
    "smallthinker",
    "grok",
    "granite_swa",
    "jais2",
    "muse-glimmer",
    "laguna",
    "spark2_5",
    "talkie",
    "minicpm3",
    "plamo3",
    "hrm_text",
    "cohere2moe",
    "mimo2",
    "mamba",
    "jamba",
    "plamo2",
    "minimax-01",
    "minimax-m3",
    "dots3note",
    "bailingmoe3",
    "hy_v4",
    "dream",
    "llada",
    "llada-moe",
    "rnd1",
    "deepseek4",
    "glm5-next",
    "qwen4exp",
    "maincoder",
    "pangu-embed",
    "pockettts",
    "minimax-m2",
    "bitnet",
    "apertus",
    "exaone-moe",
    "flint",
    "deci",
    "hunyuan_vl",
    "hunyuan-moe",
    "plm",
    "paddleocr",
    "maple",
    "gemma3n",
    "rwkv6",
    "rwkv7",
    "rwkv6qwen2",
    "arwkv7",
    "inkling2",
    "maion-coder",
    "domynedge",
    "limite",
    "ricursive",
    "muse-spark",
    "beam",
    "zonos3",
    "zaya1",
    "k2-horizon",
    "chameleon",
    "cogvlm",
    "nanbeige",
    "kolibri1",
    "afmoe",
    "lfm3",
];

/// llama.cpp architectures that reuse another's graph and hyperparameters under their own name (llama.cpp's
/// `using graph = ...` subclasses); they run as that layout.
pub const ALIASES: &[(&str, &str)] = &[
    ("mistral4", "deepseek2"),
    ("deepseek32", "deepseek2"),
    ("glm-dsa", "deepseek2"),
    ("qwen3tts", "qwen3vl"),
    ("hunyuan-dense", "hunyuan_vl"),
    ("deepseek2ocr", "deepseek2"),
    ("inkling2_loop", "inkling2"),
    ("mistral-large4", "deepseek2"),
];

/// Whether the engine runs a GGUF file of this `general.architecture`, natively, as an alias or through a mod.
pub fn runs_gguf(arch: &str) -> bool {
    SUPPORTED.contains(&arch)
        || ALIASES.iter().any(|(alias, _)| *alias == arch)
        || extend::arch(arch).and_then(|p| p.like).is_some_and(|like| SUPPORTED.contains(&like.as_str()))
}

impl Recipe {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let name = g.architecture().unwrap_or("").to_string();
        let profile = extend::arch(&name);
        let (arch, origin) = if SUPPORTED.contains(&name.as_str()) {
            (name.clone(), "reference")
        } else if let Some((_, base)) = ALIASES.iter().find(|(alias, _)| *alias == name) {
            (base.to_string(), "reference")
        } else if let Some(like) = profile.as_ref().and_then(|p| p.like.clone()) {
            (like, "mod")
        } else {
            match extend::infer_family(g) {
                Some(family) => (family.to_string(), if profile.is_some() { "mod" } else { "inferred" }),
                None => bail!("unsupported model architecture: {name}"),
            }
        };
        ensure!(SUPPORTED.contains(&arch.as_str()), "{name} is mapped to {arch}, which is not a supported layout");
        let nextn = u64_key(g, "nextn_predict_layers").unwrap_or(0) as usize;
        let count = (g.block_count().unwrap_or(0) as usize).saturating_sub(nextn);
        ensure!(count > 0, "model has no block count");
        let embedding = g.embedding_length().unwrap_or(0) as usize;
        ensure!(embedding > 0, "model has no embedding length");
        let heads = per_layer(g, "attention.head_count", count).unwrap_or_else(|| vec![0; count]);
        ensure!(
            heads.iter().any(|h| *h > 0)
                || matches!(arch.as_str(), "mamba2" | "mamba" | "rwkv6" | "rwkv7" | "rwkv6qwen2" | "arwkv7"),
            "model has no head count"
        );
        let heads_kv = per_layer(g, "attention.head_count_kv", count).unwrap_or_else(|| heads.clone());
        let first_heads = heads.iter().copied().find(|h| *h > 0).unwrap_or(1);
        let head_k = u64_key(g, "attention.key_length").map(|x| x as usize).unwrap_or(embedding / first_heads);
        let head_v = u64_key(g, "attention.value_length").map(|x| x as usize).unwrap_or(head_k);
        let head_k_swa = u64_key(g, "attention.key_length_swa").map(|x| x as usize).unwrap_or(head_k);
        let head_v_swa = u64_key(g, "attention.value_length_swa").map(|x| x as usize).unwrap_or(head_v);
        let feed_forward = per_layer(g, "feed_forward_length", count).unwrap_or_else(|| vec![0; count]);
        let rope_dims_full = u64_key(g, "rope.dimension_count").map(|x| x as usize).unwrap_or(head_k);
        let rope_dims_swa = u64_key(g, "rope.dimension_count_swa")
            .map(|x| x as usize)
            .unwrap_or(if head_k_swa != head_k { head_k_swa } else { rope_dims_full });
        let base = f32_key(g, "rope.freq_base").unwrap_or(10000.0);
        let mut base_swa = f32_key(g, "rope.freq_base_swa").unwrap_or(base);
        let scaling = g.arch_key("rope.scaling.type").and_then(Value::as_str).unwrap_or("linear").to_string();
        let factor = f32_key(g, "rope.scaling.factor")
            .or_else(|| f32_key(g, "rope.scale_linear"))
            .filter(|x| *x > 0.0)
            .unwrap_or(1.0);
        let freq_scale = if scaling == "none" { 1.0 } else { 1.0 / factor };
        let mut freq_scale_swa = freq_scale;
        let original =
            u64_key(g, "rope.scaling.original_context_length").or_else(|| g.context_length()).unwrap_or(4096) as f32;
        let mut attn_factor = 1.0f32;
        let mut declared = None;
        let log_mul_raw = f32_key(g, "rope.scaling.yarn_log_multiplier");
        let log_mul = match (arch.as_str(), log_mul_raw) {
            ("deepseek2", Some(x)) => x / 0.1,
            (_, Some(x)) => x,
            _ => 0.0,
        };
        if scaling == "yarn" {
            let ext = f32_key(g, "rope.scaling.yarn_ext_factor").filter(|x| *x >= 0.0).unwrap_or(1.0);
            if ext != 0.0 {
                let factor = 1.0 / freq_scale;
                attn_factor = if log_mul != 0.0 {
                    let m = if arch == "deepseek2" && log_mul != 1.0 { log_mul } else { 1.0 };
                    mscale(factor, m) / mscale(factor, log_mul)
                } else {
                    mscale(factor, 1.0)
                };
                attn_factor *= 1.0 / (1.0 + 0.1 * factor.ln());
            }
            declared = Some(Declared {
                ext_factor: ext,
                beta_fast: f32_key(g, "rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                beta_slow: f32_key(g, "rope.scaling.yarn_beta_slow").unwrap_or(1.0),
                original_context: original,
            });
        }
        attn_factor *= f32_key(g, "rope.scaling.attn_factor").unwrap_or(1.0);
        let eps = f32_key(g, "attention.layer_norm_rms_epsilon")
            .or_else(|| f32_key(g, "attention.layer_norm_epsilon"))
            .unwrap_or(1e-5);
        let window = u64_key(g, "attention.sliding_window").map(|x| x as usize).filter(|x| *x > 0);
        let mut recipe = Recipe {
            arch: arch.clone(),
            name: name.clone(),
            origin,
            norm: Norm::Rms,
            eps,
            head_norm: Norm::Rms,
            act: Act::Silu,
            rope_kind: RopeKind::Halves,
            residual: Residual::Sequential,
            embed_scale: f32_key(g, "embedding_scale").filter(|x| *x != 0.0).unwrap_or(1.0),
            residual_scale: f32_key(g, "residual_scale").filter(|x| *x != 0.0).unwrap_or(1.0),
            logit_scale: 1.0,
            // Only these read the key in llama.cpp; files written with every key present carry a default elsewhere.
            final_softcap: if matches!(arch.as_str(), "gemma2" | "gemma3" | "gemma3n" | "gemma4" | "grok") {
                f32_key(g, "final_logit_softcapping").unwrap_or(0.0)
            } else {
                0.0
            },
            attn_softcap: 0.0,
            attn_factor,
            declared,
            reach: None,
            // Most graphs fix their gating; only these read `expert_gating_func` in llama.cpp.
            gating: match u64_key(g, "expert_gating_func")
                .filter(|_| GATING_KEY_ARCHS.contains(&name.as_str()) || GATING_KEY_ARCHS.contains(&arch.as_str()))
            {
                Some(2) => Gating::Sigmoid,
                Some(3) => Gating::SoftmaxWeight,
                Some(4) => Gating::SqrtSoftplus,
                _ => Gating::Softmax,
            },
            norm_weights: match arch.as_str() {
                "deepseek2" | "glm4moe" | "dots1" | "bailingmoe2" | "kimi-k3" | "nemotron_h_moe" | "exaone-moe"
                | "flint" | "kolibri1" | "afmoe" => {
                    g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false)
                }
                "deepseek" | "olmoe" | "qwen2moe" | "gpt-oss" => false,
                _ => true,
            },
            expert_scale: f32_key(g, "expert_weights_scale").filter(|x| *x != 0.0).unwrap_or(1.0),
            groups: u64_key(g, "expert_group_count").unwrap_or(0) as usize,
            group_used: u64_key(g, "expert_group_used_count").unwrap_or(0) as usize,
            experts: g.expert_count().unwrap_or(0) as usize,
            experts_used: g.expert_used_count().unwrap_or(0) as usize,
            per_layer_width: u64_key(g, "embedding_length_per_layer_input").unwrap_or(0) as usize,
            gemma4: arch == "gemma4",
            mla: None,
            long_factors: (g.context_length().unwrap_or(0) as f32) > original,
            rope_factor_tensors: [name.as_str(), arch.as_str()].iter().any(|a| ROPE_FACTOR_ARCHS.contains(a)),
            full_qk_norm: matches!(arch.as_str(), "olmo2" | "olmoe" | "minimax-m2"),
            ffn_norm_is_post_attention: matches!(arch.as_str(), "seed_oss" | "glm4moe" | "openai-moe" | "gpt-oss"),
            attn_temp: f32_key(g, "attention.temperature_scale").filter(|x| *x != 0.0).map(|scale| {
                let floor = u64_key(g, "attention.temperature_length")
                    .map(|x| x as f32)
                    .filter(|x| *x > 0.0)
                    .unwrap_or(original);
                (scale, floor, 0.0)
            }),
            delta: None,
            kda: None,
            gated_query: false,
            situ: (
                f32_key(g, "activation.situ_beta").unwrap_or(1.0),
                f32_key(g, "activation.situ_linear_beta").unwrap_or(0.0),
            ),
            attn_res_block: u64_key(g, "attn_res.block_size").unwrap_or(0) as usize,
            mamba: None,
            shortconv: 0,
            single_op: false,
            qk_rms: false,
            temp_nope_only: false,
            weight_before_ffn: false,
            alibi: 0.0,
            clamp_kqv: 0.0,
            bare_norm: false,
            embed_norm: false,
            attn_out_norm_ffn: false,
            mrope: None,
            ffn_bias: true,
            out_bias: true,
            output_bias: true,
            router_from_input: false,
            query_scale: 1.0,
            dense_moe_scale: None,
            output_norms: false,
            attn_gate: false,
            gate_softplus: false,
            qk_norm_after_rope: false,
            k_bare_norm: false,
            q_bare_norm: false,
            embed_skip: false,
            hrm: None,
            shared_mix_scale: None,
            qkv_bias: true,
            value_scale: 1.0,
            lightning: false,
            normed_residual: false,
            mla_rope_norm: false,
            swiglu_clamp: Vec::new(),
            swiglu_clamp_shexp: Vec::new(),
            clamp_gate_input: false,
            hyper: None,
            bidirectional: false,
            diffusion: None,
            dsv4: None,
            gated_hyper: None,
            ngram: None,
            post_norm_eps: None,
            embed_rms: false,
            xielu: Vec::new(),
            index_heads: 0,
            index_dim: 0,
            index_top_k: 0,
            index_rope: RopeKind::Halves,
            index_full: Vec::new(),
            altup: 0,
            rwkv: None,
            inkling: None,
            final_sigmoid: None,
            xsa_eps: 1e-6,
            mudd_taps: Vec::new(),
            ffn_clamp: Vec::new(),
            value_residual: false,
            head_out_norm: false,
            attn_temp_pow: false,
            head_eps: None,
            attn_res_full: false,
            gate_softplus2: false,
            value_experts: (0, 0),
            vocab_unpadded: u64_key(g, "vocab_size_unpadded").unwrap_or(0) as usize,
            swin_norm: false,
            suppress_logits: None,
            loops: 1,
            loop_norm: true,
            select_on_logits: false,
            layers: Vec::new(),
            nextn,
            block_base: 0,
        };
        let mut swa = vec![false; count];
        let mut rope_on = vec![true; count];
        // Layers that read another layer's cache instead of keeping their own (Mistral Large 4's KV source map).
        let mut kv_map: Option<Vec<usize>> = None;
        let mut recurrent = vec![false; count];
        let mut scale_override: Option<f32> = f32_key(g, "attention.scale").filter(|x| *x != 0.0);
        let leading_dense = u64_key(g, "leading_dense_block_count").unwrap_or(0) as usize;
        let mut chunk: Option<usize> = None;
        let mut window_override: Option<usize> = None;
        let mut shared_override: Option<usize> = None;
        let mamba = || Mamba {
            conv: u64_key(g, "ssm.conv_kernel").unwrap_or(4) as usize,
            inner: u64_key(g, "ssm.inner_size").unwrap_or(0) as usize,
            state: u64_key(g, "ssm.state_size").unwrap_or(0) as usize,
            heads: u64_key(g, "ssm.time_step_rank").unwrap_or(0) as usize,
            groups: u64_key(g, "ssm.group_count").unwrap_or(1).max(1) as usize,
        };
        match arch.as_str() {
            // Maincoder adds per-head query/key norms, which run whenever the file has them.
            // Deci (Nemotron 51B, Ultra 253B): Llama with per-layer head and feed-forward counts, some of them zero.
            "llama" | "mistral3" | "internlm2" | "xverse" | "arcee" | "exaone" | "maincoder" | "deci" | "chameleon"
            | "cogvlm" | "nanbeige" => {
                recipe.rope_kind =
                    if arch == "exaone" || arch == "cogvlm" { RopeKind::Halves } else { RopeKind::Pairs };
                if arch == "chameleon" {
                    // Chameleon: query/key layer norms with biases, image tokens kept out of text, optional swin norm.
                    recipe.head_norm = Norm::Layer;
                    recipe.swin_norm = g.arch_key("swin_norm").and_then(Value::as_bool).unwrap_or(false);
                    recipe.suppress_logits = Some((4, 8196));
                }
                if arch == "nanbeige" {
                    recipe.loops = u64_key(g, "num_loops").unwrap_or(1).max(1) as usize;
                    recipe.loop_norm = !g.arch_key("skip_loop_final_norm").and_then(Value::as_bool).unwrap_or(false);
                }
                if arch == "arcee" {
                    recipe.act = Act::ReluSquared;
                }
            }
            // BitNet b1.58: norms before the attention output and the down projection (run whenever the file has them).
            "qwen" | "qwen2vl" | "codeshell" | "plamo" | "openelm" | "pockettts" | "bitnet" => {
                recipe.rope_kind = RopeKind::Halves;
                // PocketTTS's language model is CodeShell's block without biases and with llama.cpp's NORM rotation.
                if arch == "pockettts" {
                    recipe.rope_kind = RopeKind::Pairs;
                    recipe.norm = Norm::Layer;
                    recipe.act = Act::Gelu;
                }
                if arch == "codeshell" {
                    recipe.norm = Norm::Layer;
                    recipe.act = Act::Gelu;
                }
                if arch == "plamo" {
                    recipe.residual = Residual::Parallel;
                }
                if arch == "qwen2vl" {
                    recipe.mrope = sections(g);
                    recipe.output_bias = false;
                }
            }
            "phi2" | "falcon" | "gptneox" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.norm = Norm::Layer;
                recipe.head_norm = Norm::Layer;
                recipe.act = Act::Gelu;
                recipe.residual = match arch.as_str() {
                    "gptneox" if !g.arch_key("use_parallel_residual").and_then(Value::as_bool).unwrap_or(true) => {
                        Residual::Sequential
                    }
                    _ => Residual::Parallel,
                };
            }
            "gpt2" | "starcoder" | "bloom" | "mpt" | "jais" => {
                recipe.rope_kind = RopeKind::None;
                recipe.norm = Norm::Layer;
                recipe.head_norm = Norm::Layer;
                recipe.act = if arch == "jais" { Act::Silu } else { Act::Gelu };
                match arch.as_str() {
                    "bloom" => {
                        recipe.alibi = 8.0;
                        recipe.embed_norm = true;
                    }
                    "mpt" => {
                        recipe.alibi = f32_key(g, "attention.max_alibi_bias").unwrap_or(0.0);
                        recipe.clamp_kqv = f32_key(g, "attention.clamp_kqv").unwrap_or(0.0);
                        recipe.full_qk_norm = true;
                    }
                    "jais" => {
                        recipe.alibi = f32_key(g, "attention.max_alibi_bias").unwrap_or(0.0);
                        scale_override = Some(1.0 / head_k as f32);
                    }
                    _ => {}
                }
            }
            "refact" | "baichuan" => {
                // Baichuan 13B (40 layers) uses ALiBi like Refact; the 7B uses rotary pairs.
                recipe.ffn_bias = false;
                recipe.out_bias = false;
                if arch == "refact" || count == 40 {
                    // RWKV: no positions; layer norms with biases (RMS norms in the Qwen hybrids, which have no token
                    // norm), the recurrence in `engine/rwkv.rs`.
                    recipe.rope_kind = RopeKind::None;
                    recipe.alibi = 8.0;
                } else {
                    // PLM: MiniCPM3's latent attention without the query compression or MiniCPM's scales, NORM rotation and
                    // an ungated ReLU² feed-forward.
                    recipe.rope_kind = RopeKind::Pairs;
                }
            }
            "olmo" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.norm = Norm::Layer;
                recipe.bare_norm = true;
                recipe.clamp_kqv = f32_key(g, "attention.clamp_kqv").unwrap_or(0.0);
            }
            "dbrx" => {
                // Multi-head latent attention with MiniCPM's fixed scales (llama.cpp ignores the keys here).
                recipe.rope_kind = RopeKind::Halves;
                recipe.norm = Norm::Layer;
                recipe.clamp_kqv = f32_key(g, "attention.clamp_kqv").unwrap_or(0.0);
                recipe.attn_out_norm_ffn = true;
            }
            "phimoe" => {
                // Attention runs dense: exact while the context fits the sparse attention's selected blocks.
                recipe.rope_kind = RopeKind::Halves;
            }
            "chatglm" => {
                recipe.rope_kind = RopeKind::Pairs;
            }
            "minicpm" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.residual_scale = f32_key(g, "residual_scale").unwrap_or(1.4 / (count as f32).sqrt());
                recipe.embed_scale = f32_key(g, "embedding_scale").unwrap_or(12.0);
                recipe.logit_scale =
                    1.0 / f32_key(g, "logit_scale").filter(|x| *x != 0.0).unwrap_or(256.0 / embedding as f32);
            }
            "granite" | "granitemoe" | "granite_swa" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.logit_scale = 1.0 / f32_key(g, "logit_scale").filter(|x| *x != 0.0).unwrap_or(1.0);
                if arch == "granite_swa" {
                    swa = swa_flags(g, count, 0, false);
                    if let Some(items) =
                        g.arch_key("attention.rope_pattern").and_then(Value::as_array).filter(|a| a.len() >= count)
                    {
                        rope_on = items[..count].iter().map(|v| v.as_u64().unwrap_or(1) != 0).collect();
                    }
                }
            }
            "rwkv6" | "rwkv7" | "rwkv6qwen2" | "arwkv7" => {
                recipe.rope_kind = RopeKind::None;
                let hybrid = arch == "rwkv6qwen2" || arch == "arwkv7";
                recipe.norm = if hybrid { Norm::Rms } else { Norm::Layer };
                recipe.embed_norm = !hybrid;
                recipe.rwkv = Some(RwkvSpec {
                    version: if arch.contains('7') { 7 } else { 6 },
                    head_size: u64_key(g, "wkv.head_size").unwrap_or(64) as usize,
                    hybrid,
                    rescale_every: u64_key(g, "rescale_every_n_layers").unwrap_or(0) as usize,
                    heads_kv: u64_key(g, "attention.head_count_kv").unwrap_or(0) as usize,
                });
            }
            "plm" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.act = Act::ReluSquared;
                recipe.mla = Some(Mla {
                    q_rank: 0,
                    kv_rank: u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize,
                    head_k,
                    head_v,
                    rope_dims: rope_dims_full,
                });
                scale_override = Some(1.0 / (head_k as f32).sqrt());
            }
            "minicpm3" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.mla = Some(Mla {
                    q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                    kv_rank: u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize,
                    head_k,
                    head_v,
                    rope_dims: rope_dims_full,
                });
                scale_override = Some(1.0 / (head_k as f32).sqrt());
                recipe.embed_scale = 12.0;
                recipe.residual_scale = 1.4 / (count as f32).sqrt();
                recipe.logit_scale = 256.0 / embedding as f32;
            }
            "minimax-m3" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = Act::SwigluOai;
                recipe.out_bias = false;
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
            }
            "minimax-01" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.lightning = true;
                recipe.normed_residual = true;
                recipe.out_bias = false;
                recipe.residual_scale = f32_key(g, "residual_scale").unwrap_or(1.0);
                recurrent = match g.arch_key("attention.recurrent_layers").and_then(Value::as_array) {
                    Some(items) if items.len() >= count => items[..count]
                        .iter()
                        .map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))
                        .collect(),
                    _ => {
                        let interval = u64_key(g, "full_attention_interval").unwrap_or(8).max(1) as usize;
                        (0..count).map(|i| (i + 1) % interval != 0).collect()
                    }
                };
            }
            "mimo2" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.qkv_bias = false;
                recipe.out_bias = false;
                recipe.gating = Gating::Sigmoid;
                recipe.value_scale = f32_key(g, "attention.value_scale").filter(|x| *x != 0.0).unwrap_or(1.0);
                swa = swa_flags(g, count, 0, false);
            }
            "cohere2moe" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.residual = Residual::Parallel;
                recipe.norm = if f32_key(g, "attention.layer_norm_rms_epsilon").unwrap_or(0.0) == 0.0 {
                    Norm::Layer
                } else {
                    Norm::Rms
                };
                recipe.head_norm = recipe.norm;
                recipe.logit_scale = f32_key(g, "logit_scale").filter(|x| *x != 0.0).unwrap_or(1.0);
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                if u64_key(g, "expert_gating_func").unwrap_or(0) == 0 {
                    recipe.gating = Gating::Sigmoid;
                }
                recipe.shared_mix_scale = Some(0.5);
                swa = swa_flags(g, count, 4, true);
                rope_on = (0..count).map(|il| swa[il] || il < leading_dense).collect();
            }
            "hrm_text" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.bare_norm = true;
                recipe.attn_gate = true;
                let lps = u64_key(g, "hrm.layers_per_stack").unwrap_or(1).max(1) as usize;
                let h = u64_key(g, "hrm.h_cycles").unwrap_or(1).max(1) as usize;
                let l = u64_key(g, "hrm.l_cycles").unwrap_or(1).max(1) as usize;
                ensure!(lps * h * (l + 1) == count, "HRM block count {count} does not match its stacks");
                recipe.hrm = Some((lps, h, l));
            }
            "plamo3" => {
                recipe.rope_kind = RopeKind::Halves;
                if window.is_some() {
                    swa = swa_flags(g, count, 8, false);
                }
            }
            "talkie" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.bare_norm = true;
                recipe.embed_rms = true;
                recipe.qk_norm_after_rope = true;
                recipe.k_bare_norm = true;
                recipe.embed_skip = true;
                recipe.logit_scale = f32_key(g, "logit_scale").unwrap_or(1.0);
            }
            "spark2_5" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = Act::Gelu;
                recipe.attn_gate = true;
                swa = swa_flags(g, count, 0, false);
            }
            "laguna" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.attn_gate = true;
                recipe.gate_softplus = true;
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                if u64_key(g, "expert_gating_func").unwrap_or(0) == 0 {
                    recipe.gating = Gating::Sigmoid;
                }
                if window.is_some() {
                    swa = swa_flags(g, count, 4, true);
                    freq_scale_swa = 1.0;
                }
            }
            "muse-glimmer" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.attn_gate = true;
                recipe.post_norm_eps = Some(1e-8);
                recipe.embed_rms = true;
                recipe.logit_scale = f32_key(g, "logit_scale").unwrap_or(1.0);
                recipe.final_softcap = f32_key(g, "final_logit_softcapping").unwrap_or(0.0);
                swa = swa_flags(g, count, 4, false);
                rope_on = swa.clone();
            }
            "jais2" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.norm = Norm::Layer;
                recipe.act = Act::ReluSquared;
            }
            // Pangu Embedded is Qwen 2's block with feed-forward biases (kept, as the file carries them).
            "qwen2" | "qwen3" | "qwen3vl" | "stablelm" | "olmo2" | "phi3" | "starcoder2" | "exaone4" | "seed_oss"
            | "dots1" | "bailingmoe2" | "nemotron" | "pangu-embed" | "apertus" | "exaone-moe" | "flint" | "afmoe" => {
                if arch == "afmoe" {
                    // Arcee AFMoE (Trinity): embeddings scaled by the root of the width, a sigmoid gate per output
                    // value, post norms, every fourth layer without rotation (and global when the file has a window),
                    // sigmoid routing unless the file says otherwise.
                    recipe.embed_scale = (embedding as f32).sqrt();
                    recipe.attn_gate = true;
                    rope_on = (0..count).map(|il| (il + 1) % 4 != 0).collect();
                    if window.is_some() {
                        swa = swa_flags(g, count, 4, false);
                    }
                    if u64_key(g, "expert_gating_func").is_none() {
                        recipe.gating = Gating::Sigmoid;
                    }
                }
                if arch == "apertus" {
                    // xIELU on an ungated feed-forward, with parameters per layer.
                    let keys = ["xielu.alpha_n", "xielu.alpha_p", "xielu.beta", "xielu.eps"]
                        .map(|k| per_layer_f32(g, k, count));
                    if let [Some(an), Some(ap), Some(b), Some(e)] = keys {
                        recipe.xielu = (0..count).map(|i| [an[i], ap[i], b[i], e[i]]).collect();
                    }
                }
                recipe.rope_kind = RopeKind::Halves;
                if arch == "stablelm" || arch == "starcoder2" || arch == "nemotron" {
                    recipe.norm = Norm::Layer;
                    recipe.head_norm = Norm::Layer;
                }
                if arch == "starcoder2" {
                    recipe.act = Act::Gelu;
                }
                if arch == "nemotron" {
                    recipe.act = Act::ReluSquared;
                }
                if arch == "olmo2" && window.is_some() {
                    // Sliding layers (every fourth is global by default, window 128) are the only rotated ones.
                    swa = swa_flags(g, count, 4, false);
                }
                if arch == "exaone-moe" {
                    swa = swa_flags(g, count, 4, false);
                    rope_on = swa.clone();
                    if window.is_none() {
                        window_override = Some(128);
                    }
                }
                if arch == "flint" {
                    // dots.llm1's block with attention sinks, sliding layers and rotation each from its own pattern.
                    swa = swa_flags(g, count, 0, false);
                    if let Some(items) = g.arch_key("attention.rope_pattern").and_then(Value::as_array) {
                        let flags: Vec<bool> =
                            items.iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect();
                        if flags.len() >= count {
                            rope_on = flags[..count].to_vec();
                        }
                    }
                }
                if arch == "exaone4" && (window.is_some() || count == 64) {
                    swa = swa_flags(g, count, 4, false);
                    rope_on = swa.clone();
                }
                if arch == "phi3" && window.is_some() {
                    swa = vec![true; count];
                }
            }
            // MiniMax-M2: OLMoE's full-width query/key norms, a partial rotation, sigmoid routing with a bias.
            // Hunyuan MoE and Hunyuan VL/Dense: Qwen 3's blocks with the query/key norms after rotation (Hunyuan MoE
            // always adds its shared expert); Hunyuan VL rotates by sections when the file has them.
            "qwen2moe" | "qwen3moe" | "qwen3vlmoe" | "olmoe" | "minimax-m2" | "hunyuan-moe" | "hunyuan_vl"
            | "maple" | "kolibri1" => {
                recipe.rope_kind = RopeKind::Halves;
                if arch == "kolibri1" {
                    // Kolibri: post-attention and post-feed-forward norms (run when present), rotation on sliding
                    // layers only, experts picked by logits plus bias, and a shared expert beside them.
                    swa = swa_flags(g, count, 0, false);
                    rope_on = swa.clone();
                    recipe.select_on_logits = true;
                    recipe.expert_scale = 1.0;
                }
                if arch == "maple" {
                    // Maple: sliding layers from the pattern are the only rotated ones (with their own base), and
                    // experts clamp the SwiGLU gate input per layer.
                    swa = swa_flags(g, count, 0, false);
                    rope_on = swa.clone();
                    recipe.swiglu_clamp = layer_values(g, "swiglu_clamp_exp", count);
                    recipe.clamp_gate_input = true;
                }
                if arch == "hunyuan-moe" || arch == "hunyuan_vl" {
                    recipe.qk_norm_after_rope = true;
                }
                if arch == "hunyuan_vl" {
                    recipe.mrope = sections(g);
                }
            }
            "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" => {
                recipe.rope_kind = RopeKind::Halves;
                if arch == "qwen4exp" {
                    // The QSA indexer is not run: exact while the context fits the blocks it keeps.
                    recipe.qkv_bias = false;
                    recipe.norm_weights = true;
                    recipe.gated_hyper = Some(u64_key(g, "hyper_connection.count").unwrap_or(4) as usize);
                    let list = |key: &str| {
                        g.arch_key(key)
                            .and_then(Value::as_array)
                            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0)).collect::<Vec<_>>())
                            .unwrap_or_default()
                    };
                    let layers = list("ple.layers");
                    if !layers.is_empty() {
                        let eos = u64_key(g, "ple.eos_token_id").unwrap_or(0) as u32;
                        recipe.ngram = Some(NgramSpec {
                            layers: layers.iter().map(|l| *l as usize).collect(),
                            ngram: u64_key(g, "ple.ngram_size").unwrap_or(0) as usize,
                            per_gram: u64_key(g, "ple.heads_per_ngram").unwrap_or(0) as usize,
                            kernel: u64_key(g, "ple.conv_kernel").unwrap_or(0) as usize,
                            eos,
                            image: u64_key(g, "ple.image_token_id").filter(|t| *t != 0).map_or(eos, |t| t as u32),
                            multipliers: list("ple.layer_multipliers"),
                            offsets: list("ple.head_offsets"),
                            sizes: list("ple.head_vocab_sizes"),
                        });
                    }
                }
                recipe.gated_query = true;
                recipe.ffn_norm_is_post_attention = true;
                recipe.delta = Some(Delta {
                    conv: u64_key(g, "ssm.conv_kernel").unwrap_or(4) as usize,
                    inner: u64_key(g, "ssm.inner_size").unwrap_or(0) as usize,
                    head_k: u64_key(g, "ssm.state_size").unwrap_or(0) as usize,
                    heads_v: u64_key(g, "ssm.time_step_rank").unwrap_or(0) as usize,
                    heads_k: u64_key(g, "ssm.group_count").unwrap_or(0) as usize,
                });
                recurrent = match g.arch_key("attention.recurrent_layers").and_then(Value::as_array) {
                    Some(items) if items.len() >= count => items[..count]
                        .iter()
                        .map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))
                        .collect(),
                    _ => {
                        let interval = u64_key(g, "full_attention_interval").unwrap_or(4).max(1) as usize;
                        (0..count).map(|i| (i + 1) % interval != 0).collect()
                    }
                };
            }
            "kimi-linear" | "kimi-k3" | "glm5-next" => {
                recipe.rope_kind = RopeKind::None;
                if arch == "kimi-k3" {
                    recipe.act = Act::Situ;
                }
                if arch == "glm5-next" {
                    // GLM-5-Next adds DeepSeek V4's Sinkhorn hyper-connections and clamped experts. Its k-pool
                    // indexer is not run: exact while the context fits the tokens it keeps.
                    recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                    recipe.swiglu_clamp = layer_values(g, "swiglu_clamp_exp", count);
                    recipe.swiglu_clamp_shexp = match layer_values(g, "swiglu_clamp_shexp", count) {
                        c if c.is_empty() => recipe.swiglu_clamp.clone(),
                        c => c,
                    };
                    recipe.hyper = Some(HyperSpec {
                        count: u64_key(g, "hyper_connection.count").unwrap_or(4) as usize,
                        eps: f32_key(g, "hyper_connection.epsilon").unwrap_or(1e-6),
                        magnitude: 2.0,
                        post_eps: 0.0,
                        sinkhorn: u64_key(g, "hyper_connection.sinkhorn_iterations").unwrap_or(1).max(1) as usize,
                    });
                }
                let head_k_mla = u64_key(g, "attention.key_length_mla").map(|x| x as usize).unwrap_or(head_k);
                recipe.mla = Some(Mla {
                    q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                    kv_rank: u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize,
                    head_k: head_k_mla,
                    head_v: u64_key(g, "attention.value_length_mla").map(|x| x as usize).unwrap_or(head_v),
                    rope_dims: rope_dims_full,
                });
                scale_override = Some(1.0 / (head_k_mla as f32).sqrt());
                recipe.kda = Some(Kda {
                    head_dim: u64_key(g, "kda.head_dim").unwrap_or(128) as usize,
                    heads: first_heads,
                    conv: u64_key(g, "ssm.conv_kernel").unwrap_or(4) as usize,
                    lower_bound: f32_key(g, "kda.gate_lower_bound").filter(|x| x.is_finite()),
                });
                recurrent = heads_kv.iter().map(|h| *h == 0).collect();
            }
            "deepseek4" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                recipe.gating = Gating::SqrtSoftplus;
                recipe.swiglu_clamp = layer_values(g, "swiglu_clamp_exp", count);
                recipe.swiglu_clamp_shexp = match layer_values(g, "swiglu_clamp_shexp", count) {
                    c if c.is_empty() => recipe.swiglu_clamp.clone(),
                    c => c,
                };
                recipe.clamp_gate_input = true;
                recipe.hyper = Some(HyperSpec {
                    count: u64_key(g, "hyper_connection.count").unwrap_or(4) as usize,
                    eps: f32_key(g, "hyper_connection.epsilon").unwrap_or(1e-6),
                    magnitude: 2.0,
                    post_eps: 0.0,
                    sinkhorn: u64_key(g, "hyper_connection.sinkhorn_iterations").unwrap_or(1).max(1) as usize,
                });
                let ratios = g
                    .arch_key("attention.compress_ratios")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect::<Vec<_>>())
                    .unwrap_or_default();
                ensure!(ratios.len() >= count, "DeepSeek V4 compress_ratios is shorter than block_count");
                ensure!(
                    ratios.iter().all(|r| matches!(r, 0 | 4 | 128)),
                    "DeepSeek V4 compression ratios must be 0, 4 or 128"
                );
                recipe.dsv4 = Some(Dsv4Spec {
                    ratios: ratios[..count].to_vec(),
                    compress_base: f32_key(g, "attention.compress_rope_freq_base").unwrap_or(base),
                    out_groups: u64_key(g, "attention.output_group_count").unwrap_or(1).max(1) as usize,
                    out_rank: u64_key(g, "attention.output_lora_rank").unwrap_or(0) as usize,
                    window: window.unwrap_or(usize::MAX),
                    hash_layers: u64_key(g, "hash_layer_count").unwrap_or(0) as usize,
                    indexer_heads: u64_key(g, "attention.indexer.head_count").unwrap_or(0) as usize,
                    indexer_dim: u64_key(g, "attention.indexer.key_length").unwrap_or(0) as usize,
                    top_k: u64_key(g, "attention.indexer.top_k").unwrap_or(u64::MAX) as usize,
                });
            }
            "dream" | "llada" | "llada-moe" | "rnd1" => {
                // Diffusion language models: every position of a batch sees the whole batch.
                recipe.rope_kind = if arch == "llada" { RopeKind::Pairs } else { RopeKind::Halves };
                recipe.bidirectional = true;
                // llama.cpp reads `diffusion.shift_logits` and assumes shifted logits when a file does not say.
                let shift_logits = g.get("diffusion.shift_logits").and_then(|v| v.as_bool()).unwrap_or(true);
                if let Some(mask) = g.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()) {
                    recipe.diffusion = Some(DiffusionSpec { mask: mask as u32, shift_logits });
                }
                if arch == "llada" || arch == "llada-moe" {
                    recipe.out_bias = false;
                }
                if arch == "llada" {
                    recipe.ffn_bias = false;
                }
                if arch == "dream" {
                    recipe.output_bias = false;
                }
                if arch == "llada-moe" {
                    recipe.norm_weights = false;
                }
            }
            "hy_v4" => {
                // Latent attention with sinks and gates inside hyper-connections. The sparse indexer is not run:
                // exact while the context fits the tokens it keeps.
                recipe.rope_kind = RopeKind::Pairs;
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                let head_k_mla = u64_key(g, "attention.key_length_mla").map(|x| x as usize).unwrap_or(head_k);
                recipe.mla = Some(Mla {
                    q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                    kv_rank: u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize,
                    head_k: head_k_mla,
                    head_v: u64_key(g, "attention.value_length_mla").map(|x| x as usize).unwrap_or(head_v),
                    rope_dims: rope_dims_full,
                });
                scale_override = Some(1.0 / (head_k_mla as f32).sqrt());
                recipe.swiglu_clamp = layer_values(g, "swiglu_clamp_exp", count);
                recipe.clamp_gate_input = true;
                recipe.hyper = Some(HyperSpec {
                    count: u64_key(g, "hyper_connection.count").unwrap_or(4) as usize,
                    eps: f32_key(g, "hyper_connection.epsilon").unwrap_or(1e-6),
                    magnitude: f32_key(g, "hyper_connection.magnitude").unwrap_or(1.0),
                    post_eps: f32_key(g, "hyper_connection.epsilon").unwrap_or(1e-6),
                    sinkhorn: 0,
                });
            }
            "bailingmoe3" => {
                // Kimi-style hybrid: delta-rule linear layers and latent attention with per-head gates.
                recipe.rope_kind = if sections(g).is_some() { RopeKind::Halves } else { RopeKind::Pairs };
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                let head_k_mla = u64_key(g, "attention.key_length_mla").map(|x| x as usize).unwrap_or(head_k);
                recipe.mla = Some(Mla {
                    q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                    kv_rank: u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize,
                    head_k: head_k_mla,
                    head_v: u64_key(g, "attention.value_length_mla").map(|x| x as usize).unwrap_or(head_v),
                    rope_dims: rope_dims_full,
                });
                scale_override = Some(1.0 / (head_k_mla as f32).sqrt());
                recipe.kda = Some(Kda {
                    head_dim: u64_key(g, "kda.head_dim").unwrap_or(128) as usize,
                    heads: first_heads,
                    conv: u64_key(g, "ssm.conv_kernel").unwrap_or(4) as usize,
                    lower_bound: f32_key(g, "kda.gate_lower_bound").filter(|x| x.is_finite()),
                });
                recurrent = heads_kv.iter().map(|h| *h == 0).collect();
                recipe.swiglu_clamp = layer_values(g, "swiglu_clamp_exp", count);
                recipe.swiglu_clamp_shexp = match layer_values(g, "swiglu_clamp_shexp", count) {
                    c if c.is_empty() => recipe.swiglu_clamp.clone(),
                    c => c,
                };
            }
            "arctic" | "bailingmoe" => {
                recipe.rope_kind = RopeKind::Pairs;
                if arch == "bailingmoe" {
                    scale_override = Some(1.0 / (rope_dims_full as f32).sqrt());
                    recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                }
            }
            "smallthinker" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = Act::Relu;
                recipe.router_from_input = true;
                if window.is_some() {
                    swa = swa_flags(g, count, 4, true);
                    window_override = Some(4096);
                    for (il, slot) in rope_on.iter_mut().enumerate() {
                        *slot = il % 4 != 0;
                    }
                }
            }
            "grok" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = Act::Gelu;
                recipe.output_norms = true;
                recipe.embed_scale = f32_key(g, "embedding_scale").filter(|x| *x != 0.0).unwrap_or(78.383_67);
                recipe.logit_scale = f32_key(g, "logit_scale").filter(|x| *x != 0.0).unwrap_or(0.577_350_26);
                recipe.query_scale = f32_key(g, "attention.output_scale").filter(|x| *x != 0.0).unwrap_or(0.088_388_35);
                recipe.attn_softcap = f32_key(g, "attn_logit_softcapping").unwrap_or(30.0);
                recipe.dense_moe_scale = Some(std::f32::consts::FRAC_1_SQRT_2);
                scale_override = Some(1.0);
            }
            "smollm3" => {
                recipe.rope_kind = RopeKind::Pairs;
                for (il, slot) in rope_on.iter_mut().enumerate() {
                    *slot = (il + 1) % 4 != 0;
                }
            }
            "gemma" | "gemma2" | "gemma3" | "gemma4" | "gemma3n" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = Act::Gelu;
                recipe.embed_scale = (embedding as f32).sqrt();
                match arch.as_str() {
                    "gemma3n" => {
                        // Gemma 3n: four AltUp streams, per-layer inputs 256 wide, sliding layers four in five, an
                        // attention scale of 1, and layers from the twentieth on reading earlier layers' caches.
                        recipe.altup = 4;
                        if recipe.per_layer_width == 0 {
                            recipe.per_layer_width = 256;
                        }
                        swa = swa_flags(g, count, 5, false);
                        scale_override = Some(1.0);
                        shared_override = Some(count.saturating_sub(20));
                    }
                    "gemma" => scale_override = Some(1.0 / (head_k as f32).sqrt()),
                    "gemma2" => {
                        swa = swa_flags(g, count, 2, false);
                        recipe.attn_softcap = f32_key(g, "attn_logit_softcapping").unwrap_or(50.0);
                        if recipe.final_softcap == 0.0 {
                            recipe.final_softcap = 30.0;
                        }
                        let big = count == 46;
                        scale_override = Some(if big {
                            1.0 / ((embedding / first_heads) as f32).sqrt()
                        } else {
                            1.0 / (head_k as f32).sqrt()
                        });
                    }
                    "gemma3" => {
                        if window.is_some() {
                            swa = swa_flags(g, count, 6, false);
                        }
                        let big = count == 62;
                        scale_override = Some(if big {
                            1.0 / ((embedding / first_heads) as f32).sqrt()
                        } else {
                            1.0 / (head_k as f32).sqrt()
                        });
                        if f32_key(g, "rope.freq_base_swa").is_none() {
                            base_swa = 10000.0;
                        }
                        freq_scale_swa = 1.0;
                    }
                    _ => {
                        swa = swa_flags(g, count, 6, false);
                        scale_override = Some(1.0);
                        if f32_key(g, "rope.freq_base_swa").is_none() {
                            base_swa = 10000.0;
                        }
                        freq_scale_swa = 1.0;
                    }
                }
            }
            "cohere2" | "command-r" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.norm = Norm::Layer;
                recipe.head_norm = Norm::Layer;
                recipe.residual = Residual::Parallel;
                recipe.logit_scale = f32_key(g, "logit_scale").filter(|x| *x != 0.0).unwrap_or(1.0);
                if arch == "cohere2" {
                    swa = swa_flags(g, count, 4, false);
                    rope_on = swa.clone();
                }
            }
            "glm4" | "glm4moe" => {
                recipe.rope_kind = if arch == "glm4" { RopeKind::Pairs } else { RopeKind::Halves };
                if arch == "glm4moe" && u64_key(g, "expert_gating_func").is_none() {
                    recipe.gating = Gating::Sigmoid;
                }
            }
            "openai-moe" | "gpt-oss" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = Act::SwigluOai;
                recipe.gating = Gating::SoftmaxWeight;
                recipe.norm_weights = false;
                swa = swa_flags(g, count, 2, false);
            }
            "deepseek" | "deepseek2" => {
                // DeepSeek V3.2 (`deepseek32`): the lightning indexer, run whenever the file has its weights.
                if let (Some(heads), Some(dim)) =
                    (u64_key(g, "attention.indexer.head_count"), u64_key(g, "attention.indexer.key_length"))
                {
                    recipe.index_heads = heads as usize;
                    recipe.index_dim = dim as usize;
                    recipe.index_top_k = u64_key(g, "attention.indexer.top_k").unwrap_or(2048) as usize;
                }
                if name == "glm-dsa" {
                    // GLM-5: the indexer rotates NORM-style; GLM-5.2 (a million-token context) runs a full indexer
                    // on layers 0, 1 and every fourth from 2, the others reusing the last choice, unless the file says.
                    recipe.index_rope = RopeKind::Pairs;
                    let pre_5_2 = g.context_length().unwrap_or(0) < 1_048_576;
                    recipe.index_full = (0..count).map(|il| pre_5_2 || il < 2 || (il - 2) % 4 == 0).collect();
                    if let Some(items) = g.arch_key("attention.indexer.types").and_then(Value::as_array) {
                        let flags: Vec<bool> = items.iter().map(|v| v.as_u64().unwrap_or(1) != 0).collect();
                        if flags.len() >= count {
                            recipe.index_full = flags[..count].to_vec();
                        }
                    }
                }
                recipe.rope_kind = RopeKind::Pairs;
                if name == "mistral-large4" {
                    // Per-layer RoPE pattern and KV sharing. Current limit: the lightning indexer is not run, exact while
                    // the context fits its top-k (2048 by default); port it if long contexts must match exactly.
                    recipe.index_top_k = 0;
                    if let Some(f) = bool_list(g, "attention.rope_pattern", count) {
                        rope_on = f;
                    }
                    if let Some(items) = g.arch_key("attention.kv_source_map").and_then(Value::as_array) {
                        let map: Vec<usize> = items
                            .iter()
                            .take(count)
                            .enumerate()
                            .map(|(il, v)| v.as_u64().map_or(il, |x| x as usize))
                            .collect();
                        if map.len() == count && map.iter().enumerate().all(|(il, s)| *s <= il) {
                            kv_map = Some(map);
                        }
                    }
                    recipe.final_softcap = f32_key(g, "final_logit_softcapping").unwrap_or(0.0);
                }
                // DeepSeek-OCR's decoder: plain multi-head attention rotated NEOX-style over the whole head.
                if name == "deepseek2ocr" {
                    recipe.rope_kind = RopeKind::Halves;
                }
                if arch == "deepseek2" && u64_key(g, "expert_gating_func").is_none() {
                    // GLM-5 defaults to sigmoid routing as GLM-4.5 does; DeepSeek V2 to softmax.
                    recipe.gating = if name == "glm-dsa" { Gating::Sigmoid } else { Gating::Softmax };
                }
                if arch == "deepseek2" && g.arch_key("expert_weights_norm").is_none() {
                    recipe.norm_weights = false;
                }
                let kv_rank = u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize;
                if arch == "deepseek2" && kv_rank > 0 && name != "deepseek2ocr" {
                    let head_k_mla = u64_key(g, "attention.key_length_mla").map(|x| x as usize).unwrap_or(head_k);
                    let head_v_mla = u64_key(g, "attention.value_length_mla").map(|x| x as usize).unwrap_or(head_v);
                    recipe.mla = Some(Mla {
                        q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                        kv_rank,
                        head_k: head_k_mla,
                        head_v: head_v_mla,
                        rope_dims: rope_dims_full,
                    });
                    let attn_org = recipe.attn_factor * (1.0 + 0.1 * (1.0 / freq_scale).ln());
                    let m = attn_org * (1.0 + 0.1 * log_mul * (1.0 / freq_scale).ln());
                    scale_override = Some(m * m / (head_k_mla as f32).sqrt());
                }
            }
            "dots3note" => {
                // DeepSeek-style latent attention with a normed rotary key, per-head gates and sliding layers. The
                // sparse indexer is not run: exact while the context fits the tokens it would keep.
                recipe.rope_kind = RopeKind::Pairs;
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                let head_k_mla = u64_key(g, "attention.key_length_mla").map(|x| x as usize).unwrap_or(head_k);
                let kv_rank = u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize;
                ensure!(
                    u64_key(g, "attention.kv_lora_rank_swa").is_none_or(|r| r as usize == kv_rank)
                        && u64_key(g, "attention.key_length_mla_swa").is_none_or(|k| k as usize == head_k_mla),
                    "sliding layers with their own latent geometry are not supported"
                );
                recipe.mla = Some(Mla {
                    q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                    kv_rank,
                    head_k: head_k_mla,
                    head_v: u64_key(g, "attention.value_length_mla").map(|x| x as usize).unwrap_or(head_v),
                    rope_dims: rope_dims_full,
                });
                recipe.mla_rope_norm = true;
                scale_override = Some(1.0 / (head_k_mla as f32).sqrt());
                swa = swa_flags(g, count, 0, false);
            }
            "ernie4_5" | "ernie4_5-moe" | "paddleocr" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.out_bias = false;
                recipe.ffn_bias = false;
                // PaddleOCR-VL's language model: ERNIE 4.5 with rotation by sections and an attention output bias.
                if arch == "paddleocr" {
                    recipe.rope_kind = RopeKind::Halves;
                    recipe.mrope = sections(g);
                    recipe.out_bias = true;
                }
            }
            "orion" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.norm = Norm::Layer;
            }
            "llama4" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.gating = Gating::Sigmoid;
                recipe.norm_weights = false;
                recipe.weight_before_ffn = true;
                recipe.qk_rms = recipe.experts != 128;
                if g.arch_key("attention.sliding_window").is_some() && window.is_none() {
                    for (il, slot) in rope_on.iter_mut().enumerate() {
                        *slot = (il + 1) % count != 0;
                    }
                } else {
                    chunk = Some(8192);
                    recipe.attn_temp = Some((0.1, 8192.0, 1.0));
                    recipe.temp_nope_only = true;
                    swa = swa_flags(g, count, 4, false);
                    for (il, slot) in rope_on.iter_mut().enumerate() {
                        *slot = (il + 1) % 4 != 0;
                    }
                    base_swa = f32_key(g, "rope.freq_base_swa").unwrap_or(base);
                    freq_scale_swa = freq_scale;
                }
            }
            "granitehybrid" => {
                recipe.rope_kind = RopeKind::Pairs;
                recipe.logit_scale = 1.0 / f32_key(g, "logit_scale").filter(|x| *x != 0.0).unwrap_or(1.0);
                let rope = g.arch_key("rope.scaling.finetuned").and_then(Value::as_bool).unwrap_or(true);
                rope_on = vec![rope; count];
                recipe.mamba = Some(mamba());
                recurrent = heads_kv.iter().map(|h| *h == 0).collect();
            }
            "falcon-h1" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.out_bias = false;
                recipe.mamba = Some(mamba());
            }
            "mamba" => {
                recipe.rope_kind = RopeKind::None;
                recipe.single_op = true;
                recipe.mamba = Some(mamba());
                recurrent = vec![true; count];
            }
            "plamo2" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.mamba = Some(mamba());
                recurrent = heads_kv.iter().map(|h| *h == 0).collect();
            }
            "jamba" => {
                recipe.rope_kind = RopeKind::None;
                recipe.mamba = Some(mamba());
                recurrent = heads_kv.iter().map(|h| *h == 0).collect();
            }
            "nemotron_h" | "nemotron_h_moe" | "mamba2" => {
                recipe.rope_kind = RopeKind::None;
                recipe.act = Act::ReluSquared;
                recipe.single_op = true;
                recipe.mamba = Some(mamba());
                recurrent = if arch == "mamba2" {
                    vec![true; count]
                } else {
                    heads_kv.iter().zip(&feed_forward).map(|(h, f)| *h == 0 && *f == 0).collect()
                };
            }
            "lfm2" | "lfm2moe" | "lfm3" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.shortconv = u64_key(g, "shortconv.l_cache").unwrap_or(3) as usize;
                recurrent = heads_kv.iter().map(|h| *h == 0).collect();
                if arch == "lfm3" {
                    // LFM3: a sigmoid gate per head on attention, sliding layers from the pattern, optional post norms.
                    recipe.attn_gate = true;
                    swa = swa_flags(g, count, 0, false).iter().zip(&recurrent).map(|(s, r)| *s && !r).collect();
                } else if window.is_some() {
                    swa = recurrent.iter().map(|r| !r).collect();
                }
            }
            "domynedge" => {
                swa = swa_flags(g, count, 0, false);
                if let Some(f) = bool_list(g, "attention.rope_pattern", count) {
                    rope_on = f;
                }
                recipe.q_bare_norm = true;
            }
            "limite" => {
                // Unweighted norms, Q/K RMS norm, RoPE only on the sliding layers (with the global base).
                recipe.rope_kind = RopeKind::Pairs;
                recipe.bare_norm = true;
                recipe.embed_rms = true;
                recipe.q_bare_norm = true;
                recipe.k_bare_norm = true;
                recipe.attn_gate = true;
                swa = swa_flags(g, count, 4, false);
                rope_on = swa.clone();
                base_swa = base;
                freq_scale_swa = freq_scale;
                recipe.xsa_eps = f32_key(g, "attention.xsa_epsilon").unwrap_or(1e-6);
                if let Some(cap) = g.arch_key("final_logit_sigmoid_capping").and_then(Value::as_array) {
                    let v: Vec<f32> = cap.iter().filter_map(Value::as_f32).collect();
                    if v.len() == 3 && v[0] != 0.0 && v[2] != 0.0 {
                        recipe.final_sigmoid = Some([v[0], v[1], v[2]]);
                    }
                }
                let taps = u64_key(g, "mudd.tap_count").unwrap_or(0) as usize;
                if taps > 0 {
                    // A negative first index marks a layer without dense connections.
                    let idx: Vec<Option<usize>> = g
                        .arch_key("mudd.tap_indices")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().map(|v| v.as_u64().map(|x| x as usize)).collect())
                        .unwrap_or_default();
                    recipe.mudd_taps = (0..count)
                        .map(|il| {
                            idx.get(il * taps..(il + 1) * taps)
                                .filter(|t| t.iter().all(Option::is_some))
                                .map(|t| t.iter().flatten().copied().collect())
                                .unwrap_or_default()
                        })
                        .collect();
                }
            }
            "k2-horizon" => {
                // CCA attention and the EDA router run in their own module (zaya1.rs).
                recipe.rope_kind = RopeKind::Halves;
                recipe.attn_gate = true;
                recipe.gate_softplus2 = true;
                recipe.out_bias = true;
                let groups = u64_key(g, "attention.group_norm_groups").unwrap_or(1).max(1) as usize;
                if groups > 1 {
                    recipe.norm = Norm::GroupRms(groups);
                }
                if u64_key(g, "expert_gating_func").unwrap_or(0) == 0 {
                    recipe.gating = Gating::Sigmoid;
                }
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                recipe.value_experts = (
                    u64_key(g, "attention.value_expert_count").unwrap_or(0) as usize,
                    u64_key(g, "attention.value_expert_used_count").unwrap_or(0) as usize,
                );
            }
            "zaya1" => {
                recipe.rope_kind = RopeKind::Halves;
            }
            "zonos3" => {
                // Gated DeltaNet layers between full attention layers, all joined by full attention residuals.
                recipe.rope_kind = RopeKind::Pairs;
                recipe.attn_gate = true;
                recipe.k_bare_norm = true;
                recipe.head_eps = Some(1e-6);
                recipe.embed_rms = true;
                recipe.attn_res_full = true;
                recipe.gating = Gating::SoftmaxWeight;
                recipe.norm_weights = false;
                recipe.delta = Some(Delta {
                    conv: u64_key(g, "ssm.conv_kernel").unwrap_or(4) as usize,
                    inner: u64_key(g, "ssm.inner_size").unwrap_or(0) as usize,
                    head_k: u64_key(g, "ssm.state_size").unwrap_or(0) as usize,
                    heads_v: u64_key(g, "ssm.time_step_rank").unwrap_or(0) as usize,
                    heads_k: u64_key(g, "ssm.group_count").unwrap_or(0) as usize,
                });
                recurrent = match bool_list(g, "attention.recurrent_layers", count) {
                    Some(flags) => flags,
                    None => {
                        let interval = u64_key(g, "full_attention_interval").unwrap_or(4).max(1) as usize;
                        (0..count).map(|i| (i + 1) % interval != 0).collect()
                    }
                };
            }
            "beam" => {
                // Sliding layers rotate; full layers scale their queries by a power-law temperature instead.
                recipe.rope_kind = RopeKind::Halves;
                recipe.attn_gate = true;
                if u64_key(g, "expert_gating_func").unwrap_or(0) == 0 {
                    recipe.gating = Gating::Sigmoid;
                }
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                recipe.final_softcap = f32_key(g, "final_logit_softcapping").unwrap_or(0.0);
                swa = swa_flags(g, count, 0, false);
                rope_on = swa.clone();
                base_swa = f32_key(g, "rope.freq_base_swa").unwrap_or(base);
                freq_scale_swa = freq_scale;
                let scale = f32_key(g, "attention.temperature_scale").filter(|x| *x != 0.0).unwrap_or(0.1);
                let length = u64_key(g, "attention.temperature_length").filter(|x| *x > 0).unwrap_or(2048) as f32;
                recipe.attn_temp = Some((scale, length, 1.0));
                recipe.temp_nope_only = true;
                recipe.attn_temp_pow = true;
            }
            "muse-spark" => {
                // Muse Glimmer's attention with per-head output norms, alpha/beta residuals and a latent MoE.
                recipe.rope_kind = RopeKind::Pairs;
                recipe.attn_gate = true;
                recipe.head_out_norm = true;
                recipe.embed_rms = true;
                recipe.post_norm_eps = f32_key(g, "post_norm_epsilon");
                recipe.logit_scale = f32_key(g, "logit_scale").unwrap_or(1.0);
                recipe.final_softcap = f32_key(g, "final_logit_softcapping").unwrap_or(0.0);
                recipe.norm_weights = g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false);
                swa = swa_flags(g, count, 0, false);
                rope_on = swa.clone();
            }
            "ricursive" => {
                // Gemma-like post norms; sliding layers are the rotated ones (global base unless their own is set).
                recipe.rope_kind = RopeKind::Halves;
                recipe.attn_gate = true;
                recipe.value_residual = true;
                swa = swa_flags(g, count, 5, false);
                rope_on = bool_list(g, "attention.rope_pattern", count).unwrap_or_else(|| swa.clone());
                base_swa = f32_key(g, "rope.freq_base_swa").unwrap_or(base);
                freq_scale_swa = freq_scale;
                recipe.ffn_clamp = layer_values(g, "swiglu_clamp", count);
            }
            "maion-coder" => {
                // Sliding layers rotate, full-attention layers do not; every few layers is a latent MoE.
                swa = swa_flags(g, count, 0, false);
                rope_on = swa.clone();
            }
            "inkling2" => {
                // No RoPE: a learned relative-position bias carries the positions.
                recipe.rope_kind = RopeKind::None;
                recipe.act = Act::Situ;
                recipe.gating = Gating::Sigmoid;
                recipe.norm_weights = true;
                recipe.embed_norm = true;
                recipe.final_softcap = f32_key(g, "final_logit_softcapping").unwrap_or(0.0);
                swa = swa_flags(g, count, 0, false);
                let start = u64_key(g, "loop.core_start").or_else(|| u64_key(g, "loop.start")).unwrap_or(0) as usize;
                let end = u64_key(g, "loop.core_end").or_else(|| u64_key(g, "loop.end")).unwrap_or(0) as usize;
                // Older files count the looped passes in block_count (num_loops); llama.cpp's count the physical layers.
                let (passes, phys) = match (u64_key(g, "num_loops"), u64_key(g, "loop.count")) {
                    (Some(n), _) if end > start => {
                        (n.max(1) as usize, count.saturating_sub((n.max(1) as usize - 1) * (end - start)))
                    }
                    (_, Some(n)) if end > start => (n.max(1) as usize, count),
                    _ => (1, count),
                };
                ensure!(phys > 0 && end <= phys, "inkling2: loop core [{start}, {end}) does not fit {phys} layers");
                recipe.inkling = Some(InklingSpec {
                    phys,
                    start,
                    end,
                    passes,
                    block: recipe.attn_res_block.max(1),
                    window: window.unwrap_or(0),
                    extent: u64_key(g, "attention.relative_extent").unwrap_or(0) as usize,
                    rel: u64_key(g, "attention.relative_length").unwrap_or(0) as usize,
                    qk_clip: f32_key(g, "attention.qk_clip").unwrap_or(f32::INFINITY),
                    rel_clip: f32_key(g, "attention.relative_clip").unwrap_or(f32::INFINITY),
                    floor: u64_key(g, "attention.log_scale_floor").unwrap_or(1) as f32,
                    alpha: f32_key(g, "attention.log_scale_alpha").unwrap_or(0.0),
                    conv: u64_key(g, "shortconv.l_cache").unwrap_or(4) as usize,
                });
                recipe.attn_res_block = 0;
            }
            "cascade" => {
                recipe.rope_kind = RopeKind::Halves;
                recipe.act = match g.arch_key("activation").and_then(Value::as_str).unwrap_or("silu") {
                    "gelu" | "geglu" => Act::Gelu,
                    "relu2" | "relu_squared" => Act::ReluSquared,
                    _ => Act::Silu,
                };
                recipe.shortconv = u64_key(g, "shortconv.l_cache").unwrap_or(0) as usize;
                if recipe.shortconv > 0 {
                    recurrent = heads_kv.iter().map(|h| *h == 0).collect();
                }
                let flags = |key: &str| -> Option<Vec<bool>> {
                    let items = g.arch_key(key).and_then(Value::as_array)?;
                    (items.len() >= count).then(|| {
                        items[..count]
                            .iter()
                            .map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))
                            .collect()
                    })
                };
                if let (Some(_), Some(f)) = (window, flags("attention.sliding_window_pattern")) {
                    swa = f;
                }
                if let Some(f) = flags("rope.layers") {
                    rope_on = f;
                }
                // Cascade's own models can use latent attention in every attention layer (DeepSeek's layout).
                let kv_rank = u64_key(g, "attention.kv_lora_rank").unwrap_or(0) as usize;
                if kv_rank > 0 {
                    recipe.mla = Some(Mla {
                        q_rank: u64_key(g, "attention.q_lora_rank").unwrap_or(0) as usize,
                        kv_rank,
                        head_k,
                        head_v,
                        rope_dims: rope_dims_full,
                    });
                    scale_override = Some(1.0 / (head_k as f32).sqrt());
                }
            }
            other => bail!("unsupported model architecture: {other}"),
        }
        if recipe.gemma4 {
            freq_scale_swa = 1.0;
        }
        let mut changes = Vec::new();
        if origin != "reference" {
            changes.push(extend::structural(g));
        }
        if let Some(profile) = &profile {
            changes.push(profile.set.clone());
        }
        for change in &changes {
            apply(&mut recipe, change, &mut scale_override)?;
            if let Some(pattern) = change.sliding_pattern {
                swa = (0..count).map(|il| pattern > 0 && il % pattern < pattern - 1).collect();
            }
        }
        let shared = shared_override.unwrap_or_else(|| u64_key(g, "attention.shared_kv_layers").unwrap_or(0) as usize);
        let first_shared = count.saturating_sub(shared);
        let mut layers = Vec::with_capacity(count);
        for il in 0..count {
            let is_swa = swa[il];
            let (hk, hv) = if is_swa { (head_k_swa, head_v_swa) } else { (head_k, head_v) };
            let kv_source = match &kv_map {
                Some(map) => map[il],
                None if shared > 0 && il >= first_shared && first_shared >= 2 => {
                    first_shared - if is_swa { 2 } else { 1 }
                }
                None => il,
            };
            layers.push(LayerPlan {
                heads: if heads[il] > 0 { heads[il] } else { first_heads },
                heads_kv: if heads_kv[il] > 0 { heads_kv[il] } else { heads[il].max(1) },
                head_k: hk,
                head_v: hv,
                rope_dims: if !rope_on[il] || recipe.rope_kind == RopeKind::None {
                    0
                } else if is_swa {
                    rope_dims_swa
                } else {
                    rope_dims_full
                }
                .min(hk),
                rope_base: if is_swa { base_swa } else { base },
                freq_scale: if is_swa { freq_scale_swa } else { freq_scale },
                sliding: if is_swa {
                    chunk.or(window_override).or(window).or(if arch == "gemma2" { Some(4096) } else { None })
                } else {
                    None
                },
                chunked: is_swa && chunk.is_some(),
                swa: is_swa,
                scale: scale_override.unwrap_or(1.0 / (hk as f32).sqrt()),
                kv_source,
                feed_forward: feed_forward[il],
                leading_dense: il < leading_dense,
                rope_factors: !recipe.gemma4 || !is_swa,
                recurrent: recurrent[il],
            });
        }
        if recipe.loops > 1 {
            // Each pass over the shared weights gets its own cache slot.
            let phys = layers.len();
            layers =
                (0..recipe.loops * phys).map(|il| LayerPlan { kv_source: il, ..layers[il % phys].clone() }).collect();
        }
        if let Some(spec) = &recipe.inkling {
            // The looped passes share the physical layers; Inkling keeps its own per-pass caches.
            layers.truncate(spec.phys);
        }
        recipe.layers = layers;
        Ok(recipe)
    }
}

/// A per-layer float key, written either once or per layer.
fn layer_values(g: &Gguf, key: &str, count: usize) -> Vec<f32> {
    match g.arch_key(key) {
        Some(v) => match v.as_array() {
            Some(items) => items.iter().map(|x| x.as_f32().unwrap_or(0.0)).collect(),
            None => vec![v.as_f32().unwrap_or(0.0); count],
        },
        None => Vec::new(),
    }
}

/// M-RoPE sections (`rope.dimension_sections`), in rotary pairs.
fn sections(g: &Gguf) -> Option<[usize; 4]> {
    let items = g.arch_key("rope.dimension_sections").and_then(Value::as_array)?;
    let mut out = [0usize; 4];
    for (slot, v) in out.iter_mut().zip(items) {
        *slot = v.as_u64().unwrap_or(0) as usize;
    }
    (out.iter().sum::<usize>() > 0).then_some(out)
}

fn apply(recipe: &mut Recipe, change: &Overrides, scale: &mut Option<f32>) -> Result<()> {
    if let Some(value) = &change.rope {
        recipe.rope_kind = match value.as_str() {
            "none" => RopeKind::None,
            "norm" | "pairs" => RopeKind::Pairs,
            "neox" | "halves" => RopeKind::Halves,
            other => bail!("unknown rope kind {other}"),
        };
    }
    if let Some(value) = &change.norm {
        recipe.norm = match value.as_str() {
            "rms" => Norm::Rms,
            "layer" => Norm::Layer,
            other => bail!("unknown norm {other}"),
        };
        recipe.head_norm = recipe.norm;
    }
    if let Some(value) = &change.act {
        recipe.act = match value.as_str() {
            "silu" | "swiglu" => Act::Silu,
            "gelu" | "geglu" => Act::Gelu,
            "relu" => Act::Relu,
            "relu2" | "relu_squared" => Act::ReluSquared,
            "swiglu_oai" => Act::SwigluOai,
            "situ" => Act::Situ,
            other => bail!("unknown activation {other}"),
        };
    }
    if let Some(value) = &change.residual {
        recipe.residual = match value.as_str() {
            "sequential" => Residual::Sequential,
            "parallel" => Residual::Parallel,
            other => bail!("unknown residual {other}"),
        };
    }
    if let Some(value) = &change.gating {
        recipe.gating = match value.as_str() {
            "softmax" => Gating::Softmax,
            "sigmoid" => Gating::Sigmoid,
            "softmax_weight" => Gating::SoftmaxWeight,
            "sqrt_softplus" => Gating::SqrtSoftplus,
            other => bail!("unknown gating {other}"),
        };
    }
    let finite = |x: Option<f32>| x.filter(|v| v.is_finite());
    if let Some(x) = finite(change.embed_scale) {
        recipe.embed_scale = x;
    }
    if let Some(x) = finite(change.residual_scale) {
        recipe.residual_scale = x;
    }
    if let Some(x) = finite(change.logit_scale) {
        recipe.logit_scale = x;
    }
    if let Some(x) = finite(change.final_softcap) {
        recipe.final_softcap = x;
    }
    if let Some(x) = finite(change.attn_softcap) {
        recipe.attn_softcap = x;
    }
    if let Some(x) = finite(change.expert_scale) {
        recipe.expert_scale = x;
    }
    if let Some(x) = finite(change.attention_scale) {
        *scale = Some(x);
    }
    if let Some(x) = change.norm_weights {
        recipe.norm_weights = x;
    }
    if let Some(x) = change.ffn_norm_is_post_attention {
        recipe.ffn_norm_is_post_attention = x;
    }
    if let Some(x) = change.full_qk_norm {
        recipe.full_qk_norm = x;
    }
    if let Some(x) = change.gated_query {
        recipe.gated_query = x;
    }
    Ok(())
}
