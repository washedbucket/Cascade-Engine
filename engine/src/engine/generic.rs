//! The forward pass of every other architecture, built from its recipe: attention variants, mixtures of experts,
//! recurrent and state-space layers, and the cache each needs.

use super::forward::project;
use super::kvstore::{Precision, Store};
use super::model::{LoadedModel, Tensor, Weights};
use super::quant;
use super::recipe::{Act, Declared, Gating, LayerPlan, Norm, Reach, Recipe, Residual, RopeKind};
use super::simd;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

pub enum Feed<'x> {
    Token(u32),
    Row(&'x [f32]),
}

#[path = "inkling.rs"]
mod inkling;
#[path = "rwkv.rs"]
mod rwkv;
#[path = "zaya1.rs"]
mod zaya1;

struct NormWeights {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

struct Mla<'a> {
    q_a: Option<Tensor<'a>>,
    q_a_norm: Option<Vec<f32>>,
    q_b: Option<Tensor<'a>>,
    q: Option<Tensor<'a>>,
    /// Absent on layers that read another layer's latent cache (Mistral Large 4's KV source map).
    kv_a: Option<Tensor<'a>>,
    kv_a_norm: Option<Vec<f32>>,
    k_b: Option<Tensor<'a>>,
    v_b: Option<Tensor<'a>>,
    kv_b: Option<Tensor<'a>>,
    k_pe_norm: Option<Vec<f32>>,
    /// Scalable softmax (Mistral Large 4): each query head scales by `s * ln(pos + 1) + b`.
    ssmax: Option<(Vec<f32>, Vec<f32>)>,
    /// DeepSeek V3.2 / GLM-5's lightning indexer: each query attends only to the keys it ranks highest.
    indexer: Option<Lightning2<'a>>,
}

/// The DSA lightning indexer's weights: queries from the compressed query, one key per token (layer-normed),
/// and per-head weights from the layer input.
struct Lightning2<'a> {
    q_b: Tensor<'a>,
    k: Tensor<'a>,
    k_norm: NormWeights,
    proj: Tensor<'a>,
}

struct Attention<'a> {
    q: Option<Tensor<'a>>,
    k: Option<Tensor<'a>>,
    v: Option<Tensor<'a>>,
    qkv: Option<Tensor<'a>>,
    output: Tensor<'a>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    qkv_bias: Option<Vec<f32>>,
    output_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_norm_bias: Option<Vec<f32>>,
    k_norm_bias: Option<Vec<f32>>,
    sinks: Option<Vec<f32>>,
    gate: Option<Tensor<'a>>,
    mla: Option<Mla<'a>>,
    /// BitNet's norm on the mixed heads before the output projection.
    sub_norm: Option<NormWeights>,
    /// Limite's sigmoid gate (one per key/value head) on the token's value embedding added to the values.
    ve_gate: Option<Tensor<'a>>,
    /// Limite's exclusive self attention: per head, how much of the token's own value direction is removed.
    xsa: Option<Vec<f32>>,
    /// Ricursive's value residual mix logit.
    vres: Option<f32>,
    /// Bias of the output gate: one per head (Beam) or one per gate element.
    gate_bias: Option<Vec<f32>>,
    /// Value experts (K2 Horizon): router, its selection bias and the stacked value projections.
    v_router: Option<Tensor<'a>>,
    v_router_bias: Option<Vec<f32>>,
    v_experts: Option<Tensor<'a>>,
}

struct DeltaWeights<'a> {
    qkv: Option<Tensor<'a>>,
    grouped: Option<Tensor<'a>>,
    z: Option<Tensor<'a>>,
    beta: Option<Tensor<'a>>,
    alpha: Option<Tensor<'a>>,
    beta_alpha: Option<Tensor<'a>>,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    output: Tensor<'a>,
}

struct KdaWeights<'a> {
    q: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    convs: [Vec<f32>; 3],
    f_a: Tensor<'a>,
    f_b: Option<Tensor<'a>>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    beta: Tensor<'a>,
    g: Option<Tensor<'a>>,
    g_a: Option<Tensor<'a>>,
    g_b: Option<Tensor<'a>>,
    norm: Vec<f32>,
    output: Tensor<'a>,
}

struct MambaWeights<'a> {
    input: Tensor<'a>,
    conv: Vec<f32>,
    conv_bias: Option<Vec<f32>>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    d: Vec<f32>,
    norm: Option<Vec<f32>>,
    output: Tensor<'a>,
    /// Mamba 1's input-dependent B, C and step from `ssm_x` and `ssm_dt` (with Jamba's optional norms on them).
    selective: Option<Selective<'a>>,
}

struct Selective<'a> {
    x_proj: Tensor<'a>,
    dt_proj: Tensor<'a>,
    dt_norm: Option<Vec<f32>>,
    b_norm: Option<Vec<f32>>,
    c_norm: Option<Vec<f32>>,
}

/// MiniMax-01's lightning attention: a decaying key-value state per head instead of a cache.
struct Lightning<'a> {
    qkv: Tensor<'a>,
    gate: Tensor<'a>,
    norm: Vec<f32>,
    output: Tensor<'a>,
    slopes: Vec<f32>,
}

/// Hyper-connection mixing weights: `fn` maps the normalized streams to the mixing logits.
struct Hyper<'a> {
    mix: Tensor<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

/// Qwen4-exp's hyper-connection module: per-stream norm weights, a low-rank gate over the streams and, inside
/// layers, the weights that inject the block's output back into each stream.
struct GatedHyper<'a> {
    norm: Vec<f32>,
    down: Tensor<'a>,
    up: Tensor<'a>,
    inject: Option<Tensor<'a>>,
}

fn gated_hyper<'a>(weights: &'a Weights, prefix: &str) -> Result<Option<GatedHyper<'a>>> {
    let Some(down) = tensor(weights, &format!("{prefix}_down.weight")) else { return Ok(None) };
    Ok(Some(GatedHyper {
        norm: vector(weights, &format!("{prefix}_norm.weight"))?.context("hyper-connection has no norm")?,
        down,
        up: weights.get(&format!("{prefix}_up.weight"))?,
        inject: tensor(weights, &format!("{prefix}_inject.weight")),
    }))
}

struct NgramWeights<'a> {
    key: Tensor<'a>,
    value: Tensor<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

fn hyper<'a>(weights: &'a Weights, prefix: &str) -> Result<Option<Hyper<'a>>> {
    let Some(mix) = tensor(weights, &format!("{prefix}_fn.weight")) else { return Ok(None) };
    Ok(Some(Hyper {
        mix,
        base: vector(weights, &format!("{prefix}_base.weight"))?.context("hyper-connection has no base")?,
        scale: vector(weights, &format!("{prefix}_scale.weight"))?.context("hyper-connection has no scale")?,
    }))
}

/// Gemma 3n's per-layer AltUp and Laurel weights.
struct AltUp<'a> {
    correct_coef: Tensor<'a>,
    correct_scale: Vec<f32>,
    predict_coef: Tensor<'a>,
    router: Tensor<'a>,
    router_norm: NormWeights,
    laurel_l: Tensor<'a>,
    laurel_r: Tensor<'a>,
    laurel_post_norm: NormWeights,
}

struct ShortConv<'a> {
    input: Tensor<'a>,
    conv: Vec<f32>,
    output: Tensor<'a>,
}

#[derive(Default, Clone)]
struct Recur {
    conv: Vec<Vec<f32>>,
    state: Vec<f32>,
    dsv4: Dsv4State,
    /// Qwen4-exp's n-gram layer: the tokens seen so far and its conv's normed input rows.
    ngram_tokens: Vec<u32>,
    ngram_rows: Vec<Vec<f32>>,
}

/// DeepSeek V4's per-layer memory: raw keys, the compressors' per-token rows and their finished blocks.
#[derive(Default, Clone)]
struct Dsv4State {
    raw: Vec<Vec<f32>>,
    rows: Vec<(Vec<f32>, Vec<f32>)>,
    blocks: Vec<Vec<f32>>,
    index_rows: Vec<(Vec<f32>, Vec<f32>)>,
    index_blocks: Vec<Vec<f32>>,
}

/// A block compressor: per-token key and score rows (scores offset by a learned per-slot bias), each finished
/// block reduced dimension by dimension with a softmax over its tokens, then normed and rotated at its start.
/// Overlapping compressors also read the previous block through the first half of each row.
struct Compressor<'a> {
    kv: Tensor<'a>,
    gate: Tensor<'a>,
    ape: Vec<f32>,
    norm: Vec<f32>,
    ratio: usize,
    width: usize,
    overlap: bool,
}

struct Dsv4Weights<'a> {
    q_a: Tensor<'a>,
    q_a_norm: Vec<f32>,
    q_b: Tensor<'a>,
    kv: Tensor<'a>,
    kv_norm: Vec<f32>,
    out_a: Tensor<'a>,
    out_b: Tensor<'a>,
    sinks: Vec<f32>,
    ratio: usize,
    compressor: Option<Compressor<'a>>,
    indexer: Option<(Tensor<'a>, Tensor<'a>, Compressor<'a>)>,
}

struct Dense<'a> {
    gate: Option<Tensor<'a>>,
    up: Tensor<'a>,
    down: Tensor<'a>,
    gate_bias: Option<Vec<f32>>,
    up_bias: Option<Vec<f32>>,
    down_bias: Option<Vec<f32>>,
    fused: bool,
    /// AWQ activation scales (MPT): the activated hidden state is divided by them.
    act_scales: Option<Vec<f32>>,
    /// BitNet's norm on the activated hidden state before the down projection.
    sub_norm: Option<NormWeights>,
    /// Apertus's xIELU activation for this layer: alpha_n, alpha_p, beta, eps.
    xielu: Option<[f32; 4]>,
}

struct Experts<'a> {
    router: Tensor<'a>,
    /// DeepSeek V4's early layers pick experts by token id from this table instead of by score.
    hash: Option<Tensor<'a>>,
    router_bias: Option<Vec<f32>>,
    router_scale: Option<Vec<f32>>,
    probs_bias: Option<Vec<f32>>,
    gate: Option<Tensor<'a>>,
    up: Option<Tensor<'a>>,
    gate_up: Option<Tensor<'a>>,
    down: Tensor<'a>,
    gate_bias: Option<Vec<f32>>,
    up_bias: Option<Vec<f32>>,
    down_bias: Option<Vec<f32>>,
    down_scale: Option<Vec<f32>>,
    gate_scale: Option<Vec<f32>>,
    up_scale: Option<Vec<f32>>,
    width: usize,
    shared: Option<Dense<'a>>,
    shared_gate: Option<Tensor<'a>>,
    routed_down: Option<Tensor<'a>>,
    routed_up: Option<Tensor<'a>>,
    routed_norm: Option<Vec<f32>>,
    /// Muse Spark: weighted RMS norm of the latent expert input, and per-expert output weight-then-norm.
    pre_norm: Option<Vec<f32>>,
    post_norm: Option<Vec<f32>>,
}

struct Layer<'a> {
    plan: LayerPlan,
    attn_norm: Option<NormWeights>,
    /// Falcon 40B's separate attention-input norm; `attn_norm` then feeds the feed-forward.
    attn_norm_2: Option<NormWeights>,
    alibi: Option<Vec<f32>>,
    attention: Option<Attention<'a>>,
    delta: Option<DeltaWeights<'a>>,
    kda: Option<KdaWeights<'a>>,
    mamba: Option<MambaWeights<'a>>,
    short: Option<ShortConv<'a>>,
    lightning: Option<Lightning<'a>>,
    dsv4: Option<Dsv4Weights<'a>>,
    hc_attn: Option<Hyper<'a>>,
    hc_ffn: Option<Hyper<'a>>,
    ghc_attn: Option<GatedHyper<'a>>,
    ghc_ffn: Option<GatedHyper<'a>>,
    ngram: Option<NgramWeights<'a>>,
    res_scores: Option<(Vec<f32>, Vec<f32>)>,
    attn_post: Option<NormWeights>,
    ffn_norm: Option<NormWeights>,
    dense: Option<Dense<'a>>,
    experts: Option<Experts<'a>>,
    ffn_post: Option<NormWeights>,
    /// Arctic's experts run beside the dense feed-forward on the layer input under their own norm.
    moe_norm: Option<NormWeights>,
    ffn_post_1: Option<NormWeights>,
    ffn_pre_2: Option<NormWeights>,
    /// Limite's learned residual scales (attention, feed-forward).
    resid_scale: Option<(f32, f32)>,
    /// Muse Spark's per-channel residual mixes: attention alpha, beta, feed-forward alpha, beta.
    resid_mix: Option<[Vec<f32>; 4]>,
    /// Limite's dense connection weights: down, up and the up bias.
    mudd: Option<(Tensor<'a>, Tensor<'a>, Vec<f32>)>,
    ffn_post_2: Option<NormWeights>,
    ple: Option<(Tensor<'a>, Tensor<'a>, NormWeights)>,
    out_scale: f32,
    frequencies: Vec<f32>,
    owns_cache: bool,
    /// Nemotron 51B's "linear attention" layers: the output projection alone, on the normed input.
    linear_attention: Option<Tensor<'a>>,
    altup: Option<AltUp<'a>>,
}

#[derive(Default)]
struct Cache {
    keys: Store,
    values: Store,
    /// The lightning indexer's key per cached position (DSA layers only).
    index_keys: Vec<f32>,
    key_width: usize,
    value_width: usize,
    base: usize,
    keep: Option<usize>,
}

const ROLLBACK: usize = 64;

/// A copy of the recurrent state at one position, as FreeToken keeps anchor checkpoints: an edit to the conversation
/// (a tool result replaced, a thinking block dropped) rolls a recurrent model back to the nearest anchor instead of
/// to the start. Attention caches need none; they are cut to the anchor's length.
struct Anchor {
    length: usize,
    states: Vec<Recur>,
    rwkv_states: Vec<rwkv::State>,
    inkling_conv: Vec<Vec<f32>>,
}

/// Anchors kept per model, and the fewest tokens between two taken while decoding (a prompt batch always ends in one).
const ANCHORS: usize = 16;
const ANCHOR_SPACING: usize = 256;

impl Cache {
    fn trim(&mut self, length: usize) {
        let Some(keep) = self.keep else { return };
        let target = length.saturating_sub(keep);
        if target < self.base + keep / 2 + ROLLBACK {
            return;
        }
        let drop = target - self.base;
        self.keys.drain_front(drop * self.key_width);
        self.values.drain_front(drop * self.value_width);
        self.base = target;
    }
}

pub struct Generic<'a> {
    recipe: Recipe,
    embedding: Tensor<'a>,
    output: Tensor<'a>,
    output_norm: Option<NormWeights>,
    output_bias: Option<Vec<f32>>,
    position_embedding: Option<Tensor<'a>>,
    embed_norm: Option<NormWeights>,
    per_layer_embedding: Option<Tensor<'a>>,
    /// Limite's value embeddings, looked up by token id.
    value_embedding: Option<Tensor<'a>>,
    /// The step's embeddings, kept for the value residual.
    embedded: Vec<Vec<f32>>,
    per_layer_projection: Option<Tensor<'a>>,
    per_layer_norm: Option<Vec<f32>>,
    hrm_init: Option<Vec<f32>>,
    layers: Vec<Layer<'a>>,
    caches: Vec<Cache>,
    states: Vec<Recur>,
    /// The token ids of the step in flight (`u32::MAX` for embedding rows), for hash-routed experts.
    tokens: Vec<u32>,
    output_res_score: Option<Vec<f32>>,
    /// The last full DSA indexer layer's choice of keys, for GLM-5.2's shared indexer layers.
    shared_kept: Option<Vec<Vec<bool>>>,
    rwkv_layers: Vec<rwkv::Layer<'a>>,
    rwkv_states: Vec<rwkv::State>,
    inkling: Option<inkling::Model<'a>>,
    zaya1: Option<zaya1::Model<'a>>,
    inkling_kv: Vec<inkling::Kv>,
    inkling_conv: Vec<Vec<f32>>,
    anchors: Vec<Anchor>,
    /// Gemma 3n's projections into and out of the extra AltUp streams.
    altup_proj: Option<Tensor<'a>>,
    altup_unembd: Option<Tensor<'a>>,
    hc_head: Option<Hyper<'a>>,
    ghc_head: Option<GatedHyper<'a>>,
    width: usize,
    vocab: usize,
    length: usize,
    capacity: usize,
    pub logits: Vec<f32>,
    pub all_logits: Vec<f32>,
    /// When set, every layer's input rows and then the final-normed output are appended here, one flat list per
    /// position in that order (Hugging Face's `output_hidden_states`).
    pub capture: Option<Vec<Vec<f32>>>,
    /// When set, each position's final-normed output is appended to `finals` with its position, for a multi-token
    /// prediction head to read.
    pub keep_finals: bool,
    pub finals: Vec<(usize, Vec<f32>)>,
    stream: Option<std::sync::Arc<super::stream::Streamer<'a>>>,
    /// The GPU that runs this graph's projections (see `accel`), lent to each step.
    accelerator: Option<super::accel::Accelerator>,
}

fn tensor<'a>(weights: &'a Weights, name: &str) -> Option<Tensor<'a>> {
    if weights.contains(name) { weights.get(name).ok() } else { None }
}

fn vector(weights: &Weights, name: &str) -> Result<Option<Vec<f32>>> {
    match tensor(weights, name) {
        Some(t) => Ok(Some(t.to_vec().with_context(|| format!("tensor {name}"))?)),
        None => Ok(None),
    }
}

fn norm_weights(weights: &Weights, base: &str) -> Result<Option<NormWeights>> {
    // Falcon-H1 names its feed-forward norm without the `.weight` suffix.
    let weight = match vector(weights, &format!("{base}.weight"))? {
        Some(w) => w,
        None => match vector(weights, base)? {
            Some(w) => w,
            None => return Ok(None),
        },
    };
    Ok(Some(NormWeights { weight, bias: vector(weights, &format!("{base}.bias"))? }))
}

fn dense<'a>(weights: &'a Weights, prefix: &str, suffix: &str, width: usize) -> Result<Option<Dense<'a>>> {
    let name = |kind: &str| format!("{prefix}.ffn_{kind}{suffix}");
    let Some(up) = tensor(weights, &format!("{}.weight", name("up"))) else { return Ok(None) };
    let down = weights.get(&format!("{}.weight", name("down")))?;
    let gate = tensor(weights, &format!("{}.weight", name("gate")));
    let fused = gate.is_none() && down.row_length() * 2 == up.rows() && width > 0;
    Ok(Some(Dense {
        gate,
        up,
        down,
        gate_bias: vector(weights, &format!("{}.bias", name("gate")))?,
        up_bias: vector(weights, &format!("{}.bias", name("up")))?,
        down_bias: vector(weights, &format!("{}.bias", name("down")))?,
        fused,
        act_scales: if suffix.is_empty() { vector(weights, &format!("{prefix}.ffn.act.scales"))? } else { None },
        sub_norm: if suffix.is_empty() { norm_weights(weights, &format!("{prefix}.ffn_sub_norm"))? } else { None },
        xielu: None,
    }))
}

/// xIELU (Apertus), as ggml computes it: quadratic above zero, an exponential knee below.
fn xielu(x: f32, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> f32 {
    if x > 0.0 { alpha_p * x * x + beta * x } else { (x.min(eps).exp_m1() - x) * alpha_n + beta * x }
}

fn apply_norm(out: &mut [f32], x: &[f32], weights: Option<&NormWeights>, kind: Norm, eps: f32) {
    let n = x.len() as f32;
    match kind {
        Norm::Rms => {
            let sum: f32 = x.iter().map(|v| v * v).sum();
            let scale = 1.0 / (sum / n + eps).sqrt();
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = x[i] * scale;
            }
        }
        Norm::GroupRms(groups) => {
            let part = x.len() / groups.max(1);
            for (o, chunk) in out.chunks_mut(part).zip(x.chunks(part)) {
                let scale = 1.0 / (chunk.iter().map(|v| v * v).sum::<f32>() / part as f32 + eps).sqrt();
                o.iter_mut().zip(chunk).for_each(|(o, v)| *o = v * scale);
            }
        }
        Norm::Layer => {
            let mean = x.iter().sum::<f32>() / n;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let scale = 1.0 / (var + eps).sqrt();
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = (x[i] - mean) * scale;
            }
        }
    }
    if let Some(w) = weights {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot *= w.weight.get(i).copied().unwrap_or(1.0);
            if let Some(b) = &w.bias {
                *slot += b.get(i).copied().unwrap_or(0.0);
            }
        }
    }
}

fn normed(x: &[f32], weights: Option<&NormWeights>, kind: Norm, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    apply_norm(&mut out, x, weights, kind, eps);
    out
}

fn norm_parts(values: &mut [f32], part: usize, weight: Option<&[f32]>, kind: Norm, eps: f32) {
    let per_part_weights = weight.is_some_and(|w| w.len() >= values.len() && w.len() > part);
    // One scalar weight per head (Talkie's query norm).
    let per_part_scalar = weight.is_some_and(|w| w.len() == values.len() / part.max(1) && w.len() != part);
    for (index, chunk) in values.chunks_mut(part).enumerate() {
        let source = chunk.to_vec();
        if per_part_scalar {
            apply_norm(chunk, &source, None, kind, eps);
            let s = weight.map_or(1.0, |w| w[index]);
            chunk.iter_mut().for_each(|v| *v *= s);
            continue;
        }
        let slice = match weight {
            Some(w) if per_part_weights => Some(&w[index * part..(index + 1) * part]),
            Some(w) => Some(w),
            None => None,
        };
        let wrapped = slice.map(|w| NormWeights { weight: w.to_vec(), bias: None });
        apply_norm(chunk, &source, wrapped.as_ref(), kind, eps);
    }
}

fn add(values: &mut [f32], bias: Option<&[f32]>) {
    if let Some(bias) = bias {
        for (v, b) in values.iter_mut().zip(bias) {
            *v += *b;
        }
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn situ(gate: f32, up: f32, beta: f32, linear: f32) -> f32 {
    let a = beta * (gate / beta).tanh() * (1.0 / (1.0 + (-gate).exp()));
    let u = if linear > 0.0 { linear * (up / linear).tanh() } else { up };
    a * u
}

fn l2_norm(values: &mut [f32], head: usize, eps: f32) {
    for chunk in values.chunks_mut(head) {
        let sum: f32 = chunk.iter().map(|v| v * v).sum();
        let scale = 1.0 / (sum + eps).sqrt();
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn conv_step(
    buffer: &mut Vec<f32>,
    weights: &[f32],
    kernel: usize,
    input: &[f32],
    bias: Option<&[f32]>,
    activate: bool,
) -> Vec<f32> {
    let channels = input.len();
    let history = kernel - 1;
    if buffer.len() != history * channels {
        buffer.clear();
        buffer.resize(history * channels, 0.0);
    }
    let mut out = vec![0.0f32; channels];
    for (c, slot) in out.iter_mut().enumerate() {
        let w = &weights[c * kernel..(c + 1) * kernel];
        let mut sum = input[c] * w[history];
        for t in 0..history {
            sum += buffer[t * channels + c] * w[t];
        }
        let sum = sum + bias.map_or(0.0, |b| b[c]);
        *slot = if activate { silu(sum) } else { sum };
    }
    if history > 0 {
        buffer.drain(..channels);
        buffer.extend_from_slice(input);
    }
    out
}

fn delta_update(state: &mut [f32], size: usize, q: &[f32], k: &[f32], v: &[f32], decay: &[f32], beta: f32) -> Vec<f32> {
    if decay.len() == 1 {
        let f = decay[0].exp();
        for s in state.iter_mut() {
            *s *= f;
        }
    } else {
        for i in 0..size {
            let f = decay[i].exp();
            for s in &mut state[i * size..(i + 1) * size] {
                *s *= f;
            }
        }
    }
    let mut delta = vec![0.0f32; size];
    for (j, d) in delta.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for i in 0..size {
            sum += state[i * size + j] * k[i];
        }
        *d = (v[j] - sum) * beta;
    }
    for i in 0..size {
        let row = &mut state[i * size..(i + 1) * size];
        for (s, d) in row.iter_mut().zip(&delta) {
            *s += k[i] * d;
        }
    }
    let scale = 1.0 / (size as f32).sqrt();
    let mut out = vec![0.0f32; size];
    for (j, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for i in 0..size {
            sum += state[i * size + j] * q[i];
        }
        *o = sum * scale;
    }
    out
}

fn activate(act: Act, x: f32) -> f32 {
    match act {
        Act::Silu | Act::SwigluOai | Act::Situ => silu(x),
        Act::Gelu => gelu(x),
        Act::Relu => x.max(0.0),
        Act::ReluSquared => x.max(0.0).powi(2),
    }
}

fn swiglu_oai(gate: f32, up: f32) -> f32 {
    let x = gate.min(7.0);
    let y = up.clamp(-7.0, 7.0);
    (x / (1.0 + (-1.702 * x).exp())) * (y + 1.0)
}

type Rows = Vec<Vec<f32>>;

type Contributions = Vec<(usize, Vec<f32>)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    None,
    Last,
    All,
}

fn quantize(rows: &[Vec<f32>]) -> Vec<quant::Activation> {
    let mut acts: Vec<quant::Activation> = (0..rows.len()).map(|_| quant::Activation::new()).collect();
    acts.par_iter_mut().zip(rows.par_iter()).for_each(|(a, r)| a.fill(r));
    acts
}

fn apply_range(weight: &Tensor<'_>, first: usize, count: usize, acts: &[quant::Activation]) -> Result<Vec<Vec<f32>>> {
    let tokens = acts.len();
    // Single-token calls are recorded inside `project`; batches here.
    if tokens > 1 && first == 0 && super::imatrix::active() {
        super::imatrix::observe(weight.bytes, acts.iter().map(|a| a.values()));
    }
    // Every architecture's projections go to the GPU first when the step has one (see `accel`).
    let inputs: Vec<&[f32]> = acts.iter().map(quant::Activation::values).collect();
    if let Some(rows) = super::accel::apply(weight, first, count, &inputs)? {
        return Ok(rows);
    }
    if tokens == 1 {
        let mut out = vec![0.0f32; count];
        project(&mut out, weight, &acts[0], first)?;
        if weight.scale != 1.0 {
            out.iter_mut().for_each(|v| *v *= weight.scale);
        }
        return Ok(vec![out]);
    }
    ensure!(
        first + count <= weight.rows(),
        "rows {first}..{} exceed the tensor row count {}",
        first + count,
        weight.rows()
    );
    ensure!(
        acts.iter().all(|a| a.len() == weight.row_length()),
        "weight row length {} does not match the input length",
        weight.row_length()
    );
    let stride = weight.row_bytes()?;
    let kind = weight.kind;
    let bytes = weight.bytes;
    let mut scratch = vec![0.0f32; count * tokens];
    let chunk = super::pool::chunk_for(count);
    super::pool::install(|| {
        scratch.par_chunks_mut(chunk * tokens).enumerate().try_for_each(|(c, slots)| -> Result<()> {
            quant::dot_tiled(kind, bytes, stride, first + c * chunk, acts, slots)
        })
    })?;
    let scale = weight.scale;
    Ok((0..tokens).map(|t| (0..count).map(|r| scratch[r * tokens + t] * scale).collect()).collect())
}

fn apply(weight: &Tensor<'_>, acts: &[quant::Activation]) -> Result<Vec<Vec<f32>>> {
    apply_range(weight, 0, weight.rows(), acts)
}

fn full_rows(weight: &Tensor<'_>, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    apply(weight, &quantize(rows))
}

fn add_rows(rows: &mut [Vec<f32>], bias: Option<&[f32]>) {
    if bias.is_some() {
        for row in rows.iter_mut() {
            add(row, bias);
        }
    }
}

fn normed_rows(rows: &[Vec<f32>], weights: Option<&NormWeights>, kind: Norm, eps: f32) -> Vec<Vec<f32>> {
    rows.par_iter().map(|r| normed(r, weights, kind, eps)).collect()
}

/// A feed-forward bias under a tensor scale: llama.cpp adds it before scaling there, (W x + b) s.
fn add_scaled(rows: &mut [Vec<f32>], bias: Option<&[f32]>, scale: f32) {
    match bias {
        Some(b) if scale != 1.0 => {
            let scaled: Vec<f32> = b.iter().map(|v| v * scale).collect();
            add_rows(rows, Some(&scaled));
        }
        _ => add_rows(rows, bias),
    }
}

/// Writes a block's output back: stream i gains the output times its weight. With a residual mix, stream i
/// starts from the mix of all streams instead of itself.
fn hyper_post(streams: &mut [Vec<f32>], out: &[Vec<f32>], post: &[Vec<f32>], comb: Option<&[Vec<f32>]>, width: usize) {
    for (t, ((s, o), p)) in streams.iter_mut().zip(out).zip(post).enumerate() {
        let n = p.len();
        if let Some(c) = comb.map(|c| &c[t]) {
            let source = s.clone();
            for dst in 0..n {
                let target = &mut s[dst * width..(dst + 1) * width];
                target.iter_mut().for_each(|v| *v = 0.0);
                for src in 0..n {
                    simd::axpy(target, c[dst + src * n], &source[src * width..(src + 1) * width]);
                }
            }
        }
        for (i, weight) in p.iter().enumerate() {
            simd::axpy(&mut s[i * width..(i + 1) * width], *weight, o);
        }
    }
}

fn clamp_rows(rows: &mut [Vec<f32>], limit: f32) {
    if limit > 0.0 {
        for v in rows.iter_mut().flatten() {
            *v = v.clamp(-limit, limit);
        }
    }
}

fn add_into(rows: &mut [Vec<f32>], delta: &[Vec<f32>]) {
    for (row, d) in rows.iter_mut().zip(delta) {
        for (a, b) in row.iter_mut().zip(d) {
            *a += b;
        }
    }
}

fn scale_rows(rows: &mut [Vec<f32>], scale: f32) {
    if scale != 1.0 {
        for row in rows.iter_mut() {
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
    }
}

fn gather_heads(parts: &[Vec<f32>], rows: usize, size: usize) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|t| {
            let mut out = Vec::with_capacity(parts.len() * size);
            for part in parts {
                out.extend_from_slice(&part[t * size..(t + 1) * size]);
            }
            out
        })
        .collect()
}

pub use cascade_reach::angles;

/// Rotary frequencies, from Reach.
pub fn frequencies(dims: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    cascade_reach::frequencies(dims, base, factors)
}

/// Lets a model read `capacity` tokens when it was trained on fewer, with Reach. A file that declares its own scaling
/// keeps it up to the length it declares (it was trained with it); only past that does Reach stretch further, on top.
pub fn stretch(recipe: &mut Recipe, trained: usize, capacity: usize) -> bool {
    if recipe.reach.is_some() {
        return false;
    }
    let covered = match recipe.declared {
        Some(d) if d.ext_factor != 0.0 => {
            let scale = recipe.layers.iter().map(|l| l.freq_scale).fold(1.0f32, f32::min).max(f32::MIN_POSITIVE);
            ((d.original_context / scale) as usize).max(trained)
        }
        _ => trained,
    }
    .max(1);
    let Some(reach) = Reach::for_lengths(covered, capacity) else { return false };
    if recipe.attn_temp.is_none() {
        recipe.attn_temp = Some(reach.temperature());
        recipe.temp_nope_only = false;
    }
    recipe.reach = Some(reach);
    true
}

/// Slows a layer's frequencies by Reach, judging each pair by the speed the model sees (after a declared scale).
fn reach_frequencies(reach: &Reach, freqs: &mut [f32], freq_scale: f32) {
    for f in freqs.iter_mut() {
        *f *= reach.slowdown(*f * freq_scale);
    }
}

#[allow(clippy::too_many_arguments)]
fn rope(
    values: &mut [f32],
    head: usize,
    dims: usize,
    kind: RopeKind,
    freqs: &[f32],
    position: usize,
    plan: &LayerPlan,
    recipe: &Recipe,
) {
    if dims == 0 || kind == RopeKind::None {
        return;
    }
    let half = dims / 2;
    let (mut cos, mut sin) = cascade_reach::angles(
        freqs,
        dims,
        position,
        plan.freq_scale,
        plan.rope_base,
        recipe.attn_factor,
        recipe.declared,
    );
    if let Some(sections) = recipe.mrope {
        // Text positions are [p, p, p, 0]: pairs in the fourth section rotate by position 0.
        let total = sections.iter().sum::<usize>().max(1);
        let spatial = sections[0] + sections[1] + sections[2];
        if spatial < total {
            let (cos0, sin0) = cascade_reach::angles(
                freqs,
                dims,
                0,
                plan.freq_scale,
                plan.rope_base,
                recipe.attn_factor,
                recipe.declared,
            );
            for i in 0..half {
                if i % total >= spatial {
                    cos[i] = cos0[i];
                    sin[i] = sin0[i];
                }
            }
        }
    }
    let layout = if kind == RopeKind::Pairs { cascade_reach::Layout::Pairs } else { cascade_reach::Layout::Halves };
    cascade_reach::rotate(values, head, dims, layout, &cos, &sin, false);
}

struct Heads<'c> {
    heads: usize,
    heads_kv: usize,
    key_dim: usize,
    value_dim: usize,
    keys: &'c Store,
    key_width: usize,
    values: &'c Store,
    value_width: usize,
    start: usize,
    end: usize,
    scale: f32,
    softcap: f32,
    sinks: Option<&'c [f32]>,
    /// ALiBi slopes per head and the query's position.
    alibi: Option<(&'c [f32], usize)>,
    /// Positions `start..end` a sparse indexer kept; the others are left out of the softmax.
    keep: Option<&'c [bool]>,
}

/// ALiBi slopes as llama.cpp computes them from the maximum bias.
fn alibi_slopes(heads: usize, max_bias: f32) -> Vec<f32> {
    let floor = 1usize << (usize::BITS - 1 - heads.max(1).leading_zeros());
    let m0 = 2f32.powf(-max_bias / floor as f32);
    let m1 = 2f32.powf(-max_bias / 2.0 / floor as f32);
    (0..heads).map(|h| if h < floor { m0.powi(h as i32 + 1) } else { m1.powi(2 * (h - floor) as i32 + 1) }).collect()
}

const ATTEND_BLOCK: usize = 256;

struct Partial {
    group: usize,
    peaks: Vec<f32>,
    sums: Vec<f32>,
    values: Vec<f32>,
}

fn attend(q: &[f32], spec: &Heads<'_>) -> Vec<f32> {
    let groups = spec.heads_kv.max(1);
    let members: Vec<Vec<usize>> =
        (0..groups).map(|g| (0..spec.heads).filter(|h| h * spec.heads_kv / spec.heads == g).collect()).collect();
    let length = spec.end - spec.start;
    let blocks = length.div_ceil(ATTEND_BLOCK).max(1);
    let partials: Vec<Partial> = (0..groups * blocks)
        .into_par_iter()
        .map(|task| {
            let (g, b) = (task / blocks, task % blocks);
            let heads = &members[g];
            let first = spec.start + b * ATTEND_BLOCK;
            let last = (first + ATTEND_BLOCK).min(spec.end);
            let count = last.saturating_sub(first);
            let mut key = vec![0.0f32; spec.key_dim];
            let mut scores = vec![0.0f32; heads.len() * count];
            for (i, p) in (first..last).enumerate() {
                let offset = p * spec.key_width + g * spec.key_dim;
                spec.keys.widen(offset, &mut key);
                for (local, h) in heads.iter().enumerate() {
                    let mut dot = simd::dot(&q[h * spec.key_dim..(h + 1) * spec.key_dim], &key);
                    if spec.softcap > 0.0 {
                        dot = spec.softcap * (dot / spec.softcap).tanh();
                    }
                    scores[local * count + i] = dot * spec.scale;
                    if let Some((slopes, query)) = spec.alibi {
                        scores[local * count + i] -= slopes[*h] * (query - p) as f32;
                    }
                    if spec.keep.is_some_and(|keep| !keep[p - spec.start]) {
                        scores[local * count + i] = f32::NEG_INFINITY;
                    }
                }
            }
            let mut peaks = vec![f32::NEG_INFINITY; heads.len()];
            let mut sums = vec![0.0f32; heads.len()];
            for (local, row) in scores.chunks_mut(count.max(1)).enumerate().take(heads.len()) {
                let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                peaks[local] = peak;
                // A block the indexer dropped entirely adds nothing (and must not turn into NaN).
                if peak == f32::NEG_INFINITY {
                    row.iter_mut().for_each(|s| *s = 0.0);
                    continue;
                }
                for s in row.iter_mut() {
                    *s = (*s - peak).exp();
                    sums[local] += *s;
                }
            }
            let mut values = vec![0.0f32; heads.len() * spec.value_dim];
            let mut value = vec![0.0f32; spec.value_dim];
            for (i, p) in (first..last).enumerate() {
                let offset = p * spec.value_width + g * spec.value_dim;
                spec.values.widen(offset, &mut value);
                for local in 0..heads.len() {
                    let w = scores[local * count + i];
                    if w != 0.0 {
                        simd::axpy(&mut values[local * spec.value_dim..(local + 1) * spec.value_dim], w, &value);
                    }
                }
            }
            Partial { group: g, peaks, sums, values }
        })
        .collect();
    let mut out = vec![0.0f32; spec.heads * spec.value_dim];
    for (g, heads) in members.iter().enumerate() {
        let parts: Vec<&Partial> = partials.iter().filter(|p| p.group == g).collect();
        for (local, h) in heads.iter().enumerate() {
            let sink = spec.sinks.map(|s| s[*h]);
            let peak = parts.iter().map(|p| p.peaks[local]).fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
            let mut total = sink.map(|s| (s - peak).exp()).unwrap_or(0.0);
            let target = &mut out[h * spec.value_dim..(h + 1) * spec.value_dim];
            for part in &parts {
                if part.peaks[local] == f32::NEG_INFINITY {
                    continue;
                }
                let factor = (part.peaks[local] - peak).exp();
                total += part.sums[local] * factor;
                simd::axpy(target, factor, &part.values[local * spec.value_dim..(local + 1) * spec.value_dim]);
            }
            let inverse = if total > 0.0 { 1.0 / total } else { 0.0 };
            for v in target.iter_mut() {
                *v *= inverse;
            }
        }
    }
    out
}

fn window_start(plan: &LayerPlan, position: usize) -> usize {
    match plan.sliding {
        Some(w) if plan.chunked && w > 0 => position / w * w,
        Some(w) => (position + 1).saturating_sub(w),
        None => 0,
    }
}

impl<'a> Generic<'a> {
    pub fn new(model: &'a LoadedModel, mut recipe: Recipe, capacity: usize) -> Result<Self> {
        stretch(&mut recipe, model.config.context, capacity);
        let weights = &model.weights;
        let embedding = weights.get("token_embd.weight")?;
        let width = embedding.row_length();
        let factors = if recipe.long_factors {
            vector(weights, "rope_factors_long.weight")?
        } else {
            vector(weights, "rope_factors_short.weight")?
        };
        let factors = match factors {
            Some(f) => Some(f),
            None => vector(weights, "rope_freqs.weight")?,
        }
        .filter(|_| recipe.rope_factor_tensors);
        let mut layers = Vec::with_capacity(recipe.layers.len());
        for (il, plan) in recipe.layers.iter().enumerate() {
            let p = match recipe.hrm {
                // The cache slot's physical block: the high stack's pass is the last of each H cycle.
                Some((lps, _, l_cycles)) => {
                    let pass = (il / lps) % (l_cycles + 1);
                    format!("blk.{}", if pass == l_cycles { lps } else { 0 } + il % lps)
                }
                None if recipe.loops > 1 => format!("blk.{}", il % (recipe.layers.len() / recipe.loops)),
                None => format!("blk.{}", il + recipe.block_base),
            };
            let get = |name: &str| tensor(weights, &format!("{p}.{name}.weight"));
            let vec_of = |name: &str| vector(weights, &format!("{p}.{name}"));
            let mla = match &recipe.mla {
                Some(_)
                    if weights.contains(&format!("{p}.attn_kv_a_mqa.weight"))
                        || weights.contains(&format!("{p}.attn_k_b.weight")) =>
                {
                    Some(Mla {
                        q_a: get("attn_q_a"),
                        q_a_norm: vec_of("attn_q_a_norm.weight")?,
                        q_b: get("attn_q_b"),
                        q: get("attn_q"),
                        kv_a: get("attn_kv_a_mqa"),
                        kv_a_norm: vec_of("attn_kv_a_norm.weight")?,
                        k_b: get("attn_k_b"),
                        v_b: get("attn_v_b"),
                        kv_b: get("attn_kv_b"),
                        k_pe_norm: if recipe.mla_rope_norm { vec_of("attn_k_norm.weight")? } else { None },
                        ssmax: match (vec_of("attn_ssmax.weight")?, vec_of("attn_ssmax.bias")?) {
                            (Some(s), Some(b)) => Some((s, b)),
                            _ => None,
                        },
                        indexer: match (
                            get("indexer.attn_q_b"),
                            get("indexer.attn_k"),
                            norm_weights(weights, &format!("{p}.indexer.k_norm"))?,
                            get("indexer.proj"),
                        ) {
                            (Some(q_b), Some(k), Some(k_norm), Some(proj)) if recipe.index_top_k > 0 => {
                                Some(Lightning2 { q_b, k, k_norm, proj })
                            }
                            _ => None,
                        },
                    })
                }
                _ => None,
            };
            let conv_of = |name: &str| -> Result<Option<Vec<f32>>> { vec_of(&format!("{name}.weight")) };
            let delta = match &recipe.delta {
                Some(_) if plan.recurrent => Some(DeltaWeights {
                    qkv: get("attn_qkv"),
                    grouped: get("ssm_in"),
                    z: get("attn_gate"),
                    beta: get("ssm_beta"),
                    alpha: get("ssm_alpha"),
                    beta_alpha: get("ssm_ba"),
                    conv: conv_of("ssm_conv1d")?.context("delta layer has no convolution")?,
                    dt_bias: vec_of("ssm_dt.bias")?.context("delta layer has no dt bias")?,
                    a: vector(weights, &format!("{p}.ssm_a"))?.context("delta layer has no A")?,
                    norm: vec_of("ssm_norm.weight")?.context("delta layer has no output norm")?,
                    output: weights.get(&format!("{p}.ssm_out.weight"))?,
                }),
                _ => None,
            };
            let kda = match &recipe.kda {
                Some(_) if plan.recurrent => Some(KdaWeights {
                    q: weights.get(&format!("{p}.attn_q.weight"))?,
                    k: weights.get(&format!("{p}.attn_k.weight"))?,
                    v: weights.get(&format!("{p}.attn_v.weight"))?,
                    convs: [
                        conv_of("ssm_conv1d_q")?.context("KDA layer has no q convolution")?,
                        conv_of("ssm_conv1d_k")?.context("KDA layer has no k convolution")?,
                        conv_of("ssm_conv1d_v")?.context("KDA layer has no v convolution")?,
                    ],
                    f_a: weights.get(&format!("{p}.ssm_f_a.weight"))?,
                    // Ling 3 projects the gate in one step, with no second low-rank factor.
                    f_b: get("ssm_f_b"),
                    dt_bias: vec_of("ssm_dt.bias")?.context("KDA layer has no dt bias")?,
                    a: vector(weights, &format!("{p}.ssm_a"))?.context("KDA layer has no A")?,
                    beta: weights.get(&format!("{p}.ssm_beta.weight"))?,
                    g: get("ssm_g"),
                    g_a: get("ssm_g_a"),
                    g_b: get("ssm_g_b"),
                    norm: vec_of("ssm_norm.weight")?.context("KDA layer has no output norm")?,
                    output: weights.get(&format!("{p}.attn_output.weight"))?,
                }),
                _ => None,
            };
            let mamba = match &recipe.mamba {
                Some(_) if delta.is_none() && kda.is_none() && weights.contains(&format!("{p}.ssm_in.weight")) => {
                    Some(MambaWeights {
                        input: weights.get(&format!("{p}.ssm_in.weight"))?,
                        conv: conv_of("ssm_conv1d")?.context("mamba layer has no convolution")?,
                        conv_bias: vec_of("ssm_conv1d.bias")?,
                        dt_bias: vec_of("ssm_dt.bias")?.context("mamba layer has no dt bias")?,
                        a: vector(weights, &format!("{p}.ssm_a"))?.context("mamba layer has no A")?,
                        d: vector(weights, &format!("{p}.ssm_d"))?.context("mamba layer has no D")?,
                        norm: vec_of("ssm_norm.weight")?,
                        output: weights.get(&format!("{p}.ssm_out.weight"))?,
                        selective: match (get("ssm_x"), get("ssm_dt")) {
                            (Some(x_proj), Some(dt_proj)) => Some(Selective {
                                x_proj,
                                dt_proj,
                                // PLaMo 2 names these without the `.weight` suffix.
                                dt_norm: norm_weights(weights, &format!("{p}.ssm_dt_norm"))?.map(|n| n.weight),
                                b_norm: norm_weights(weights, &format!("{p}.ssm_b_norm"))?.map(|n| n.weight),
                                c_norm: norm_weights(weights, &format!("{p}.ssm_c_norm"))?.map(|n| n.weight),
                            }),
                            _ => None,
                        },
                    })
                }
                _ => None,
            };
            let short = if recipe.shortconv > 0 && plan.recurrent {
                Some(ShortConv {
                    input: weights.get(&format!("{p}.shortconv.in_proj.weight"))?,
                    conv: conv_of("shortconv.conv")?.context("short convolution layer has no kernel")?,
                    output: weights.get(&format!("{p}.shortconv.out_proj.weight"))?,
                })
            } else {
                None
            };
            let lightning = if recipe.lightning && plan.recurrent {
                // Slopes start^(h+1) with start = 2^-(2^-(log2(heads) - 3)), fading with depth.
                let heads = plan.heads as f32;
                let start = 2f32.powf(-(2f32.powf(-(heads.log2() - 3.0))));
                let depth = 1.0 - il as f32 / (recipe.layers.len().max(2) - 1) as f32 + 1e-5;
                Some(Lightning {
                    qkv: weights.get(&format!("{p}.attn_qkv.weight"))?,
                    gate: weights.get(&format!("{p}.attn_gate.weight"))?,
                    norm: vec_of("attn_norm_2.weight")?.context("lightning layer has no output norm")?,
                    output: weights.get(&format!("{p}.attn_output.weight"))?,
                    slopes: (0..plan.heads).map(|h| start.powi(h as i32 + 1) * depth).collect(),
                })
            } else {
                None
            };
            let dsv4 = match &recipe.dsv4 {
                Some(spec) => {
                    let ratio = spec.ratios[il];
                    let head = plan.head_k;
                    let compressor = |prefix: &str, width: usize| -> Result<Compressor<'a>> {
                        Ok(Compressor {
                            kv: weights.get(&format!("{p}.{prefix}_kv.weight"))?,
                            gate: weights.get(&format!("{p}.{prefix}_gate.weight"))?,
                            ape: vector(weights, &format!("{p}.{prefix}_ape.weight"))?
                                .context("compressor has no position bias")?,
                            norm: vector(weights, &format!("{p}.{prefix}_norm.weight"))?
                                .context("compressor has no norm")?,
                            ratio,
                            width,
                            overlap: ratio == 4,
                        })
                    };
                    Some(Dsv4Weights {
                        q_a: weights.get(&format!("{p}.attn_q_a.weight"))?,
                        q_a_norm: vec_of("attn_q_a_norm.weight")?.context("attention has no q_a norm")?,
                        q_b: weights.get(&format!("{p}.attn_q_b.weight"))?,
                        kv: weights.get(&format!("{p}.attn_kv.weight"))?,
                        kv_norm: vec_of("attn_kv_a_norm.weight")?.context("attention has no kv norm")?,
                        out_a: weights.get(&format!("{p}.attn_output_a.weight"))?,
                        out_b: weights.get(&format!("{p}.attn_output_b.weight"))?,
                        sinks: vec_of("attn_sinks.weight")?.unwrap_or_else(|| vec![f32::NEG_INFINITY; plan.heads]),
                        ratio,
                        compressor: if ratio > 0 { Some(compressor("attn_compressor", head)?) } else { None },
                        indexer: if ratio == 4 {
                            Some((
                                weights.get(&format!("{p}.indexer.attn_q_b.weight"))?,
                                weights.get(&format!("{p}.indexer.proj.weight"))?,
                                compressor("indexer_compressor", spec.indexer_dim)?,
                            ))
                        } else {
                            None
                        },
                    })
                }
                None => None,
            };
            // Deci layers with heads but no key/value heads keep only the output projection.
            let linear_attention =
                if recipe.arch == "deci" && plan.heads > 0 && plan.heads_kv == 0 { get("attn_output") } else { None };
            let attention = if linear_attention.is_some()
                || dsv4.is_some()
                || lightning.is_some()
                || delta.is_some()
                || kda.is_some()
                || short.is_some()
                || !weights.contains(&format!("{p}.attn_output.weight"))
            {
                None
            } else {
                Some(Attention {
                    q: if mla.is_some() { None } else { get("attn_q") },
                    k: get("attn_k"),
                    v: get("attn_v"),
                    qkv: get("attn_qkv"),
                    output: weights.get(&format!("{p}.attn_output.weight"))?,
                    q_bias: if recipe.qkv_bias { vec_of("attn_q.bias")? } else { None },
                    k_bias: if recipe.qkv_bias { vec_of("attn_k.bias")? } else { None },
                    v_bias: if recipe.qkv_bias { vec_of("attn_v.bias")? } else { None },
                    qkv_bias: if recipe.qkv_bias { vec_of("attn_qkv.bias")? } else { None },
                    output_bias: if recipe.out_bias { vec_of("attn_output.bias")? } else { None },
                    q_norm: vec_of("attn_q_norm.weight")?,
                    // MPT normalizes keys only together with queries.
                    k_norm: if recipe.full_qk_norm && !weights.contains(&format!("{p}.attn_q_norm.weight")) {
                        None
                    } else {
                        vec_of("attn_k_norm.weight")?
                    },
                    q_norm_bias: vec_of("attn_q_norm.bias")?,
                    k_norm_bias: vec_of("attn_k_norm.bias")?,
                    sinks: vec_of("attn_sinks.weight")?,
                    gate: if recipe.gated_query { None } else { get("attn_gate").or_else(|| get("attn_qkv_gate")) },
                    mla,
                    sub_norm: norm_weights(weights, &format!("{p}.attn_sub_norm"))?,
                    ve_gate: get("attn_ve_gate"),
                    xsa: vec_of("attn_xsa_alpha.weight")?,
                    vres: vec_of("attn_vres_lambda.weight")?.and_then(|v| v.first().copied()),
                    gate_bias: vec_of("attn_gate.bias")?,
                    v_router: get("attn_v_gate"),
                    v_router_bias: vec_of("attn_v_gate.bias")?,
                    v_experts: get("attn_v_exps"),
                })
            };
            if let Some(attention) = &attention {
                ensure!(
                    attention.mla.is_some() || attention.q.is_some() || attention.qkv.is_some(),
                    "layer {il} has no query projection"
                );
            }
            let experts = match get("ffn_gate_inp") {
                // Leading dense layers fall back to experts where the graph has no dense weights there (Ling).
                Some(router) if !plan.leading_dense || !weights.contains(&format!("{p}.ffn_up.weight")) => {
                    let down = weights.get(&format!("{p}.ffn_down_exps.weight"))?;
                    let width_ff = down.row_length();
                    Some(Experts {
                        router,
                        hash: if il < recipe.dsv4.as_ref().map_or(0, |d| d.hash_layers) {
                            get("ffn_gate_tid2eid")
                        } else {
                            None
                        },
                        router_bias: vec_of("ffn_gate_inp.bias")?,
                        router_scale: vec_of("ffn_gate_inp.scale")?,
                        probs_bias: vec_of("exp_probs_b.bias")?,
                        gate: get("ffn_gate_exps"),
                        up: get("ffn_up_exps"),
                        gate_up: get("ffn_gate_up_exps"),
                        down,
                        gate_bias: vec_of("ffn_gate_exps.bias")?,
                        up_bias: vec_of("ffn_up_exps.bias")?,
                        down_bias: vec_of("ffn_down_exps.bias")?,
                        // One scale per expert; a single value is already the tensor's own scale.
                        down_scale: vec_of("ffn_down_exps.scale")?.filter(|v| v.len() > 1),
                        // A fused gate/up projection's per-expert scale applies to both halves.
                        gate_scale: vec_of("ffn_gate_exps.scale")?
                            .or(vec_of("ffn_gate_up_exps.scale")?)
                            .filter(|v| v.len() > 1),
                        up_scale: vec_of("ffn_up_exps.scale")?
                            .or(vec_of("ffn_gate_up_exps.scale")?)
                            .filter(|v| v.len() > 1),
                        width: width_ff,
                        shared: dense(weights, &p, "_shexp", width)?,
                        shared_gate: get("ffn_gate_inp_shexp"),
                        routed_down: get("ffn_routed_down").or_else(|| get("ffn_latent_down")),
                        routed_up: get("ffn_routed_up").or_else(|| get("ffn_latent_up")),
                        routed_norm: vec_of("ffn_routed_norm.weight")?,
                        pre_norm: vec_of("ffn_pre_exp_norm.weight")?,
                        post_norm: vec_of("ffn_post_exp_norm.weight")?,
                    })
                }
                _ => None,
            };
            let dense_ffn = dense(weights, &p, "", width)?.map(|mut d| {
                if !recipe.ffn_bias {
                    (d.gate_bias, d.up_bias, d.down_bias) = (None, None, None);
                }
                d.xielu = recipe.xielu.get(il).copied();
                d
            });
            // Deci (Nemotron Ultra) has layers without a feed-forward.
            ensure!(
                experts.is_some()
                    || dense_ffn.is_some()
                    || recipe.single_op
                    || recipe.arch == "deci"
                    || recipe.rwkv.is_some(),
                "layer {il} has no feed-forward weights"
            );
            let ple = match (get("inp_gate"), get("proj"), norm_weights(weights, &format!("{p}.post_norm"))?) {
                (Some(g), Some(pr), Some(n)) if recipe.per_layer_width > 0 => Some((g, pr, n)),
                _ => None,
            };
            let own = plan.kv_source == il;
            let res_scores = match (vec_of("attn_res_score.weight")?, vec_of("ffn_res_score.weight")?) {
                (Some(a), Some(f)) if recipe.attn_res_block > 0 || recipe.attn_res_full => Some((a, f)),
                _ => None,
            };
            layers.push(Layer {
                // Swin norm (Chameleon): the pre-norms become post-norms.
                attn_norm: if recipe.swin_norm { None } else { norm_weights(weights, &format!("{p}.attn_norm"))? },
                // MiniMax-01's attn_norm_2 normalizes the lightning output instead.
                attn_norm_2: if recipe.lightning { None } else { norm_weights(weights, &format!("{p}.attn_norm_2"))? },
                alibi: (recipe.alibi > 0.0).then(|| alibi_slopes(plan.heads, recipe.alibi)),
                attention,
                delta,
                kda,
                mamba,
                short,
                lightning,
                dsv4,
                hc_attn: hyper(weights, &format!("{p}.hc_attn"))?,
                hc_ffn: hyper(weights, &format!("{p}.hc_ffn"))?,
                ghc_attn: gated_hyper(weights, &format!("{p}.hc_attn"))?,
                ghc_ffn: gated_hyper(weights, &format!("{p}.hc_ffn"))?,
                ngram: match tensor(weights, &format!("{p}.ple_key.weight")) {
                    Some(key) => Some(NgramWeights {
                        key,
                        value: weights.get(&format!("{p}.ple_value.weight"))?,
                        norm_key: vec_of("ple_norm_key.weight")?.context("n-gram embedding has no key norm")?,
                        norm_query: vec_of("ple_norm_query.weight")?.context("n-gram embedding has no query norm")?,
                        norm_conv: vec_of("ple_norm_conv.weight")?.context("n-gram embedding has no conv norm")?,
                        conv: vec_of("ple_conv1d.weight")?.context("n-gram embedding has no conv")?,
                    }),
                    None => None,
                },
                res_scores,
                attn_post: if recipe.swin_norm {
                    norm_weights(weights, &format!("{p}.attn_norm"))?
                } else if recipe.ffn_norm_is_post_attention {
                    None
                } else if recipe.output_norms {
                    norm_weights(weights, &format!("{p}.attn_output_norm"))?
                } else {
                    norm_weights(weights, &format!("{p}.post_attention_norm"))?
                },
                moe_norm: norm_weights(weights, &format!("{p}.ffn_norm_exps"))?,
                ffn_norm: if recipe.swin_norm {
                    None
                } else if recipe.ffn_norm_is_post_attention {
                    norm_weights(weights, &format!("{p}.post_attention_norm"))?
                } else if recipe.attn_out_norm_ffn {
                    norm_weights(weights, &format!("{p}.attn_output_norm"))?
                } else {
                    norm_weights(weights, &format!("{p}.ffn_norm"))?
                },
                dense: dense_ffn,
                experts,
                ffn_post: match norm_weights(weights, &format!("{p}.post_ffw_norm"))? {
                    None if recipe.swin_norm => norm_weights(weights, &format!("{p}.ffn_norm"))?,
                    None if recipe.output_norms => norm_weights(weights, &format!("{p}.layer_output_norm"))?,
                    other => other,
                },
                ffn_post_1: norm_weights(weights, &format!("{p}.post_ffw_norm_1"))?,
                ffn_pre_2: norm_weights(weights, &format!("{p}.pre_ffw_norm_2"))?,
                resid_scale: match (vec_of("attn_resid_scale.weight")?, vec_of("ffn_resid_scale.weight")?) {
                    (Some(a), Some(f)) if !a.is_empty() && !f.is_empty() => Some((a[0], f[0])),
                    _ => None,
                },
                resid_mix: match (
                    vec_of("attn_resid_alpha.weight")?,
                    vec_of("attn_resid_beta.weight")?,
                    vec_of("ffn_resid_alpha.weight")?,
                    vec_of("ffn_resid_beta.weight")?,
                ) {
                    (Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
                    _ => None,
                },
                mudd: match (get("mudd_down"), get("mudd_up"), vec_of("mudd_up.bias")?) {
                    (Some(d), Some(u), Some(b)) => Some((d, u, b)),
                    _ => None,
                },
                ffn_post_2: norm_weights(weights, &format!("{p}.post_ffw_norm_2"))?,
                ple,
                out_scale: vec_of("layer_output_scale.weight")?.and_then(|v| v.first().copied()).unwrap_or(1.0),
                linear_attention,
                altup: match (
                    get("altup_correct_coef"),
                    get("altup_predict_coef"),
                    get("altup_router"),
                    get("laurel_l"),
                    get("laurel_r"),
                ) {
                    (Some(correct_coef), Some(predict_coef), Some(router), Some(laurel_l), Some(laurel_r)) => {
                        Some(AltUp {
                            correct_coef,
                            correct_scale: vec_of("altup_correct_scale.weight")?
                                .context("AltUp layer has no correction scale")?,
                            predict_coef,
                            router,
                            router_norm: norm_weights(weights, &format!("{p}.altup_router_norm"))?
                                .context("AltUp layer has no router norm")?,
                            laurel_l,
                            laurel_r,
                            laurel_post_norm: norm_weights(weights, &format!("{p}.laurel_post_norm"))?
                                .context("Laurel layer has no post norm")?,
                        })
                    }
                    _ => None,
                },
                frequencies: {
                    let mut f = frequencies(
                        recipe.mla.as_ref().map(|m| m.rope_dims).unwrap_or(plan.rope_dims),
                        plan.rope_base,
                        if plan.rope_factors { factors.as_deref() } else { None },
                    );
                    // Sliding windows never look further back than they were trained to.
                    if let Some(reach) = recipe.reach.filter(|_| plan.sliding.is_none()) {
                        reach_frequencies(&reach, &mut f, plan.freq_scale);
                    }
                    f
                },
                owns_cache: own,
                plan: plan.clone(),
            });
        }
        let output = if weights.contains("output.weight") { weights.get("output.weight")? } else { embedding.clone() };
        let caches = (0..layers.len())
            .map(|c| {
                let readers: Vec<&LayerPlan> =
                    layers.iter().filter(|l| l.plan.kv_source == c && l.attention.is_some()).map(|l| &l.plan).collect();
                let keep = if !readers.is_empty() && readers.iter().all(|p| p.sliding.is_some_and(|w| w > 0)) {
                    readers.iter().filter_map(|p| p.sliding).max().map(|w| w + ROLLBACK)
                } else {
                    None
                };
                let precision = Precision::from_bits(super::resources::kv_bits());
                Cache { keep, keys: Store::new(precision), values: Store::new(precision), ..Cache::default() }
            })
            .collect();
        let states = (0..layers.len()).map(|_| Recur::default()).collect();
        let inkling = match &recipe.inkling {
            Some(spec) => Some(inkling::load(weights, spec, &recipe.layers, width)?),
            None => None,
        };
        Ok(Self {
            zaya1: if recipe.arch == "zaya1" { Some(zaya1::load(weights, layers.len())?) } else { None },
            inkling_kv: inkling.as_ref().map(inkling::Model::caches).unwrap_or_default(),
            inkling_conv: inkling.as_ref().map(inkling::Model::conv_states).unwrap_or_default(),
            inkling,
            vocab: if recipe.vocab_unpadded > 0 { recipe.vocab_unpadded.min(output.rows()) } else { output.rows() },
            output,
            output_norm: match norm_weights(weights, "output_norm")? {
                Some(n) => Some(n),
                None if recipe.embed_norm => None,
                None => match norm_weights(weights, "token_embd_norm")? {
                    Some(n) => Some(n),
                    None if recipe.bare_norm || recipe.gated_hyper.is_some() => None,
                    None => bail!("model has no output norm"),
                },
            },
            position_embedding: tensor(weights, "position_embd.weight"),
            embed_norm: if recipe.embed_norm { norm_weights(weights, "token_embd_norm")? } else { None },
            output_bias: if recipe.output_bias { vector(weights, "output.bias")? } else { None },
            per_layer_embedding: tensor(weights, "per_layer_token_embd.weight"),
            value_embedding: tensor(weights, "value_embd.weight"),
            embedded: Vec::new(),
            per_layer_projection: tensor(weights, "per_layer_model_proj.weight"),
            per_layer_norm: vector(weights, "per_layer_proj_norm.weight")?,
            hrm_init: vector(weights, "hrm.z_l_init")?,
            embedding,
            layers,
            caches,
            states,
            tokens: Vec::new(),
            output_res_score: vector(weights, "output_res_score.weight")?,
            shared_kept: None,
            rwkv_layers: match &recipe.rwkv {
                Some(spec) => rwkv::load(weights, spec, recipe.layers.len(), width)?,
                None => Vec::new(),
            },
            rwkv_states: Vec::new(),
            anchors: Vec::new(),
            altup_proj: tensor(weights, "altup_proj.weight"),
            altup_unembd: tensor(weights, "altup_unembd_proj.weight"),
            hc_head: hyper(weights, "output_hc")?,
            ghc_head: gated_hyper(weights, "output_hc")?,
            width,
            length: 0,
            capacity,
            logits: Vec::new(),
            all_logits: Vec::new(),
            capture: None,
            keep_finals: false,
            finals: Vec::new(),
            stream: None,
            accelerator: None,
            recipe,
        })
    }

    pub fn position(&self) -> usize {
        self.length
    }

    pub fn reset(&mut self) {
        self.length = 0;
        for cache in &mut self.caches {
            cache.keys.clear();
            cache.values.clear();
            cache.index_keys.clear();
            cache.base = 0;
        }
        self.rwkv_states.clear();
        self.inkling_reset();
        self.anchors.clear();
        for state in &mut self.states {
            state.conv.clear();
            state.state.clear();
            state.dsv4 = Dsv4State::default();
            state.ngram_tokens.clear();
            state.ngram_rows.clear();
        }
    }

    pub fn recurrent(&self) -> bool {
        self.recipe.rwkv.is_some()
            || self.inkling.is_some()
            || self.zaya1.is_some()
            || self.layers.iter().any(|l| {
                l.delta.is_some()
                    || l.kda.is_some()
                    || l.mamba.is_some()
                    || l.short.is_some()
                    || l.lightning.is_some()
                    || l.dsv4.is_some()
            })
    }

    pub fn truncate(&mut self, length: usize) -> Result<()> {
        ensure!(length <= self.length, "cannot roll the cache forward from {} to {length}", self.length);
        let lost =
            self.caches.iter().any(|c| c.keep.is_some_and(|k| c.base > (length + 1).saturating_sub(k - ROLLBACK)))
                || self.inkling_lost(length);
        // A recurrent model cannot step back; it returns to the last anchor at or before `length`, and the caller
        // feeds the tokens after it again (`position()` says where it stands).
        let mut length = length;
        if length < self.length && (self.recurrent() || lost) {
            self.anchors.retain(|anchor| anchor.length <= length);
            let Some(anchor) = self.anchors.last().filter(|_| !lost) else {
                self.reset();
                return Ok(());
            };
            length = anchor.length;
            self.states = anchor.states.clone();
            self.rwkv_states = anchor.rwkv_states.clone();
            self.inkling_conv = anchor.inkling_conv.clone();
            self.finals.retain(|(at, _)| *at < length);
        }
        self.length = length;
        let index_width = self.recipe.index_dim;
        for cache in &mut self.caches {
            cache.keys.truncate((length - cache.base) * cache.key_width);
            cache.values.truncate((length - cache.base) * cache.value_width);
            cache.index_keys.truncate((length - cache.base) * index_width);
        }
        self.inkling_truncate(length);
        Ok(())
    }

    pub fn cache_bytes(&self) -> usize {
        self.caches.iter().map(|c| c.keys.bytes() + c.values.bytes()).sum::<usize>() + self.inkling_bytes()
    }

    fn per_layer_inputs(&self, feeds: &[Feed<'_>], xs: &[Vec<f32>]) -> Result<Option<Vec<Vec<f32>>>> {
        let (Some(table), Some(projection)) = (&self.per_layer_embedding, &self.per_layer_projection) else {
            return Ok(None);
        };
        let w = self.recipe.per_layer_width;
        let layers = self.layers.len();
        let scale = (w as f32).sqrt();
        let inv = 1.0 / (self.width as f32).sqrt();
        let half = 1.0 / 2f32.sqrt();
        let norm = self.per_layer_norm.as_ref().map(|w| NormWeights { weight: w.clone(), bias: None });
        let mut projected = full_rows(projection, xs)?;
        let mut token = vec![0.0f32; table.row_length()];
        for (feed, row) in feeds.iter().zip(projected.iter_mut()) {
            let id = match feed {
                Feed::Token(t) => *t as usize,
                Feed::Row(_) => 0,
            };
            quant::dequantize(table.kind, table.row(id)?, &mut token)?;
            for v in row.iter_mut() {
                *v *= inv;
            }
            for chunk in row.chunks_mut(w).take(layers) {
                let source = chunk.to_vec();
                apply_norm(chunk, &source, norm.as_ref(), Norm::Rms, self.recipe.eps);
            }
            for (p, t) in row.iter_mut().zip(&token) {
                *p = (*p + *t * scale) * half;
            }
        }
        Ok(Some(projected))
    }

    fn mix(&self, bank: &[&[f32]], current: &[f32], score: &[f32]) -> Vec<f32> {
        if bank.is_empty() {
            return current.to_vec();
        }
        let eps = self.recipe.eps;
        let rate = |x: &[f32]| -> f32 { normed(x, None, Norm::Rms, eps).iter().zip(score).map(|(a, b)| a * b).sum() };
        let mut scores: Vec<f32> = bank.iter().map(|b| rate(b)).collect();
        scores.push(rate(current));
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
        let total: f32 = exps.iter().sum();
        let mut out = vec![0.0f32; current.len()];
        for (b, e) in bank.iter().zip(&exps) {
            for (o, v) in out.iter_mut().zip(b.iter()) {
                *o += v * e / total;
            }
        }
        let last = exps[exps.len() - 1] / total;
        for (o, v) in out.iter_mut().zip(current) {
            *o += v * last;
        }
        out
    }

    fn mix_rows(&self, bank: &[Vec<Vec<f32>>], current: &[Vec<f32>], score: &[f32]) -> Vec<Vec<f32>> {
        (0..current.len())
            .map(|t| {
                let rows: Vec<&[f32]> = bank.iter().map(|b| &b[t][..]).collect();
                self.mix(&rows, &current[t], score)
            })
            .collect()
    }

    pub fn set_stream(&mut self, stream: std::sync::Arc<super::stream::Streamer<'a>>) {
        self.stream = Some(stream);
    }

    /// Gives the graph a GPU for its projections; every architecture on this path then multiplies on it.
    pub fn set_accelerator(&mut self, accelerator: Option<super::accel::Accelerator>) {
        self.accelerator = accelerator;
    }

    /// The GPU this graph's projections run on, if any.
    pub fn accelerator_name(&self) -> Option<String> {
        self.accelerator.as_ref().map(super::accel::Accelerator::name)
    }

    pub fn step(&mut self, feed: Feed<'_>, want_logits: bool) -> Result<()> {
        self.step_batch(std::slice::from_ref(&feed), if want_logits { Logits::Last } else { Logits::None })
    }

    pub fn step_batch(&mut self, feeds: &[Feed<'_>], logits: Logits) -> Result<()> {
        // The step runs on this thread, so the GPU is lent to it here (inside the caller's thread pool).
        let lent = self.accelerator.take();
        let (result, returned) = super::accel::with(lent, || self.step_batch_on(feeds, logits));
        self.accelerator = returned;
        result
    }

    /// Records the recurrent state at the current position (see `Anchor`); nothing for attention-only models.
    fn anchor(&mut self) {
        if !self.recurrent() || self.anchors.last().is_some_and(|anchor| anchor.length == self.length) {
            return;
        }
        if self.anchors.len() == ANCHORS {
            // Drop the anchor closest to the one before it (never the newest), so old anchors thin out instead of
            // vanishing.
            let crowded =
                (1..ANCHORS - 1).min_by_key(|i| self.anchors[*i].length - self.anchors[i - 1].length).unwrap_or(1);
            self.anchors.remove(crowded);
        }
        self.anchors.push(Anchor {
            length: self.length,
            states: self.states.clone(),
            rwkv_states: self.rwkv_states.clone(),
            inkling_conv: self.inkling_conv.clone(),
        });
    }

    fn step_batch_on(&mut self, feeds: &[Feed<'_>], logits: Logits) -> Result<()> {
        // A batch may be a draft under verification, cut back to its accepted part afterwards: anchor its start.
        if feeds.len() > 1 {
            self.anchor();
        }
        let count = feeds.len();
        ensure!(count > 0, "a step needs at least one input");
        ensure!(self.length + count <= self.capacity, "context window of {} tokens is full", self.capacity);
        if let Some(stream) = self.stream.as_deref() {
            stream.begin_token();
        }
        let eps = self.recipe.eps;
        self.tokens = feeds.iter().map(|f| if let Feed::Token(t) = f { *t } else { u32::MAX }).collect();
        let mut xs: Vec<Vec<f32>> = Vec::with_capacity(count);
        for feed in feeds {
            let mut x = vec![0.0f32; self.width];
            match feed {
                Feed::Token(t) => {
                    ensure!((*t as usize) < self.embedding.rows(), "token id {t} is outside the vocabulary");
                    quant::dequantize(self.embedding.kind, self.embedding.row(*t as usize)?, &mut x)?;
                    if self.recipe.embed_scale != 1.0 {
                        for v in x.iter_mut() {
                            *v *= self.recipe.embed_scale;
                        }
                    }
                }
                Feed::Row(row) => x.copy_from_slice(row),
            }
            xs.push(x);
        }
        let ple = self.per_layer_inputs(feeds, &xs)?;
        let position = self.length;
        if let Some(table) = &self.position_embedding {
            let mut row = vec![0.0f32; self.width];
            for (index, x) in xs.iter_mut().enumerate() {
                let at = (position + index).min(table.rows().saturating_sub(1));
                quant::dequantize(table.kind, table.row(at)?, &mut row)?;
                for (v, p) in x.iter_mut().zip(&row) {
                    *v += p;
                }
            }
        }
        if let Some(norm) = &self.embed_norm {
            xs = normed_rows(&xs, Some(norm), self.recipe.norm, eps);
        }
        if self.recipe.embed_rms {
            xs = normed_rows(&xs, None, Norm::Rms, eps);
        }
        let embed_skip = self.recipe.embed_skip.then(|| xs.clone());
        if self.recipe.value_residual {
            self.embedded = xs.clone();
        }
        if let Some(spec) = self.recipe.rwkv.clone() {
            xs = rwkv::forward(&self.rwkv_layers, &mut self.rwkv_states, &spec, xs, eps)?;
        } else if self.inkling.is_some() {
            xs = self.inkling_forward(xs, position)?;
        } else if self.zaya1.is_some() {
            xs = self.zaya1_forward(xs, position)?;
        } else if self.recipe.arch == "limite" {
            xs = self.limite_layers(xs, position)?;
        } else if self.recipe.attn_res_full {
            xs = self.full_residual_layers(xs, position)?;
        } else if self.recipe.arch == "beam" {
            xs = self.beam_layers(xs, position)?;
        } else if self.recipe.arch == "muse-spark" {
            xs = self.muse_spark_layers(xs, position)?;
        } else if self.recipe.altup > 0 {
            xs = self.gemma3n_layers(xs, ple.as_deref(), position)?;
        } else if let Some((lps, h_cycles, l_cycles)) = self.recipe.hrm {
            let init = self.hrm_init.clone().unwrap_or_else(|| vec![0.0; self.width]);
            let mut zh = std::mem::take(&mut xs);
            let mut zl: Vec<Vec<f32>> = vec![init; count];
            let sum = |a: &[Vec<f32>], b: &[Vec<f32>]| -> Vec<Vec<f32>> {
                a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect()).collect()
            };
            for h in 0..h_cycles {
                for l in 0..l_cycles {
                    zl = self.hrm_stack((h * (l_cycles + 1) + l) * lps, lps, sum(&zh, &zl), position)?;
                }
                zh = self.hrm_stack((h * (l_cycles + 1) + l_cycles) * lps, lps, sum(&zh, &zl), position)?;
            }
            xs = zh;
        } else if let Some(hc) = self.recipe.gated_hyper {
            let mut streams: Vec<Vec<f32>> = xs.iter().map(|x| x.repeat(hc)).collect();
            for il in 0..self.layers.len() {
                if self.layers[il].ngram.is_some() {
                    self.ngram_layer(il, &mut streams)?;
                }
                let (cur, inject) = self.gated_mix(
                    &streams,
                    self.layers[il].ghc_attn.as_ref().context("layer has no attention hyper-connection")?,
                    hc,
                )?;
                let a = self.mixer(il, &cur, position)?;
                inject_streams(&mut streams, &a, &inject, hc);
                let (cur, inject) = self.gated_mix(
                    &streams,
                    self.layers[il].ghc_ffn.as_ref().context("layer has no feed-forward hyper-connection")?,
                    hc,
                )?;
                let f = self.feed_forward(il, &cur, &cur)?;
                inject_streams(&mut streams, &f, &inject, hc);
            }
            xs = self.gated_mix(&streams, self.ghc_head.as_ref().context("model has no hyper-connection head")?, hc)?.0;
        } else if let Some(hc) = self.recipe.hyper {
            // Hyper-connections: hc parallel residual streams, each block reading a weighted sum of them and
            // writing its output back into every stream with its own weight.
            let w = self.width;
            let mut streams: Vec<Vec<f32>> = xs.iter().map(|x| x.repeat(hc.count)).collect();
            for il in 0..self.layers.len() {
                let (cur, post, comb) = self.hyper_pre(
                    &streams,
                    self.layers[il].hc_attn.as_ref().context("layer has no attention hyper-connection")?,
                    hc,
                )?;
                let a = self.mixer(il, &cur, position)?;
                hyper_post(&mut streams, &a, &post, comb.as_deref(), w);
                let (cur, post, comb) = self.hyper_pre(
                    &streams,
                    self.layers[il].hc_ffn.as_ref().context("layer has no feed-forward hyper-connection")?,
                    hc,
                )?;
                let h = normed_rows(&cur, self.layers[il].ffn_norm.as_ref(), self.recipe.norm, eps);
                let f = self.feed_forward(il, &h, &h)?;
                hyper_post(&mut streams, &f, &post, comb.as_deref(), w);
            }
            xs = match self.hc_head.as_ref() {
                Some(head) => self.hyper_pre(&streams, head, hc)?.0,
                // Without a head the streams are averaged (GLM-5-Next).
                None => streams
                    .iter()
                    .map(|s| {
                        let mut mean = vec![0.0f32; self.width];
                        for part in s.chunks(self.width) {
                            simd::axpy(&mut mean, 1.0 / hc.count as f32, part);
                        }
                        mean
                    })
                    .collect(),
            };
        } else if self.recipe.normed_residual {
            // MiniMax-01: each residual is the scaled output of the norm before it, not the stream itself.
            let scale = self.recipe.residual_scale;
            // Nemotron's searched layers, as llama.cpp runs them: no heads means no attention, heads without key/value
            // heads mean the output projection alone, and a layer without a feed-forward leaves the stream as it
            // found it (llama.cpp continues before writing the layer's result back).
            for il in 0..self.layers.len() {
                let h = normed_rows(&xs, self.layers[il].attn_norm.as_ref(), self.recipe.norm, eps);
                let mut a = self.mixer(il, &xs, position)?;
                for (o, r) in a.iter_mut().zip(&h) {
                    simd::axpy(o, scale, r);
                }
                let h2 = normed_rows(&a, self.layers[il].ffn_norm.as_ref(), self.recipe.norm, eps);
                let mut f = self.feed_forward(il, &h2, &h2)?;
                for (o, r) in f.iter_mut().zip(&h2) {
                    simd::axpy(o, scale, r);
                }
                xs = f;
            }
        } else if self.recipe.arch == "deci" {
            for il in 0..self.layers.len() {
                let layer = &self.layers[il];
                let mut next = xs.clone();
                if let Some(wo) = &layer.linear_attention {
                    let h = normed_rows(&xs, layer.attn_norm.as_ref(), self.recipe.norm, eps);
                    add_into(&mut next, &full_rows(wo, &h)?);
                } else if layer.attention.is_some() {
                    let a = self.mixer(il, &xs, position)?;
                    add_into(&mut next, &a);
                }
                let layer = &self.layers[il];
                if layer.dense.is_none() && layer.experts.is_none() {
                    continue;
                }
                let h = normed_rows(&next, layer.ffn_norm.as_ref(), self.recipe.norm, eps);
                let f = self.feed_forward(il, &h, &h)?;
                add_into(&mut next, &f);
                xs = next;
            }
        } else if self.recipe.single_op {
            for il in 0..self.layers.len() {
                let layer = &self.layers[il];
                let a = if layer.attention.is_some() || layer.mamba.is_some() || layer.short.is_some() {
                    self.mixer(il, &xs, position)?
                } else {
                    let h = normed_rows(&xs, layer.attn_norm.as_ref(), self.recipe.norm, eps);
                    self.feed_forward(il, &h, &h)?
                };
                add_into(&mut xs, &a);
            }
        } else if self.recipe.attn_res_block > 0 {
            let block = self.recipe.attn_res_block;
            let mut bank: Vec<Vec<Vec<f32>>> = Vec::new();
            for il in 0..self.layers.len() {
                let scores = self.layers[il].res_scores.clone();
                let input = match &scores {
                    Some((a, _)) => self.mix_rows(&bank, &xs, a),
                    None => xs.clone(),
                };
                let banked = il % block == 0;
                if banked {
                    bank.push(xs.clone());
                }
                let a = self.mixer(il, &input, position)?;
                if banked {
                    xs = a;
                } else {
                    add_into(&mut xs, &a);
                }
                let input = match &scores {
                    Some((_, f)) => self.mix_rows(&bank, &xs, f),
                    None => xs.clone(),
                };
                let h = normed_rows(&input, self.layers[il].ffn_norm.as_ref(), self.recipe.norm, eps);
                let f = self.feed_forward(il, &h, &h)?;
                add_into(&mut xs, &f);
            }
            if let Some(score) = &self.output_res_score {
                xs = self.mix_rows(&bank, &xs, score);
            }
        } else {
            for il in 0..self.layers.len() {
                if let Some(capture) = self.capture.as_mut() {
                    capture.resize(capture.len().max(self.layers.len() + 1), Vec::new());
                    xs.iter().for_each(|x| capture[il].extend_from_slice(x));
                }
                let layer_input =
                    (self.recipe.router_from_input || self.layers[il].moe_norm.is_some()).then(|| xs.clone());
                let mut a = self.mixer(il, &xs, position)?;
                let layer = &self.layers[il];
                let recipe = &self.recipe;
                if let Some(post) = &layer.attn_post {
                    a = normed_rows(&a, Some(post), recipe.norm, recipe.post_norm_eps.unwrap_or(eps));
                }
                scale_rows(&mut a, recipe.residual_scale);
                match recipe.residual {
                    Residual::Parallel => {
                        // GPT-NeoX normalizes the feed-forward's input separately; Phi-2, Falcon and Command R reuse
                        // the attention norm.
                        let h = match layer.ffn_norm.as_ref().or(layer.attn_norm.as_ref()) {
                            Some(n) => normed_rows(&xs, Some(n), recipe.norm, eps),
                            None if recipe.bare_norm => normed_rows(&xs, None, recipe.norm, eps),
                            None => xs.clone(),
                        };
                        let f = self.feed_forward(il, &h, &h)?;
                        add_into(&mut xs, &a);
                        add_into(&mut xs, &f);
                    }
                    Residual::Sequential => {
                        add_into(&mut xs, &a);
                        let mut f = if recipe.gemma4 && layer.experts.is_some() {
                            self.gemma4_mixture(il, &xs)?
                        } else {
                            let h = match &layer.ffn_norm {
                                Some(n) => normed_rows(&xs, Some(n), recipe.norm, eps),
                                None if recipe.bare_norm => normed_rows(&xs, None, recipe.norm, eps),
                                None => xs.clone(),
                            };
                            let router = match &layer_input {
                                Some(input) if recipe.router_from_input => input.as_slice(),
                                _ => h.as_slice(),
                            };
                            match (&layer.moe_norm, &layer.experts, &layer.dense, recipe.dense_moe_scale) {
                                (Some(norm), Some(experts), Some(dense), _) => {
                                    let mut f = self.run_dense(dense, &h)?;
                                    let m_in = normed_rows(
                                        layer_input.as_deref().unwrap_or(&xs),
                                        Some(norm),
                                        recipe.norm,
                                        eps,
                                    );
                                    add_into(&mut f, &self.mixture(il, experts, &m_in, &m_in, None)?);
                                    f
                                }
                                (None, Some(experts), Some(dense), Some(scale)) => {
                                    let mut f = self.run_dense(dense, &h)?;
                                    add_into(&mut f, &self.mixture(il, experts, &h, router, None)?);
                                    scale_rows(&mut f, scale);
                                    f
                                }
                                _ => self.feed_forward(il, &h, router)?,
                            }
                        };
                        if let Some(post) = &layer.ffn_post {
                            f = normed_rows(&f, Some(post), recipe.norm, recipe.post_norm_eps.unwrap_or(eps));
                        }
                        scale_rows(&mut f, recipe.residual_scale);
                        add_into(&mut xs, &f);
                    }
                }
                if let (Some((gate, proj, post)), Some(inputs)) = (&layer.ple, &ple) {
                    let w = recipe.per_layer_width;
                    let mut g = full_rows(gate, &xs)?;
                    for (row, input) in g.iter_mut().zip(inputs) {
                        for (v, s) in row.iter_mut().zip(&input[il * w..(il + 1) * w]) {
                            *v = gelu(*v) * s;
                        }
                    }
                    let pr = normed_rows(&full_rows(proj, &g)?, Some(post), Norm::Rms, eps);
                    add_into(&mut xs, &pr);
                }
                if recipe.embed_skip {
                    if let Some(skip) = &embed_skip {
                        for (x, s) in xs.iter_mut().zip(skip) {
                            simd::axpy(x, layer.out_scale, s);
                        }
                    }
                } else {
                    scale_rows(&mut xs, layer.out_scale);
                }
                // Nanbeige: the output norm closes every pass over the looped stack but the last.
                let recipe = &self.recipe;
                if recipe.loops > 1 && recipe.loop_norm {
                    let phys = self.layers.len() / recipe.loops;
                    if (il + 1) % phys == 0 && il + 1 < self.layers.len() {
                        xs = normed_rows(&xs, self.output_norm.as_ref(), recipe.norm, eps);
                    }
                }
            }
        }
        if self.capture.is_some() {
            let last = normed_rows(&xs, self.output_norm.as_ref(), self.recipe.norm, eps);
            if let Some(capture) = self.capture.as_mut() {
                let at = self.layers.len();
                capture.resize(capture.len().max(at + 1), Vec::new());
                last.iter().for_each(|x| capture[at].extend_from_slice(x));
            }
        }
        if self.keep_finals {
            let at = self.length;
            let rows = normed_rows(&xs, self.output_norm.as_ref(), self.recipe.norm, eps);
            self.finals.extend(rows.into_iter().enumerate().map(|(i, row)| (at + i, row)));
            // A long prompt only needs its last stretch: the head starts again from what is kept.
            if self.finals.len() > FINALS_KEPT {
                self.finals.drain(..self.finals.len() - FINALS_KEPT);
            }
        }
        self.length += count;
        let length = self.length;
        for cache in &mut self.caches {
            cache.trim(length);
        }
        self.inkling_trim(length);
        if count > 1 || self.anchors.last().is_none_or(|anchor| length - anchor.length >= ANCHOR_SPACING) {
            self.anchor();
        }
        let chosen: Vec<Vec<f32>> = match logits {
            Logits::None => return Ok(()),
            // HRM's stacks end in a norm of their own.
            Logits::Last if self.recipe.hrm.is_some() => vec![xs[count - 1].clone()],
            Logits::All if self.recipe.hrm.is_some() => xs.clone(),
            // Qwen4-exp's hyper-connection head carries the final norm.
            Logits::Last if self.recipe.gated_hyper.is_some() => vec![xs[count - 1].clone()],
            Logits::All if self.recipe.gated_hyper.is_some() => xs.clone(),
            Logits::Last => vec![normed(&xs[count - 1], self.output_norm.as_ref(), self.recipe.norm, eps)],
            Logits::All => normed_rows(&xs, self.output_norm.as_ref(), self.recipe.norm, eps),
        };
        let recipe = &self.recipe;
        let mut out = full_rows(&self.output, &chosen)?;
        for row in out.iter_mut() {
            add(row, self.output_bias.as_deref());
            if recipe.logit_scale != 1.0 {
                for v in row.iter_mut() {
                    *v *= recipe.logit_scale;
                }
            }
            if recipe.final_softcap > 0.0 {
                let cap = recipe.final_softcap;
                for v in row.iter_mut() {
                    *v = cap * (*v / cap).tanh();
                }
            }
            if let Some([scale, shift, temp]) = recipe.final_sigmoid {
                row.iter_mut().for_each(|v| *v = scale * sigmoid((*v + shift) / temp));
            }
            if let Some((from, to)) = recipe.suppress_logits {
                let end = to.min(row.len());
                row[from.min(end)..end].iter_mut().for_each(|v| *v = -f32::MAX);
            }
            row.truncate(self.vocab);
        }
        if logits == Logits::All {
            self.all_logits = out.concat();
        }
        self.logits = out.pop().unwrap_or_default();
        Ok(())
    }

    /// Reads the streams: per token, the weights come from the RMS-normed streams; returns the mix and, for
    /// layer blocks (whose logits are twice the stream count), the write-back weights.
    /// Also returns, with Sinkhorn mixing (DeepSeek V4), each token's stream-to-stream residual weights
    /// `comb[dst + src * hc]`.
    #[allow(clippy::type_complexity)]
    fn hyper_pre(
        &self,
        streams: &[Vec<f32>],
        hy: &Hyper<'_>,
        hc: super::recipe::HyperSpec,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)> {
        let w = self.width;
        let n = hc.count;
        let flat = normed_rows(streams, None, Norm::Rms, self.recipe.eps);
        let mixes = full_rows(&hy.mix, &flat)?;
        let mut cur = Vec::with_capacity(streams.len());
        let mut post = Vec::with_capacity(streams.len());
        let mut combs = Vec::with_capacity(streams.len());
        for (s, m) in streams.iter().zip(&mixes) {
            let pre: Vec<f32> = (0..n).map(|i| sigmoid(m[i] * hy.scale[0] + hy.base[i]) + hc.eps).collect();
            let mut x = vec![0.0f32; w];
            for (i, p) in pre.iter().enumerate() {
                simd::axpy(&mut x, *p, &s[i * w..(i + 1) * w]);
            }
            cur.push(x);
            if m.len() >= 2 * n {
                post.push(
                    (0..n)
                        .map(|i| hc.magnitude * sigmoid(m[n + i] * hy.scale[1] + hy.base[n + i]) + hc.post_eps)
                        .collect(),
                );
            }
            if hc.sinkhorn > 0 && m.len() >= (2 + n) * n {
                let mut comb: Vec<f32> = (0..n * n).map(|k| m[2 * n + k] * hy.scale[2] + hy.base[2 * n + k]).collect();
                // Softmax over destinations for each source, then alternate source and destination sums to one.
                for src in 0..n {
                    let col = &mut comb[src * n..(src + 1) * n];
                    let peak = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let total: f32 = col.iter().map(|v| (v - peak).exp()).sum();
                    col.iter_mut().for_each(|v| *v = (*v - peak).exp() / total + hc.eps);
                }
                let by_dst = |comb: &mut Vec<f32>| {
                    for dst in 0..n {
                        let total: f32 = (0..n).map(|src| comb[dst + src * n]).sum::<f32>() + hc.eps;
                        (0..n).for_each(|src| comb[dst + src * n] /= total);
                    }
                };
                let by_src = |comb: &mut Vec<f32>| {
                    for src in 0..n {
                        let total: f32 = comb[src * n..(src + 1) * n].iter().sum::<f32>() + hc.eps;
                        comb[src * n..(src + 1) * n].iter_mut().for_each(|v| *v /= total);
                    }
                };
                by_dst(&mut comb);
                for _ in 1..hc.sinkhorn {
                    by_src(&mut comb);
                    by_dst(&mut comb);
                }
                combs.push(comb);
            }
        }
        Ok((cur, post, (!combs.is_empty()).then_some(combs)))
    }

    /// DeepSeek V4 attention, token by token: one shared key/value head (keys are values) over a sliding window
    /// of raw keys plus the compressed blocks finished so far (for ratio 4, those the lightning indexer ranks
    /// highest), with sinks; the output is rotated back and projected per head group.
    fn dsv4_layer(&mut self, il: usize, h: &[Vec<f32>], position: usize) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, .. } = self;
        let spec = recipe.dsv4.clone().context("missing DeepSeek V4 settings")?;
        let layer = &layers[il];
        let w = layer.dsv4.as_ref().context("missing DeepSeek V4 weights")?;
        let (heads, dim, rot) = (layer.plan.heads, layer.plan.head_k, layer.plan.rope_dims);
        let eps = recipe.eps;
        let compressed = w.ratio != 0;
        // Compressed layers rotate with the compression base and the model's YaRN; window-only layers plainly.
        let (base, freq_scale, declared) = if compressed {
            (spec.compress_base, layer.plan.freq_scale, recipe.declared)
        } else {
            (layer.plan.rope_base, 1.0, None)
        };
        let attn_factor = match declared {
            Some(y) if y.ext_factor != 0.0 => 1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln()),
            _ => 1.0,
        };
        let mut freqs = frequencies(rot, base, None);
        let mut comp_freqs = frequencies(rot, spec.compress_base, None);
        if let Some(reach) = recipe.reach {
            if compressed {
                reach_frequencies(&reach, &mut freqs, freq_scale);
            }
            reach_frequencies(&reach, &mut comp_freqs, layer.plan.freq_scale);
        }
        let comp_declared = recipe.declared;
        let comp_scale = layer.plan.freq_scale;
        let comp_factor = match comp_declared {
            Some(y) if y.ext_factor != 0.0 => 1.0 / (1.0 + 0.1 * (1.0 / comp_scale).ln()),
            _ => 1.0,
        };
        // Rotary pairs on the last `rot` dimensions of each `size` chunk; `back` undoes it.
        let rotate = |v: &mut [f32],
                      size: usize,
                      pos: usize,
                      (f, base): (&[f32], f32),
                      scale: f32,
                      factor: f32,
                      y: Option<Declared>,
                      back: bool| {
            let (cos, sin) = cascade_reach::angles(f, rot, pos, scale, base, factor, y);
            for chunk in v.chunks_mut(size) {
                cascade_reach::rotate(
                    &mut chunk[size - rot..],
                    rot,
                    rot,
                    cascade_reach::Layout::Pairs,
                    &cos,
                    &sin,
                    back,
                );
            }
        };
        let qa = normed_rows(
            &full_rows(&w.q_a, h)?,
            Some(&NormWeights { weight: w.q_a_norm.clone(), bias: None }),
            Norm::Rms,
            eps,
        );
        let mut qs = full_rows(&w.q_b, &qa)?;
        let mut kvs = normed_rows(
            &full_rows(&w.kv, h)?,
            Some(&NormWeights { weight: w.kv_norm.clone(), bias: None }),
            Norm::Rms,
            eps,
        );
        let comp_rows = match &w.compressor {
            Some(c) => Some((full_rows(&c.kv, h)?, full_rows(&c.gate, h)?)),
            None => None,
        };
        let index_rows = match &w.indexer {
            Some((q_b, proj, c)) => {
                Some((full_rows(q_b, &qa)?, full_rows(proj, h)?, full_rows(&c.kv, h)?, full_rows(&c.gate, h)?))
            }
            None => None,
        };
        let compress = |c: &Compressor<'_>, rows: &[(Vec<f32>, Vec<f32>)], pos: usize| -> Vec<f32> {
            let start = pos + 1 - c.ratio;
            let d = c.width;
            let mut out = vec![0.0f32; d];
            for (k, slot) in out.iter_mut().enumerate() {
                let mut pairs: Vec<(f32, f32)> = Vec::with_capacity(2 * c.ratio);
                if c.overlap {
                    for j in 0..c.ratio {
                        match (start + j).checked_sub(c.ratio) {
                            Some(p) => pairs.push((rows[p].1[k], rows[p].0[k])),
                            None => pairs.push((f32::NEG_INFINITY, 0.0)),
                        }
                    }
                    for j in 0..c.ratio {
                        pairs.push((rows[start + j].1[d + k], rows[start + j].0[d + k]));
                    }
                } else {
                    for j in 0..c.ratio {
                        pairs.push((rows[start + j].1[k], rows[start + j].0[k]));
                    }
                }
                let peak = pairs.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = pairs.iter().map(|p| (p.0 - peak).exp()).sum();
                *slot = pairs.iter().map(|p| (p.0 - peak).exp() * p.1).sum::<f32>() / total;
            }
            let mut out = normed(&out, Some(&NormWeights { weight: c.norm.clone(), bias: None }), Norm::Rms, eps);
            rotate(
                &mut out,
                d,
                start,
                (&comp_freqs, spec.compress_base),
                comp_scale,
                comp_factor,
                comp_declared,
                false,
            );
            out
        };
        let st = &mut states[il].dsv4;
        let scale = layer.plan.scale;
        let mut outs = Vec::with_capacity(h.len());
        for t in 0..h.len() {
            let pos = position + t;
            let q = &mut qs[t];
            norm_parts(q, dim, None, Norm::Rms, eps);
            rotate(q, dim, pos, (&freqs, base), freq_scale, attn_factor, declared, false);
            let kv = &mut kvs[t];
            rotate(kv, dim, pos, (&freqs, base), freq_scale, attn_factor, declared, false);
            st.raw.push(kv.clone());
            if let (Some(c), Some((ckv, cgate))) = (&w.compressor, &comp_rows) {
                let ape = &c.ape[(pos % c.ratio) * cgate[t].len()..(pos % c.ratio + 1) * cgate[t].len()];
                st.rows.push((ckv[t].clone(), cgate[t].iter().zip(ape).map(|(a, b)| a + b).collect()));
                if (pos + 1).is_multiple_of(c.ratio) {
                    let block = compress(c, &st.rows, pos);
                    st.blocks.push(block);
                }
            }
            if let (Some((_, _, c)), Some((_, _, ikv, igate))) = (&w.indexer, &index_rows) {
                let ape = &c.ape[(pos % c.ratio) * igate[t].len()..(pos % c.ratio + 1) * igate[t].len()];
                st.index_rows.push((ikv[t].clone(), igate[t].iter().zip(ape).map(|(a, b)| a + b).collect()));
                if (pos + 1).is_multiple_of(c.ratio) {
                    let block = compress(c, &st.index_rows, pos);
                    st.index_blocks.push(block);
                }
            }
            let visible = (pos + 1).checked_div(w.ratio).unwrap_or(0);
            let mut chosen: Vec<usize> = (0..visible).collect();
            if let (Some((_, _, _)), Some((iq, iw, _, _))) = (&w.indexer, &index_rows)
                && visible > spec.top_k
            {
                let idim = spec.indexer_dim;
                let mut iq = iq[t].clone();
                rotate(
                    &mut iq,
                    idim,
                    pos,
                    (&comp_freqs, spec.compress_base),
                    comp_scale,
                    comp_factor,
                    comp_declared,
                    false,
                );
                let norm = 1.0 / ((idim * spec.indexer_heads) as f32).sqrt();
                let mut scored: Vec<(usize, f32)> = (0..visible)
                    .map(|j| {
                        let key = &st.index_blocks[j];
                        let score = (0..spec.indexer_heads)
                            .map(|hd| simd::dot(&iq[hd * idim..(hd + 1) * idim], key).max(0.0) * iw[t][hd] * norm)
                            .sum();
                        (j, score)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                chosen = scored.into_iter().take(spec.top_k).map(|x| x.0).collect();
            }
            let first = (pos + 1).saturating_sub(spec.window);
            let keys: Vec<&[f32]> = st.raw[first..=pos]
                .iter()
                .map(Vec::as_slice)
                .chain(chosen.iter().map(|j| st.blocks[*j].as_slice()))
                .collect();
            let mut out = vec![0.0f32; heads * dim];
            for hd in 0..heads {
                let qh = &q[hd * dim..(hd + 1) * dim];
                let scores: Vec<f32> = keys.iter().map(|k| simd::dot(qh, k) * scale).collect();
                let sink = w.sinks[hd];
                let peak = scores.iter().copied().fold(sink, f32::max);
                let total: f32 = scores.iter().map(|s| (s - peak).exp()).sum::<f32>() + (sink - peak).exp();
                let target = &mut out[hd * dim..(hd + 1) * dim];
                for (s, k) in scores.iter().zip(&keys) {
                    simd::axpy(target, (s - peak).exp() / total, k);
                }
            }
            rotate(&mut out, dim, pos, (&freqs, base), freq_scale, attn_factor, declared, true);
            outs.push(out);
        }
        // Each group of heads goes through its own low-rank projection before the shared output.
        let group = heads * dim / spec.out_groups;
        let mut lowered = vec![Vec::with_capacity(spec.out_rank * spec.out_groups); outs.len()];
        for g in 0..spec.out_groups {
            let parts: Vec<Vec<f32>> = outs.iter().map(|o| o[g * group..(g + 1) * group].to_vec()).collect();
            let projected = apply_range(&w.out_a, g * spec.out_rank, spec.out_rank, &quantize(&parts))?;
            for (l, p) in lowered.iter_mut().zip(projected) {
                l.extend(p);
            }
        }
        full_rows(&w.out_b, &lowered)
    }

    /// Normalizes each stream with its own weights, then mixes them by a low-rank sigmoid gate into one row;
    /// also returns the per-stream injection logits when the module has them.
    fn gated_mix(&self, streams: &[Vec<f32>], g: &GatedHyper<'_>, hc: usize) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let w = self.width;
        let eps = self.recipe.eps;
        let xn: Vec<Vec<f32>> = streams
            .iter()
            .map(|s| {
                let mut out = s.clone();
                norm_parts(&mut out, w, Some(&g.norm), Norm::Rms, eps);
                out
            })
            .collect();
        let mut lo = full_rows(&g.down, &xn)?;
        for v in lo.iter_mut().flatten() {
            let x = *v / hc as f32;
            *v = x / (1.0 + (-x).exp());
        }
        let gate = full_rows(&g.up, &lo)?;
        let mixed = xn
            .iter()
            .zip(&gate)
            .map(|(x, gt)| {
                let mut out = vec![0.0f32; w];
                for (i, o) in out.iter_mut().enumerate() {
                    *o = (0..hc).map(|s| x[s * w + i] / (1.0 + (-gt[s * w + i]).exp())).sum::<f32>() / hc as f32;
                }
                out
            })
            .collect();
        let inject = match &g.inject {
            Some(t) => full_rows(t, &xn)?,
            None => Vec::new(),
        };
        Ok((mixed, inject))
    }

    /// Qwen4-exp's n-gram embeddings: hashed rows for the token and the n-grams ending at it, gated per stream
    /// against the streams, plus a dilated causal conv over the gated rows, all added to the streams.
    fn ngram_layer(&mut self, il: usize, streams: &mut [Vec<f32>]) -> Result<()> {
        let spec = self.recipe.ngram.clone().context("missing n-gram settings")?;
        let table = self.per_layer_embedding.as_ref().context("model has no n-gram table")?;
        let (w, eps) = (self.width, self.recipe.eps);
        let hc = self.recipe.gated_hyper.unwrap_or(1);
        let heads = (spec.ngram - 1) * spec.per_gram;
        let mut embs = Vec::with_capacity(streams.len());
        let state = &mut self.states[il];
        let mut row = vec![0.0f32; table.row_length()];
        for t in 0..streams.len() {
            let token = match self.tokens.get(t) {
                Some(id) if *id != u32::MAX => *id,
                _ => spec.image,
            };
            let mut ctx = vec![token as u64];
            let mut cut = false;
            for s in 1..spec.ngram {
                let prev = state.ngram_tokens.len().checked_sub(s).map(|i| state.ngram_tokens[i]);
                cut = cut || prev.is_none_or(|p| p == spec.eos);
                ctx.push(if cut { spec.eos as u64 } else { prev.unwrap_or(spec.eos) as u64 });
            }
            state.ngram_tokens.push(token);
            let mut emb = Vec::with_capacity(heads * row.len());
            for n in 2..=spec.ngram {
                let mut mixed = ctx[0].wrapping_mul(spec.multipliers[0]);
                #[allow(clippy::needless_range_loop)]
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(spec.multipliers[j]);
                }
                for g in 0..spec.per_gram {
                    let h = (n - 2) * spec.per_gram + g;
                    let at = (mixed % spec.sizes[h] + spec.offsets[h]) as usize;
                    quant::dequantize(table.kind, table.row(at)?, &mut row)?;
                    emb.extend_from_slice(&row);
                }
            }
            embs.push(emb);
        }
        let ng = self.layers[il].ngram.as_ref().context("missing n-gram weights")?;
        let keys = full_rows(&ng.key, &embs)?;
        let values = full_rows(&ng.value, &embs)?;
        let hist = (spec.kernel - 1) * spec.ngram;
        let state = &mut self.states[il];
        for ((stream, mut key), value) in streams.iter_mut().zip(keys).zip(values) {
            norm_parts(&mut key, w, Some(&ng.norm_key), Norm::Rms, eps);
            let mut query = stream.clone();
            norm_parts(&mut query, w, Some(&ng.norm_query), Norm::Rms, eps);
            let mut gated = Vec::with_capacity(hc * w);
            for s in 0..hc {
                let score = simd::dot(&key[s * w..(s + 1) * w], &query[s * w..(s + 1) * w]) / (w as f32).sqrt();
                let x = score.signum() * score.abs().max(1e-6).sqrt() * if score == 0.0 { 0.0 } else { 1.0 };
                let gate = 1.0 / (1.0 + (-x).exp());
                gated.extend(value.iter().map(|v| v * gate));
            }
            let mut normalized = gated.clone();
            norm_parts(&mut normalized, w, Some(&ng.norm_conv), Norm::Rms, eps);
            state.ngram_rows.push(normalized);
            let now = state.ngram_rows.len() - 1;
            for (c, out) in stream.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for k in 0..spec.kernel {
                    let lag = (spec.kernel - 1 - k) * spec.ngram;
                    if let Some(at) = now.checked_sub(lag) {
                        acc += ng.conv[c * spec.kernel + k] * state.ngram_rows[at][c];
                    }
                }
                *out += gated[c] + acc / (1.0 + (-acc).exp());
            }
            if state.ngram_rows.len() > hist + 1 {
                state.ngram_rows.remove(0);
            }
        }
        Ok(())
    }

    fn lightning_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, .. } = self;
        let layer = &layers[il];
        let lt = layer.lightning.as_ref().context("missing lightning weights")?;
        let (heads, dim) = (layer.plan.heads, layer.plan.head_k);
        let mut qkv = full_rows(&lt.qkv, h)?;
        qkv.iter_mut().flatten().for_each(|v| *v = silu(*v));
        let gates = full_rows(&lt.gate, h)?;
        let state = &mut states[il].state;
        if state.len() != heads * dim * dim {
            *state = vec![0.0; heads * dim * dim];
        }
        let norm = NormWeights { weight: lt.norm.clone(), bias: None };
        let mut out = Vec::with_capacity(h.len());
        for (row, gate) in qkv.iter().zip(&gates) {
            let mut o = vec![0.0f32; heads * dim];
            for hd in 0..heads {
                let base = hd * 3 * dim;
                let (q, k, v) =
                    (&row[base..base + dim], &row[base + dim..base + 2 * dim], &row[base + 2 * dim..base + 3 * dim]);
                let decay = (-lt.slopes[hd]).exp();
                let s = &mut state[hd * dim * dim..(hd + 1) * dim * dim];
                // S = e^-slope S + k v^T, then o = q S (rows of S indexed by the key dimension).
                for (a, ka) in k.iter().enumerate() {
                    let srow = &mut s[a * dim..(a + 1) * dim];
                    for (sv, vv) in srow.iter_mut().zip(v) {
                        *sv = *sv * decay + ka * vv;
                    }
                }
                let target = &mut o[hd * dim..(hd + 1) * dim];
                for (a, qa) in q.iter().enumerate() {
                    simd::axpy(target, *qa, &s[a * dim..(a + 1) * dim]);
                }
            }
            let mut o = normed(&o, Some(&norm), Norm::Rms, recipe.eps);
            for (v, g) in o.iter_mut().zip(gate) {
                *v *= sigmoid(*g);
            }
            out.push(o);
        }
        full_rows(&lt.output, &out)
    }

    /// One pass of an HRM stack: pre-norm layers in their cache slots, then a weightless RMS norm.
    fn hrm_stack(
        &mut self,
        first: usize,
        count: usize,
        mut x: Vec<Vec<f32>>,
        position: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        for il in first..first + count {
            let a = self.mixer(il, &x, position)?;
            add_into(&mut x, &a);
            let h = normed_rows(&x, None, Norm::Rms, eps);
            let f = self.feed_forward(il, &h, &h)?;
            add_into(&mut x, &f);
        }
        Ok(normed_rows(&x, None, Norm::Rms, eps))
    }

    /// Gemma 3n's layers as llama.cpp runs them: `n` AltUp streams (the first is the active one) predicted from
    /// each other before every layer and corrected by the layer's output after it, Laurel's low-rank branch beside
    /// attention, activation sparsity on the first ten feed-forwards, and per-layer inputs added to the other streams.
    fn gemma3n_layers(
        &mut self,
        xs: Vec<Vec<f32>>,
        ple: Option<&[Vec<f32>]>,
        position: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let n = self.recipe.altup;
        let (width, eps) = (self.width, self.recipe.eps);
        let magnitude = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let rescale = |rows: &mut [Vec<f32>], target: &[f32]| {
            for (row, t) in rows.iter_mut().zip(target) {
                let m = magnitude(row);
                if m > 0.0 {
                    row.iter_mut().for_each(|v| *v *= t / m);
                }
            }
        };
        let target: Vec<f32> = xs.iter().map(|x| magnitude(x)).collect();
        let proj = self.altup_proj.as_ref().context("Gemma 3n has no altup_proj")?;
        let mut streams: Vec<Vec<Vec<f32>>> = vec![xs.clone()];
        let acts = quantize(&xs);
        for j in 1..n {
            let mut extra = apply_range(proj, (j - 1) * width, width, &acts)?;
            rescale(&mut extra, &target);
            streams.push(extra);
        }
        let router_modalities = |altup: &AltUp<'_>, x: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
            let mut normed = normed_rows(x, Some(&altup.router_norm), Norm::Rms, eps);
            scale_rows(&mut normed, 1.0 / width as f32);
            let mut m = full_rows(&altup.router, &normed)?;
            m.iter_mut().for_each(|row| row.iter_mut().for_each(|v| *v = v.tanh()));
            Ok(m)
        };
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let pw = self.recipe.per_layer_width;
        for il in 0..self.layers.len() {
            let layer = &self.layers[il];
            let altup = layer.altup.as_ref().context("Gemma 3n layer has no AltUp weights")?;
            // Predict every stream from all of them, with coefficients routed from the active stream.
            let modalities = router_modalities(altup, &streams[0])?;
            let coefs = full_rows(&altup.predict_coef, &modalities)?;
            let rows = streams[0].len();
            let mut preds: Vec<Vec<Vec<f32>>> = streams.clone();
            for t in 0..rows {
                for j in 0..n {
                    for i in 0..n {
                        let c = coefs[t][j * n + i];
                        if c != 0.0 {
                            simd::axpy(&mut preds[j][t], c, &streams[i][t]);
                        }
                    }
                }
            }
            let active = preds[0].clone();
            let cur = normed_rows(&active, layer.attn_norm.as_ref(), Norm::Rms, eps);
            // Laurel: a low-rank branch on the normed input, added back to it.
            let mut laurel = normed_rows(
                &full_rows(&altup.laurel_r, &full_rows(&altup.laurel_l, &cur)?)?,
                Some(&altup.laurel_post_norm),
                Norm::Rms,
                eps,
            );
            add_into(&mut laurel, &cur);
            let mut a = self.attention(il, &cur, position)?;
            let layer = &self.layers[il];
            let altup = layer.altup.as_ref().context("Gemma 3n layer has no AltUp weights")?;
            a = normed_rows(&a, layer.attn_post.as_ref(), Norm::Rms, eps);
            add_into(&mut a, &active);
            add_into(&mut a, &laurel);
            scale_rows(&mut a, half);
            let attn_laurel = a;
            let h = normed_rows(&attn_laurel, layer.ffn_norm.as_ref(), Norm::Rms, eps);
            let dense = layer.dense.as_ref().context("Gemma 3n layer has no feed-forward")?;
            let hacts = quantize(&h);
            let up = apply(&dense.up, &hacts)?;
            let mut gate = apply(dense.gate.as_ref().context("Gemma 3n feed-forward has no gate")?, &hacts)?;
            for (g, u) in gate.iter_mut().zip(&up) {
                if il < 10 {
                    // Activation sparsity: keep what lies above the 95th percentile of a normal fit to the row.
                    let count = g.len() as f32;
                    let mean = g.iter().sum::<f32>() / count;
                    let std = (g.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (count - 1.0)).sqrt();
                    let cutoff = mean + std * 1.644_853_4;
                    g.iter_mut().for_each(|v| *v = (*v - cutoff).max(0.0));
                }
                g.iter_mut().zip(u).for_each(|(v, u)| *v = gelu(*v) * u);
            }
            let mut f = normed_rows(&full_rows(&dense.down, &gate)?, layer.ffn_post.as_ref(), Norm::Rms, eps);
            add_into(&mut f, &attn_laurel);
            // Correct every prediction by the innovation of the active stream.
            let modalities = router_modalities(altup, &f)?;
            let corrections = full_rows(&altup.correct_coef, &modalities)?;
            for t in 0..rows {
                let innovation: Vec<f32> = f[t].iter().zip(&preds[0][t]).map(|(a, p)| a - p).collect();
                for j in 0..n {
                    simd::axpy(&mut preds[j][t], corrections[t][j] + 1.0, &innovation);
                }
            }
            // Per-layer inputs, gated by the corrected active stream, go into the other streams.
            if let (Some((gate_w, proj_w, post)), Some(inputs)) = (&layer.ple, ple) {
                let first: Vec<Vec<f32>> =
                    preds[0].iter().map(|r| r.iter().zip(&altup.correct_scale).map(|(v, s)| v * s).collect()).collect();
                let mut g = full_rows(gate_w, &first)?;
                for (row, input) in g.iter_mut().zip(inputs) {
                    for (v, s) in row.iter_mut().zip(&input[il * pw..(il + 1) * pw]) {
                        *v = gelu(*v) * s;
                    }
                }
                let pr = normed_rows(&full_rows(proj_w, &g)?, Some(post), Norm::Rms, eps);
                for stream in preds.iter_mut().skip(1) {
                    add_into(stream, &pr);
                }
            }
            streams = preds;
        }
        // Merge the streams back: the others are projected out, rescaled to the active one and averaged with it.
        let target: Vec<f32> = streams[0].iter().map(|x| magnitude(x)).collect();
        let unembd = self.altup_unembd.as_ref().context("Gemma 3n has no altup_unembd_proj")?;
        let mut out = streams[0].clone();
        #[allow(clippy::needless_range_loop)]
        for j in 1..n {
            let mut back = apply_range(unembd, (j - 1) * width, width, &quantize(&streams[j]))?;
            rescale(&mut back, &target);
            add_into(&mut out, &back);
        }
        scale_rows(&mut out, 1.0 / n as f32);
        Ok(out)
    }

    /// Limite: each layer may read a learned mix of earlier layer inputs (MUDD) for its attention input and its
    /// residual, and scales both residuals.
    fn limite_layers(&mut self, mut xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        let mut hist: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len());
        for il in 0..self.layers.len() {
            hist.push(xs);
            let current = &hist[il];
            let (cur, resid) = match &self.layers[il].mudd {
                Some((down, up, bias)) => {
                    let taps = &self.recipe.mudd_taps[il];
                    let n = taps.len();
                    ensure!(n > 0 && taps.iter().all(|&t| t <= il), "layer {il} has invalid dense connection taps");
                    let mut w = apply(down, &quantize(&normed_rows(current, None, Norm::Rms, eps)))?;
                    w.iter_mut().for_each(|r| {
                        r.iter_mut().for_each(|v| {
                            *v = 0.5
                                * *v
                                * (1.0 + crate::vision::encoder::erf(*v as f64 / std::f64::consts::SQRT_2) as f32)
                        })
                    });
                    let mut w = apply(up, &quantize(&w))?;
                    add_rows(&mut w, Some(bias));
                    let mix = |offset: usize| -> Vec<Vec<f32>> {
                        (0..current.len())
                            .map(|t| {
                                let mut out = vec![0.0f32; self.width];
                                for (j, &tap) in taps.iter().enumerate() {
                                    let s = w[t][offset + j];
                                    out.iter_mut().zip(&hist[tap][t]).for_each(|(o, x)| *o += s * x);
                                }
                                out
                            })
                            .collect()
                    };
                    (mix(0), mix(n))
                }
                None => (current.clone(), current.clone()),
            };
            let a = self.mixer(il, &cur, position)?;
            let (sa, sf) = self.layers[il].resid_scale.unwrap_or((1.0, 1.0));
            let mut h: Vec<Vec<f32>> =
                resid.iter().zip(&a).map(|(r, a)| r.iter().zip(a).map(|(r, a)| r * sa + a).collect()).collect();
            let normed = normed_rows(&h, self.layers[il].ffn_norm.as_ref(), Norm::Rms, eps);
            let f = self.feed_forward(il, &normed, &normed)?;
            h.iter_mut().zip(&f).for_each(|(x, f)| x.iter_mut().zip(f).for_each(|(x, f)| *x = *x * sf + f));
            xs = h;
        }
        Ok(xs)
    }

    /// Full attention residuals: a bank of the embeddings and every block's output; each block (and the head) reads a
    /// softmax-routed mix of it. The router sees an unweighted RMS norm of the feed-forward input.
    fn full_residual_layers(&mut self, xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        let mut bank = vec![xs];
        let route = |me: &Self, bank: &[Vec<Vec<f32>>], score: &[f32]| -> Vec<Vec<f32>> {
            let (last, rest) = bank.split_last().expect("the bank holds the embeddings");
            me.mix_rows(rest, last, score)
        };
        for il in 0..self.layers.len() {
            let (sa, sf) =
                self.layers[il].res_scores.clone().with_context(|| format!("layer {il} has no residual scores"))?;
            let cur = route(self, &bank, &sa);
            let a = self.mixer(il, &cur, position)?;
            bank.push(a);
            let cur = route(self, &bank, &sf);
            let h = normed_rows(&cur, self.layers[il].ffn_norm.as_ref(), Norm::Rms, eps);
            let router = normed_rows(&h, None, Norm::Rms, eps);
            let f = self.feed_forward(il, &h, &router)?;
            bank.push(f);
        }
        let score = self.output_res_score.clone().context("model has no output residual score")?;
        Ok(route(self, &bank, &score))
    }

    /// Beam: post-normed blocks whose residual adds are depth-scaled, h/sqrt(i) + r*sqrt((i-1)/i).
    fn beam_layers(&mut self, mut xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        let add = |h: &[Vec<f32>], r: &[Vec<f32>], i: usize| -> Vec<Vec<f32>> {
            let (hs, rs) = ((1.0 / (i as f64).sqrt()) as f32, (((i - 1) as f64) / i as f64).sqrt() as f32);
            h.iter().zip(r).map(|(h, r)| h.iter().zip(r).map(|(h, r)| h * hs + r * rs).collect()).collect()
        };
        for il in 0..self.layers.len() {
            let a = self.mixer(il, &xs, position)?;
            let a = normed_rows(&a, self.layers[il].attn_post.as_ref(), Norm::Rms, eps);
            let h = add(&a, &xs, 2 * (il + 1));
            let normed = normed_rows(&h, self.layers[il].ffn_norm.as_ref(), Norm::Rms, eps);
            let f = self.feed_forward(il, &normed, &normed)?;
            let f = normed_rows(&f, self.layers[il].ffn_post.as_ref(), Norm::Rms, eps);
            xs = add(&f, &h, 2 * (il + 1) + 1);
        }
        Ok(xs)
    }

    /// Muse Spark: unweighted post norms and per-channel alpha/beta residual mixes around attention and the MoE.
    fn muse_spark_layers(&mut self, mut xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        let post_eps = self.recipe.post_norm_eps.unwrap_or(eps);
        let blend = |x: &[Vec<f32>], y: &[Vec<f32>], a: &[f32], b: &[f32]| -> Vec<Vec<f32>> {
            x.iter()
                .zip(y)
                .map(|(x, y)| x.iter().zip(y).zip(a.iter().zip(b)).map(|((x, y), (a, b))| x * a + y * b).collect())
                .collect()
        };
        for il in 0..self.layers.len() {
            let a = normed_rows(&self.mixer(il, &xs, position)?, None, Norm::Rms, post_eps);
            let mix = self.layers[il].resid_mix.clone().with_context(|| format!("layer {il} has no residual mixes"))?;
            let h = blend(&xs, &a, &mix[0], &mix[1]);
            let normed = normed_rows(&h, self.layers[il].ffn_norm.as_ref(), Norm::Rms, eps);
            let mut f = self.feed_forward(il, &normed, &normed)?;
            if let Some(post) = &self.layers[il].ffn_post {
                f.iter_mut().for_each(|r| r.iter_mut().zip(&post.weight).for_each(|(v, w)| *v *= w));
            }
            let f = normed_rows(&f, None, Norm::Rms, post_eps);
            xs = blend(&h, &f, &mix[2], &mix[3]);
        }
        Ok(xs)
    }

    fn mixer(&mut self, il: usize, xs: &[Vec<f32>], position: usize) -> Result<Vec<Vec<f32>>> {
        if let Some(stream) = self.stream.as_deref() {
            stream.enter_layer(il);
        }
        let layer = &self.layers[il];
        let h = match layer.attn_norm_2.as_ref().or(layer.attn_norm.as_ref()) {
            Some(n) => normed_rows(xs, Some(n), self.recipe.norm, self.recipe.eps),
            None if self.recipe.bare_norm => normed_rows(xs, None, self.recipe.norm, self.recipe.eps),
            None => xs.to_vec(),
        };
        if layer.delta.is_some() {
            return self.delta_layer(il, &h);
        }
        if layer.kda.is_some() {
            return self.kda_layer(il, &h);
        }
        if layer.short.is_some() {
            return self.short_layer(il, &h);
        }
        if layer.dsv4.is_some() {
            return self.dsv4_layer(il, &h, position);
        }
        if layer.lightning.is_some() {
            return self.lightning_layer(il, &h);
        }
        if layer.mamba.is_some() {
            let m = self.mamba_layer(il, &h)?;
            if self.layers[il].attention.is_none() {
                return Ok(m);
            }
            let mut a = self.attention(il, &h, position)?;
            add_into(&mut a, &m);
            return Ok(a);
        }
        let mla = layer.attention.as_ref().is_some_and(|a| a.mla.is_some());
        if !mla {
            return self.attention(il, &h, position);
        }
        let mut out = self.mla_attention(il, &h, position)?;
        let attention = self.layers[il].attention.as_ref().context("missing attention weights")?;
        if let Some(gate) = &attention.gate {
            let g = full_rows(gate, &h)?;
            let heads = self.layers[il].plan.heads;
            for (o, g) in out.iter_mut().zip(&g) {
                if g.len() == heads && heads < o.len() {
                    // One gate per head (dots.llm3).
                    let per = o.len() / heads;
                    for (head, value) in o.chunks_mut(per).zip(g) {
                        let s = sigmoid(*value);
                        head.iter_mut().for_each(|a| *a *= s);
                    }
                } else {
                    for (a, b) in o.iter_mut().zip(g) {
                        *a *= sigmoid(*b);
                    }
                }
            }
        }
        let mut projected = full_rows(&attention.output, &out)?;
        add_rows(&mut projected, attention.output_bias.as_deref());
        Ok(projected)
    }

    /// Mamba 1: one state row per channel, with the step, B and C computed from the convolved input.
    fn selective_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, .. } = self;
        let spec = recipe.mamba.clone().context("missing mamba settings")?;
        let eps = recipe.eps;
        let weights = layers[il].mamba.as_ref().context("missing mamba weights")?;
        let sel = weights.selective.as_ref().context("missing selective weights")?;
        let (inner, size) = (spec.inner, spec.state);
        let rank = sel.dt_proj.row_length();
        let all = full_rows(&weights.input, h)?;
        ensure!(all.iter().all(|a| a.len() >= 2 * inner), "mamba layer {il} projection has an unexpected size");
        let state = &mut states[il];
        if state.conv.is_empty() {
            state.conv = vec![Vec::new()];
        }
        let xs: Vec<Vec<f32>> = all
            .iter()
            .map(|a| {
                conv_step(&mut state.conv[0], &weights.conv, spec.conv, &a[..inner], weights.conv_bias.as_deref(), true)
            })
            .collect();
        let dbc = full_rows(&sel.x_proj, &xs)?;
        let rms = |v: &[f32], w: &Option<Vec<f32>>| -> Vec<f32> {
            match w {
                Some(w) => normed(v, Some(&NormWeights { weight: w.clone(), bias: None }), Norm::Rms, eps),
                None => v.to_vec(),
            }
        };
        let mut steps = Vec::with_capacity(xs.len());
        let mut bcs = Vec::with_capacity(xs.len());
        for row in &dbc {
            steps.push(rms(&row[..rank], &sel.dt_norm));
            bcs.push((rms(&row[rank..rank + size], &sel.b_norm), rms(&row[rank + size..rank + 2 * size], &sel.c_norm)));
        }
        let mut dts = full_rows(&sel.dt_proj, &steps)?;
        add_rows(&mut dts, Some(&weights.dt_bias));
        if state.state.len() != inner * size {
            state.state = vec![0.0; inner * size];
        }
        let mut ys = vec![vec![0.0f32; inner]; xs.len()];
        for (t, ((x, dt), (b, c))) in xs.iter().zip(&dts).zip(&bcs).enumerate() {
            for i in 0..inner {
                let step = softplus(dt[i]);
                let row = &mut state.state[i * size..(i + 1) * size];
                let a = &weights.a[i * size..(i + 1) * size];
                let mut sum = 0.0f32;
                for s in 0..size {
                    row[s] = row[s] * (step * a[s]).exp() + b[s] * x[i] * step;
                    sum += row[s] * c[s];
                }
                ys[t][i] = (sum + x[i] * weights.d[i]) * silu(all[t][inner + i]);
            }
        }
        full_rows(&weights.output, &ys)
    }

    /// PLaMo 2's Mamba: z and x interleaved per head, one shared B and C, a normed step projected to the heads.
    fn plamo_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, width, .. } = self;
        let spec = recipe.mamba.clone().context("missing mamba settings")?;
        let eps = recipe.eps;
        let weights = layers[il].mamba.as_ref().context("missing mamba weights")?;
        let sel = weights.selective.as_ref().context("missing selective weights")?;
        let (inner, size, heads) = (spec.inner, spec.state, spec.heads.max(1));
        let head_dim = inner / heads;
        let step_dim = 64.max(*width / 16);
        let all = full_rows(&weights.input, h)?;
        ensure!(all.iter().all(|a| a.len() >= 2 * inner), "mamba layer {il} projection has an unexpected size");
        let split = |a: &[f32], second: bool| -> Vec<f32> {
            (0..heads)
                .flat_map(|hd| a[hd * 2 * head_dim + if second { head_dim } else { 0 }..][..head_dim].to_vec())
                .collect()
        };
        let state = &mut states[il];
        if state.conv.is_empty() {
            state.conv = vec![Vec::new()];
        }
        let xs: Vec<Vec<f32>> = all
            .iter()
            .map(|a| {
                conv_step(
                    &mut state.conv[0],
                    &weights.conv,
                    spec.conv,
                    &split(a, true),
                    weights.conv_bias.as_deref(),
                    true,
                )
            })
            .collect();
        let rms = |v: &[f32], w: &Option<Vec<f32>>| {
            normed(v, w.as_ref().map(|w| NormWeights { weight: w.clone(), bias: None }).as_ref(), Norm::Rms, eps)
        };
        let bcd = full_rows(&sel.x_proj, &xs)?;
        let steps: Vec<Vec<f32>> = bcd.iter().map(|r| rms(&r[2 * size..2 * size + step_dim], &sel.dt_norm)).collect();
        let mut dts = full_rows(&sel.dt_proj, &steps)?;
        add_rows(&mut dts, Some(&weights.dt_bias));
        if state.state.len() != inner * size {
            state.state = vec![0.0; inner * size];
        }
        let mut ys = vec![vec![0.0f32; inner]; xs.len()];
        for (t, (x, row)) in xs.iter().zip(&bcd).enumerate() {
            let b = rms(&row[..size], &sel.b_norm);
            let c = rms(&row[size..2 * size], &sel.c_norm);
            let z = split(&all[t], false);
            #[allow(clippy::needless_range_loop)]
            for hd in 0..heads {
                let step = softplus(dts[t][hd]);
                let decay = (step * weights.a[hd]).exp();
                for i in hd * head_dim..(hd + 1) * head_dim {
                    let st = &mut state.state[i * size..(i + 1) * size];
                    let mut sum = 0.0f32;
                    for s in 0..size {
                        st[s] = st[s] * decay + b[s] * x[i] * step;
                        sum += st[s] * c[s];
                    }
                    ys[t][i] = (sum + x[i] * weights.d[hd]) * silu(z[i]);
                }
            }
        }
        full_rows(&weights.output, &ys)
    }

    fn mamba_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if self.layers[il].mamba.as_ref().is_some_and(|m| m.selective.is_some()) {
            return if self.recipe.arch == "plamo2" { self.plamo_layer(il, h) } else { self.selective_layer(il, h) };
        }
        let Self { recipe, layers, states, .. } = self;
        let spec = recipe.mamba.clone().context("missing mamba settings")?;
        let eps = recipe.eps;
        let weights = layers[il].mamba.as_ref().context("missing mamba weights")?;
        let heads = spec.heads.max(1);
        let groups = spec.groups.max(1);
        let head_dim = spec.inner / heads;
        let size = spec.state;
        let conv_dim = spec.inner + 2 * groups * size;
        let all = full_rows(&weights.input, h)?;
        ensure!(
            all.iter().all(|a| a.len() >= spec.inner + conv_dim + heads),
            "mamba layer {il} projection has an unexpected size"
        );
        let state = &mut states[il];
        if state.conv.is_empty() {
            state.conv = vec![Vec::new()];
        }
        let convs: Vec<Vec<f32>> = all
            .iter()
            .map(|a| {
                conv_step(
                    &mut state.conv[0],
                    &weights.conv,
                    spec.conv,
                    &a[spec.inner..spec.inner + conv_dim],
                    weights.conv_bias.as_deref(),
                    true,
                )
            })
            .collect();
        if state.state.len() != spec.inner * size {
            state.state = vec![0.0; spec.inner * size];
        }
        let rows = h.len();
        let per_group = (heads / groups).max(1);
        let parts: Vec<Vec<f32>> = state
            .state
            .par_chunks_mut(head_dim * size)
            .enumerate()
            .map(|(hd, st)| {
                let g = hd / per_group;
                let mut y = vec![0.0f32; rows * head_dim];
                for t in 0..rows {
                    let dt_soft = softplus(all[t][spec.inner + conv_dim + hd] + weights.dt_bias[hd]);
                    let decay = (dt_soft * weights.a[hd]).exp();
                    let conv = &convs[t];
                    let bg = &conv[spec.inner + g * size..spec.inner + (g + 1) * size];
                    let c = &conv[spec.inner + groups * size..];
                    let cg = &c[g * size..(g + 1) * size];
                    for i in 0..head_dim {
                        let ii = hd * head_dim + i;
                        let x_dt = conv[ii] * dt_soft;
                        let row = &mut st[i * size..(i + 1) * size];
                        let mut sum = 0.0f32;
                        for ((s, bv), cv) in row.iter_mut().zip(bg).zip(cg) {
                            *s = *s * decay + bv * x_dt;
                            sum += *s * cv;
                        }
                        y[t * head_dim + i] = sum + conv[ii] * weights.d[hd];
                    }
                }
                y
            })
            .collect();
        let ys: Vec<Vec<f32>> = (0..rows)
            .map(|t| {
                let mut y = vec![0.0f32; spec.inner];
                for (hd, part) in parts.iter().enumerate() {
                    y[hd * head_dim..(hd + 1) * head_dim].copy_from_slice(&part[t * head_dim..(t + 1) * head_dim]);
                }
                for (yv, zv) in y.iter_mut().zip(&all[t][..spec.inner]) {
                    *yv *= silu(*zv);
                }
                if let Some(norm) = &weights.norm {
                    let part = spec.inner / groups;
                    for (gi, chunk) in y.chunks_mut(part).enumerate() {
                        let wrapped = NormWeights { weight: norm[gi * part..(gi + 1) * part].to_vec(), bias: None };
                        let source = chunk.to_vec();
                        apply_norm(chunk, &source, Some(&wrapped), Norm::Rms, eps);
                    }
                }
                y
            })
            .collect();
        full_rows(&weights.output, &ys)
    }

    fn short_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, .. } = self;
        let kernel = recipe.shortconv;
        let weights = layers[il].short.as_ref().context("missing short convolution weights")?;
        let bcx = full_rows(&weights.input, h)?;
        let state = &mut states[il];
        if state.conv.is_empty() {
            state.conv = vec![Vec::new()];
        }
        let ys: Vec<Vec<f32>> = bcx
            .iter()
            .map(|row| {
                let n = row.len() / 3;
                let (b, rest) = row.split_at(n);
                let (c, x) = rest.split_at(n);
                let bx: Vec<f32> = b.iter().zip(x).map(|(b, x)| b * x).collect();
                let conv = conv_step(&mut state.conv[0], &weights.conv, kernel, &bx, None, false);
                c.iter().zip(&conv).map(|(c, v)| c * v).collect()
            })
            .collect();
        full_rows(&weights.output, &ys)
    }

    fn delta_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, .. } = self;
        let spec = recipe.delta.clone().context("missing delta settings")?;
        let eps = recipe.eps;
        let weights = layers[il].delta.as_ref().context("missing delta weights")?;
        let key_dim = spec.head_k * spec.heads_k;
        let head_v = spec.inner / spec.heads_v.max(1);
        let value_dim = head_v * spec.heads_v;
        let ratio = spec.heads_v / spec.heads_k.max(1);
        let split = |both: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut beta = Vec::with_capacity(spec.heads_v);
            let mut alpha = Vec::with_capacity(spec.heads_v);
            for j in 0..spec.heads_k {
                beta.extend_from_slice(&both[j * 2 * ratio..j * 2 * ratio + ratio]);
                alpha.extend_from_slice(&both[j * 2 * ratio + ratio..(j + 1) * 2 * ratio]);
            }
            (beta, alpha)
        };
        let acts = quantize(h);
        let (mixed, z, beta_raw, alpha_raw): (Rows, Rows, Rows, Rows) = match (&weights.qkv, &weights.grouped) {
            (Some(qkv), _) => {
                let mixed = apply(qkv, &acts)?;
                let z = apply(weights.z.as_ref().context("delta layer has no gate projection")?, &acts)?;
                let (beta, alpha) = match (&weights.beta, &weights.alpha, &weights.beta_alpha) {
                    (Some(b), Some(a), _) => (apply(b, &acts)?, apply(a, &acts)?),
                    (_, _, Some(ba)) => apply(ba, &acts)?.iter().map(|r| split(r)).unzip(),
                    _ => bail!("delta layer has no beta/alpha projections"),
                };
                (mixed, z, beta, alpha)
            }
            (None, Some(grouped)) => {
                let all = apply(grouped, &acts)?;
                let per = 2 * spec.head_k + 2 * head_v * ratio;
                let (mixed, z): (Vec<Vec<f32>>, Vec<Vec<f32>>) = all
                    .iter()
                    .map(|row| {
                        let (mut q, mut k, mut v, mut z) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                        for j in 0..spec.heads_k {
                            let block = &row[j * per..(j + 1) * per];
                            q.extend_from_slice(&block[..spec.head_k]);
                            k.extend_from_slice(&block[spec.head_k..2 * spec.head_k]);
                            v.extend_from_slice(&block[2 * spec.head_k..2 * spec.head_k + head_v * ratio]);
                            z.extend_from_slice(&block[2 * spec.head_k + head_v * ratio..]);
                        }
                        q.extend(k);
                        q.extend(v);
                        (q, z)
                    })
                    .unzip();
                let (beta, alpha) =
                    apply(weights.beta_alpha.as_ref().context("delta layer has no beta/alpha projection")?, &acts)?
                        .iter()
                        .map(|r| split(r))
                        .unzip();
                (mixed, z, beta, alpha)
            }
            _ => bail!("delta layer {il} has no input projection"),
        };
        ensure!(
            mixed.iter().all(|m| m.len() == 2 * key_dim + value_dim),
            "delta layer {il} projection has an unexpected size"
        );
        ensure!(spec.head_k == head_v, "delta layers need equal key and value head sizes");
        let state = &mut states[il];
        if state.conv.is_empty() {
            state.conv = vec![Vec::new()];
        }
        let convs: Vec<Vec<f32>> = mixed
            .iter()
            .map(|m| {
                let mut conv = conv_step(&mut state.conv[0], &weights.conv, spec.conv, m, None, true);
                l2_norm(&mut conv[..key_dim], spec.head_k, eps);
                l2_norm(&mut conv[key_dim..2 * key_dim], spec.head_k, eps);
                conv
            })
            .collect();
        let size = head_v;
        if state.state.len() != spec.heads_v * size * size {
            state.state = vec![0.0; spec.heads_v * size * size];
        }
        let rows = h.len();
        let norm = NormWeights { weight: weights.norm.clone(), bias: None };
        let parts: Vec<Vec<f32>> = state
            .state
            .par_chunks_mut(size * size)
            .enumerate()
            .map(|(i, st)| {
                let kh = i % spec.heads_k.max(1);
                let mut out = vec![0.0f32; rows * size];
                for t in 0..rows {
                    let conv = &convs[t];
                    let decay = [softplus(alpha_raw[t][i] + weights.dt_bias[i]) * weights.a[i]];
                    let beta = sigmoid(beta_raw[t][i]);
                    let o = delta_update(
                        st,
                        size,
                        &conv[kh * size..(kh + 1) * size],
                        &conv[key_dim + kh * size..key_dim + (kh + 1) * size],
                        &conv[2 * key_dim + i * size..2 * key_dim + (i + 1) * size],
                        &decay,
                        beta,
                    );
                    let normed_o = normed(&o, Some(&norm), Norm::Rms, eps);
                    for (j, value) in normed_o.iter().enumerate() {
                        out[t * size + j] = value * silu(z[t][i * size + j]);
                    }
                }
                out
            })
            .collect();
        let outs = gather_heads(&parts, rows, size);
        full_rows(&weights.output, &outs)
    }

    fn kda_layer(&mut self, il: usize, h: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, states, .. } = self;
        let spec = recipe.kda.clone().context("missing KDA settings")?;
        let eps = recipe.eps;
        let weights = layers[il].kda.as_ref().context("missing KDA weights")?;
        let size = spec.head_dim;
        let heads = spec.heads;
        let acts = quantize(h);
        let q_in = apply(&weights.q, &acts)?;
        let k_in = apply(&weights.k, &acts)?;
        let v_in = apply(&weights.v, &acts)?;
        let mut g = match &weights.f_b {
            Some(f_b) => full_rows(f_b, &apply(&weights.f_a, &acts)?)?,
            None => apply(&weights.f_a, &acts)?,
        };
        let plain = weights.f_b.is_none();
        for row in g.iter_mut() {
            add(row, Some(&weights.dt_bias));
            for (index, value) in row.iter_mut().enumerate() {
                let a = weights.a[index / size];
                *value = match spec.lower_bound {
                    Some(bound) if plain => bound * sigmoid(*value * a),
                    Some(bound) => bound * sigmoid(-(*value * a)),
                    None => softplus(*value) * a,
                };
            }
        }
        let beta: Vec<Vec<f32>> =
            apply(&weights.beta, &acts)?.into_iter().map(|r| r.iter().map(|v| sigmoid(*v)).collect()).collect();
        let gate = match (&weights.g, &weights.g_a, &weights.g_b) {
            (Some(t), _, _) => apply(t, &acts)?,
            (None, Some(a), Some(b)) => full_rows(b, &apply(a, &acts)?)?,
            (None, Some(a), None) => apply(a, &acts)?,
            _ => bail!("KDA layer {il} has no output gate"),
        };
        let state = &mut states[il];
        if state.conv.len() != 3 {
            state.conv = vec![Vec::new(), Vec::new(), Vec::new()];
        }
        let rows = h.len();
        let mut qs = Vec::with_capacity(rows);
        let mut ks = Vec::with_capacity(rows);
        let mut vs = Vec::with_capacity(rows);
        for t in 0..rows {
            let mut q = conv_step(&mut state.conv[0], &weights.convs[0], spec.conv, &q_in[t], None, true);
            let mut k = conv_step(&mut state.conv[1], &weights.convs[1], spec.conv, &k_in[t], None, true);
            let v = conv_step(&mut state.conv[2], &weights.convs[2], spec.conv, &v_in[t], None, true);
            l2_norm(&mut q, size, eps);
            l2_norm(&mut k, size, eps);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        if state.state.len() != heads * size * size {
            state.state = vec![0.0; heads * size * size];
        }
        let norm = NormWeights { weight: weights.norm.clone(), bias: None };
        let parts: Vec<Vec<f32>> = state
            .state
            .par_chunks_mut(size * size)
            .enumerate()
            .map(|(head, st)| {
                let range = head * size..(head + 1) * size;
                let mut out = vec![0.0f32; rows * size];
                for t in 0..rows {
                    let o = delta_update(
                        st,
                        size,
                        &qs[t][range.clone()],
                        &ks[t][range.clone()],
                        &vs[t][range.clone()],
                        &g[t][range.clone()],
                        beta[t][head],
                    );
                    let normed_o = normed(&o, Some(&norm), Norm::Rms, eps);
                    for (j, value) in normed_o.iter().enumerate() {
                        out[t * size + j] = value * sigmoid(gate[t][head * size + j]);
                    }
                }
                out
            })
            .collect();
        let outs = gather_heads(&parts, rows, size);
        full_rows(&weights.output, &outs)
    }

    fn attention(&mut self, il: usize, h: &[Vec<f32>], position: usize) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, caches, tokens, value_embedding, embedded, .. } = self;
        let recipe = &*recipe;
        let eps = recipe.head_eps.unwrap_or(recipe.eps);
        let layer = &layers[il];
        let plan = &layer.plan;
        let rows = h.len();
        let attn = layer.attention.as_ref().context("missing attention weights")?;
        let (qw, kw, vw) = (plan.heads * plan.head_k, plan.heads_kv * plan.head_k, plan.heads_kv * plan.head_v);
        let acts = quantize(h);
        // Value residual: the values read embeddings + (input - embeddings) * sigmoid(lambda).
        let value_acts = attn.vres.filter(|_| embedded.len() == rows).map(|lambda| {
            let mix = sigmoid(lambda);
            quantize(
                &h.iter()
                    .zip(embedded.iter())
                    .map(|(x, e)| x.iter().zip(e).map(|(x, e)| e + (x - e) * mix).collect())
                    .collect::<Vec<Vec<f32>>>(),
            )
        });
        let mut gates: Option<Vec<Vec<f32>>> = None;
        let (mut qs, mut ks, mut vs) = match &attn.qkv {
            Some(qkv) => {
                let mut all = apply(qkv, &acts)?;
                add_rows(&mut all, attn.qkv_bias.as_deref());
                clamp_rows(&mut all, recipe.clamp_kqv);
                let mut q = Vec::with_capacity(rows);
                let mut k = Vec::with_capacity(rows);
                let mut v = Vec::with_capacity(rows);
                for mut row in all {
                    k.push(if row.len() >= qw + kw { row[qw..qw + kw].to_vec() } else { Vec::new() });
                    v.push(if row.len() >= qw + kw + vw { row[qw + kw..qw + kw + vw].to_vec() } else { Vec::new() });
                    row.truncate(qw);
                    q.push(row);
                }
                (q, k, v)
            }
            None => {
                let mut q = apply(attn.q.as_ref().context("missing query projection")?, &acts)?;
                add_rows(&mut q, attn.q_bias.as_deref());
                clamp_rows(&mut q, recipe.clamp_kqv);
                if recipe.gated_query && q.first().is_some_and(|r| r.len() == 2 * qw) {
                    let mut gate_rows = Vec::with_capacity(rows);
                    for row in q.iter_mut() {
                        let mut query = Vec::with_capacity(qw);
                        let mut gate = Vec::with_capacity(qw);
                        for head in 0..plan.heads {
                            query.extend_from_slice(&row[head * 2 * plan.head_k..head * 2 * plan.head_k + plan.head_k]);
                            gate.extend_from_slice(
                                &row[head * 2 * plan.head_k + plan.head_k..(head + 1) * 2 * plan.head_k],
                            );
                        }
                        *row = query;
                        gate_rows.push(gate);
                    }
                    gates = Some(gate_rows);
                }
                let (mut k, mut v) = (vec![Vec::new(); rows], vec![Vec::new(); rows]);
                if layer.owns_cache {
                    k = apply(attn.k.as_ref().context("missing key projection")?, &acts)?;
                    add_rows(&mut k, attn.k_bias.as_deref());
                    clamp_rows(&mut k, recipe.clamp_kqv);
                    v = match &attn.v {
                        Some(t) => {
                            let mut v = apply(t, value_acts.as_ref().unwrap_or(&acts))?;
                            add_rows(&mut v, attn.v_bias.as_deref());
                            clamp_rows(&mut v, recipe.clamp_kqv);
                            v
                        }
                        None => match (&attn.v_router, &attn.v_experts) {
                            (Some(router), Some(table)) => {
                                // Each token mixes its top value experts: silu(W_e x) weighted by the router.
                                let (count, used) = recipe.value_experts;
                                let logits = apply(router, &acts)?;
                                let mut out = Vec::with_capacity(rows);
                                for (t, l) in logits.iter().enumerate() {
                                    let probs: Vec<f32> = match recipe.gating {
                                        Gating::Softmax => {
                                            let peak = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                            let e: Vec<f32> = l.iter().map(|v| (v - peak).exp()).collect();
                                            let total: f32 = e.iter().sum();
                                            e.iter().map(|v| v / total).collect()
                                        }
                                        _ => l.iter().map(|v| sigmoid(*v)).collect(),
                                    };
                                    let mut order: Vec<usize> = (0..count).collect();
                                    let pick = |e: usize| probs[e] + attn.v_router_bias.as_ref().map_or(0.0, |b| b[e]);
                                    order.sort_by(|a, b| pick(*b).total_cmp(&pick(*a)));
                                    order.truncate(used.max(1));
                                    let mut weights: Vec<f32> = order.iter().map(|e| probs[*e]).collect();
                                    if recipe.norm_weights {
                                        let total = weights.iter().sum::<f32>().max(6.103_515_6e-5);
                                        weights.iter_mut().for_each(|w| *w /= total);
                                    }
                                    if recipe.expert_scale != 0.0 && recipe.expert_scale != 1.0 {
                                        weights.iter_mut().for_each(|w| *w *= recipe.expert_scale);
                                    }
                                    let one = &acts[t..t + 1];
                                    let mut value = vec![0.0f32; vw];
                                    for (e, w) in order.iter().zip(&weights) {
                                        let row = apply_range(table, e * vw, vw, one)?.remove(0);
                                        value.iter_mut().zip(&row).for_each(|(a, b)| *a += silu(*b) * w);
                                    }
                                    out.push(value);
                                }
                                out
                            }
                            _ => k.clone(),
                        },
                    };
                }
                (q, k, v)
            }
        };
        if layer.owns_cache
            && let (Some(gate), Some(table)) = (&attn.ve_gate, value_embedding.as_ref())
        {
            let g = apply(gate, &acts)?;
            let mut row = vec![0.0f32; vw];
            for ((v, g), t) in vs.iter_mut().zip(&g).zip(tokens.iter()) {
                if (*t as usize) >= table.rows() {
                    continue;
                }
                quant::dequantize(table.kind, table.row(*t as usize)?, &mut row)?;
                for (head, (vh, eh)) in v.chunks_mut(plan.head_v).zip(row.chunks(plan.head_v)).enumerate() {
                    let s = sigmoid(g[head]);
                    vh.iter_mut().zip(eh).for_each(|(a, b)| *a += b * s);
                }
            }
        }
        let head_norm = |values: &mut Vec<f32>, weight: &Option<Vec<f32>>, bias: &Option<Vec<f32>>, head: usize| {
            if let Some(w) = weight {
                if recipe.full_qk_norm {
                    let source = values.clone();
                    apply_norm(
                        values,
                        &source,
                        Some(&NormWeights { weight: w.clone(), bias: bias.clone() }),
                        recipe.head_norm,
                        eps,
                    );
                } else {
                    norm_parts(values, head, Some(w), recipe.head_norm, eps);
                }
            }
        };
        let qk_rms = recipe.qk_rms && plan.rope_dims > 0;
        if recipe.query_scale != 1.0 {
            scale_rows(&mut qs, recipe.query_scale);
        }
        let temp = recipe.attn_temp.filter(|_| !recipe.temp_nope_only || plan.rope_dims == 0);
        let own = layer.owns_cache;
        qs.par_iter_mut().zip(ks.par_iter_mut()).zip(vs.par_iter_mut()).enumerate().for_each(|(t, ((q, k), v))| {
            let pos = position + t;
            if !recipe.qk_norm_after_rope {
                head_norm(q, &attn.q_norm, &attn.q_norm_bias, plan.head_k);
            }
            if recipe.q_bare_norm && attn.q_norm.is_none() {
                norm_parts(q, plan.head_k, None, Norm::Rms, eps);
            }
            rope(q, plan.head_k, plan.rope_dims, recipe.rope_kind, &layer.frequencies, pos, plan, recipe);
            if recipe.qk_norm_after_rope {
                head_norm(q, &attn.q_norm, &attn.q_norm_bias, plan.head_k);
            }
            if qk_rms {
                norm_parts(q, plan.head_k, None, Norm::Rms, eps);
            }
            if let Some((scale, floor, offset)) = temp {
                let factor = if recipe.attn_temp_pow {
                    (scale as f64 * ((pos as f64 + offset as f64) / floor as f64).ln_1p()).exp() as f32
                } else {
                    (((pos as f32 + offset) / floor).floor() + 1.0).ln() * scale + 1.0
                };
                for value in q.iter_mut() {
                    *value *= factor;
                }
            }
            if own {
                if !recipe.qk_norm_after_rope {
                    head_norm(k, &attn.k_norm, &attn.k_norm_bias, plan.head_k);
                }
                if recipe.gemma4 || recipe.altup > 0 {
                    norm_parts(v, plan.head_v, None, Norm::Rms, eps);
                }
                rope(k, plan.head_k, plan.rope_dims, recipe.rope_kind, &layer.frequencies, pos, plan, recipe);
                if recipe.qk_norm_after_rope {
                    head_norm(k, &attn.k_norm, &attn.k_norm_bias, plan.head_k);
                }
                if recipe.k_bare_norm && attn.k_norm.is_none() {
                    norm_parts(k, plan.head_k, None, Norm::Rms, eps);
                }
                if qk_rms {
                    norm_parts(k, plan.head_k, None, Norm::Rms, eps);
                }
            }
        });
        if own {
            ensure!(
                ks.iter().all(|k| k.len() == kw) && vs.iter().all(|v| v.len() == vw),
                "layer {il} key/value projections have unexpected sizes"
            );
            let cache = &mut caches[il];
            cache.key_width = kw;
            cache.value_width = vw;
            for (k, v) in ks.iter().zip(&vs) {
                cache.keys.push(k);
                cache.values.push(v);
            }
        }
        let cache = &caches[plan.kv_source];
        let sinks = attn.sinks.as_deref();
        let mut mixed: Vec<Vec<f32>> = qs
            .par_iter()
            .enumerate()
            .map(|(t, q)| {
                let pos = position + t;
                attend(
                    q,
                    &Heads {
                        heads: plan.heads,
                        heads_kv: plan.heads_kv,
                        key_dim: plan.head_k,
                        value_dim: plan.head_v,
                        keys: &cache.keys,
                        key_width: cache.key_width,
                        values: &cache.values,
                        value_width: cache.value_width,
                        start: window_start(plan, pos) - cache.base,
                        end: if recipe.bidirectional { position + rows } else { pos + 1 } - cache.base,
                        scale: plan.scale,
                        softcap: recipe.attn_softcap,
                        sinks,
                        alibi: layer.alibi.as_deref().map(|s| (s, pos)),
                        keep: None,
                    },
                )
            })
            .collect();
        if recipe.head_out_norm {
            mixed.iter_mut().for_each(|m| norm_parts(m, plan.head_v, None, Norm::Rms, eps));
        }
        if let Some(alpha) = &attn.xsa {
            // Remove from each head's output its projection on the token's own (L2-normed) value.
            let group = plan.heads / plan.heads_kv.max(1);
            for (m, v) in mixed.iter_mut().zip(&vs) {
                for (head, y) in m.chunks_mut(plan.head_v).enumerate() {
                    let vh = &v[(head / group) * plan.head_v..(head / group + 1) * plan.head_v];
                    let norm = vh.iter().map(|x| x * x).sum::<f32>().sqrt().max(recipe.xsa_eps);
                    let proj = y.iter().zip(vh).map(|(a, b)| a * b / norm).sum::<f32>() * alpha[head];
                    y.iter_mut().zip(vh).for_each(|(a, b)| *a -= b / norm * proj);
                }
            }
        }
        if recipe.attn_gate
            && gates.is_none()
            && let Some(gate) = &attn.gate
        {
            let mut g = apply(gate, &acts)?;
            if let Some(bias) = &attn.gate_bias {
                for row in g.iter_mut() {
                    if bias.len() == plan.heads && row.len() == plan.heads * plan.head_v {
                        for (head, part) in row.chunks_mut(plan.head_v).enumerate() {
                            part.iter_mut().for_each(|v| *v += bias[head]);
                        }
                    } else {
                        row.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
                    }
                }
            }
            gates = Some(g);
        }
        if let Some(gates) = &gates {
            let squash = |v: f32| {
                if recipe.gate_softplus2 {
                    softplus(v * std::f32::consts::LN_2) / std::f32::consts::LN_2
                } else if recipe.gate_softplus {
                    softplus(v)
                } else {
                    sigmoid(v)
                }
            };
            for (m, g) in mixed.iter_mut().zip(gates) {
                if g.len() == plan.heads && plan.heads < m.len() {
                    // One gate per head (Laguna).
                    for (head, value) in m.chunks_mut(plan.head_v).zip(g) {
                        let s = squash(*value);
                        head.iter_mut().for_each(|a| *a *= s);
                    }
                } else {
                    for (a, b) in m.iter_mut().zip(g) {
                        *a *= squash(*b);
                    }
                }
            }
        }
        let mixed = match &attn.sub_norm {
            Some(norm) => normed_rows(&mixed, Some(norm), Norm::Rms, recipe.eps),
            None => mixed,
        };
        let mut out = full_rows(&attn.output, &mixed)?;
        add_rows(&mut out, attn.output_bias.as_deref());
        scale_rows(&mut out, recipe.value_scale);
        Ok(out)
    }

    fn mla_attention(&mut self, il: usize, h: &[Vec<f32>], position: usize) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, caches, shared_kept, .. } = self;
        let recipe = &*recipe;
        let spec = recipe.mla.clone().context("layer uses MLA but the model has no MLA settings")?;
        let eps = recipe.eps;
        let layer = &layers[il];
        let plan = &layer.plan;
        let attn = layer.attention.as_ref().context("missing attention weights")?;
        let mla = attn.mla.as_ref().context("missing MLA weights")?;
        let heads = plan.heads;
        // Layers without RoPE (Mistral Large 4's pattern) have no rotated part: their keys are the latents alone.
        // (Models without any RoPE, like Kimi Linear, still carry an unrotated key part.)
        let rope_dims = if plan.rope_dims == 0 && recipe.rope_kind != RopeKind::None { 0 } else { spec.rope_dims };
        let nope = spec.head_k - rope_dims;
        let rows = h.len();
        let own = layer.owns_cache;
        let acts = quantize(h);
        let mut compressed_q: Option<Vec<Vec<f32>>> = None;
        let mut qs = match (&mla.q_a, &mla.q_b, &mla.q) {
            (Some(a), Some(b), _) => {
                let norm = mla.q_a_norm.as_ref().map(|w| NormWeights { weight: w.clone(), bias: None });
                let compressed: Vec<Vec<f32>> =
                    apply(a, &acts)?.iter().map(|c| normed(c, norm.as_ref(), Norm::Rms, eps)).collect();
                let q = full_rows(b, &compressed)?;
                compressed_q = Some(compressed);
                q
            }
            (_, _, Some(q)) => apply(q, &acts)?,
            _ => bail!("MLA layer {il} has no query projection"),
        };
        let kvpe = match (&mla.kv_a, own) {
            (Some(a), true) => apply(a, &acts)?,
            (None, true) => bail!("MLA layer {il} owns its cache but has no kv_a projection"),
            _ => Vec::new(),
        };
        let kv_norm = NormWeights { weight: mla.kv_a_norm.clone().unwrap_or_default(), bias: None };
        let mut latents = Vec::with_capacity(rows);
        let mut pes = Vec::with_capacity(rows);
        for (t, q) in qs.iter_mut().enumerate() {
            let pos = position + t;
            if let Some(row) = kvpe.get(t) {
                let mut k_pe = row[spec.kv_rank..spec.kv_rank + rope_dims].to_vec();
                if let Some(w) = &mla.k_pe_norm {
                    k_pe = normed(&k_pe, Some(&NormWeights { weight: w.clone(), bias: None }), Norm::Rms, eps);
                }
                latents.push(normed(&row[..spec.kv_rank], Some(&kv_norm), Norm::Rms, eps));
                rope(&mut k_pe, rope_dims, rope_dims, recipe.rope_kind, &layer.frequencies, pos, plan, recipe);
                pes.push(k_pe);
            }
            for head in 0..heads {
                rope(
                    &mut q[head * spec.head_k + nope..(head + 1) * spec.head_k],
                    rope_dims,
                    rope_dims,
                    recipe.rope_kind,
                    &layer.frequencies,
                    pos,
                    plan,
                    recipe,
                );
            }
            if let Some((scale, floor, offset)) = recipe.attn_temp {
                let factor = (((pos as f32 + offset) / floor).floor() + 1.0).ln() * scale + 1.0;
                for value in q.iter_mut() {
                    *value *= factor;
                }
            }
            if let Some((s, b)) = &mla.ssmax {
                let f = ((pos + 1) as f32).ln();
                for (head, part) in q.chunks_mut(spec.head_k).enumerate() {
                    let m = s[head] * f + b[head];
                    part.iter_mut().for_each(|v| *v *= m);
                }
            }
        }
        // DSA: the lightning indexer ranks every cached position for each query, and attention keeps the top ones.
        let full_indexer = recipe.index_full.get(il).copied().unwrap_or(true);
        let kept: Option<Vec<Vec<bool>>> = match (&mla.indexer, &compressed_q) {
            // GLM-5.2's shared layers take the previous indexer layer's choice for the same queries.
            _ if recipe.index_top_k > 0 && !full_indexer => shared_kept.clone(),
            (Some(ix), Some(qr)) => {
                let (idim, iheads, top) = (recipe.index_dim, recipe.index_heads, recipe.index_top_k);
                let mut iq = full_rows(&ix.q_b, qr)?;
                let mut ik = apply(&ix.k, &acts)?;
                let weights = apply(&ix.proj, &acts)?;
                let rot = rope_dims.min(idim);
                for (t, (q, k)) in iq.iter_mut().zip(ik.iter_mut()).enumerate() {
                    let pos = position + t;
                    *k = normed(k, Some(&ix.k_norm), Norm::Layer, 1e-6);
                    // llama.cpp's indexer heads are [rope | nope] and rotate NEOX-style whatever the model's layout.
                    rope(&mut k[..rot], rot, rot, recipe.index_rope, &layer.frequencies, pos, plan, recipe);
                    for head in 0..iheads {
                        rope(
                            &mut q[head * idim..head * idim + rot],
                            rot,
                            rot,
                            recipe.index_rope,
                            &layer.frequencies,
                            pos,
                            plan,
                            recipe,
                        );
                    }
                }
                let cache = &mut caches[il];
                for k in &ik {
                    cache.index_keys.extend_from_slice(k);
                }
                let cache = &caches[il];
                let norm = 1.0 / ((idim * iheads) as f32).sqrt();
                Some(
                    (0..rows)
                        .into_par_iter()
                        .map(|t| {
                            let pos = position + t;
                            let start = window_start(plan, pos) - cache.base;
                            let end = if recipe.bidirectional { position + rows } else { pos + 1 } - cache.base;
                            let count = end - start;
                            if count <= top {
                                return vec![true; count];
                            }
                            let scores: Vec<f32> = (start..end)
                                .map(|j| {
                                    let key = &cache.index_keys[j * idim..(j + 1) * idim];
                                    (0..iheads)
                                        .map(|h| {
                                            simd::dot(&iq[t][h * idim..(h + 1) * idim], key).max(0.0)
                                                * weights[t][h]
                                                * norm
                                        })
                                        .sum()
                                })
                                .collect();
                            let mut order: Vec<usize> = (0..count).collect();
                            order.select_nth_unstable_by(top - 1, |a, b| scores[*b].total_cmp(&scores[*a]));
                            let mut keep = vec![false; count];
                            order[..top].iter().for_each(|&i| keep[i] = true);
                            keep
                        })
                        .collect(),
                )
            }
            _ => None,
        };
        if recipe.index_top_k > 0 && full_indexer {
            *shared_kept = kept.clone();
        }
        if let (Some(k_b), Some(v_b)) = (&mla.k_b, &mla.v_b) {
            let key_width = spec.kv_rank + rope_dims;
            if own {
                let cache = &mut caches[il];
                cache.key_width = key_width;
                cache.value_width = key_width;
                for (latent, pe) in latents.iter().zip(&pes) {
                    let mut row = Vec::with_capacity(latent.len() + pe.len());
                    row.extend_from_slice(latent);
                    row.extend_from_slice(pe);
                    cache.keys.push(&row);
                }
            }
            let mut absorbed = vec![vec![0.0f32; heads * key_width]; rows];
            for head in 0..heads {
                let nopes: Vec<Vec<f32>> =
                    qs.iter().map(|q| q[head * spec.head_k..head * spec.head_k + nope].to_vec()).collect();
                let projected = apply_range(k_b, head * spec.kv_rank, spec.kv_rank, &quantize(&nopes))?;
                for (t, p) in projected.iter().enumerate() {
                    absorbed[t][head * key_width..head * key_width + spec.kv_rank].copy_from_slice(p);
                    absorbed[t][head * key_width + spec.kv_rank..(head + 1) * key_width]
                        .copy_from_slice(&qs[t][head * spec.head_k + nope..(head + 1) * spec.head_k]);
                }
            }
            let cache = &caches[plan.kv_source];
            let latent_out: Vec<Vec<f32>> = absorbed
                .par_iter()
                .enumerate()
                .map(|(t, q)| {
                    let pos = position + t;
                    attend(
                        q,
                        &Heads {
                            heads,
                            heads_kv: 1,
                            key_dim: key_width,
                            value_dim: spec.kv_rank,
                            keys: &cache.keys,
                            key_width,
                            values: &cache.keys,
                            value_width: key_width,
                            start: window_start(plan, pos) - cache.base,
                            end: if recipe.bidirectional { position + rows } else { pos + 1 } - cache.base,
                            scale: plan.scale,
                            softcap: 0.0,
                            sinks: attn.sinks.as_deref(),
                            alibi: None,
                            keep: kept.as_ref().map(|k| k[t].as_slice()),
                        },
                    )
                })
                .collect();
            let mut mixed = vec![vec![0.0f32; heads * spec.head_v]; rows];
            for head in 0..heads {
                let parts: Vec<Vec<f32>> =
                    latent_out.iter().map(|l| l[head * spec.kv_rank..(head + 1) * spec.kv_rank].to_vec()).collect();
                let out = apply_range(v_b, head * spec.head_v, spec.head_v, &quantize(&parts))?;
                for (t, o) in out.iter().enumerate() {
                    mixed[t][head * spec.head_v..(head + 1) * spec.head_v].copy_from_slice(o);
                }
            }
            return Ok(mixed);
        }
        let kv_b = mla.kv_b.as_ref().context("MLA layer has neither k_b/v_b nor kv_b")?;
        let kvs = full_rows(kv_b, &latents)?;
        let per = nope + spec.head_v;
        if own {
            let cache = &mut caches[il];
            cache.key_width = heads * spec.head_k;
            cache.value_width = heads * spec.head_v;
            for (kv, pe) in kvs.iter().zip(&pes) {
                let mut keys = vec![0.0f32; heads * spec.head_k];
                let mut values = vec![0.0f32; heads * spec.head_v];
                for head in 0..heads {
                    keys[head * spec.head_k..head * spec.head_k + nope]
                        .copy_from_slice(&kv[head * per..head * per + nope]);
                    keys[head * spec.head_k + nope..(head + 1) * spec.head_k].copy_from_slice(pe);
                    values[head * spec.head_v..(head + 1) * spec.head_v]
                        .copy_from_slice(&kv[head * per + nope..(head + 1) * per]);
                }
                cache.keys.push(&keys);
                cache.values.push(&values);
            }
        }
        let cache = &caches[plan.kv_source];
        Ok(qs
            .par_iter()
            .enumerate()
            .map(|(t, q)| {
                let pos = position + t;
                attend(
                    q,
                    &Heads {
                        heads,
                        heads_kv: heads,
                        key_dim: spec.head_k,
                        value_dim: spec.head_v,
                        keys: &cache.keys,
                        key_width: cache.key_width,
                        values: &cache.values,
                        value_width: cache.value_width,
                        start: window_start(plan, pos) - cache.base,
                        end: if recipe.bidirectional { position + rows } else { pos + 1 } - cache.base,
                        scale: plan.scale,
                        softcap: 0.0,
                        sinks: attn.sinks.as_deref(),
                        alibi: None,
                        keep: kept.as_ref().map(|k| k[t].as_slice()),
                    },
                )
            })
            .collect())
    }

    fn run_dense(&self, ffn: &Dense<'_>, input: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        self.run_dense_clamped(ffn, input, 0.0)
    }

    /// A gated feed-forward whose SwiGLU is clamped (Ling 3: up to [-limit, limit], the activated gate to limit).
    fn run_dense_clamped(&self, ffn: &Dense<'_>, input: &[Vec<f32>], limit: f32) -> Result<Vec<Vec<f32>>> {
        let act = self.recipe.act;
        let acts = quantize(input);
        let hidden: Vec<Vec<f32>> = if ffn.fused {
            let mut u = apply(&ffn.up, &acts)?;
            add_scaled(&mut u, ffn.up_bias.as_deref(), ffn.up.scale);
            u.iter()
                .map(|u| {
                    let half = u.len() / 2;
                    (0..half).map(|i| silu(u[i]) * u[half + i]).collect()
                })
                .collect()
        } else if let Some(gate) = &ffn.gate {
            let mut g = apply(gate, &acts)?;
            add_scaled(&mut g, ffn.gate_bias.as_deref(), gate.scale);
            let mut u = apply(&ffn.up, &acts)?;
            add_scaled(&mut u, ffn.up_bias.as_deref(), ffn.up.scale);
            let (beta, linear) = self.recipe.situ;
            g.iter()
                .zip(&u)
                .map(|(g, u)| {
                    g.iter()
                        .zip(u)
                        .map(|(g, u)| match act {
                            Act::SwigluOai => swiglu_oai(*g, *u),
                            Act::Situ => situ(*g, *u, beta, linear),
                            Act::Silu if limit > 1e-6 && !self.recipe.ffn_clamp.is_empty() => {
                                silu(g.min(limit)) * u.clamp(-limit, limit)
                            }
                            Act::Silu if limit > 1e-6 => silu(*g).min(limit) * u.clamp(-limit, limit),
                            _ => activate(act, *g) * u,
                        })
                        .collect()
                })
                .collect()
        } else {
            let mut u = apply(&ffn.up, &acts)?;
            add_scaled(&mut u, ffn.up_bias.as_deref(), ffn.up.scale);
            u.iter()
                .map(|u| {
                    let mut h: Vec<f32> = match ffn.xielu {
                        Some([alpha_n, alpha_p, beta, eps]) => {
                            u.iter().map(|&x| xielu(x, alpha_n, alpha_p, beta, eps)).collect()
                        }
                        None => u.iter().map(|v| activate(act, *v)).collect(),
                    };
                    if let Some(scales) = &ffn.act_scales {
                        h.iter_mut().zip(scales).for_each(|(v, s)| *v /= s);
                    }
                    h
                })
                .collect()
        };
        let hidden = match &ffn.sub_norm {
            Some(norm) => normed_rows(&hidden, Some(norm), Norm::Rms, self.recipe.eps),
            None => hidden,
        };
        let mut out = full_rows(&ffn.down, &hidden)?;
        add_scaled(&mut out, ffn.down_bias.as_deref(), ffn.down.scale);
        Ok(out)
    }

    fn feed_forward(&self, il: usize, input: &[Vec<f32>], router_input: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let layer = &self.layers[il];
        match (&layer.experts, &layer.dense) {
            (Some(experts), _) => self.mixture(il, experts, input, router_input, None),
            (None, Some(dense)) => {
                self.run_dense_clamped(dense, input, self.recipe.ffn_clamp.get(il).copied().unwrap_or(0.0))
            }
            _ => bail!("layer {il} has no feed-forward weights"),
        }
    }

    fn route(&self, experts: &Experts<'_>, logits: &[f32], token: u32) -> Vec<(usize, f32)> {
        let recipe = &self.recipe;
        let count = recipe.experts.max(1);
        let probs: Vec<f32> = match recipe.gating {
            Gating::Softmax => {
                let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|v| (v - peak).exp()).collect();
                let total: f32 = exps.iter().sum();
                exps.iter().map(|v| v / total).collect()
            }
            Gating::Sigmoid => logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(),
            Gating::SoftmaxWeight => logits.to_vec(),
            Gating::SqrtSoftplus => logits.iter().map(|v| (v.exp().ln_1p()).sqrt()).collect(),
        };
        let mut selection = if recipe.select_on_logits { logits.to_vec() } else { probs.clone() };
        if let Some(bias) = &experts.probs_bias {
            for (s, b) in selection.iter_mut().zip(bias) {
                *s += b;
            }
        }
        if recipe.groups > 1 && recipe.group_used > 0 {
            let per = count / recipe.groups;
            let mut scores: Vec<(usize, f32)> = (0..recipe.groups)
                .map(|g| {
                    let mut group: Vec<f32> = selection[g * per..(g + 1) * per].to_vec();
                    group.sort_by(|a, b| b.total_cmp(a));
                    (g, group.iter().take(2).sum())
                })
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let keep: Vec<usize> = scores.iter().take(recipe.group_used).map(|x| x.0).collect();
            for g in 0..recipe.groups {
                if !keep.contains(&g) {
                    for s in &mut selection[g * per..(g + 1) * per] {
                        *s = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let hashed = match &experts.hash {
            Some(table) if token != u32::MAX => table.row(token as usize).ok().map(|row| {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
                    .filter(|e| *e < count)
                    .collect::<Vec<_>>()
            }),
            _ => None,
        };
        let order = match hashed {
            Some(order) => order,
            None => {
                let mut order: Vec<usize> = (0..count).collect();
                order.sort_by(|a, b| selection[*b].total_cmp(&selection[*a]));
                order.truncate(recipe.experts_used.clamp(1, count));
                order
            }
        };
        let mut weights: Vec<f32> = order.iter().map(|e| probs[*e]).collect();
        if recipe.gating == Gating::SoftmaxWeight {
            let peak = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = weights.iter().map(|v| (v - peak).exp()).collect();
            let total: f32 = exps.iter().sum();
            weights = exps.iter().map(|v| v / total).collect();
        }
        if recipe.norm_weights {
            let total: f32 = weights.iter().sum::<f32>().max(6.103_515_6e-5);
            for w in weights.iter_mut() {
                *w /= total;
            }
        }
        if recipe.expert_scale != 1.0 && recipe.expert_scale != 0.0 {
            for w in weights.iter_mut() {
                *w *= recipe.expert_scale;
            }
        }
        order.into_iter().zip(weights).collect()
    }

    fn mixture(
        &self,
        il: usize,
        experts: &Experts<'_>,
        input: &[Vec<f32>],
        router_input: &[Vec<f32>],
        logits: Option<Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        let recipe = &self.recipe;
        let count = recipe.experts.max(1);
        let rows = input.len();
        let logits = match logits {
            Some(l) => l,
            None => {
                let mut l = full_rows(&experts.router, router_input)?;
                add_rows(&mut l, experts.router_bias.as_deref());
                l
            }
        };
        let latent_input;
        let input: &[Vec<f32>] = match &experts.routed_down {
            Some(down) => {
                latent_input = match &experts.pre_norm {
                    Some(w) => normed_rows(
                        &full_rows(down, input)?,
                        Some(&NormWeights { weight: w.clone(), bias: None }),
                        Norm::Rms,
                        recipe.eps,
                    ),
                    None => full_rows(down, input)?,
                };
                &latent_input
            }
            None => input,
        };
        let mut members: Vec<Vec<(usize, f32)>> = vec![Vec::new(); count];
        for (t, l) in logits.iter().enumerate() {
            for (e, w) in self.route(experts, l, self.tokens.get(t).copied().unwrap_or(u32::MAX)) {
                members[e].push((t, w));
            }
        }
        let ff = experts.width;
        let act = recipe.act;
        let (situ_beta, situ_linear) = recipe.situ;
        let expert_width = experts.down.rows() / count;
        let before = recipe.weight_before_ffn;
        let active: Vec<(usize, &Vec<(usize, f32)>)> =
            members.iter().enumerate().filter(|(_, m)| !m.is_empty()).collect();
        if let Some(stream) = self.stream.as_deref() {
            stream.fetch(il, &active.iter().map(|(e, _)| *e).collect::<Vec<_>>());
            if let Some(last) = router_input.last() {
                stream.lookahead(il, last);
            }
        }
        let results: Vec<Result<Contributions>> = active
            .par_iter()
            .map(|(e, group)| -> Result<Contributions> {
                let e = *e;
                let rows_in: Vec<Vec<f32>> = group
                    .iter()
                    .map(|(t, w)| if before { input[*t].iter().map(|v| v * w).collect() } else { input[*t].clone() })
                    .collect();
                let acts = quantize(&rows_in);
                let (mut g, mut u) = match &experts.gate_up {
                    Some(gu) => apply_range(gu, e * 2 * ff, 2 * ff, &acts)?
                        .into_iter()
                        .map(|mut both| {
                            let up = both.split_off(ff);
                            (both, up)
                        })
                        .unzip(),
                    None => {
                        let up = experts.up.as_ref().context("experts have no up projection")?;
                        let u = apply_range(up, e * ff, ff, &acts)?;
                        let g = match &experts.gate {
                            Some(gate) => apply_range(gate, e * ff, ff, &acts)?,
                            None => u.clone(),
                        };
                        (g, u)
                    }
                };
                for (rows, scales) in [(&mut g, &experts.gate_scale), (&mut u, &experts.up_scale)] {
                    if let Some(s) = scales.as_ref().and_then(|s| s.get(e)) {
                        rows.iter_mut().flatten().for_each(|v| *v *= s);
                    }
                }
                if let Some(b) = &experts.gate_bias {
                    add_rows(&mut g, Some(&b[e * ff..(e + 1) * ff]));
                }
                if let Some(b) = &experts.up_bias {
                    add_rows(&mut u, Some(&b[e * ff..(e + 1) * ff]));
                }
                let gated = experts.gate.is_some() || experts.gate_up.is_some();
                let clamp = recipe.swiglu_clamp.get(il).copied().unwrap_or(0.0);
                let hidden: Vec<Vec<f32>> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| {
                        if !gated {
                            u.iter().map(|v| activate(act, *v)).collect()
                        } else if act == Act::SwigluOai {
                            g.iter().zip(u).map(|(g, u)| swiglu_oai(*g, *u)).collect()
                        } else if act == Act::Situ {
                            g.iter().zip(u).map(|(g, u)| situ(*g, *u, situ_beta, situ_linear)).collect()
                        } else if act == Act::Silu && clamp > 1e-6 && recipe.clamp_gate_input {
                            g.iter().zip(u).map(|(g, u)| silu(g.min(clamp)) * u.clamp(-clamp, clamp)).collect()
                        } else if act == Act::Silu && clamp > 1e-6 {
                            g.iter().zip(u).map(|(g, u)| silu(*g).min(clamp) * u.clamp(-clamp, clamp)).collect()
                        } else {
                            g.iter().zip(u).map(|(g, u)| activate(act, *g) * u).collect()
                        }
                    })
                    .collect();
                let mut d = apply_range(&experts.down, e * expert_width, expert_width, &quantize(&hidden))?;
                if let Some(b) = &experts.down_bias {
                    add_rows(&mut d, Some(&b[e * expert_width..(e + 1) * expert_width]));
                }
                if let Some(w) = &experts.post_norm {
                    for row in d.iter_mut() {
                        row.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
                    }
                    d = normed_rows(&d, None, Norm::Rms, recipe.post_norm_eps.unwrap_or(recipe.eps));
                }
                let down_scale = experts.down_scale.as_ref().and_then(|s| s.get(e)).copied().unwrap_or(1.0);
                Ok(group
                    .iter()
                    .zip(d)
                    .map(|((t, w), mut row)| {
                        let scale = down_scale * if before { 1.0 } else { *w };
                        for v in row.iter_mut() {
                            *v *= scale;
                        }
                        (*t, row)
                    })
                    .collect())
            })
            .collect();
        let mut out = vec![vec![0.0f32; expert_width]; rows];
        for result in results {
            for (t, row) in result? {
                for (o, v) in out[t].iter_mut().zip(&row) {
                    *o += v;
                }
            }
        }
        if let Some(norm) = &experts.routed_norm {
            let wrapped = NormWeights { weight: norm.clone(), bias: None };
            out = normed_rows(&out, Some(&wrapped), Norm::Rms, recipe.eps);
        }
        if let Some(up) = &experts.routed_up {
            out = full_rows(up, &out)?;
        }
        if let Some(shared) = &experts.shared {
            let s = self.run_dense_clamped(
                shared,
                router_input,
                self.recipe.swiglu_clamp_shexp.get(il).copied().unwrap_or(0.0),
            )?;
            let factors: Option<Vec<f32>> = match &experts.shared_gate {
                Some(gate) => Some(
                    full_rows(gate, router_input)?
                        .iter()
                        .map(|l| 1.0 / (1.0 + (-l.first().copied().unwrap_or(0.0)).exp()))
                        .collect(),
                ),
                None => None,
            };
            for (t, (o, s)) in out.iter_mut().zip(&s).enumerate() {
                let factor = factors.as_ref().map_or(1.0, |f| f[t]);
                for (a, b) in o.iter_mut().zip(s) {
                    *a += b * factor;
                }
            }
            if let Some(scale) = self.recipe.shared_mix_scale {
                scale_rows(&mut out, scale);
            }
        }
        Ok(out)
    }

    fn gemma4_mixture(&self, il: usize, attn_out: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let recipe = &self.recipe;
        let eps = recipe.eps;
        let layer = &self.layers[il];
        let experts = layer.experts.as_ref().context("missing experts")?;
        let dense = layer.dense.as_ref().context("gemma 4 mixture layer has no shared MLP")?;
        let mlp_in = normed_rows(attn_out, layer.ffn_norm.as_ref(), Norm::Rms, eps);
        let mlp = normed_rows(&self.run_dense(dense, &mlp_in)?, layer.ffn_post_1.as_ref(), Norm::Rms, eps);
        let moe_in = normed_rows(attn_out, layer.ffn_pre_2.as_ref(), Norm::Rms, eps);
        let inv = 1.0 / (self.width as f32).sqrt();
        let router_in: Vec<Vec<f32>> = attn_out
            .iter()
            .map(|x| {
                let mut r = normed(x, None, Norm::Rms, eps);
                for (i, v) in r.iter_mut().enumerate() {
                    *v *= inv * experts.router_scale.as_ref().and_then(|s| s.get(i)).copied().unwrap_or(1.0);
                }
                r
            })
            .collect();
        let logits = full_rows(&experts.router, &router_in)?;
        let moe = normed_rows(
            &self.mixture(il, experts, &moe_in, &router_in, Some(logits))?,
            layer.ffn_post_2.as_ref(),
            Norm::Rms,
            eps,
        );
        let mut out = mlp;
        add_into(&mut out, &moe);
        Ok(out)
    }
}

/// Qwen4-exp's write-back: every stream gains the block output times twice the sigmoid of its injection logit.
fn inject_streams(streams: &mut [Vec<f32>], out: &[Vec<f32>], inject: &[Vec<f32>], hc: usize) {
    let w = out.first().map_or(0, Vec::len);
    for ((stream, o), j) in streams.iter_mut().zip(out).zip(inject) {
        for s in 0..hc {
            let weight = 2.0 / (1.0 + (-j[s] / hc as f32).exp());
            simd::axpy(&mut stream[s * w..(s + 1) * w], weight, o);
        }
    }
}

/// Multi-token prediction: the extra block some models ship after their last layer (DeepSeek V3, GLM-4.5 and later,
/// MiMo) reads the main model's final hidden state together with the token that followed it and guesses the token
/// after that. Its guesses go through the same batched check as a helper model's, so answers stay exactly the same;
/// only the speed changes. The head keeps its own attention cache, one row per position of the main model.
const FINALS_KEPT: usize = 1024;

pub struct Mtp<'a> {
    head: Generic<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Tensor<'a>,
    embedding: Tensor<'a>,
    eps: f32,
    /// The main model's position of the head's first row.
    start: usize,
    /// The token each row read, in row order.
    fed: Vec<u32>,
    hidden: std::collections::BTreeMap<usize, Vec<f32>>,
}

impl<'a> Mtp<'a> {
    /// The model's MTP head, or `None` when its file carries none.
    pub fn new(model: &'a LoadedModel, capacity: usize) -> Result<Option<Self>> {
        let Some(recipe) = model.recipe.as_ref() else { return Ok(None) };
        if recipe.nextn == 0 || recipe.hrm.is_some() || recipe.gated_hyper.is_some() {
            return Ok(None);
        }
        let n = recipe.layers.len();
        let p = format!("blk.{n}.nextn");
        let weights = &model.weights;
        let (Some(eh_proj), Some(enorm), Some(hnorm)) = (
            tensor(weights, &format!("{p}.eh_proj.weight")),
            vector(weights, &format!("{p}.enorm.weight"))?,
            vector(weights, &format!("{p}.hnorm.weight"))?,
        ) else {
            return Ok(None);
        };
        let mut plan = recipe.layers.last().cloned().context("model has no layers")?;
        plan.kv_source = 0;
        let mut own = recipe.clone();
        own.layers = vec![plan];
        own.block_base = n;
        own.nextn = 0;
        let mut head = Generic::new(model, own, capacity)?;
        if head.recurrent() {
            return Ok(None);
        }
        if let Some(norm) = norm_weights(weights, &format!("{p}.shared_head_norm"))? {
            head.output_norm = Some(norm);
        }
        if let Some(output) = tensor(weights, &format!("{p}.shared_head_head.weight")) {
            head.vocab = output.rows();
            head.output = output;
        }
        head.keep_finals = true;
        let embedding = tensor(weights, &format!("{p}.embed_tokens.weight")).unwrap_or_else(|| head.embedding.clone());
        ensure!(eh_proj.row_length() == 2 * head.width, "the MTP projection does not take two hidden states");
        Ok(Some(Self {
            eps: recipe.eps,
            head,
            enorm,
            hnorm,
            eh_proj,
            embedding,
            start: 0,
            fed: Vec::new(),
            hidden: std::collections::BTreeMap::new(),
        }))
    }

    /// The head's input for one position: the next token's embedding and the main model's hidden state, each
    /// RMS-normed, side by side and projected back to the model width.
    fn input(&self, token: u32, hidden: &[f32]) -> Result<Vec<f32>> {
        let w = self.head.width;
        ensure!((token as usize) < self.embedding.rows(), "token id {token} is outside the vocabulary");
        let mut embedded = vec![0.0f32; w];
        quant::dequantize(self.embedding.kind, self.embedding.row(token as usize)?, &mut embedded)?;
        let mut both = vec![0.0f32; 2 * w];
        super::forward::rms_norm(&mut both[..w], &embedded, &self.enorm, self.eps);
        super::forward::rms_norm(&mut both[w..], hidden, &self.hnorm, self.eps);
        full_rows(&self.eh_proj, &[both])?.pop().context("the MTP projection gave no row")
    }

    /// Up to `limit` guesses after `history`, whose last token the main model runs next at `position`. `finals` are
    /// the main model's final-normed rows since the previous call, by position.
    pub fn propose(
        &mut self,
        history: &[u32],
        position: usize,
        finals: Vec<(usize, Vec<f32>)>,
        limit: usize,
    ) -> Result<Vec<u32>> {
        for (at, row) in finals {
            self.hidden.insert(at, row);
        }
        self.hidden.retain(|at, _| *at < position);
        if limit == 0 || position == 0 || history.len() != position + 1 || position + limit + 1 >= self.head.capacity {
            return Ok(Vec::new());
        }
        // Rows still valid: the tokens they read match the history, and the row for `position - 1` is always run
        // again since its logits are the first guess.
        let rows = self.head.position();
        let mut same =
            self.fed.iter().zip(history.iter().skip(self.start + 1)).take_while(|(a, b)| a == b).count().min(rows);
        same = same.min((position - 1).saturating_sub(self.start));
        if position - 1 < self.start {
            same = 0;
        }
        if same < rows {
            self.head.truncate(same)?;
            self.fed.truncate(same);
        }
        let mut from = self.start + same;
        if same == 0 || (from..position).any(|at| !self.hidden.contains_key(&at)) {
            // Start over from the longest run of known hidden states that ends at `position - 1`.
            let mut first = position;
            while first > 0 && self.hidden.contains_key(&(first - 1)) {
                first -= 1;
            }
            if first == position {
                return Ok(Vec::new());
            }
            self.head.reset();
            self.fed.clear();
            self.start = first;
            from = first;
        }
        let rows: Vec<Vec<f32>> =
            (from..position).map(|at| self.input(history[at + 1], &self.hidden[&at])).collect::<Result<_>>()?;
        let feeds: Vec<Feed<'_>> = rows.iter().map(|r| Feed::Row(r)).collect();
        self.head.finals.clear();
        self.head.step_batch(&feeds, Logits::Last)?;
        self.fed.extend_from_slice(&history[from + 1..=position]);
        self.hidden.retain(|at, _| *at >= position);
        let mut out = Vec::with_capacity(limit);
        loop {
            let best = self
                .head
                .logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i);
            let Some(best) = best.filter(|b| *b < self.head.vocab) else { break };
            out.push(best as u32);
            if out.len() >= limit {
                break;
            }
            let Some((_, last)) = self.head.finals.last().cloned() else { break };
            let row = self.input(best as u32, &last)?;
            self.head.step_batch(&[Feed::Row(&row)], Logits::Last)?;
        }
        // Chained guesses read the head's own output, not the main model's; they leave the cache.
        self.head.truncate(position - self.start)?;
        self.head.finals.clear();
        Ok(out)
    }
}
