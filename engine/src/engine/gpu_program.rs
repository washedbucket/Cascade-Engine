//! The token program of the portable GPU backend, written once for every device that runs WGSL: wgpu on Vulkan,
//! Metal, DirectX 12 and OpenGL ES, and the browser's own WebGPU in the WebAssembly build. A device only has to
//! make buffers, compile pipelines and remember dispatches; this file decides which buffers and dispatches one token
//! needs (norms, projections, rotary positions, the key/value cache, attention, the feed-forward and the output).

use super::gpu_shaders as shaders;
use super::model::{LoadedModel, ModelConfig, Tensor};
use anyhow::{Context, Result, ensure};

const NARROW_MIN_ROWS: usize = 512;
const NARROW_MAX_COLS: usize = 2048;
/// Rows one gemv dispatch covers in its first dimension; more rows go to the second (65535 is WebGPU's floor).
pub const DISPATCH_ROWS: u32 = 32768;
/// Rows the compressed cache keeps in half precision: the first ones and a window of the newest.
pub const KV_FIRST: usize = 4;
pub const KV_WINDOW: usize = 128;
/// Half-precision window slots: the window plus one prompt run, so a prompt run's newest rows never overwrite a slot
/// an earlier row of the same run still reads (attention looks at the newest `KV_WINDOW` positions only; the extra
/// slots are the shaders' `RING_SLACK`).
pub const KV_RING: usize = KV_WINDOW + PROMPT_ROWS;
const _: () = assert!(PROMPT_ROWS == 64, "RING_SLACK in the shaders' common code must equal PROMPT_ROWS");
/// The most storage buffers one of the engine's shaders binds (packed-cache attention).
pub const STORAGE_BUFFERS: u32 = 6;

/// What a GPU has to offer the token program.
pub trait Device {
    type Buffer: Clone;
    /// A zeroed buffer of `n` floats the shaders read and write.
    fn floats(&mut self, label: &str, n: usize) -> Self::Buffer;
    /// A read-only storage buffer holding `bytes` (padded to whole words).
    fn data(&mut self, label: &str, bytes: &[u8]) -> Self::Buffer;
    /// A uniform buffer; `writable` ones are rewritten every token (the position).
    fn uniform(&mut self, bytes: &[u8], writable: bool) -> Self::Buffer;
    /// A compute pipeline from WGSL, compiled once per key.
    fn pipeline(&mut self, key: &str, source: &str) -> usize;
    /// One dispatch of `pipeline` with `buffers` bound in order at group 0.
    fn step(&mut self, pipeline: usize, buffers: &[&Self::Buffer], groups: (u32, u32));
    /// The largest storage buffer binding the device takes.
    fn max_binding(&self) -> u64;
    /// A read-only buffer of model weights. `bytes` lies in the model's mapped file for as long as the model is open,
    /// so a device may hand back the buffer it made for the same bytes before (the token and the prompt programs
    /// share their weights this way instead of holding two copies).
    fn weight(&mut self, bytes: &[u8]) -> Self::Buffer {
        self.data("weight", bytes)
    }
}

/// The buffers a token run writes and reads back.
pub struct Recorded<B> {
    pub x: B,
    pub angles: B,
    pub token: B,
    /// The logits, or the hidden state when only some layers are on the device.
    pub output: B,
    pub output_len: usize,
    /// Each layer's cache buffers, for the prompt program to write into: the half-precision keys and values, or
    /// with a packed cache its steps, scales and tags, and half-precision window.
    pub caches: Vec<Vec<B>>,
}

/// Cache bits on the device: 4 or 8 when the shapes allow packing (groups of 32 inside each head), else 16.
pub fn kv_bits(config: &ModelConfig) -> u32 {
    match super::resources::kv_bits() {
        bits @ (4 | 8) if config.head_dim.is_multiple_of(32) && config.head_dim <= 256 => u32::from(bits),
        _ => 16,
    }
}

/// Bytes of one layer's key/value cache on the device.
pub fn cache_bytes(config: &ModelConfig, capacity: usize) -> u64 {
    let kvd = config.kv_dim();
    let bits = kv_bits(config) as usize;
    if bits == 16 {
        return (capacity * kvd * 4) as u64;
    }
    let groups = kvd / 32;
    (2 * capacity * groups * bits * 4 + (2 * capacity * groups + KV_RING) * 4 + (KV_FIRST + KV_RING) * kvd * 4) as u64
}

/// Bytes one layer takes on the device: its weights plus its key/value cache.
pub fn layer_bytes(model: &LoadedModel, layer: usize, capacity: usize) -> u64 {
    let w = &model.weights;
    let mut bytes = cache_bytes(&model.config, capacity);
    for n in [
        "attn_norm",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_norm",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
        "attn_q_norm",
        "attn_k_norm",
    ] {
        if let Some(t) = w.optional(&format!("blk.{layer}.{n}.weight")) {
            bytes += t.bytes.len() as u64;
        }
    }
    bytes
}

/// How many leading layers fit a memory budget, with the output layer counted when all of them do.
pub fn layers_within(model: &LoadedModel, capacity: usize, budget: u64) -> usize {
    let config = &model.config;
    // Scratch buffers, pipelines and driver overhead.
    let mut used = 64 << 20;
    let mut count = 0;
    while count < config.blocks {
        let next = layer_bytes(model, count, capacity);
        if used + next > budget {
            break;
        }
        used += next;
        count += 1;
    }
    if count == config.blocks {
        let output = model.output_weight().map_or(0, |t| t.bytes.len() as u64) + (config.vocab * 4) as u64;
        if used + output > budget {
            count -= 1;
        }
    }
    count
}

/// The layer counts to try: a fixed count as is, otherwise all layers, then smaller shares after an out-of-memory
/// error, so a model too large for the device still puts what fits on it.
pub fn layer_tries(blocks: usize, fixed: Option<usize>) -> Vec<usize> {
    match fixed {
        Some(n) => vec![n],
        None => {
            let mut t = vec![blocks];
            for share in [0.75, 0.5, 0.3, 0.15] {
                let n = ((blocks as f64 * share) as usize).max(1);
                if t.last().is_some_and(|&last| n < last) {
                    t.push(n);
                }
            }
            t
        }
    }
}

/// Whether the device kernels cover this model with `count` layers on the device.
pub fn eligible(model: &LoadedModel, count: usize) -> Result<bool> {
    if model.recipe.is_some() || model.config.is_mixture() {
        return Ok(false);
    }
    let partial = count < model.config.blocks;
    let w = &model.weights;
    let mut names = if partial { Vec::new() } else { vec!["output_norm.weight".to_string()] };
    for b in 0..count {
        for n in
            ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]
        {
            names.push(format!("blk.{b}.{n}.weight"));
        }
    }
    for n in &names {
        let t = w.get(n)?;
        // The kernels do not apply a per-tensor output scale (FP8 and NVFP4 conversions carry one).
        if !shaders::supported(t.kind) || !t.row_length().is_multiple_of(32) || t.scale != 1.0 {
            return Ok(false);
        }
    }
    let output = model.output_weight()?;
    Ok((partial || (shaders::supported(output.kind) && output.scale == 1.0))
        && model.config.kv_dim().is_multiple_of(2)
        && model.config.head_dim.is_multiple_of(2))
}

pub fn params<D: Device>(device: &mut D, u: [u32; 8], f: f32) -> D::Buffer {
    floats4(device, u, [f, 0.0, 0.0, 0.0])
}

/// Parameters with all four float slots.
pub fn floats4<D: Device>(device: &mut D, u: [u32; 8], f: [f32; 4]) -> D::Buffer {
    let mut bytes = Vec::with_capacity(48);
    for v in u {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in f {
        bytes.extend_from_slice(&f32::to_le_bytes(v));
    }
    device.uniform(&bytes, false)
}

fn vector<D: Device>(device: &mut D, label: &str, tensor: &Tensor<'_>) -> Result<D::Buffer> {
    let values = tensor.to_vec()?;
    Ok(device.data(label, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()))
}

/// out (+)= W x, with the weight split into several buffers when it exceeds the binding limit.
pub fn gemv<D: Device>(
    device: &mut D,
    tensor: &Tensor<'_>,
    x: &D::Buffer,
    out: &D::Buffer,
    accumulate: bool,
) -> Result<()> {
    let (rows, cols, row_bytes) = (tensor.rows(), tensor.row_length(), tensor.row_bytes()?);
    let narrow = rows >= NARROW_MIN_ROWS && cols <= NARROW_MAX_COLS;
    let (label, source) =
        if narrow { ("gemv-rows", shaders::gemv_rows(tensor.kind)) } else { ("gemv", shaders::gemv(tensor.kind)) };
    let source = source.with_context(|| format!("{} weights have no GPU kernel", tensor.kind.name()))?;
    let pipeline = device.pipeline(&format!("{label}-{}", tensor.kind.name()), &source);
    ensure!(cols.is_multiple_of(32), "rows of {cols} values do not split into groups of 32");
    let per = ((device.max_binding() as usize / row_bytes.max(1)).max(1)).min(rows);
    let mut first = 0;
    while first < rows {
        let count = per.min(rows - first);
        let buffer = device.weight(&tensor.bytes[first * row_bytes..(first + count) * row_bytes]);
        let p = params(
            device,
            [count as u32, cols as u32, row_bytes as u32, u32::from(accumulate), first as u32, DISPATCH_ROWS, 0, 0],
            0.0,
        );
        let groups = if narrow {
            ((count as u32).div_ceil(64), 1)
        } else {
            ((count as u32).min(DISPATCH_ROWS), (count as u32).div_ceil(DISPATCH_ROWS))
        };
        device.step(pipeline, &[&buffer, x, out, &p], groups);
        first += count;
    }
    Ok(())
}

/// x += W input, or x += norm(W input) when the layer has a Gemma post norm.
#[allow(clippy::too_many_arguments)]
fn post_residual<D: Device>(
    device: &mut D,
    weight: &Tensor<'_>,
    input: &D::Buffer,
    x: &D::Buffer,
    proj: Option<&D::Buffer>,
    post_norm: Option<Tensor<'_>>,
    scratch: &D::Buffer,
    pipelines: (usize, usize),
    width_norm: &D::Buffer,
    width: usize,
) -> Result<()> {
    let (Some(proj), Some(post)) = (proj, post_norm) else { return gemv(device, weight, input, x, true) };
    gemv(device, weight, input, proj, false)?;
    let post = vector(device, "post_norm", &post)?;
    // A buffer cannot be read and written in one dispatch, so the norm lands in the scratch row first.
    device.step(pipelines.0, &[proj, &post, scratch, width_norm], (1, 1));
    let len = params(device, [width as u32, 0, 0, 0, 0, 0, 0, 0], 0.0);
    device.step(pipelines.1, &[x, scratch, &len], ((width as u32).div_ceil(64), 1));
    Ok(())
}

/// Records the whole token for the first `count` layers (and the output layer when that is all of them).
pub fn record<D: Device>(
    device: &mut D,
    model: &LoadedModel,
    capacity: usize,
    interleaved: bool,
    count: usize,
) -> Result<Recorded<D::Buffer>> {
    let partial = count < model.config.blocks;
    let config = &model.config;
    let w = &model.weights;
    let (width, heads, heads_kv, hd, ff, vocab) =
        (config.embedding, config.heads, config.heads_kv, config.head_dim, config.feed_forward, config.vocab);
    let (qd, kvd) = (heads * hd, config.kv_dim());
    let x = device.floats("x", width);
    let xn = device.floats("xn", width);
    let q = device.floats("q", qd);
    let k = device.floats("k", kvd);
    let v = device.floats("v", kvd);
    let att = device.floats("att", qd);
    let gate = device.floats("gate", ff);
    let up = device.floats("up", ff);
    let output_len = if partial { width } else { vocab };
    let output = if partial { x.clone() } else { device.floats("logits", vocab) };
    let scores = device.floats("scores", heads * capacity);
    // Sines then cosines; with Gemma 3's second table, each half holds the global values and then the local ones.
    let angles = device.floats("angles", 2 * hd);
    let variant = &config.variant;
    let local_table = variant.local_rope.is_some();
    let proj = if variant.post_norms { Some(device.floats("proj", width)) } else { None };
    let token = device.uniform(&[0; 16], true);

    let norm = device.pipeline("rms-norm", shaders::RMS_NORM);
    let add = device.pipeline("add", shaders::ADD);
    let rope_pipe = device.pipeline("rope", shaders::ROPE);
    let bits = kv_bits(config);
    let (store, attend) = if bits == 16 {
        (device.pipeline("kv-store", shaders::KV_STORE), device.pipeline("attention", shaders::ATTENTION))
    } else {
        (
            device.pipeline("kv-store-packed", shaders::KV_STORE_PACKED),
            device.pipeline("attention-packed", shaders::ATTENTION_PACKED),
        )
    };
    let silu = if variant.gelu {
        device.pipeline("gelu-mul", shaders::GELU_MUL)
    } else {
        device.pipeline("silu-mul", shaders::SILU_MUL)
    };
    let head_norm = device.pipeline("head-norm", shaders::HEAD_NORM);
    let eps = config.rms_epsilon;
    let width_norm = params(device, [width as u32, 1, 0, 0, 0, 0, 0, 0], eps);
    let q_heads = params(device, [hd as u32, heads as u32, 0, 0, 0, 0, 0, 0], eps);
    let k_heads = params(device, [hd as u32, heads_kv as u32, 0, 0, 0, 0, 0, 0], eps);
    let half = (hd / 2) as u32;
    // Offsets of the sines and cosines: [sin, cos] normally, [sin, sin_local, cos, cos_local] with a second table.
    let (cos_at, local_at) = if local_table { (2 * half, half) } else { (half, 0) };
    let rope = |device: &mut D, n: usize, local: bool| {
        let (s, c) = if local { (local_at, cos_at + local_at) } else { (0, cos_at) };
        params(device, [n as u32, hd as u32, u32::from(interleaved), s, c, 0, 0, 0], 0.0)
    };
    let (rope_q, rope_k) = (rope(device, heads, false), rope(device, heads_kv, false));
    let (rope_q_local, rope_k_local) = (rope(device, heads, true), rope(device, heads_kv, true));
    let (window, first) = (KV_RING as u32, KV_FIRST as u32);
    let kv_params = params(device, [kvd as u32, bits, window, capacity as u32, first, 0, 0, 0], 0.0);
    let attn_u =
        [heads as u32, hd as u32, config.group_size() as u32, kvd as u32, capacity as u32, bits, window, first];
    let attn_params = params(device, attn_u, 0.0);
    let ff_params = params(device, [ff as u32, 0, 0, 0, 0, 0, 0, 0], 0.0);
    let len_q = params(device, [qd as u32, 0, 0, 0, 0, 0, 0, 0], 0.0);
    let len_kv = params(device, [kvd as u32, 0, 0, 0, 0, 0, 0, 0], 0.0);
    let groups = |n: usize| ((n as u32).div_ceil(64), 1);
    let mut caches = Vec::new();
    for layer in 0..count {
        let get = |n: &str| w.get(&format!("blk.{layer}.{n}.weight"));
        let attn_norm = vector(device, "attn_norm", &get("attn_norm")?)?;
        device.step(norm, &[&x, &attn_norm, &xn, &width_norm], (1, 1));
        gemv(device, &get("attn_q")?, &xn, &q, false)?;
        gemv(device, &get("attn_k")?, &xn, &k, false)?;
        gemv(device, &get("attn_v")?, &xn, &v, false)?;
        for (name, target, len, n) in
            [("attn_q", &q, &len_q, qd), ("attn_k", &k, &len_kv, kvd), ("attn_v", &v, &len_kv, kvd)]
        {
            if let Some(bias) = w.optional(&format!("blk.{layer}.{name}.bias")) {
                let buffer = vector(device, "bias", &bias)?;
                device.step(add, &[target, &buffer, len], groups(n));
            }
        }
        for (name, target, p, n) in [("attn_q_norm", &q, &q_heads, heads), ("attn_k_norm", &k, &k_heads, heads_kv)] {
            if let Some(weight) = w.optional(&format!("blk.{layer}.{name}.weight")) {
                let buffer = vector(device, "head_norm", &weight)?;
                device.step(head_norm, &[target, &buffer, p], (n as u32, 1));
            }
        }
        let shape = variant.layer(layer).copied();
        let local = shape.is_some_and(|s| s.local_rope);
        let (rq, rk) = if local { (&rope_q_local, &rope_k_local) } else { (&rope_q, &rope_k) };
        device.step(rope_pipe, &[&q, &angles, rq], groups(heads * hd / 2));
        device.step(rope_pipe, &[&k, &angles, rk], groups(heads_kv * hd / 2));
        let layer_attn = match shape {
            Some(s) => floats4(
                device,
                attn_u,
                [s.scale, variant.attn_softcap, s.window as f32, if s.local_rope { 1.0 } else { 0.0 }],
            ),
            None => attn_params.clone(),
        };
        let attn_params = &layer_attn;
        if bits == 16 {
            let kc = device.floats("kcache", capacity * kvd / 2);
            let vc = device.floats("vcache", capacity * kvd / 2);
            device.step(store, &[&k, &v, &kc, &vc, &kv_params, &token], groups(kvd / 2));
            device.step(attend, &[&q, &kc, &vc, &scores, &att, attn_params, &token], (heads as u32, 1));
            caches.push(vec![kc, vc]);
        } else {
            let cache_groups = kvd / 32;
            let packed = device.floats("kv-packed", 2 * capacity * cache_groups * bits as usize);
            let steps = device.floats("kv-steps", 2 * capacity * cache_groups + KV_RING);
            let recent = device.floats("kv-recent", (KV_FIRST + KV_RING) * kvd);
            device.step(store, &[&k, &v, &packed, &steps, &recent, &kv_params, &token], groups(2 * cache_groups));
            device.step(attend, &[&q, &packed, &steps, &recent, &scores, &att, attn_params, &token], (heads as u32, 1));
            caches.push(vec![packed, steps, recent]);
        }
        post_residual(
            device,
            &get("attn_output")?,
            &att,
            &x,
            proj.as_ref(),
            w.optional(&format!("blk.{layer}.post_attention_norm.weight")),
            &xn,
            (norm, add),
            &width_norm,
            width,
        )?;
        let ffn_norm = vector(device, "ffn_norm", &get("ffn_norm")?)?;
        device.step(norm, &[&x, &ffn_norm, &xn, &width_norm], (1, 1));
        gemv(device, &get("ffn_gate")?, &xn, &gate, false)?;
        gemv(device, &get("ffn_up")?, &xn, &up, false)?;
        device.step(silu, &[&gate, &up, &ff_params], groups(ff));
        post_residual(
            device,
            &get("ffn_down")?,
            &gate,
            &x,
            proj.as_ref(),
            w.optional(&format!("blk.{layer}.post_ffw_norm.weight")),
            &xn,
            (norm, add),
            &width_norm,
            width,
        )?;
    }
    if !partial {
        let output_norm = vector(device, "output_norm", &w.get("output_norm.weight")?)?;
        device.step(norm, &[&x, &output_norm, &xn, &width_norm], (1, 1));
        gemv(device, &model.output_weight()?, &xn, &output, false)?;
    }
    Ok(Recorded { x, angles, token, output, output_len, caches })
}

/// The per-token inputs in the byte layout the shaders read: the embedding, then sines followed by cosines, then the
/// position, the cache length and Reach's query sharpening (1 inside the trained length).
pub fn token_inputs(
    x: &[f32],
    sin: &[f32],
    cos: &[f32],
    sharpen: f32,
    position: usize,
) -> (Vec<u8>, Vec<u8>, [u8; 16]) {
    let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let mut angles = bytes(sin);
    angles.extend(bytes(cos));
    let mut token = [0u8; 16];
    token[..4].copy_from_slice(&(position as u32).to_le_bytes());
    token[4..8].copy_from_slice(&(position as u32 + 1).to_le_bytes());
    token[8..12].copy_from_slice(&sharpen.to_le_bytes());
    (bytes(x), angles, token)
}

/// The prompt program's buffers: rows of embeddings in, rows of angles (sines, cosines, then the row's query
/// sharpening), the batch uniform (first position, number of rows), and the last row's logits out.
pub struct RecordedBatch<B> {
    pub x: B,
    pub angles: B,
    pub token: B,
    pub output: B,
    pub output_len: usize,
    /// The most rows one run takes.
    pub rows: usize,
    /// Floats per row of `angles`.
    pub angle_stride: usize,
}

/// Rows a prompt run takes: enough that each weight is read a handful of times per prompt instead of once per
/// token, few enough that the activations stay small next to the weights.
pub const PROMPT_ROWS: usize = 64;

/// Whether the prompt program covers this model: the whole model on the device and one rotary table (Gemma 3's
/// second table runs prompts through the token program).
pub fn batch_eligible(model: &LoadedModel, count: usize) -> bool {
    count == model.config.blocks
        && model.config.variant.local_rope.is_none()
        && std::env::var("CASCADE_GPU_PROMPT").map_or(true, |v| v.trim() != "off")
}

/// Batched product of `tensor` with `rows` input rows in `x` into `out` (rows of the weight's row count).
fn gemm_rows<D: Device>(
    device: &mut D,
    tensor: &Tensor<'_>,
    x: &D::Buffer,
    out: &D::Buffer,
    accumulate: bool,
    rows: usize,
    batch: &D::Buffer,
) -> Result<()> {
    let source = shaders::gemm_batch(tensor.kind)
        .with_context(|| format!("{} weights have no GPU kernel", tensor.kind.name()))?;
    let pipeline = device.pipeline(&format!("gemm-batch-{}", tensor.kind.name()), &source);
    let (total, cols, row_bytes) = (tensor.rows(), tensor.row_length(), tensor.row_bytes()?);
    ensure!(cols.is_multiple_of(32), "rows of {cols} values do not split into groups of 32");
    let per = ((device.max_binding() as usize / row_bytes.max(1)).max(1)).min(total);
    let mut first = 0;
    while first < total {
        let count = per.min(total - first);
        let buffer = device.weight(&tensor.bytes[first * row_bytes..(first + count) * row_bytes]);
        let p = params(
            device,
            [
                count as u32,
                cols as u32,
                row_bytes as u32,
                u32::from(accumulate),
                first as u32,
                0,
                total as u32,
                rows as u32,
            ],
            0.0,
        );
        let groups = ((count as u32).div_ceil(64), (rows as u32).div_ceil(64));
        device.step(pipeline, &[&buffer, x, out, &p, batch], groups);
        first += count;
    }
    Ok(())
}

/// Records the prompt program: the token program's layers for up to `rows` rows at once, writing into the token
/// program's caches, so a prompt of N tokens costs N / rows passes over the weights instead of N.
pub fn record_batch<D: Device>(
    device: &mut D,
    model: &LoadedModel,
    capacity: usize,
    interleaved: bool,
    rows: usize,
    caches: &[Vec<D::Buffer>],
) -> Result<RecordedBatch<D::Buffer>> {
    let config = &model.config;
    ensure!(caches.len() == config.blocks, "the prompt program needs every layer's cache");
    let w = &model.weights;
    let (width, heads, heads_kv, hd, ff, vocab) =
        (config.embedding, config.heads, config.heads_kv, config.head_dim, config.feed_forward, config.vocab);
    let (qd, kvd) = (heads * hd, config.kv_dim());
    let stride = hd + 4;
    let x = device.floats("bx", rows * width);
    let xn = device.floats("bxn", rows * width);
    let q = device.floats("bq", rows * qd);
    let k = device.floats("bk", rows * kvd);
    let v = device.floats("bv", rows * kvd);
    let att = device.floats("batt", rows * qd);
    let gate = device.floats("bgate", rows * ff);
    let up = device.floats("bup", rows * ff);
    let last = device.floats("blast", width);
    let output = device.floats("blogits", vocab);
    let angles = device.floats("bangles", rows * stride);
    let variant = &config.variant;
    let proj = if variant.post_norms { Some(device.floats("bproj", rows * width)) } else { None };
    let batch = device.uniform(&[0; 16], true);
    // The scores scratch holds one sub-batch of rows; long contexts take fewer rows per attention dispatch.
    let sub = ((64usize << 20) / (heads * capacity * 4).max(1)).clamp(1, rows);
    let scores = device.floats("bscores", sub * heads * capacity);

    let norm = device.pipeline("rms-norm", shaders::RMS_NORM);
    let add = device.pipeline("add", shaders::ADD);
    let add_rows = device.pipeline("add-rows", shaders::ADD_ROWS);
    let rope_pipe = device.pipeline("rope-rows", shaders::ROPE_ROWS);
    let bits = kv_bits(config);
    let (store, attend) = if bits == 16 {
        (
            device.pipeline("kv-store-rows", shaders::KV_STORE_ROWS),
            device.pipeline("attention-rows", shaders::ATTENTION_ROWS),
        )
    } else {
        (
            device.pipeline("kv-store-packed-rows", shaders::KV_STORE_PACKED_ROWS),
            device.pipeline("attention-packed-rows", shaders::ATTENTION_PACKED_ROWS),
        )
    };
    let sharpen = device.pipeline("sharpen-rows", shaders::SHARPEN_ROWS);
    let sharpen_params = params(device, [qd as u32, stride as u32, hd as u32, 0, 0, 0, 0, 0], 0.0);
    let copy_last = device.pipeline("copy-last", shaders::COPY_LAST);
    let silu = if variant.gelu {
        device.pipeline("gelu-mul", shaders::GELU_MUL)
    } else {
        device.pipeline("silu-mul", shaders::SILU_MUL)
    };
    let head_norm = device.pipeline("head-norm", shaders::HEAD_NORM);
    let eps = config.rms_epsilon;
    let width_norm = params(device, [width as u32, 1, 0, 0, 0, 0, 0, 0], eps);
    let head_params = params(device, [hd as u32, 0, 0, 0, 0, 0, 0, 0], eps);
    let rope = |device: &mut D, n: usize| {
        params(device, [n as u32, hd as u32, u32::from(interleaved), 0, 0, 0, stride as u32, rows as u32], 0.0)
    };
    let (rope_q, rope_k) = (rope(device, heads), rope(device, heads_kv));
    // The same parameters as the token program's store and attention, so both read and write one cache layout.
    let kv_params = params(device, [kvd as u32, bits, KV_RING as u32, capacity as u32, KV_FIRST as u32, 0, 0, 0], 0.0);
    let attn_u = [
        heads as u32,
        hd as u32,
        config.group_size() as u32,
        kvd as u32,
        capacity as u32,
        bits,
        KV_RING as u32,
        KV_FIRST as u32,
    ];
    let sub_batches: Vec<(D::Buffer, u32)> = (0..rows)
        .step_by(sub)
        .map(|base| (params(device, [base as u32, stride as u32, 0, 0, 0, 0, 0, 0], 0.0), sub.min(rows - base) as u32))
        .collect();
    let elements = |device: &mut D, n: usize| params(device, [n as u32, 0, 0, 0, 0, 0, 0, 0], 0.0);
    let (len_x, len_ff) = (elements(device, rows * width), elements(device, rows * ff));
    let groups = |n: usize| ((n as u32).div_ceil(64), 1);
    let rows32 = rows as u32;
    for (layer, cache) in caches.iter().enumerate() {
        let get = |n: &str| w.get(&format!("blk.{layer}.{n}.weight"));
        let attn_norm = vector(device, "attn_norm", &get("attn_norm")?)?;
        device.step(norm, &[&x, &attn_norm, &xn, &width_norm], (rows32, 1));
        gemm_rows(device, &get("attn_q")?, &xn, &q, false, rows, &batch)?;
        gemm_rows(device, &get("attn_k")?, &xn, &k, false, rows, &batch)?;
        gemm_rows(device, &get("attn_v")?, &xn, &v, false, rows, &batch)?;
        for (name, target, n) in [("attn_q", &q, qd), ("attn_k", &k, kvd), ("attn_v", &v, kvd)] {
            if let Some(bias) = w.optional(&format!("blk.{layer}.{name}.bias")) {
                let buffer = vector(device, "bias", &bias)?;
                let p = params(device, [(rows * n) as u32, n as u32, 0, 0, 0, 0, 0, 0], 0.0);
                device.step(add_rows, &[target, &buffer, &p], groups(rows * n));
            }
        }
        for (name, target, n) in [("attn_q_norm", &q, heads), ("attn_k_norm", &k, heads_kv)] {
            if let Some(weight) = w.optional(&format!("blk.{layer}.{name}.weight")) {
                let buffer = vector(device, "head_norm", &weight)?;
                device.step(head_norm, &[target, &buffer, &head_params], ((rows * n) as u32, 1));
            }
        }
        device.step(rope_pipe, &[&q, &angles, &rope_q, &batch], groups(rows * heads * hd / 2));
        device.step(rope_pipe, &[&k, &angles, &rope_k, &batch], groups(rows * heads_kv * hd / 2));
        device.step(sharpen, &[&q, &angles, &sharpen_params, &batch], groups(rows * qd));
        if bits == 16 {
            device.step(store, &[&k, &v, &cache[0], &cache[1], &kv_params, &batch], groups(rows * kvd / 2));
        } else {
            device.step(
                store,
                &[&k, &v, &cache[0], &cache[1], &cache[2], &kv_params, &batch],
                groups(rows * 2 * (kvd / 32)),
            );
        }
        let layer_attn = match variant.layer(layer).copied() {
            Some(s) => floats4(device, attn_u, [s.scale, variant.attn_softcap, s.window as f32, 0.0]),
            None => params(device, attn_u, 0.0),
        };
        for (base, count) in &sub_batches {
            if bits == 16 {
                device.step(
                    attend,
                    &[&q, &cache[0], &cache[1], &scores, &att, &layer_attn, &batch, base],
                    (heads as u32, *count),
                );
            } else {
                device.step(
                    attend,
                    &[&q, &cache[0], &cache[1], &cache[2], &scores, &att, &layer_attn, &batch, base],
                    (heads as u32, *count),
                );
            }
        }
        let post = w.optional(&format!("blk.{layer}.post_attention_norm.weight"));
        residual_rows(
            device,
            &get("attn_output")?,
            &att,
            &x,
            proj.as_ref(),
            post,
            &xn,
            (norm, add),
            &width_norm,
            &len_x,
            rows,
            &batch,
        )?;
        let ffn_norm = vector(device, "ffn_norm", &get("ffn_norm")?)?;
        device.step(norm, &[&x, &ffn_norm, &xn, &width_norm], (rows32, 1));
        gemm_rows(device, &get("ffn_gate")?, &xn, &gate, false, rows, &batch)?;
        gemm_rows(device, &get("ffn_up")?, &xn, &up, false, rows, &batch)?;
        device.step(silu, &[&gate, &up, &len_ff], groups(rows * ff));
        let post = w.optional(&format!("blk.{layer}.post_ffw_norm.weight"));
        residual_rows(
            device,
            &get("ffn_down")?,
            &gate,
            &x,
            proj.as_ref(),
            post,
            &xn,
            (norm, add),
            &width_norm,
            &len_x,
            rows,
            &batch,
        )?;
    }
    let output_norm = vector(device, "output_norm", &w.get("output_norm.weight")?)?;
    device.step(norm, &[&x, &output_norm, &xn, &width_norm], (rows32, 1));
    let len_width = elements(device, width);
    device.step(copy_last, &[&xn, &last, &len_width, &batch], groups(width));
    gemv(device, &model.output_weight()?, &last, &output, false)?;
    Ok(RecordedBatch { x, angles, token: batch, output, output_len: vocab, rows, angle_stride: stride })
}

/// x += W input for every row, or x += norm(W input) with a Gemma post norm.
#[allow(clippy::too_many_arguments)]
fn residual_rows<D: Device>(
    device: &mut D,
    weight: &Tensor<'_>,
    input: &D::Buffer,
    x: &D::Buffer,
    proj: Option<&D::Buffer>,
    post_norm: Option<Tensor<'_>>,
    scratch: &D::Buffer,
    pipelines: (usize, usize),
    width_norm: &D::Buffer,
    len_x: &D::Buffer,
    rows: usize,
    batch: &D::Buffer,
) -> Result<()> {
    let (Some(proj), Some(post)) = (proj, post_norm) else {
        return gemm_rows(device, weight, input, x, true, rows, batch);
    };
    gemm_rows(device, weight, input, proj, false, rows, batch)?;
    let post = vector(device, "post_norm", &post)?;
    device.step(pipelines.0, &[proj, &post, scratch, width_norm], (rows as u32, 1));
    device.step(pipelines.1, &[x, scratch, len_x], (((rows * weight.rows()) as u32).div_ceil(64), 1));
    Ok(())
}

/// The prompt rows in the byte layout the prompt program reads: embeddings, and per row its sines, cosines and
/// query sharpening padded to `stride` floats; the batch uniform holds the first position and the row count.
pub fn batch_inputs(
    xs: &[f32],
    sin: &[f32],
    cos: &[f32],
    sharpen: &[f32],
    start: usize,
    stride: usize,
) -> (Vec<u8>, Vec<u8>, [u8; 16]) {
    let rows = sharpen.len();
    let half = sin.len() / rows.max(1);
    let mut angles = vec![0.0f32; rows * stride];
    for r in 0..rows {
        let at = r * stride;
        angles[at..at + half].copy_from_slice(&sin[r * half..(r + 1) * half]);
        angles[at + half..at + 2 * half].copy_from_slice(&cos[r * half..(r + 1) * half]);
        angles[at + 2 * half] = sharpen[r];
    }
    let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let mut token = [0u8; 16];
    token[..4].copy_from_slice(&(start as u32).to_le_bytes());
    token[4..8].copy_from_slice(&(rows as u32).to_le_bytes());
    (bytes(xs), bytes(&angles), token)
}
