//! The forward pass of Llama and Qwen layouts on the processor (and through wgpu when a GPU runs them): the attention
//! cache, verification of drafted tokens, and streaming of weights.

use super::kvstore::{Precision, Store};
use super::model::{Architecture, LoadedModel, ModelConfig, Tensor};
use super::profile::{Profiler, Stage};
use super::quant;
use anyhow::{Result, ensure};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RopeLayout {
    Interleaved,
    Halves,
}

pub struct KvCache {
    capacity: usize,
    length: usize,
    kv_dim: usize,
    keys: Vec<Store>,
    values: Vec<Store>,
}

impl KvCache {
    pub fn new(config: &ModelConfig, capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let precision = Precision::from_bits(super::resources::kv_bits());
        Self {
            capacity,
            length: 0,
            kv_dim: config.kv_dim(),
            keys: (0..config.blocks).map(|_| Store::new(precision)).collect(),
            values: (0..config.blocks).map(|_| Store::new(precision)).collect(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn length(&self) -> usize {
        self.length
    }

    pub fn clear(&mut self) {
        self.length = 0;
        for layer in self.keys.iter_mut().chain(self.values.iter_mut()) {
            layer.clear();
        }
    }

    pub fn bytes(&self) -> usize {
        self.keys.iter().chain(self.values.iter()).map(Store::bytes).sum()
    }

    fn truncate(&mut self, length: usize) {
        self.length = length;
        let stored = length * self.kv_dim;
        for layer in self.keys.iter_mut().chain(self.values.iter_mut()) {
            layer.truncate(stored);
        }
    }

    fn append(&mut self, block: usize, keys: &[f32], values: &[f32]) {
        debug_assert_eq!(keys.len(), self.kv_dim);
        self.keys[block].push(keys);
        self.values[block].push(values);
    }
}

enum FeedForward<'a> {
    Dense { gate: Tensor<'a>, up: Tensor<'a>, down: Tensor<'a> },
    Mixture { router: Tensor<'a>, gate: Tensor<'a>, up: Tensor<'a>, down: Tensor<'a> },
}

struct Block<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    query: Tensor<'a>,
    key: Tensor<'a>,
    value: Tensor<'a>,
    output: Tensor<'a>,
    query_bias: Option<Vec<f32>>,
    key_bias: Option<Vec<f32>>,
    value_bias: Option<Vec<f32>>,
    query_norm: Option<Vec<f32>>,
    key_norm: Option<Vec<f32>>,
    /// Gemma's norms on the attention and feed-forward outputs, before each residual add.
    post_attn_norm: Option<Vec<f32>>,
    post_ffn_norm: Option<Vec<f32>>,
    feed_forward: FeedForward<'a>,
}

struct Graph<'a> {
    embedding: Tensor<'a>,
    blocks: Vec<Block<'a>>,
    output_norm: Vec<f32>,
    output: Tensor<'a>,
}

impl<'a> Graph<'a> {
    fn resolve(model: &'a LoadedModel) -> Result<Self> {
        let config = &model.config;
        let weights = &model.weights;
        if model.recipe.is_some() {
            return Ok(Self {
                embedding: weights.get("token_embd.weight")?,
                blocks: Vec::new(),
                // The generic path keeps its own output norm (some architectures name it differently or have none).
                output_norm: weights
                    .optional("output_norm.weight")
                    .map(|t| t.to_vec())
                    .transpose()?
                    .unwrap_or_default(),
                output: model.output_weight()?,
            });
        }
        let mut blocks = Vec::with_capacity(config.blocks);
        for block in 0..config.blocks {
            let feed_forward = if config.is_mixture() {
                FeedForward::Mixture {
                    router: weights.get(&format!("blk.{block}.ffn_gate_inp.weight"))?,
                    gate: weights.get(&format!("blk.{block}.ffn_gate_exps.weight"))?,
                    up: weights.get(&format!("blk.{block}.ffn_up_exps.weight"))?,
                    down: weights.get(&format!("blk.{block}.ffn_down_exps.weight"))?,
                }
            } else {
                FeedForward::Dense {
                    gate: weights.get(&format!("blk.{block}.ffn_gate.weight"))?,
                    up: weights.get(&format!("blk.{block}.ffn_up.weight"))?,
                    down: weights.get(&format!("blk.{block}.ffn_down.weight"))?,
                }
            };
            blocks.push(Block {
                attn_norm: weights.get(&format!("blk.{block}.attn_norm.weight"))?.to_vec()?,
                ffn_norm: weights.get(&format!("blk.{block}.ffn_norm.weight"))?.to_vec()?,
                query: weights.get(&format!("blk.{block}.attn_q.weight"))?,
                key: weights.get(&format!("blk.{block}.attn_k.weight"))?,
                value: weights.get(&format!("blk.{block}.attn_v.weight"))?,
                output: weights.get(&format!("blk.{block}.attn_output.weight"))?,
                query_bias: optional_vector(weights.optional(&format!("blk.{block}.attn_q.bias")))?,
                key_bias: optional_vector(weights.optional(&format!("blk.{block}.attn_k.bias")))?,
                value_bias: optional_vector(weights.optional(&format!("blk.{block}.attn_v.bias")))?,
                query_norm: optional_vector(weights.optional(&format!("blk.{block}.attn_q_norm.weight")))?,
                key_norm: optional_vector(weights.optional(&format!("blk.{block}.attn_k_norm.weight")))?,
                post_attn_norm: optional_vector(weights.optional(&format!("blk.{block}.post_attention_norm.weight")))?,
                post_ffn_norm: optional_vector(weights.optional(&format!("blk.{block}.post_ffw_norm.weight")))?,
                feed_forward,
            });
        }
        Ok(Self {
            embedding: weights.get("token_embd.weight")?,
            blocks,
            output_norm: weights.get("output_norm.weight")?.to_vec()?,
            output: model.output_weight()?,
        })
    }
}

fn projection_tensors<'a, 'm>(graph: &'a Graph<'m>) -> Vec<&'a Tensor<'m>> {
    let mut tensors: Vec<&Tensor<'m>> = Vec::with_capacity(graph.blocks.len() * 7 + 1);
    tensors.push(&graph.output);
    for block in &graph.blocks {
        tensors.extend([&block.query, &block.key, &block.value, &block.output]);
        match &block.feed_forward {
            FeedForward::Dense { gate, up, down } => tensors.extend([gate, up, down]),
            FeedForward::Mixture { router, gate, up, down } => tensors.extend([router, gate, up, down]),
        }
    }
    tensors
}

fn layer_tensors<'a, 'm>(graph: &'a Graph<'m>) -> Vec<Vec<&'a Tensor<'m>>> {
    graph
        .blocks
        .iter()
        .map(|block| match &block.feed_forward {
            FeedForward::Dense { gate, up, down } => {
                vec![&block.query, &block.key, &block.value, &block.output, gate, up, down]
            }
            FeedForward::Mixture { .. } => Vec::new(),
        })
        .collect()
}

fn stream_eligible(config: &ModelConfig, graph: &Graph<'_>) -> bool {
    !config.is_mixture()
        && config.variant.is_plain()
        && graph.blocks.iter().all(|block| {
            block.query_norm.is_none()
                && block.key_norm.is_none()
                && matches!(block.feed_forward, FeedForward::Dense { .. })
        })
}

fn optional_vector(tensor: Option<Tensor<'_>>) -> Result<Option<Vec<f32>>> {
    match tensor {
        Some(tensor) => Ok(Some(tensor.to_vec()?)),
        None => Ok(None),
    }
}

struct Buffers {
    x: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    router: Vec<f32>,
    expert: Vec<f32>,
    ranked: Vec<(usize, f32)>,
    activation: quant::Activation,
    inner: quant::Activation,
    logits: Vec<f32>,
}

impl Buffers {
    fn new(config: &ModelConfig, capacity: usize) -> Self {
        Self {
            x: vec![0.0; config.embedding],
            normed: vec![0.0; config.embedding],
            q: vec![0.0; config.attention_dim()],
            k: vec![0.0; config.kv_dim()],
            v: vec![0.0; config.kv_dim()],
            scores: vec![0.0; config.heads * capacity],
            attention: vec![0.0; config.attention_dim()],
            projected: vec![0.0; config.embedding],
            gate: vec![0.0; config.feed_forward.max(1)],
            up: vec![0.0; config.feed_forward.max(1)],
            router: vec![0.0; config.experts.max(1)],
            expert: vec![0.0; config.embedding],
            ranked: Vec::with_capacity(config.experts.max(1)),
            activation: quant::Activation::new(),
            inner: quant::Activation::new(),
            logits: vec![0.0; config.vocab],
        }
    }

    fn bytes(&self) -> usize {
        let floats = self.x.len()
            + self.normed.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.scores.len()
            + self.attention.len()
            + self.projected.len()
            + self.gate.len()
            + self.up.len()
            + self.router.len()
            + self.expert.len()
            + self.logits.len();
        floats * std::mem::size_of::<f32>()
    }
}

pub struct Runtime<'a> {
    model: &'a LoadedModel,
    graph: Graph<'a>,
    cache: KvCache,
    buffers: Buffers,
    frequencies: Vec<f32>,
    sin: Vec<f32>,
    cos: Vec<f32>,
    /// The second rotary table of Gemma 3's sliding-window layers.
    local: Option<LocalRope>,
    /// Positions, from Reach: the rotary table the model was trained with, stretched by Reach when the context is
    /// longer than that, with queries sharpened past the trained length.
    rotary: cascade_reach::Rotary,
    layout: RopeLayout,
    profiler: Profiler,
    device: Option<super::device::DeviceModel>,
    device_stream: bool,
    /// Leading layers that run whole on the CUDA device while the processor runs the rest; 0 when not split.
    device_layers: usize,
    prefill_batch: usize,
    batch_x: Vec<f32>,
    batch_sine: Vec<f32>,
    batch_cosine: Vec<f32>,
    host: HostBatch,
    verified: Vec<f32>,
    verified_hidden: Vec<f32>,
    verified_count: usize,
    verified_ready: bool,
    generic: Option<super::generic::Generic<'a>>,
    stream: Option<std::sync::Arc<super::stream::Streamer<'a>>>,
    gpu: Option<super::gpu::GpuModel>,
}

struct LocalRope {
    rotary: cascade_reach::Rotary,
    sin: Vec<f32>,
    cos: Vec<f32>,
    batch_sine: Vec<f32>,
    batch_cosine: Vec<f32>,
}

impl LocalRope {
    fn fill(&self, position: usize, sin: &mut [f32], cos: &mut [f32]) {
        self.rotary.fill(position, sin, cos);
    }
}

/// Attention settings of one layer: Gemma's query scale, softcap and sliding window.
#[derive(Clone, Copy)]
struct Attention {
    scale: f32,
    softcap: f32,
    window: usize,
}

impl Attention {
    fn of(config: &ModelConfig, layer: usize) -> Self {
        let plain = 1.0 / (config.head_dim as f32).sqrt();
        match config.variant.layer(layer) {
            Some(v) => Self { scale: v.scale, softcap: config.variant.attn_softcap, window: v.window },
            None => Self { scale: plain, softcap: 0.0, window: 0 },
        }
    }
}

fn softcap(values: &mut [f32], cap: f32) {
    if cap > 0.0 {
        values.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
    }
}

/// GELU with the tanh approximation, as ggml computes it.
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn scale_rows(values: &mut [f32], factor: f32) {
    if factor != 1.0 && factor != 0.0 {
        values.iter_mut().for_each(|v| *v *= factor);
    }
}

#[derive(Default)]
struct HostBatch {
    normed: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    rows: Vec<f32>,
    downloads: Vec<Vec<f32>>,
    activations: Vec<quant::Activation>,
}

impl HostBatch {
    fn prepare(&mut self, config: &ModelConfig, tokens: usize) {
        let width = config.heads * config.head_dim;
        let kv_dim = config.kv_dim();
        self.normed.resize(tokens * config.embedding, 0.0);
        self.query.resize(tokens * width, 0.0);
        self.key.resize(tokens * kv_dim, 0.0);
        self.value.resize(tokens * kv_dim, 0.0);
        self.attention.resize(tokens * width, 0.0);
        self.projected.resize(tokens * config.embedding, 0.0);
        self.gate.resize(tokens * config.feed_forward, 0.0);
        self.up.resize(tokens * config.feed_forward, 0.0);
        if self.activations.len() < tokens {
            self.activations.resize_with(tokens, quant::Activation::new);
        }
    }
}

fn quantize_rows(activations: &mut [quant::Activation], rows: &[f32], width: usize) {
    let tokens = activations.len();
    super::pool::install(|| {
        activations
            .par_iter_mut()
            .zip(rows[..tokens * width].par_chunks(width))
            .for_each(|(activation, row)| activation.fill(row));
    });
}

fn project_batch_group(
    device: &mut Option<super::device::DeviceModel>,
    targets: &mut [(&mut [f32], &Tensor<'_>)],
    scratch: &mut Vec<f32>,
    downloads: &mut Vec<Vec<f32>>,
    activations: &[quant::Activation],
    inputs: &[f32],
) -> Result<()> {
    let tokens = activations.len();
    if let Some(unit) = device.as_mut() {
        let plan: Vec<(usize, &Tensor<'_>)> =
            targets.iter().map(|(_, tensor)| (unit.resident_rows(tensor).min(tensor.rows()), *tensor)).collect();
        if plan.iter().all(|(resident, _)| *resident > 0) && unit.launch_split_batch(&plan, inputs, tokens)? {
            let mut outcome = Ok(());
            for ((out, tensor), (resident, _)) in targets.iter_mut().zip(&plan) {
                if outcome.is_ok() && *resident < tensor.rows() {
                    outcome = project_batch(out, scratch, tensor, activations, *resident);
                }
            }
            if downloads.len() < plan.len() {
                downloads.resize_with(plan.len(), Vec::new);
            }
            for (buffer, (resident, _)) in downloads.iter_mut().zip(&plan) {
                buffer.resize(resident * tokens, 0.0);
            }
            {
                let mut slots: Vec<&mut [f32]> =
                    downloads.iter_mut().take(plan.len()).map(|buffer| &mut buffer[..]).collect();
                unit.collect_split(&mut slots)?;
            }
            outcome?;
            for (((out, tensor), (resident, _)), buffer) in targets.iter_mut().zip(&plan).zip(downloads.iter()) {
                let rows = tensor.rows();
                for token in 0..tokens {
                    out[token * rows..token * rows + resident]
                        .copy_from_slice(&buffer[token * resident..(token + 1) * resident]);
                }
            }
            return Ok(());
        }
    }
    for (out, tensor) in targets.iter_mut() {
        project_batch(out, scratch, tensor, activations, 0)?;
    }
    Ok(())
}

fn project_batch(
    out: &mut [f32],
    scratch: &mut Vec<f32>,
    weight: &Tensor<'_>,
    activations: &[quant::Activation],
    first_row: usize,
) -> Result<()> {
    if first_row == 0 && super::imatrix::active() {
        super::imatrix::observe(weight.bytes, activations.iter().map(|a| a.values()));
    }
    let tokens = activations.len();
    let rows = weight.rows();
    ensure!(
        out.len() == tokens * rows,
        "batched projection of {tokens} tokens needs {} outputs, not {}",
        tokens * rows,
        out.len()
    );
    ensure!(first_row < rows, "batched projection starts past the last row");
    ensure!(
        activations.iter().all(|activation| activation.len() == weight.row_length()),
        "batched projection input width does not match the weight rows"
    );
    // Phone and tablet accelerators take whole batches (prefill, drafted-token checks).
    if first_row == 0
        && super::npu::requested()
        && super::npu::project_batch(out, weight, activations, configured_prefill_batch().max(super::npu::MIN_TOKENS))?
    {
        return Ok(());
    }
    // TPUs (Kaggle, Colab, Cloud TPU VMs) the same way, through the PJRT plugin.
    #[cfg(feature = "native")]
    if first_row == 0
        && super::tpu::requested()
        && super::tpu::project_batch(out, weight, activations, configured_prefill_batch().max(super::tpu::MIN_TOKENS))?
    {
        return Ok(());
    }
    let stride = weight.row_bytes()?;
    let kind = weight.kind;
    let bytes = weight.bytes;
    let computed = rows - first_row;
    scratch.resize(computed * tokens, 0.0);
    let chunk_rows = super::pool::chunk_for(computed);
    super::pool::install(|| {
        scratch.par_chunks_mut(chunk_rows * tokens).enumerate().try_for_each(|(chunk, slots)| -> Result<()> {
            let first = first_row + chunk * chunk_rows;
            quant::dot_tiled(kind, bytes, stride, first, activations, slots)
        })
    })?;
    super::pool::install(|| {
        out.par_chunks_mut(rows).enumerate().for_each(|(token, target)| {
            for (index, slot) in target[first_row..].iter_mut().enumerate() {
                *slot = scratch[index * tokens + token];
            }
        });
    });
    Ok(())
}

/// The most prompt rows one host pass takes. Larger batches pay the thread pool's start and each row's decoding over
/// more tokens (the processor's prompt speed kept rising up to here); the CUDA stream takes at most
/// `DEVICE_BATCH_LIMIT` per pass.
const PREFILL_BATCH_LIMIT: usize = 512;
// Passes over 64 rows leave the fast CUDA kernels (`CASCADE_MAX_BATCH`) and read a prompt twenty times slower.
const DEVICE_BATCH_LIMIT: usize = 64;
pub const VERIFY_LIMIT: usize = 16;
const DEFAULT_PREFILL_BATCH: usize = 128;

fn requested_prefill_batch() -> Option<usize> {
    let value = super::autotune::knob("CASCADE_PREFILL_BATCH")?;
    value.trim().parse::<usize>().ok().map(|rows| rows.clamp(1, PREFILL_BATCH_LIMIT))
}

fn configured_prefill_batch() -> usize {
    requested_prefill_batch().unwrap_or(DEFAULT_PREFILL_BATCH)
}

impl<'a> Runtime<'a> {
    pub fn new(model: &'a LoadedModel, context: usize) -> Result<Self> {
        let config = &model.config;
        let context = context.clamp(1, model.context_limit());
        let graph = Graph::resolve(model)?;
        let mut generic = match &model.recipe {
            Some(recipe) => Some(super::generic::Generic::new(model, recipe.clone(), context)?),
            None => None,
        };
        let mut device = if generic.is_some() { None } else { super::device::open() };
        let device_stream = device.is_some() && stream_eligible(config, &graph);
        let mut device_stream = device_stream;
        let mut on_device = 0.0f32;
        let mut device_layers = 0;
        if let Some(unit) = device.as_mut() {
            // A model that does not fit whole is split between layers: one hand-over per pass instead of a round
            // trip per matrix.
            let wanted: u64 = projection_tensors(&graph).iter().map(|tensor| tensor.bytes.len() as u64).sum();
            if device_stream && wanted > unit.free_budget() && context <= config.context {
                let cache = (context * config.kv_dim() * 2 * std::mem::size_of::<u16>()) as u64;
                let layers = layer_tensors(&graph);
                device_layers = unit.fit_layers(&layers, cache);
                if device_layers > 0 {
                    let held: Vec<&Tensor<'_>> = layers[..device_layers].concat();
                    if unit.plan(&held)? < 1.0 {
                        device_layers = 0;
                    }
                }
            }
            on_device = if device_layers > 0 { 0.0 } else { unit.plan(&projection_tensors(&graph))? };
            if on_device < 1.0 {
                device_stream = false;
            }
        }
        let layout = match config.architecture {
            Architecture::Llama | Architecture::Mixtral => RopeLayout::Interleaved,
            Architecture::Qwen2 | Architecture::Qwen3 | Architecture::Qwen3Moe | Architecture::Generic => {
                RopeLayout::Halves
            }
        };
        // Without CUDA, AMD, Intel and Apple GPUs (and NVIDIA through Vulkan) run the whole token through wgpu.
        let gpu = if device.is_none() && generic.is_none() {
            super::gpu::GpuModel::open(model, context, layout == RopeLayout::Interleaved)
        } else {
            None
        };
        // Weights held whole in VRAM never need the host copy, so only a model the device cannot hold may stream. What
        // the device does hold (whole layers through wgpu, leading rows through CUDA) is the top tier: the streamer
        // releases those host pages and plans RAM for the rest, reading the remainder from the SSD.
        let gpu_layers = gpu.as_ref().filter(|g| g.is_partial()).map_or(0, super::gpu::GpuModel::layers);
        let full_gpu = gpu.as_ref().is_some_and(|g| !g.is_partial());
        let stream = if on_device >= 1.0 || full_gpu {
            None
        } else {
            super::stream::Streamer::for_model(model).map(|mut s| {
                if gpu_layers > 0 {
                    s.offload_layers(gpu_layers);
                }
                if let Some(unit) = device.as_ref() {
                    for tensor in projection_tensors(&graph) {
                        let rows = unit.resident_rows(tensor);
                        if rows > 0
                            && let Ok(row_bytes) = tensor.row_bytes()
                        {
                            s.offload_prefix(tensor.bytes, rows * row_bytes);
                        }
                    }
                }
                std::sync::Arc::new(s)
            })
        };
        if let (Some(generic), Some(stream)) = (generic.as_mut(), stream.as_ref()) {
            generic.set_stream(stream.clone());
        }
        // Every architecture on the generic path multiplies on the GPU when there is one (CUDA, ROCm or wgpu).
        if let Some(generic) = generic.as_mut() {
            generic.set_accelerator(super::accel::Accelerator::open(model));
        }
        let half = config.head_dim / 2;
        let factors = match model.weights.optional("rope_freqs.weight") {
            Some(tensor) => Some(tensor.to_vec()?),
            None => None,
        };
        // Positions come from Reach: the trained table (Llama 3's factors and a declared linear scale included), and
        // past the trained length Reach's stretch instead of YaRN. `CASCADE_REACH=off` keeps the plain table.
        let capacity = if std::env::var("CASCADE_REACH").is_ok_and(|v| v.trim() == "off") { 0 } else { context };
        let rotary = cascade_reach::Rotary::new(
            config.head_dim,
            config.rope_base,
            factors.as_deref(),
            1.0 / config.rope_scale.max(f32::MIN_POSITIVE),
            None,
            config.context,
            capacity,
        );
        let frequencies = rotary.frequencies().to_vec();
        if rotary.reach.is_some() {
            // The fused CUDA block does not sharpen queries; the stretched context runs the per-matrix device path.
            device_stream = false;
            device_layers = 0;
        }
        // Sliding-window layers (Gemma's local table) never look further back than they were trained to.
        let local = config.variant.local_rope.map(|(base, divisor)| LocalRope {
            rotary: cascade_reach::Rotary::new(
                config.head_dim,
                base,
                None,
                1.0 / divisor.max(f32::MIN_POSITIVE),
                None,
                config.context,
                0,
            ),
            sin: vec![0.0; half],
            cos: vec![0.0; half],
            batch_sine: Vec::new(),
            batch_cosine: Vec::new(),
        });
        Ok(Self {
            model,
            graph,
            local,
            rotary,
            cache: KvCache::new(config, context),
            buffers: Buffers::new(config, context),
            frequencies,
            sin: vec![0.0; half],
            cos: vec![0.0; half],
            layout,
            profiler: Profiler::default(),
            device_stream,
            device_layers,
            device,
            prefill_batch: requested_prefill_batch().unwrap_or(if device_stream {
                DEVICE_BATCH_LIMIT
            } else {
                DEFAULT_PREFILL_BATCH
            }),
            batch_x: Vec::new(),
            batch_sine: Vec::new(),
            batch_cosine: Vec::new(),
            host: HostBatch::default(),
            verified: Vec::new(),
            verified_hidden: Vec::new(),
            verified_count: 0,
            verified_ready: false,
            generic,
            stream,
            gpu,
        })
    }

    pub fn context(&self) -> usize {
        self.cache.capacity()
    }

    pub fn stream_report(&self) -> Option<super::stream::StreamReport> {
        self.stream.as_deref().map(super::stream::Streamer::report)
    }
    pub fn position(&self) -> usize {
        match &self.generic {
            Some(generic) => generic.position(),
            None => self.cache.length(),
        }
    }

    pub fn cache_bytes(&self) -> usize {
        match &self.generic {
            Some(generic) => generic.cache_bytes(),
            None => self.cache.bytes(),
        }
    }

    pub fn buffer_bytes(&self) -> usize {
        self.buffers.bytes()
    }

    pub fn reset(&mut self) {
        if let Some(generic) = self.generic.as_mut() {
            generic.reset();
        }
        self.cache.clear();
    }

    pub fn truncate(&mut self, length: usize) -> Result<()> {
        if let Some(generic) = self.generic.as_mut() {
            return generic.truncate(length);
        }
        ensure!(length <= self.cache.length, "cannot roll the cache forward from {} to {length}", self.cache.length);
        self.cache.truncate(length);
        Ok(())
    }

    pub fn verify(&mut self, tokens: &[u32]) -> Result<()> {
        let vocab = self.model.config.vocab;
        let count = tokens.len();
        ensure!(count > 0, "verification requires at least one token");
        ensure!(
            self.position() + count <= self.cache.capacity,
            "context window of {} tokens is full",
            self.cache.capacity
        );
        self.verified_count = 0;
        self.verified_ready = false;
        if let Some(generic) = self.generic.as_mut() {
            let feeds: Vec<super::generic::Feed<'_>> = tokens.iter().map(|t| super::generic::Feed::Token(*t)).collect();
            let mark = self.profiler.mark();
            super::pool::install(|| generic.step_batch(&feeds, super::generic::Logits::All))?;
            self.profiler.add(Stage::FeedForward, mark);
            for _ in 0..count {
                self.profiler.count_step();
            }
            let rows = generic.all_logits.len() / count;
            self.verified.resize(count * vocab, 0.0);
            for index in 0..count {
                let width = rows.min(vocab);
                self.verified[index * vocab..index * vocab + width]
                    .copy_from_slice(&generic.all_logits[index * rows..index * rows + width]);
            }
            self.verified_ready = true;
            self.verified_count = count;
            return Ok(());
        }
        // With a GPU holding the cache, rows must go through it: the host batch would read a CPU cache it never filled.
        let batched = self.generic.is_none()
            && self.gpu.is_none()
            && count > 1
            && count <= PREFILL_BATCH_LIMIT
            && self.prefill_batch > 1
            && (self.device_stream
                || self.cache.keys.get(self.device_layers).is_none_or(|store| store.batch_room(count) == count))
            && if self.device_stream {
                self.prefill_on_device(Input::Tokens(tokens), true)?
            } else {
                super::pool::install(|| self.prefill_on_host(Input::Tokens(tokens), true))?
            };
        if !batched {
            self.verified.resize(count * vocab, 0.0);
            for (index, token) in tokens.iter().enumerate() {
                self.step(*token, true)?;
                let Self { buffers, verified, .. } = self;
                verified[index * vocab..(index + 1) * vocab].copy_from_slice(&buffers.logits);
            }
            self.verified_ready = true;
        }
        self.verified_count = count;
        Ok(())
    }

    pub fn verified_logits(&mut self, index: usize) -> Result<&[f32]> {
        ensure!(
            index < self.verified_count,
            "verified row {index} is outside the {} verified tokens",
            self.verified_count
        );
        let vocab = self.model.config.vocab;
        // On the host, every verified row goes through the output layer in one batched pass on the first call: the
        // output matrix is the largest weight, and the batched kernels unpack each of its rows once for all tokens
        // instead of once per token. Draft checks and perplexity read most rows, so the rare unread ones cost less
        // than the saved passes.
        if !self.verified_ready && self.device.is_none() && self.verified_count > 1 && self.graph.output.rows() == vocab
        {
            let Self {
                model, graph, host, verified, verified_hidden, verified_ready, verified_count, profiler, ..
            } = self;
            let (count, embedding) = (*verified_count, model.config.embedding);
            let mark = profiler.mark();
            if host.activations.len() < count {
                host.activations.resize_with(count, quant::Activation::new);
            }
            quantize_rows(&mut host.activations[..count], verified_hidden, embedding);
            verified.resize(count * vocab, 0.0);
            super::pool::install(|| {
                project_batch(
                    &mut verified[..count * vocab],
                    &mut host.rows,
                    &graph.output,
                    &host.activations[..count],
                    0,
                )
            })?;
            softcap(&mut verified[..count * vocab], model.config.variant.final_softcap);
            profiler.add(Stage::Output, mark);
            *verified_ready = true;
        }
        if self.verified_ready {
            return Ok(&self.verified[index * vocab..(index + 1) * vocab]);
        }
        let Self { model, graph, buffers, device, verified_hidden, profiler, .. } = self;
        let embedding = model.config.embedding;
        let mark = profiler.mark();
        buffers.activation.fill(&verified_hidden[index * embedding..(index + 1) * embedding]);
        super::pool::install(|| dispatch(device, &mut buffers.logits, &graph.output, &buffers.activation, 0))?;
        softcap(&mut buffers.logits, model.config.variant.final_softcap);
        profiler.add(Stage::Output, mark);
        Ok(&self.buffers.logits)
    }

    pub fn enable_profiling(&mut self) {
        self.profiler.enable();
    }

    pub fn device_stats(&self) -> Option<&super::device::DeviceStats> {
        self.device.as_ref().map(|device| device.stats())
    }

    pub fn reset_device_stats(&mut self) {
        if let Some(device) = self.device.as_mut() {
            device.reset_stats();
        }
    }

    pub fn stage_times(&self) -> &super::profile::StageTimes {
        self.profiler.times()
    }

    pub fn reset_profile(&mut self) {
        self.profiler.reset();
    }

    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    pub fn device_stream(&self) -> bool {
        self.device_stream
    }

    /// The GPU running this model through wgpu, if one does.
    pub fn gpu_name(&self) -> Option<&str> {
        self.gpu.as_ref().map(super::gpu::GpuModel::name)
    }

    pub fn set_device_trace(&mut self, enabled: bool) {
        if let Some(device) = self.device.as_mut() {
            device.set_trace(enabled);
        }
    }

    /// Keeps each position's final hidden state for a multi-token prediction head; only Cascade's own layouts report
    /// them, so this says whether they will.
    pub fn keep_finals(&mut self, on: bool) -> bool {
        match self.generic.as_mut() {
            Some(generic) if !generic.recurrent() => {
                generic.keep_finals = on;
                generic.finals.clear();
                true
            }
            _ => false,
        }
    }

    /// The hidden states kept since the last call, by position.
    pub fn take_finals(&mut self) -> Vec<(usize, Vec<f32>)> {
        self.generic.as_mut().map(|g| std::mem::take(&mut g.finals)).unwrap_or_default()
    }

    pub fn set_prefill_batch(&mut self, tokens: usize) {
        self.prefill_batch = tokens.clamp(1, PREFILL_BATCH_LIMIT);
    }

    /// Every layer's hidden states for `tokens`, as Hugging Face returns them with `output_hidden_states`: the
    /// embeddings, each later layer's input, and the final-normed output; each entry is (tokens, width) row-major.
    /// The cache is reset before and after.
    pub fn hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        ensure!(self.generic.is_some(), "this model's layout does not report its hidden states");
        self.reset();
        if let Some(generic) = self.generic.as_mut() {
            generic.capture = Some(Vec::new());
        }
        let run = self.prefill(tokens);
        let captured = self.generic.as_mut().and_then(|g| g.capture.take()).unwrap_or_default();
        self.reset();
        run?;
        Ok(captured)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill_input(Input::Tokens(tokens))
    }

    pub fn prefill_embeddings(&mut self, rows: &[f32]) -> Result<()> {
        let width = self.model.config.embedding;
        ensure!(
            !rows.is_empty() && rows.len().is_multiple_of(width),
            "embedding input of {} values is not a whole number of {width}-wide rows",
            rows.len()
        );
        ensure!(rows.iter().all(|value| value.is_finite()), "embedding input contains non-finite values");
        self.prefill_input(Input::Embeddings(rows))
    }

    fn prefill_input(&mut self, input: Input<'_>) -> Result<()> {
        let width = self.model.config.embedding;
        let total = input.count(width);
        ensure!(total > 0, "prefill requires at least one token");
        let mut done_rows = 0;
        if let Some(generic) = self.generic.as_mut() {
            let step = self.prefill_batch.max(1);
            while done_rows < total {
                let take = (total - done_rows).min(step);
                let feeds: Vec<super::generic::Feed<'_>> = match input.range(done_rows, done_rows + take, width) {
                    Input::Tokens(tokens) => tokens.iter().map(|t| super::generic::Feed::Token(*t)).collect(),
                    Input::Embeddings(rows) => rows.chunks(width).map(super::generic::Feed::Row).collect(),
                };
                let mark = self.profiler.mark();
                super::pool::install(|| generic.step_batch(&feeds, super::generic::Logits::None))?;
                self.profiler.add(Stage::FeedForward, mark);
                for _ in 0..take {
                    self.profiler.count_step();
                }
                done_rows += take;
            }
            return Ok(());
        }
        // Metal, Vulkan and DirectX 12 GPUs (Apple, AMD, Intel, Qualcomm Adreno, Samsung Xclipse, Arm Mali) run the
        // prompt through the prompt program: each pass covers up to its row count, so the weights are read once per
        // batch instead of once per token. The last row goes through the token program like the host path does.
        let gpu_rows = self.gpu.as_ref().filter(|g| !g.is_partial()).map_or(0, super::gpu::GpuModel::batch_rows);
        if gpu_rows > 0 && self.prefill_batch > 1 && self.local.is_none() {
            let Self { model, graph, cache, rotary, profiler, gpu, .. } = self;
            let config = &model.config;
            let half = config.head_dim / 2;
            let unit = gpu.as_mut().expect("checked above");
            while total - done_rows > 1 {
                let take = (total - done_rows - 1).min(gpu_rows);
                let start = cache.length;
                ensure!(start + take < cache.capacity, "context window of {} tokens is full", cache.capacity);
                let chunk = input.range(done_rows, done_rows + take, width);
                let mark = profiler.mark();
                let mut xs = vec![0.0f32; take * width];
                let (mut sin, mut cos) = (vec![0.0f32; take * half], vec![0.0f32; take * half]);
                let mut sharpen = Vec::with_capacity(take);
                for row in 0..take {
                    let x = &mut xs[row * width..(row + 1) * width];
                    chunk.embed(row, &graph.embedding, config.vocab, x)?;
                    scale_rows(x, config.variant.embed_scale);
                    rotary.fill(
                        start + row,
                        &mut sin[row * half..(row + 1) * half],
                        &mut cos[row * half..(row + 1) * half],
                    );
                    sharpen.push(rotary.sharpening(start + row));
                }
                unit.step_batch(&xs, &sin, &cos, &sharpen, start, None)?;
                profiler.add(Stage::DeviceBlocks, mark);
                cache.length += take;
                for _ in 0..take {
                    profiler.count_step();
                }
                done_rows += take;
            }
        }
        if self.prefill_batch > 1 && self.generic.is_none() && self.gpu.is_none() {
            while total - done_rows > 1 {
                let mut take = (total - done_rows).min(if self.device_stream {
                    self.prefill_batch.min(DEVICE_BATCH_LIMIT)
                } else {
                    self.prefill_batch
                });
                // The processor's packed cache must not pack rows in the middle of a batch (see `Store::batch_room`).
                if !self.device_stream
                    && let Some(store) = self.cache.keys.get(self.device_layers)
                {
                    take = store.batch_room(take);
                }
                let chunk = input.range(done_rows, done_rows + take, width);
                let done = if self.device_stream {
                    self.prefill_on_device(chunk, false)?
                } else {
                    super::pool::install(|| self.prefill_on_host(chunk, false))?
                };
                if !done {
                    break;
                }
                done_rows += take;
            }
        }
        for index in done_rows..total {
            let single = input.range(index, index + 1, width);
            super::pool::install(|| self.step_inside(single, false))?;
        }
        Ok(())
    }

    fn prefill_on_host(&mut self, input: Input<'_>, want_logits: bool) -> Result<bool> {
        let Self {
            model,
            graph,
            cache,
            buffers,
            frequencies,
            local,
            rotary,
            layout,
            profiler,
            device,
            device_stream,
            device_layers,
            batch_x,
            batch_sine,
            batch_cosine,
            host,
            verified_hidden,
            stream,
            ..
        } = self;
        if *device_stream || graph.blocks.iter().any(|block| !matches!(block.feed_forward, FeedForward::Dense { .. })) {
            return Ok(false);
        }
        if let Some(stream) = stream.as_deref() {
            stream.begin_token();
        }
        let config = &model.config;
        let count = input.count(config.embedding);
        let start = cache.length;
        ensure!(start + count <= cache.capacity, "context window of {} tokens is full", cache.capacity);
        let embedding = config.embedding;
        let width = config.heads * config.head_dim;
        let kv_dim = config.kv_dim();
        let hidden = config.feed_forward;
        let half = frequencies.len();
        host.prepare(config, count);
        let HostBatch { normed, query, key, value, attention, projected, gate, up, rows, downloads, activations } =
            host;
        let activations = &mut activations[..count];
        batch_x.resize(count * embedding, 0.0);
        batch_sine.resize(count * half, 0.0);
        batch_cosine.resize(count * half, 0.0);

        let mark = profiler.mark();
        if let Some(table) = local.as_mut() {
            table.batch_sine.resize(count * half, 0.0);
            table.batch_cosine.resize(count * half, 0.0);
        }
        for index in 0..count {
            input.embed(
                index,
                &graph.embedding,
                config.vocab,
                &mut batch_x[index * embedding..(index + 1) * embedding],
            )?;
            scale_rows(&mut batch_x[index * embedding..(index + 1) * embedding], config.variant.embed_scale);
            rotary.fill(
                start + index,
                &mut batch_sine[index * half..(index + 1) * half],
                &mut batch_cosine[index * half..(index + 1) * half],
            );
            if let Some(table) = local.as_mut() {
                let (mut s, mut c) = (std::mem::take(&mut table.batch_sine), std::mem::take(&mut table.batch_cosine));
                table.fill(
                    start + index,
                    &mut s[index * half..(index + 1) * half],
                    &mut c[index * half..(index + 1) * half],
                );
                (table.batch_sine, table.batch_cosine) = (s, c);
            }
        }
        profiler.add(Stage::Embedding, mark);

        let split = *device_layers;
        let mut none = None;
        let device = if split > 0 {
            let unit = device.as_mut().expect("a split has a device");
            let shape = |layer: usize| super::device::BlockShape {
                layer,
                position: start,
                embedding,
                hidden,
                heads: config.heads,
                heads_kv: config.heads_kv,
                head_dim: config.head_dim,
                capacity: cache.capacity,
                epsilon: config.rms_epsilon,
                interleaved_rope: *layout == RopeLayout::Interleaved,
            };
            let mark = profiler.mark();
            if !unit.begin_batch(batch_x, batch_sine, batch_cosine, count, &shape(0), split)? {
                return Ok(false);
            }
            for (index, block) in graph.blocks.iter().enumerate().take(split) {
                let FeedForward::Dense { gate, up, down } = &block.feed_forward else { return Ok(false) };
                let weights = super::device::BlockWeights {
                    attn_norm: &block.attn_norm,
                    ffn_norm: &block.ffn_norm,
                    query: &block.query,
                    key: &block.key,
                    value: &block.value,
                    output: &block.output,
                    gate,
                    up,
                    down,
                    query_bias: block.query_bias.as_deref(),
                    key_bias: block.key_bias.as_deref(),
                    value_bias: block.value_bias.as_deref(),
                };
                if !unit.run_block_batch(&weights, &shape(index), count)? {
                    return Ok(false);
                }
            }
            unit.read_hidden(batch_x, true)?;
            profiler.add(Stage::DeviceBlocks, mark);
            &mut none
        } else {
            device
        };

        let epsilon = config.rms_epsilon;
        let gelu_gate = config.variant.gelu;
        let norm_rows = |out: &mut [f32], x: &[f32], weight: &[f32]| {
            super::pool::install(|| {
                out.par_chunks_mut(embedding)
                    .zip(x.par_chunks(embedding))
                    .for_each(|(slot, row)| rms_norm(slot, row, weight, epsilon));
            });
        };

        for (index, block) in graph.blocks.iter().enumerate().skip(split) {
            let FeedForward::Dense { gate: gate_weight, up: up_weight, down } = &block.feed_forward else {
                return Ok(false);
            };
            if let Some(stream) = stream.as_deref() {
                stream.enter_layer(index);
            }

            let mark = profiler.mark();
            norm_rows(normed, batch_x, &block.attn_norm);
            quantize_rows(activations, normed, embedding);
            profiler.add(Stage::Quantization, mark);

            let mark = profiler.mark();
            {
                let mut targets =
                    [(&mut query[..], &block.query), (&mut key[..], &block.key), (&mut value[..], &block.value)];
                project_batch_group(device, &mut targets, rows, downloads, activations, normed)?;
            }
            profiler.add(Stage::Projections, mark);

            let mark = profiler.mark();
            for token in 0..count {
                let q = &mut query[token * width..(token + 1) * width];
                let k = &mut key[token * kv_dim..(token + 1) * kv_dim];
                let v = &mut value[token * kv_dim..(token + 1) * kv_dim];
                add_bias(q, block.query_bias.as_deref());
                add_bias(k, block.key_bias.as_deref());
                add_bias(v, block.value_bias.as_deref());
                if let Some(norm) = block.query_norm.as_deref() {
                    normalize_heads(q, config.head_dim, norm, epsilon);
                }
                if let Some(norm) = block.key_norm.as_deref() {
                    normalize_heads(k, config.head_dim, norm, epsilon);
                }
                let (sine, cosine) = match local.as_ref() {
                    Some(table) if config.variant.layer(index).is_some_and(|v| v.local_rope) => (
                        &table.batch_sine[token * half..(token + 1) * half],
                        &table.batch_cosine[token * half..(token + 1) * half],
                    ),
                    _ => {
                        (&batch_sine[token * half..(token + 1) * half], &batch_cosine[token * half..(token + 1) * half])
                    }
                };
                apply_rope(q, config.head_dim, sine, cosine, *layout);
                apply_rope(k, config.head_dim, sine, cosine, *layout);
                if !config.variant.layer(index).is_some_and(|v| v.local_rope) {
                    scale_rows(q, rotary.sharpening(start + token));
                }
                cache.append(index, k, v);
            }
            profiler.add(Stage::Rope, mark);

            let mark = profiler.mark();
            let opts = Attention::of(config, index);
            if !attend_rows(
                &mut attention[..count * width],
                &query[..count * width],
                &cache.keys[index],
                &cache.values[index],
                start,
                count,
                config,
                opts,
            ) {
                for token in 0..count {
                    attend(
                        &mut attention[token * width..(token + 1) * width],
                        &mut buffers.scores,
                        &query[token * width..(token + 1) * width],
                        &cache.keys[index],
                        &cache.values[index],
                        start + token + 1,
                        cache.capacity,
                        config,
                        opts,
                    );
                }
            }
            profiler.add(Stage::Attention, mark);

            let mark = profiler.mark();
            quantize_rows(activations, attention, width);
            project_batch_group(
                device,
                &mut [(&mut projected[..], &block.output)],
                rows,
                downloads,
                activations,
                attention,
            )?;
            residual_rows(batch_x, projected, normed, block.post_attn_norm.as_deref(), embedding, epsilon);
            profiler.add(Stage::AttentionOutput, mark);

            let mark = profiler.mark();
            norm_rows(normed, batch_x, &block.ffn_norm);
            quantize_rows(activations, normed, embedding);
            {
                let mut targets = [(&mut gate[..], gate_weight), (&mut up[..], up_weight)];
                project_batch_group(device, &mut targets, rows, downloads, activations, normed)?;
            }
            super::pool::install(|| {
                gate.par_chunks_mut(hidden).zip(up.par_chunks(hidden)).for_each(|(gate_row, up_row)| {
                    for (slot, factor) in gate_row.iter_mut().zip(up_row) {
                        *slot = if gelu_gate { gelu(*slot) } else { silu(*slot) } * *factor;
                    }
                });
            });
            quantize_rows(activations, gate, hidden);
            project_batch_group(device, &mut [(&mut projected[..], down)], rows, downloads, activations, gate)?;
            residual_rows(batch_x, projected, normed, block.post_ffn_norm.as_deref(), embedding, epsilon);
            profiler.add(Stage::FeedForward, mark);
        }

        if want_logits {
            verified_hidden.resize(count * embedding, 0.0);
            norm_rows(verified_hidden, batch_x, &graph.output_norm);
        }
        cache.length += count;
        for _ in 0..count {
            profiler.count_step();
        }
        Ok(true)
    }

    fn prefill_on_device(&mut self, input: Input<'_>, want_logits: bool) -> Result<bool> {
        let Self {
            model,
            graph,
            cache,
            frequencies,
            rotary,
            layout,
            profiler,
            device,
            batch_x,
            batch_sine,
            batch_cosine,
            verified,
            verified_ready,
            ..
        } = self;
        let Some(unit) = device.as_mut() else { return Ok(false) };
        let config = &model.config;
        // The CUDA kernels do not sharpen queries, so a stretched context stays on the host.
        if !config.variant.is_plain() || rotary.reach.is_some() {
            return Ok(false);
        }
        let count = input.count(config.embedding);
        let start = cache.length;
        ensure!(start + count <= cache.capacity, "context window of {} tokens is full", cache.capacity);
        let half = frequencies.len();
        batch_x.resize(count * config.embedding, 0.0);
        batch_sine.resize(count * half, 0.0);
        batch_cosine.resize(count * half, 0.0);
        let mark = profiler.mark();
        for index in 0..count {
            let row = &mut batch_x[index * config.embedding..(index + 1) * config.embedding];
            input.embed(index, &graph.embedding, config.vocab, row)?;
            rotary.fill(
                start + index,
                &mut batch_sine[index * half..(index + 1) * half],
                &mut batch_cosine[index * half..(index + 1) * half],
            );
        }
        profiler.add(Stage::Embedding, mark);
        let shape = |layer: usize| super::device::BlockShape {
            layer,
            position: start,
            embedding: config.embedding,
            hidden: config.feed_forward,
            heads: config.heads,
            heads_kv: config.heads_kv,
            head_dim: config.head_dim,
            capacity: cache.capacity,
            epsilon: config.rms_epsilon,
            interleaved_rope: *layout == RopeLayout::Interleaved,
        };
        let mark = profiler.mark();
        if !unit.begin_batch(batch_x, batch_sine, batch_cosine, count, &shape(0), graph.blocks.len())? {
            return Ok(false);
        }
        for (index, block) in graph.blocks.iter().enumerate() {
            let FeedForward::Dense { gate, up, down } = &block.feed_forward else { return Ok(false) };
            let weights = super::device::BlockWeights {
                attn_norm: &block.attn_norm,
                ffn_norm: &block.ffn_norm,
                query: &block.query,
                key: &block.key,
                value: &block.value,
                output: &block.output,
                gate,
                up,
                down,
                query_bias: block.query_bias.as_deref(),
                key_bias: block.key_bias.as_deref(),
                value_bias: block.value_bias.as_deref(),
            };
            if !unit.run_block_batch(&weights, &shape(index), count)? {
                return Ok(false);
            }
        }
        if want_logits {
            verified.resize(count * config.vocab, 0.0);
            if !unit.finish_batch_logits(&graph.output_norm, &graph.output, verified, count, config.rms_epsilon)? {
                unit.finish_batch()?;
                return Ok(false);
            }
            *verified_ready = true;
        } else {
            unit.finish_batch()?;
        }
        profiler.add(Stage::DeviceBlocks, mark);
        cache.length += count;
        for _ in 0..count {
            profiler.count_step();
        }
        Ok(true)
    }

    pub fn forward(&mut self, token: u32) -> Result<&[f32]> {
        self.step(token, true)?;
        Ok(&self.buffers.logits)
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<()> {
        let tokens = [token];
        super::pool::install(move || self.step_inside(Input::Tokens(&tokens), want_logits))
    }

    fn step_inside(&mut self, input: Input<'_>, want_logits: bool) -> Result<()> {
        if let Some(generic) = self.generic.as_mut() {
            let width = self.model.config.embedding;
            ensure!(input.count(width) == 1, "a single step takes exactly one input row");
            let feed = match input {
                Input::Tokens(tokens) => super::generic::Feed::Token(tokens[0]),
                Input::Embeddings(rows) => super::generic::Feed::Row(&rows[..width]),
            };
            let mark = self.profiler.mark();
            generic.step(feed, want_logits)?;
            if want_logits {
                let logits = &generic.logits;
                self.buffers.logits.resize(logits.len(), 0.0);
                self.buffers.logits.copy_from_slice(logits);
            }
            self.profiler.add(Stage::FeedForward, mark);
            self.profiler.count_step();
            return Ok(());
        }
        let Self {
            model,
            graph,
            cache,
            buffers,
            sin,
            cos,
            local,
            rotary,
            layout,
            profiler,
            device,
            device_stream,
            device_layers,
            stream,
            gpu,
            ..
        } = self;
        let sharpen = rotary.sharpening(cache.length);
        let config = &model.config;
        let layout = *layout;
        let position = cache.length;
        let stream = stream.as_deref();
        if let Some(stream) = stream {
            stream.begin_token();
        }
        ensure!(position < cache.capacity, "context window of {} tokens is full", cache.capacity);
        ensure!(input.count(config.embedding) == 1, "a single step takes exactly one input row");

        let mark = profiler.mark();
        input.embed(0, &graph.embedding, config.vocab, &mut buffers.x)?;
        scale_rows(&mut buffers.x, config.variant.embed_scale);
        profiler.add(Stage::Embedding, mark);

        rotary.fill(position, sin, cos);
        if let Some(table) = local.as_mut() {
            let (mut s, mut c) = (std::mem::take(&mut table.sin), std::mem::take(&mut table.cos));
            table.fill(position, &mut s, &mut c);
            (table.sin, table.cos) = (s, c);
        }

        let mut first_layer = 0;
        if let Some(unit) = gpu.as_mut() {
            let mark = profiler.mark();
            // With Gemma 3's second rotary table the device reads [sin, sin_local] and [cos, cos_local].
            let joined =
                local.as_ref().map(|table| ([&sin[..], &table.sin[..]].concat(), [&cos[..], &table.cos[..]].concat()));
            let (sin, cos): (&[f32], &[f32]) = match &joined {
                Some((s, c)) => (s, c),
                None => (&sin[..], &cos[..]),
            };
            if unit.is_partial() {
                // The device runs the leading layers; the CPU takes the hidden state from there.
                let mut hidden = Vec::with_capacity(config.embedding);
                unit.step(&buffers.x, sin, cos, sharpen, position, Some(&mut hidden))?;
                buffers.x.copy_from_slice(&hidden[..config.embedding]);
                first_layer = unit.layers();
                profiler.add(Stage::DeviceBlocks, mark);
            } else {
                unit.step(&buffers.x, sin, cos, sharpen, position, want_logits.then_some(&mut buffers.logits))?;
                if want_logits {
                    softcap(&mut buffers.logits, config.variant.final_softcap);
                }
                profiler.add(Stage::DeviceBlocks, mark);
                cache.length += 1;
                profiler.count_step();
                return Ok(());
            }
        }

        if *device_stream && let Some(unit) = device.as_mut() {
            let shape = |layer: usize| super::device::BlockShape {
                layer,
                position,
                embedding: config.embedding,
                hidden: config.feed_forward,
                heads: config.heads,
                heads_kv: config.heads_kv,
                head_dim: config.head_dim,
                capacity: cache.capacity,
                epsilon: config.rms_epsilon,
                interleaved_rope: layout == RopeLayout::Interleaved,
            };
            let mark = profiler.mark();
            let mut ready = unit.begin_token(&buffers.x, sin, cos, &shape(0), graph.blocks.len())?;
            if ready {
                for (index, block) in graph.blocks.iter().enumerate() {
                    let FeedForward::Dense { gate, up, down } = &block.feed_forward else {
                        ready = false;
                        break;
                    };
                    let weights = super::device::BlockWeights {
                        attn_norm: &block.attn_norm,
                        ffn_norm: &block.ffn_norm,
                        query: &block.query,
                        key: &block.key,
                        value: &block.value,
                        output: &block.output,
                        gate,
                        up,
                        down,
                        query_bias: block.query_bias.as_deref(),
                        key_bias: block.key_bias.as_deref(),
                        value_bias: block.value_bias.as_deref(),
                    };
                    if !unit.run_block(&weights, &shape(index))? {
                        ready = false;
                        break;
                    }
                }
            }
            profiler.add(Stage::DeviceBlocks, mark);
            if ready && want_logits {
                let mark = profiler.mark();
                ready =
                    unit.finish_token(&graph.output_norm, &graph.output, &mut buffers.logits, config.rms_epsilon)?;
                profiler.add(Stage::Output, mark);
            }
            if ready {
                cache.length += 1;
                profiler.count_step();
                return Ok(());
            }
            ensure!(position == 0, "the device stream stopped being available after the first token");
            *device_stream = false;
        }

        let mut none = None;
        let device = if *device_layers > 0 {
            let unit = device.as_mut().expect("a split has a device");
            let shape = |layer: usize| super::device::BlockShape {
                layer,
                position,
                embedding: config.embedding,
                hidden: config.feed_forward,
                heads: config.heads,
                heads_kv: config.heads_kv,
                head_dim: config.head_dim,
                capacity: cache.capacity,
                epsilon: config.rms_epsilon,
                interleaved_rope: layout == RopeLayout::Interleaved,
            };
            let mark = profiler.mark();
            let mut ready = unit.begin_token(&buffers.x, sin, cos, &shape(0), *device_layers)?;
            for (index, block) in graph.blocks.iter().enumerate().take(*device_layers) {
                let FeedForward::Dense { gate, up, down } = &block.feed_forward else {
                    ready = false;
                    break;
                };
                if !ready {
                    break;
                }
                ready = unit.run_block(
                    &super::device::BlockWeights {
                        attn_norm: &block.attn_norm,
                        ffn_norm: &block.ffn_norm,
                        query: &block.query,
                        key: &block.key,
                        value: &block.value,
                        output: &block.output,
                        gate,
                        up,
                        down,
                        query_bias: block.query_bias.as_deref(),
                        key_bias: block.key_bias.as_deref(),
                        value_bias: block.value_bias.as_deref(),
                    },
                    &shape(index),
                )?;
            }
            if ready {
                unit.read_hidden(&mut buffers.x, false)?;
                first_layer = *device_layers;
            } else {
                ensure!(position == 0, "the split stopped being available after the first token");
                *device_layers = 0;
            }
            profiler.add(Stage::DeviceBlocks, mark);
            &mut none
        } else {
            device
        };

        for (index, block) in graph.blocks.iter().enumerate().skip(first_layer) {
            if let Some(stream) = stream {
                stream.enter_layer(index);
            }
            let mark = profiler.mark();
            rms_norm(&mut buffers.normed, &buffers.x, &block.attn_norm, config.rms_epsilon);
            buffers.activation.fill(&buffers.normed);
            profiler.add(Stage::Quantization, mark);

            let mark = profiler.mark();
            {
                let Buffers { q, k, v, activation, .. } = &mut *buffers;
                let mut targets = [(&mut q[..], &block.query), (&mut k[..], &block.key), (&mut v[..], &block.value)];
                dispatch_group(device, &mut targets, activation)?;
            }
            profiler.add(Stage::Projections, mark);

            let mark = profiler.mark();
            add_bias(&mut buffers.q, block.query_bias.as_deref());
            add_bias(&mut buffers.k, block.key_bias.as_deref());
            add_bias(&mut buffers.v, block.value_bias.as_deref());

            if let Some(norm) = block.query_norm.as_deref() {
                normalize_heads(&mut buffers.q, config.head_dim, norm, config.rms_epsilon);
            }
            if let Some(norm) = block.key_norm.as_deref() {
                normalize_heads(&mut buffers.k, config.head_dim, norm, config.rms_epsilon);
            }

            let (layer_sin, layer_cos): (&[f32], &[f32]) = match local.as_ref() {
                Some(table) if config.variant.layer(index).is_some_and(|v| v.local_rope) => (&table.sin, &table.cos),
                _ => (&sin[..], &cos[..]),
            };
            apply_rope(&mut buffers.q, config.head_dim, layer_sin, layer_cos, layout);
            apply_rope(&mut buffers.k, config.head_dim, layer_sin, layer_cos, layout);
            if !config.variant.layer(index).is_some_and(|v| v.local_rope) {
                scale_rows(&mut buffers.q, sharpen);
            }
            cache.append(index, &buffers.k, &buffers.v);
            profiler.add(Stage::Rope, mark);

            let mark = profiler.mark();
            attend(
                &mut buffers.attention,
                &mut buffers.scores,
                &buffers.q,
                &cache.keys[index],
                &cache.values[index],
                position + 1,
                cache.capacity,
                config,
                Attention::of(config, index),
            );
            profiler.add(Stage::Attention, mark);

            let mark = profiler.mark();
            buffers.activation.fill(&buffers.attention);
            dispatch(device, &mut buffers.projected, &block.output, &buffers.activation, 0)?;
            add_residual(
                &mut buffers.x,
                &buffers.projected,
                &mut buffers.normed,
                block.post_attn_norm.as_deref(),
                config.rms_epsilon,
            );
            profiler.add(Stage::AttentionOutput, mark);

            let mark = profiler.mark();
            rms_norm(&mut buffers.normed, &buffers.x, &block.ffn_norm, config.rms_epsilon);
            buffers.activation.fill(&buffers.normed);
            match &block.feed_forward {
                FeedForward::Dense { gate, up, down } => {
                    dense_feed_forward(device, buffers, gate, up, down, config.variant.gelu)?
                }
                FeedForward::Mixture { router, gate, up, down } => {
                    mixture_feed_forward(device, buffers, router, gate, up, down, config, stream.map(|s| (s, index)))?
                }
            }
            add_residual(
                &mut buffers.x,
                &buffers.projected,
                &mut buffers.normed,
                block.post_ffn_norm.as_deref(),
                config.rms_epsilon,
            );
            profiler.add(Stage::FeedForward, mark);
        }

        cache.length += 1;
        profiler.count_step();
        if !want_logits {
            return Ok(());
        }
        let mark = profiler.mark();
        rms_norm(&mut buffers.normed, &buffers.x, &graph.output_norm, config.rms_epsilon);
        buffers.activation.fill(&buffers.normed);
        dispatch(device, &mut buffers.logits, &graph.output, &buffers.activation, 0)?;
        softcap(&mut buffers.logits, config.variant.final_softcap);
        profiler.add(Stage::Output, mark);
        Ok(())
    }
}

/// Rows of x += rows of delta, each through Gemma's post norm when the layer has one.
fn residual_rows(x: &mut [f32], delta: &[f32], scratch: &mut [f32], norm: Option<&[f32]>, width: usize, epsilon: f32) {
    let rows = x.len() / width;
    super::pool::install(|| {
        x.par_chunks_mut(width)
            .zip(delta[..rows * width].par_chunks(width))
            .zip(scratch[..rows * width].par_chunks_mut(width))
            .for_each(|((row, d), s)| add_residual(row, d, s, norm, epsilon));
    });
}

/// x += delta, through Gemma's post norm when the layer has one.
fn add_residual(x: &mut [f32], delta: &[f32], scratch: &mut [f32], norm: Option<&[f32]>, epsilon: f32) {
    match norm {
        Some(weight) => {
            rms_norm(&mut scratch[..delta.len()], delta, weight, epsilon);
            x.iter_mut().zip(scratch.iter()).for_each(|(v, d)| *v += *d);
        }
        None => x.iter_mut().zip(delta).for_each(|(v, d)| *v += *d),
    }
}

fn grouped_splits() -> bool {
    static GROUPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GROUPED.get_or_init(|| std::env::var("CASCADE_SPLIT_GROUPS").map(|value| value.trim() != "off").unwrap_or(true))
}

fn dispatch_group(
    device: &mut Option<super::device::DeviceModel>,
    targets: &mut [(&mut [f32], &Tensor<'_>)],
    activation: &quant::Activation,
) -> Result<()> {
    if device.is_some() && !grouped_splits() {
        for (out, tensor) in targets.iter_mut() {
            dispatch(device, &mut out[..], tensor, activation, 0)?;
        }
        return Ok(());
    }
    if let Some(unit) = device.as_mut() {
        let mut plan: Vec<(usize, &Tensor<'_>)> = Vec::with_capacity(targets.len());
        for (out, tensor) in targets.iter() {
            plan.push((unit.resident_rows(tensor).min(out.len()), *tensor));
        }
        if plan.iter().all(|(rows, _)| *rows > 0) {
            let complete = targets.iter().zip(&plan).all(|((out, _), (rows, _))| *rows >= out.len());
            if complete {
                let mut group: Vec<(&mut [f32], &Tensor<'_>, usize)> =
                    targets.iter_mut().map(|(out, tensor)| (&mut out[..], *tensor, 0usize)).collect();
                if unit.project_group(&mut group, activation.values())? {
                    return Ok(());
                }
            } else if unit.launch_split(&plan, activation.values())? {
                let mut offloaded: Vec<&mut [f32]> = Vec::with_capacity(targets.len());
                let mut host: Vec<(&mut [f32], &Tensor<'_>, usize)> = Vec::with_capacity(targets.len());
                for ((out, tensor), (rows, _)) in targets.iter_mut().zip(&plan) {
                    let (left, right) = out.split_at_mut(*rows);
                    offloaded.push(left);
                    if !right.is_empty() {
                        host.push((right, *tensor, *rows));
                    }
                }
                let outcome = super::pool::install(|| {
                    host.into_par_iter().try_for_each(|(slot, tensor, first)| project(slot, tensor, activation, first))
                });
                unit.collect_split(&mut offloaded)?;
                return outcome;
            }
        }
    }
    project_group(targets, activation)
}

fn dispatch(
    device: &mut Option<super::device::DeviceModel>,
    out: &mut [f32],
    tensor: &Tensor<'_>,
    activation: &quant::Activation,
    first_row: usize,
) -> Result<()> {
    if let Some(unit) = device.as_mut() {
        let resident = unit.resident_rows(tensor);
        if first_row == 0
            && resident > 0
            && resident < out.len()
            && unit.launch_rows(resident, tensor, activation.values())?
        {
            let (offloaded, host) = out.split_at_mut(resident);
            let outcome = project(host, tensor, activation, resident);
            unit.collect_rows(offloaded)?;
            return outcome;
        }
        if unit.project(out, tensor, activation.values(), first_row)? {
            return Ok(());
        }
    }
    project(out, tensor, activation, first_row)
}

fn dense_feed_forward(
    device: &mut Option<super::device::DeviceModel>,
    buffers: &mut Buffers,
    gate: &Tensor<'_>,
    up: &Tensor<'_>,
    down: &Tensor<'_>,
    gelu_gate: bool,
) -> Result<()> {
    let hidden = buffers.gate.len();
    // The fused device feed-forward computes SiLU; GELU models take the separate projections.
    if !gelu_gate && let Some(unit) = device.as_mut() {
        let Buffers { projected, activation, .. } = &mut *buffers;
        if unit.feed_forward(projected, activation.values(), gate, up, down, hidden, 0, 0)? {
            return Ok(());
        }
    }
    {
        let Buffers { gate: gate_out, up: up_out, activation, .. } = &mut *buffers;
        let mut targets = [(&mut gate_out[..], gate), (&mut up_out[..], up)];
        dispatch_group(device, &mut targets, activation)?;
    }
    for (gate, up) in buffers.gate.iter_mut().zip(&buffers.up) {
        *gate = if gelu_gate { gelu(*gate) } else { silu(*gate) } * *up;
    }
    buffers.activation.fill(&buffers.gate);
    dispatch(device, &mut buffers.projected, down, &buffers.activation, 0)
}

#[allow(clippy::too_many_arguments)]
fn mixture_feed_forward(
    device: &mut Option<super::device::DeviceModel>,
    buffers: &mut Buffers,
    router: &Tensor<'_>,
    gate: &Tensor<'_>,
    up: &Tensor<'_>,
    down: &Tensor<'_>,
    config: &ModelConfig,
    stream: Option<(&super::stream::Streamer<'_>, usize)>,
) -> Result<()> {
    dispatch(device, &mut buffers.router, router, &buffers.activation, 0)?;
    let mut selected = std::mem::take(&mut buffers.ranked);
    selected.clear();
    selected.extend(buffers.router.iter().copied().enumerate());
    selected.sort_by(|a, b| b.1.total_cmp(&a.1));
    selected.truncate(config.experts_used.clamp(1, config.experts));
    let peak = selected.first().map(|x| x.1).unwrap_or(0.0);
    let mut total = 0.0f32;
    for (_, weight) in selected.iter_mut() {
        *weight = (*weight - peak).exp();
        total += *weight;
    }
    if let Some((stream, layer)) = stream {
        let chosen: Vec<usize> = selected.iter().map(|(e, _)| *e).collect();
        stream.fetch(layer, &chosen);
        stream.lookahead(layer, buffers.activation.values());
    }
    buffers.projected.fill(0.0);
    for (expert, weight) in &selected {
        let share = if total > 0.0 { *weight / total } else { 0.0 };
        if share == 0.0 {
            continue;
        }
        let offset = expert * config.feed_forward;
        dispatch(device, &mut buffers.gate, gate, &buffers.activation, offset)?;
        dispatch(device, &mut buffers.up, up, &buffers.activation, offset)?;
        for (gate, up) in buffers.gate.iter_mut().zip(&buffers.up) {
            *gate = silu(*gate) * *up;
        }
        let mut inner = std::mem::take(&mut buffers.inner);
        inner.fill(&buffers.gate);
        dispatch(device, &mut buffers.expert, down, &inner, expert * config.embedding)?;
        buffers.inner = inner;
        for (value, delta) in buffers.projected.iter_mut().zip(&buffers.expert) {
            *value += share * *delta;
        }
    }
    buffers.ranked = selected;
    Ok(())
}

pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], epsilon: f32) {
    let sum: f32 = x.iter().map(|value| value * value).sum();
    let scale = 1.0 / (sum / x.len() as f32 + epsilon).sqrt();
    if weight.len() >= out.len() {
        for ((slot, value), factor) in out.iter_mut().zip(x).zip(weight) {
            *slot = *value * scale * *factor;
        }
        return;
    }
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = x[index] * scale * weight.get(index).copied().unwrap_or(1.0);
    }
}

fn normalize_heads(values: &mut [f32], head_dim: usize, weight: &[f32], epsilon: f32) {
    for head in values.chunks_mut(head_dim) {
        let sum: f32 = head.iter().map(|value| value * value).sum();
        let scale = 1.0 / (sum / head_dim as f32 + epsilon).sqrt();
        for (index, value) in head.iter_mut().enumerate() {
            *value = *value * scale * weight.get(index).copied().unwrap_or(1.0);
        }
    }
}

pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn add_bias(values: &mut [f32], bias: Option<&[f32]>) {
    let Some(bias) = bias else { return };
    for (value, delta) in values.iter_mut().zip(bias) {
        *value += *delta;
    }
}

/// Turns every head by the angles, through Reach.
fn apply_rope(values: &mut [f32], head_dim: usize, sin: &[f32], cos: &[f32], layout: RopeLayout) {
    let layout = match layout {
        RopeLayout::Interleaved => cascade_reach::Layout::Pairs,
        RopeLayout::Halves => cascade_reach::Layout::Halves,
    };
    cascade_reach::rotate(values, head_dim, head_dim, layout, cos, sin, false);
}

/// Attention over the cache, one task per key head: each cached row is read (and unpacked, when the cache is
/// compressed) once and shared by every query head of that group.
/// The most cache values (positions times key width) `attend_rows` widens at once; past it the per-row path runs.
#[allow(clippy::too_many_arguments)]
const WIDEN_LIMIT: usize = 8 << 20;

/// Causal attention for a whole prompt batch (rows at positions `start..start + count`, their keys and values already
/// in the cache). The cache rows the batch reads are widened to floats once for the batch, where the one-row path
/// widens every row again for every query, and the rows run in parallel. The arithmetic per row is the one-row
/// path's, in the same order. Returns false (and does nothing) when the widened rows would be too large.
#[allow(clippy::too_many_arguments)]
fn attend_rows(
    out: &mut [f32],
    queries: &[f32],
    keys: &Store,
    values: &Store,
    start: usize,
    count: usize,
    config: &ModelConfig,
    opts: Attention,
) -> bool {
    let (head_dim, kv_dim, group, heads) = (config.head_dim, config.kv_dim(), config.group_size(), config.heads);
    let width = heads * head_dim;
    let length = start + count;
    let first = if opts.window > 0 { (start + 1).saturating_sub(opts.window) } else { 0 };
    let rows = length - first;
    if count < 2 || rows * kv_dim > WIDEN_LIMIT {
        return false;
    }
    let mut widened_keys = vec![0.0f32; rows * kv_dim];
    let mut widened_values = vec![0.0f32; rows * kv_dim];
    super::pool::install(|| {
        widened_keys.par_chunks_mut(kv_dim).zip(widened_values.par_chunks_mut(kv_dim)).enumerate().for_each(
            |(row, (k, v))| {
                keys.widen((first + row) * kv_dim, k);
                values.widen((first + row) * kv_dim, v);
            },
        );
        out.par_chunks_mut(width).zip(queries.par_chunks(width)).enumerate().for_each_init(
            || vec![0.0f32; rows],
            |scores, (token, (target, query))| {
                let len = start + token + 1;
                let lo = if opts.window > 0 { len.saturating_sub(opts.window) } else { 0 };
                for head in 0..heads {
                    let kv_head = head / group;
                    let q = &query[head * head_dim..(head + 1) * head_dim];
                    let mut peak = f32::NEG_INFINITY;
                    for position in lo..len {
                        let at = (position - first) * kv_dim + kv_head * head_dim;
                        let mut score = super::simd::dot(q, &widened_keys[at..at + head_dim]) * opts.scale;
                        if opts.softcap > 0.0 {
                            score = (score / opts.softcap).tanh() * opts.softcap;
                        }
                        scores[position - first] = score;
                        if score > peak {
                            peak = score;
                        }
                    }
                    let total = super::simd::exp_shifted(&mut scores[lo - first..len - first], peak);
                    let inverse = if total > 0.0 { 1.0 / total } else { 0.0 };
                    let output = &mut target[head * head_dim..(head + 1) * head_dim];
                    output.fill(0.0);
                    for position in lo..len {
                        let weight = scores[position - first] * inverse;
                        if weight != 0.0 {
                            let at = (position - first) * kv_dim + kv_head * head_dim;
                            super::simd::axpy(output, weight, &widened_values[at..at + head_dim]);
                        }
                    }
                }
            },
        );
    });
    true
}

#[allow(clippy::too_many_arguments)]
fn attend(
    out: &mut [f32],
    scratch: &mut [f32],
    q: &[f32],
    keys: &Store,
    values: &Store,
    length: usize,
    capacity: usize,
    config: &ModelConfig,
    opts: Attention,
) {
    let head_dim = config.head_dim;
    let kv_dim = config.kv_dim();
    let group = config.group_size();
    let scale = opts.scale;
    // A sliding-window layer sees only the newest `window` positions, counting the query's own.
    let first = if opts.window > 0 { length.saturating_sub(opts.window) } else { 0 };
    // One task per key/value head on the spinning step workers, like the projections around it: rayon threads would
    // fight those workers for the same cores while they spin between steps.
    let heads: Vec<std::sync::Mutex<(&mut [f32], &mut [f32])>> =
        out.chunks_mut(head_dim * group).zip(scratch.chunks_mut(capacity * group)).map(std::sync::Mutex::new).collect();
    super::pool::for_each_task(heads.len(), &|kv_head| {
        let mut guard = heads[kv_head].lock().unwrap_or_else(|e| e.into_inner());
        let (targets, scratch) = &mut *guard;
        let queries = &q[kv_head * head_dim * group..(kv_head + 1) * head_dim * group];
        let mut row = vec![0.0f32; head_dim];
        let mut peaks = vec![f32::NEG_INFINITY; group];
        for position in first..length {
            keys.widen(position * kv_dim + kv_head * head_dim, &mut row);
            for (member, peak) in peaks.iter_mut().enumerate() {
                let mut score = super::simd::dot(&queries[member * head_dim..(member + 1) * head_dim], &row) * scale;
                if opts.softcap > 0.0 {
                    score = (score / opts.softcap).tanh() * opts.softcap;
                }
                scratch[member * capacity + position] = score;
                if score > *peak {
                    *peak = score;
                }
            }
        }
        for (member, peak) in peaks.iter().enumerate() {
            let scores = &mut scratch[member * capacity + first..member * capacity + length];
            let total = super::simd::exp_shifted(scores, *peak);
            let inverse = if total > 0.0 { 1.0 / total } else { 0.0 };
            scores.iter_mut().for_each(|score| *score *= inverse);
        }
        targets.fill(0.0);
        for position in first..length {
            if (0..group).all(|member| scratch[member * capacity + position] == 0.0) {
                continue;
            }
            values.widen(position * kv_dim + kv_head * head_dim, &mut row);
            for (member, target) in targets.chunks_mut(head_dim).enumerate() {
                let weight = scratch[member * capacity + position];
                if weight != 0.0 {
                    super::simd::axpy(target, weight, &row);
                }
            }
        }
    });
}

pub fn matvec(out: &mut [f32], weight: &Tensor<'_>, x: &[f32]) -> Result<()> {
    matvec_rows(out, weight, x, 0)
}

pub fn matvec_rows(out: &mut [f32], weight: &Tensor<'_>, x: &[f32], first_row: usize) -> Result<()> {
    let mut activation = quant::Activation::new();
    activation.fill(x);
    project(out, weight, &activation, first_row)
}

#[derive(Clone, Copy)]
enum Input<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32]),
}

impl<'a> Input<'a> {
    fn count(&self, width: usize) -> usize {
        match self {
            Self::Tokens(tokens) => tokens.len(),
            Self::Embeddings(rows) => rows.len() / width,
        }
    }

    fn range(&self, start: usize, end: usize, width: usize) -> Input<'a> {
        match *self {
            Self::Tokens(tokens) => Self::Tokens(&tokens[start..end]),
            Self::Embeddings(rows) => Self::Embeddings(&rows[start * width..end * width]),
        }
    }

    fn embed(&self, index: usize, table: &Tensor<'_>, vocab: usize, out: &mut [f32]) -> Result<()> {
        match self {
            Self::Tokens(tokens) => {
                let token = tokens[index];
                ensure!((token as usize) < vocab, "token id {token} is outside the vocabulary");
                quant::dequantize(table.kind, table.row(token as usize)?, out)
            }
            Self::Embeddings(rows) => {
                out.copy_from_slice(&rows[index * out.len()..(index + 1) * out.len()]);
                Ok(())
            }
        }
    }
}

pub fn project(out: &mut [f32], weight: &Tensor<'_>, activation: &quant::Activation, first_row: usize) -> Result<()> {
    ensure!(
        weight.row_length() == activation.len(),
        "weight row length {} does not match the input length {}",
        weight.row_length(),
        activation.len()
    );
    if first_row == 0 && super::imatrix::active() {
        super::imatrix::observe(weight.bytes, [activation.values()]);
    }
    ensure!(
        first_row + out.len() <= weight.rows(),
        "requested rows {}..{} exceed the tensor row count {}",
        first_row,
        first_row + out.len(),
        weight.rows()
    );
    let stride = weight.row_bytes()?;
    let kind = weight.kind;
    let bytes = weight.bytes;
    let chunk_rows = super::pool::chunk_for(out.len());
    let rows = out.len();
    let target = SharedRows(out.as_mut_ptr());
    let failure = std::sync::Mutex::new(None);
    super::pool::for_each_task(rows.div_ceil(chunk_rows), &|chunk| {
        let begin = chunk * chunk_rows;
        let end = (begin + chunk_rows).min(rows);
        // Each task writes its own rows of `out`, so the slices never overlap.
        let slots = unsafe { std::slice::from_raw_parts_mut(target.at(begin), end - begin) };
        match quant::dot_rows(kind, bytes, stride, first_row + begin, activation, slots) {
            Ok(true) => return,
            Ok(false) => {}
            Err(error) => {
                failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                return;
            }
        }
        for (index, slot) in slots.iter_mut().enumerate() {
            let start = (first_row + begin + index) * stride;
            match quant::dot_quantized(kind, &bytes[start..start + stride], activation) {
                Ok(value) => *slot = value,
                Err(error) => {
                    failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                    return;
                }
            }
        }
    });
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Several projections of the same input (query, key and value; gate and up) as one parallel step, so no thread
/// waits at the end of the smaller ones.
fn project_group(targets: &mut [(&mut [f32], &Tensor<'_>)], activation: &quant::Activation) -> Result<()> {
    if super::imatrix::active() {
        for (_, weight) in targets.iter() {
            super::imatrix::observe(weight.bytes, [activation.values()]);
        }
    }
    let mut plan = Vec::with_capacity(targets.len());
    let mut tasks = 0usize;
    for (out, weight) in targets.iter_mut() {
        ensure!(
            weight.row_length() == activation.len(),
            "weight row length {} does not match the input length {}",
            weight.row_length(),
            activation.len()
        );
        ensure!(out.len() <= weight.rows(), "requested {} rows from a tensor of {}", out.len(), weight.rows());
        let chunk = super::pool::chunk_for(out.len());
        let count = out.len().div_ceil(chunk);
        plan.push((
            SharedRows(out.as_mut_ptr()),
            out.len(),
            chunk,
            tasks,
            weight.row_bytes()?,
            weight.kind,
            weight.bytes,
        ));
        tasks += count;
    }
    let failure = std::sync::Mutex::new(None);
    super::pool::for_each_task(tasks, &|task| {
        let index = plan.partition_point(|entry| entry.3 <= task) - 1;
        let (target, rows, chunk, first_task, stride, kind, bytes) = plan[index];
        let begin = (task - first_task) * chunk;
        let end = (begin + chunk).min(rows);
        // Each task writes its own rows of one output, so the slices never overlap.
        let slots = unsafe { std::slice::from_raw_parts_mut(target.at(begin), end - begin) };
        match quant::dot_rows(kind, bytes, stride, begin, activation, slots) {
            Ok(true) => return,
            Ok(false) => {}
            Err(error) => {
                failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                return;
            }
        }
        for (offset, slot) in slots.iter_mut().enumerate() {
            let start = (begin + offset) * stride;
            match quant::dot_quantized(kind, &bytes[start..start + stride], activation) {
                Ok(value) => *slot = value,
                Err(error) => {
                    failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                    return;
                }
            }
        }
    });
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// The output of a projection, shared with the tasks that each fill their own rows of it.
///
/// `stream_eligible` accepts attention bias; it rejects mixtures, non-plain variants and query or key norms.
#[derive(Clone, Copy)]
struct SharedRows(*mut f32);
unsafe impl Send for SharedRows {}
unsafe impl Sync for SharedRows {}
impl SharedRows {
    fn at(self, row: usize) -> *mut f32 {
        unsafe { self.0.add(row) }
    }
}
