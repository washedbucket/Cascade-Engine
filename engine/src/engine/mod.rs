//! The inference engine: model files, the forward passes, tokenizers and templates, quantization, GPU backends,
//! scheduling, and the chip details it tunes for.

pub mod accel;
pub mod autotune;
pub mod cache;
pub mod chat;
pub mod device;
pub mod diffusion;
pub mod draft;
pub mod extend;
pub mod forward;
pub mod generic;
pub mod gguf;
pub mod gpu;
#[cfg(any(feature = "gpu", target_arch = "wasm32"))]
pub mod gpu_program;
#[cfg(any(feature = "gpu", target_arch = "wasm32"))]
pub mod gpu_shaders;
pub mod grids;
pub mod hf;
pub mod imatrix;
pub mod iquant;
pub mod kv;
pub mod kvstore;
pub mod littlebit;
pub mod loader;
pub mod local;
pub mod lowbit;
pub mod machdep;
pub mod memory;
pub mod model;
pub mod npu;
pub mod paged_kv;
pub mod plan;
pub mod pool;
pub mod prefetch;
pub mod prefix;
pub mod pretokenize;
pub mod profile;
pub mod prune;
pub mod quant;
pub mod quantize;
pub mod recipe;
pub mod requantize;
pub mod resources;
pub mod runtime;
pub mod safetensors;
pub mod sampler;
pub mod scheduler;
#[cfg(feature = "native")]
pub mod service;
pub mod simd;
pub mod stream;
pub mod telemetry;
pub mod tokenizer;
#[cfg(feature = "native")]
pub mod tpu;
#[cfg(feature = "native")]
pub mod tune;
pub mod unicode;
pub mod writer;

use anyhow::Result;
use clap::Subcommand;
use plan::EngineMode;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
#[cfg(feature = "native")]
use tokio::fs;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Interactive,
    Tool,
    Prefill,
    Decode,
    Background,
    Maintenance,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnginePlan {
    pub device: String,
    pub residency: String,
    pub vram_bytes: u64,
    pub vram_available_bytes: u64,
    pub ram_bytes: u64,
    pub ram_available_bytes: u64,
    pub model_bytes: u64,
    pub context: usize,
    pub prefetch: usize,
    pub double_buffer: bool,
    pub priority: Priority,
    pub disk_streaming: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineManifest {
    pub format: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub tensors: usize,
    pub parameters: Option<u64>,
    pub context: usize,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default)]
    pub expert_count: Option<u64>,
    #[serde(default)]
    pub kv_bytes_per_token: Option<u64>,
}

pub const DEFAULT_CONTEXT: usize = 32768;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    CpuReference,
    GpuOptional,
}

pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &'static str;
}

pub struct CpuReferenceBackend;
impl Backend for CpuReferenceBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CpuReference
    }
    fn name(&self) -> &'static str {
        "cpu-reference"
    }
}

#[derive(Subcommand, Debug)]
pub enum EngineCommand {
    /// The engine as a Model Context Protocol server on standard input and output: generate, describe, devices.
    #[doc = " The engine as a Model Context Protocol server on standard input and output: generate, describe, devices."]
    Mcp,
    Plan {
        path: PathBuf,
        #[arg(long, default_value_t = 8192)]
        context: usize,
    },
    Inspect {
        path: PathBuf,
    },
    /// The chip: core clusters, instruction-set extensions, neural accelerator and the NNAPI devices.
    #[doc = " The chip: core clusters, instruction-set extensions, neural accelerator and the NNAPI devices."]
    Chip,
    /// Every processor feature and GPU the engine can use and which one each part attaches to, like NetBSD's dmesg;
    /// `CASCADE_CPU=generic` shows the portable path.
    #[doc = " Every processor feature and GPU the engine can use and which one each part attaches to, like NetBSD's dmesg;"]
    #[doc = " `CASCADE_CPU=generic` shows the portable path."]
    Devices {
        #[arg(long)]
        json: bool,
    },
    /// Power and clock limits of the CPU and GPUs (governor, energy preference, turbo, GPU power caps and clocks)
    /// for faster or quieter inference, with a restore.
    /// Google TPUs through the PJRT plugin (libtpu): which plugin was found and what it reports.
    #[doc = " Power and clock limits of the CPU and GPUs (governor, energy preference, turbo, GPU power caps and clocks)"]
    #[doc = " for faster or quieter inference, with a restore."]
    #[doc = " Google TPUs through the PJRT plugin (libtpu): which plugin was found and what it reports."]
    #[cfg(feature = "native")]
    Tpu,
    #[cfg(feature = "native")]
    Tune {
        #[command(subcommand)]
        command: tune::TuneCommand,
    },
    /// Measures this machine for up to a minute and a half and keeps the fastest thread count, row split and prompt
    /// batch for it (saved in the data folder; an environment variable still wins).
    #[doc = " Measures this machine for up to a minute and a half and keeps the fastest thread count, row split and prompt"]
    #[doc = " batch for it (saved in the data folder; an environment variable still wins)."]
    #[cfg(feature = "native")]
    Autotune {
        path: PathBuf,
    },
    Doctor {
        path: PathBuf,
        #[arg(long, default_value_t = 8192)]
        context: usize,
    },
    Kernel {
        #[command(subcommand)]
        command: KernelCommand,
    },
    Perplexity {
        path: PathBuf,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long, default_value_t = 4096)]
        context: usize,
    },
    Profile {
        path: PathBuf,
        #[arg(long, default_value_t = 32)]
        tokens: usize,
        #[arg(long, default_value_t = 64)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        context: usize,
    },
    PrefillCheck {
        path: PathBuf,
        #[arg(long, default_value_t = 256)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 1024)]
        context: usize,
        #[arg(long)]
        trace: bool,
        #[arg(long)]
        dump: Option<PathBuf>,
    },
    /// Writes a GGUF, safetensors folder or PyTorch checkpoint as one GGUF file, optionally quantized for small machines.
    #[doc = " Writes a GGUF, safetensors folder or PyTorch checkpoint as one GGUF file, optionally quantized for small machines."]
    Convert {
        input: PathBuf,
        output: PathBuf,
        // A smaller model of the same family that drafts tokens for this one to check.
        #[arg(long, value_enum, default_value = "q8_0")]
        store: hf::Store,
    },
    Bench {
        path: PathBuf,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 128)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        context: usize,
        #[arg(long, default_value_t = 0)]
        draft: usize,
        #[doc = " A smaller model of the same family that drafts tokens for this one to check."]
        #[arg(long)]
        helper: Option<PathBuf>,
    },
    /// Re-quantizes a GGUF model like llama.cpp's llama-quantize: Q2_K to Q8_0, the K mixes (Q4_K_M, Q5_K_S, ...),
    /// IQ4_NL and IQ4_XS, optionally guided by an importance matrix (llama.cpp imatrix.dat or GGUF imatrix).
    #[doc = " Re-quantizes a GGUF model like llama.cpp's llama-quantize: Q2_K to Q8_0, the K mixes (Q4_K_M, Q5_K_S, ...),"]
    #[doc = " IQ4_NL and IQ4_XS, optionally guided by an importance matrix (llama.cpp imatrix.dat or GGUF imatrix)."]
    Quantize {
        input: PathBuf,
        output: PathBuf,
        // Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q3_K_M, Q2_K, IQ4_XS, ... (see `cascade engine quantize --help`), or
        // littlebit-<bits> (`littlebit-0.55`, `littlebit-0.1`) for LittleBit binary low-rank factors.
        #[doc = " Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q3_K_M, Q2_K, IQ4_XS, ... (see `cascade engine quantize --help`), or"]
        #[doc = " littlebit-<bits> (`littlebit-0.55`, `littlebit-0.1`) for LittleBit binary low-rank factors."]
        #[arg(long = "type", default_value = "Q4_K_M")]
        kind: String,
        #[arg(long)]
        imatrix: Option<PathBuf>,
    },
    /// Computes an importance matrix from a calibration text, like llama.cpp's llama-imatrix (written as imatrix.dat).
    #[doc = " Computes an importance matrix from a calibration text, like llama.cpp's llama-imatrix (written as imatrix.dat)."]
    Imatrix {
        path: PathBuf,
        #[arg(long)]
        file: PathBuf,
        #[arg(long, short)]
        output: PathBuf,
        #[arg(long, default_value_t = 512)]
        context: usize,
    },
    /// Writes a mixture-of-experts model with only the experts a workload uses (any MoE architecture).
    #[doc = " Writes a mixture-of-experts model with only the experts a workload uses (any MoE architecture)."]
    PruneExperts {
        input: PathBuf,
        output: PathBuf,
        // Share of each layer's experts to keep.
        #[doc = " Share of each layer's experts to keep."]
        #[arg(long, default_value_t = 0.5)]
        keep: f64,
        #[doc = " A text like the work the model will do (code, for a coding model), run through it to learn which experts matter."]
        #[arg(long)]
        calibrate: Option<PathBuf>,
        #[arg(long, default_value_t = 4096)]
        context: usize,
    },
    // A text like the work the model will do (code, for a coding model), run through it to learn which experts matter.
}

#[cfg(feature = "native")]
pub async fn handle(workspace: &Path, cmd: EngineCommand) -> Result<()> {
    match cmd {
        EngineCommand::Mcp => tokio::task::block_in_place(mcp)?,
        EngineCommand::Inspect { path } => println!("{}", serde_json::to_string_pretty(&inspect(&path).await?)?),
        EngineCommand::Chip => println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "soc": crate::hardware::soc::detect(),
                "compute_threads": pool::threads(),
                "nnapi_devices": npu::devices(),
                "npu_requested": npu::requested(),
                "npu": npu::stats(),
            }))?
        ),
        EngineCommand::Plan { path, context } => {
            println!("{}", serde_json::to_string_pretty(&plan(workspace, &path, context)?)?)
        }
        EngineCommand::Doctor { path, context } => {
            println!("{}", serde_json::to_string_pretty(&memory::doctor(workspace, &path, context)?)?)
        }
        EngineCommand::Kernel { command } => handle_kernel(command)?,
        EngineCommand::Devices { json } => {
            let report = machdep::attach_report();
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                report.iter().for_each(|attachment| println!("{}", attachment.line()));
            }
        }
        #[cfg(feature = "native")]
        EngineCommand::Tpu => println!("{}", tpu::describe()?),
        #[cfg(feature = "native")]
        EngineCommand::Tune { command } => tune::handle(workspace, command)?,
        #[cfg(feature = "native")]
        EngineCommand::Autotune { path } => println!("{}", serde_json::to_string_pretty(&autotune::run(&path)?)?),
        EngineCommand::Convert { input, output, store } => {
            println!("{}", hf::convert(&input, &output, store)?.display())
        }
        EngineCommand::Perplexity { path, text, file, context } => {
            let text = match (text, file) {
                (Some(text), _) => text,
                (None, Some(file)) => std::fs::read_to_string(file)?,
                (None, None) => anyhow::bail!("provide --text or --file"),
            };
            let model = model::LoadedModel::open(&path)?;
            eprintln!("{}", model.describe());
            println!("{}", serde_json::to_string_pretty(&local::perplexity(&model, &text, context)?)?);
        }
        EngineCommand::Profile { path, tokens, prompt_tokens, context } => {
            println!("{}", serde_json::to_string_pretty(&profile::run(&path, prompt_tokens, tokens, context)?)?);
        }
        EngineCommand::PrefillCheck { path, prompt_tokens, context, trace, dump } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&prefill_check(&path, prompt_tokens, context, trace, dump.as_deref())?)?
            );
        }
        EngineCommand::Bench { path, tokens, prompt_tokens, context, draft, helper } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&benchmark(&path, prompt_tokens, tokens, context, draft, helper)?)?
            );
        }
        EngineCommand::Quantize { input, output, kind, imatrix } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&requantize::run(&input, &output, &kind, imatrix.as_deref())?)?
            );
        }
        EngineCommand::Imatrix { path, file, output, context } => {
            let text = std::fs::read_to_string(&file)?;
            let model = model::LoadedModel::open(&path)?;
            let imatrix = imatrix::compute(&model, &text, context)?;
            imatrix::save_dat(
                &imatrix,
                &output,
                &file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
            )?;
            println!(
                "{}",
                serde_json::json!({ "output": output, "entries": imatrix.entries.len(), "chunks": imatrix.chunks })
            );
        }
        EngineCommand::PruneExperts { input, output, keep, calibrate, context } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&prune::prune(&input, &output, keep, calibrate.as_deref(), context)?)?
            );
        }
    }
    Ok(())
}

#[derive(Debug, Serialize)]
pub struct PrefillCheck {
    pub prompt_tokens: usize,
    pub batch: usize,
    pub device_stream: bool,
    pub batched_seconds: f64,
    pub batched_tokens_per_second: f64,
    pub sequential_seconds: f64,
    pub sequential_tokens_per_second: f64,
    pub speedup: f64,
    pub max_abs_logit_difference: f32,
    pub mean_abs_logit_difference: f32,
    pub cosine_similarity: f64,
    pub same_argmax: bool,
    pub top5_overlap: usize,
    pub traced_operations: Vec<TracedOperation>,
}

#[derive(Debug, Serialize)]
pub struct TracedOperation {
    pub operation: String,
    pub milliseconds_per_token: f64,
    pub share: f64,
}

pub fn prefill_check(
    path: &Path,
    prompt_tokens: usize,
    context: usize,
    trace: bool,
    dump: Option<&Path>,
) -> Result<PrefillCheck> {
    let model = model::LoadedModel::open(path)?;
    let seed = "the quick brown fox jumps over the lazy dog and then keeps running through the quiet field ";
    let mut prompt = String::new();
    while model.tokenizer.encode(&prompt, false).len() < prompt_tokens.max(2) {
        prompt.push_str(seed);
    }
    let mut ids = model.tokenizer.encode(&prompt, true);
    ids.truncate(prompt_tokens.max(2));
    let context = context.min(model.context_limit()).max(ids.len() + 1);
    let mut runtime = forward::Runtime::new(&model, context)?;
    let batch = runtime.prefill_batch();
    let (head, last) = ids.split_at(ids.len() - 1);

    runtime.prefill(&head[..head.len().min(batch * 2)])?;
    runtime.reset();

    let measure = |runtime: &mut forward::Runtime<'_>, size: usize| -> Result<(f64, Vec<f32>)> {
        runtime.reset();
        runtime.set_prefill_batch(size);
        let started = std::time::Instant::now();
        runtime.prefill(head)?;
        let logits = runtime.forward(last[0])?.to_vec();
        Ok((started.elapsed().as_secs_f64(), logits))
    };
    let (batched_seconds, batched) = measure(&mut runtime, batch)?;
    let (sequential_seconds, sequential) = measure(&mut runtime, 1)?;
    if let Some(directory) = dump {
        std::fs::create_dir_all(directory)?;
        let bytes = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(directory.join("batched.f32"), bytes(&batched))?;
        std::fs::write(directory.join("sequential.f32"), bytes(&sequential))?;
    }
    let mut traced_operations = Vec::new();
    if trace {
        runtime.reset_device_stats();
        runtime.set_device_trace(true);
        let _ = measure(&mut runtime, batch)?;
        runtime.set_device_trace(false);
        if let Some(stats) = runtime.device_stats() {
            let total: f64 = stats.traced_operations.values().sum();
            let prefilled = (head.len() as f64).max(1.0);
            let mut rows: Vec<TracedOperation> = stats
                .traced_operations
                .iter()
                .map(|(operation, seconds)| TracedOperation {
                    operation: operation.clone(),
                    milliseconds_per_token: seconds * 1000.0 / prefilled,
                    share: seconds / total.max(f64::MIN_POSITIVE),
                })
                .collect();
            rows.sort_by(|a, b| b.share.total_cmp(&a.share));
            traced_operations = rows;
        }
    }
    runtime.set_prefill_batch(batch);

    let mut max_abs = 0.0f32;
    let mut total_abs = 0.0f64;
    let (mut dot, mut left, mut right) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in batched.iter().zip(&sequential) {
        let difference = (a - b).abs();
        max_abs = max_abs.max(difference);
        total_abs += difference as f64;
        dot += *a as f64 * *b as f64;
        left += *a as f64 * *a as f64;
        right += *b as f64 * *b as f64;
    }
    let top = |values: &[f32]| {
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_unstable_by(|x, y| values[*y].total_cmp(&values[*x]));
        order.truncate(5);
        order
    };
    let (top_batched, top_sequential) = (top(&batched), top(&sequential));
    let tokens = head.len() + 1;
    Ok(PrefillCheck {
        prompt_tokens: tokens,
        batch,
        device_stream: runtime.device_stream(),
        batched_seconds,
        batched_tokens_per_second: tokens as f64 / batched_seconds,
        sequential_seconds,
        sequential_tokens_per_second: tokens as f64 / sequential_seconds,
        speedup: sequential_seconds / batched_seconds,
        max_abs_logit_difference: max_abs,
        mean_abs_logit_difference: (total_abs / batched.len().max(1) as f64) as f32,
        cosine_similarity: dot / (left.sqrt() * right.sqrt()).max(f64::MIN_POSITIVE),
        same_argmax: top_batched.first() == top_sequential.first(),
        top5_overlap: top_batched.iter().filter(|index| top_sequential.contains(index)).count(),
        traced_operations,
    })
}

pub fn benchmark(
    path: &Path,
    prompt_tokens: usize,
    tokens: usize,
    context: usize,
    draft: usize,
    helper: Option<PathBuf>,
) -> Result<local::GenerateStats> {
    let model = model::LoadedModel::open(path)?;
    eprintln!("{}", model.describe());
    let seed = "the quick brown fox jumps over the lazy dog and then keeps running through the quiet field ";
    let mut prompt = String::new();
    while model.tokenizer.encode(&prompt, false).len() < prompt_tokens {
        prompt.push_str(seed);
    }
    let options = local::GenerateOptions {
        max_tokens: tokens,
        context,
        sampling: sampler::SamplingParams::greedy(),
        system: None,
        apply_template: false,
        draft,
        helper,
        mtp: true,
    };
    local::generate(&model, &prompt, &options, |_| {})
}

pub fn run_local(path: &Path, prompt: &str, options: &local::GenerateOptions) -> Result<local::GenerateStats> {
    use std::io::Write;
    let model = model::LoadedModel::open(path)?;
    eprintln!("{}", model.describe());
    let mut out = std::io::stdout().lock();
    let stats = local::generate(&model, prompt, options, |chunk| {
        let _ = out.write_all(chunk.as_bytes());
        let _ = out.flush();
    })?;
    let _ = out.write_all(
        b"
",
    );
    Ok(stats)
}

#[derive(Subcommand, Debug)]
pub enum KernelCommand {
    Device,
    Benchmark {
        #[arg(long, default_value = "all")]
        kind: String,
    },
}

#[cfg(feature = "native")]
fn handle_kernel(command: KernelCommand) -> Result<()> {
    match command {
        KernelCommand::Device => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(device) = crate::kernels::cuda::first_device() {
                    println!(
                        "{}",
                        serde_json::json!({"backend":"cuda","device":device.name,"free_bytes":device.free_bytes,"total_bytes":device.total_bytes,"compute_capability":[device.major, device.minor],"sms":device.sm_count})
                    );
                    return Ok(());
                }
            }
            println!("{}", serde_json::json!({"backend":"cpu-reference","cuda":false}));
        }
        KernelCommand::Benchmark { kind } => {
            let backend = crate::kernels::preferred_backend();
            if kind == "all" {
                for k in [
                    crate::kernels::KernelKind::VectorAdd,
                    crate::kernels::KernelKind::GemmF32,
                    crate::kernels::KernelKind::RmsNorm,
                    crate::kernels::KernelKind::RoPe,
                ] {
                    match backend.benchmark(k) {
                        Ok(r) => println!("{}", serde_json::to_string(&r)?),
                        Err(e) => println!("{}", serde_json::json!({"kernel":format!("{:?}",k),"error":e.to_string()})),
                    }
                }
            } else {
                let selected = match kind.as_str() {
                    "vector-add" => crate::kernels::KernelKind::VectorAdd,
                    "gemm" => crate::kernels::KernelKind::GemmF32,
                    "rmsnorm" => crate::kernels::KernelKind::RmsNorm,
                    "rope" => crate::kernels::KernelKind::RoPe,
                    _ => anyhow::bail!("unknown kernel kind"),
                };
                println!("{}", serde_json::to_string(&backend.benchmark(selected)?)?);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
pub async fn inspect(path: &Path) -> Result<EngineManifest> {
    fs::metadata(path).await?;
    inspect_sync(path)
}

pub fn inspect_sync(path: &Path) -> Result<EngineManifest> {
    if path.is_dir() && hf::recognizes(path) {
        let (model, weights) = model::open_source(path)?;
        return Ok(EngineManifest {
            format: "safetensors".into(),
            path: path.to_path_buf(),
            bytes: weights.total_bytes(),
            tensors: model.tensors.len(),
            parameters: Some(model.parameters()),
            context: model.context_length().unwrap_or(DEFAULT_CONTEXT as u64) as usize,
            architecture: model.architecture().map(str::to_string),
            quantization: model.quantization().map(str::to_string),
            expert_count: model.expert_count(),
            kv_bytes_per_token: model.kv_bytes_per_token(),
        });
    }
    let ext = path.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
    inspect_sync_as(path, &ext)
}

pub fn inspect_sync_as(path: &Path, ext: &str) -> Result<EngineManifest> {
    let bytes = std::fs::metadata(path)?.len();
    let format = match ext {
        "gguf" => "gguf",
        "safetensors" => "safetensors",
        _ => "unknown",
    }
    .to_string();
    let mut manifest = EngineManifest {
        format,
        path: path.to_path_buf(),
        bytes,
        tensors: 0,
        parameters: None,
        context: DEFAULT_CONTEXT,
        architecture: None,
        quantization: None,
        expert_count: None,
        kv_bytes_per_token: None,
    };
    match manifest.format.as_str() {
        "safetensors" => {
            let (tensors, parameters) = inspect_safetensors_header(path)?;
            manifest.tensors = tensors;
            manifest.parameters = parameters;
        }
        "gguf" => {
            let (_mapped, model) = gguf::Gguf::open(path)?;
            manifest.tensors = model.tensors.len();
            manifest.parameters = Some(model.parameters());
            manifest.context = model.context_length().unwrap_or(DEFAULT_CONTEXT as u64).min(usize::MAX as u64) as usize;
            manifest.architecture = model.architecture().map(str::to_string);
            manifest.quantization = model.quantization().map(str::to_string);
            manifest.expert_count = model.expert_count();
            manifest.kv_bytes_per_token = model.kv_bytes_per_token();
        }
        _ => {}
    }
    Ok(manifest)
}

fn inspect_safetensors_header(path: &Path) -> Result<(usize, Option<u64>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let header_len = u64::from_le_bytes(len);
    if header_len > 16 * 1024 * 1024 {
        anyhow::bail!("safetensors header is too large");
    }
    file.seek(SeekFrom::Start(8))?;
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let value: serde_json::Value = serde_json::from_slice(&header)?;
    let data_bytes = file
        .metadata()?
        .len()
        .checked_sub(8 + header_len)
        .ok_or_else(|| anyhow::anyhow!("safetensors header extends past the end of the file"))?;
    let mut tensors = 0usize;
    let mut parameters = 0u64;
    if let Some(obj) = value.as_object() {
        for (name, item) in obj {
            if name == "__metadata__" {
                continue;
            }
            tensors += 1;
            let offsets = item
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name} has no data offsets"))?;
            let (Some(start), Some(end)) =
                (offsets.first().and_then(|x| x.as_u64()), offsets.get(1).and_then(|x| x.as_u64()))
            else {
                anyhow::bail!("safetensors tensor {name} has malformed data offsets");
            };
            if offsets.len() != 2 || start > end || end > data_bytes {
                anyhow::bail!("safetensors tensor {name} points outside the file");
            }
            if let Some(shape) = item.get("shape").and_then(|x| x.as_array()) {
                let mut count = 1u64;
                for dim in shape {
                    count = count.saturating_mul(dim.as_u64().unwrap_or(0));
                }
                parameters = parameters.saturating_add(count);
            }
        }
    }
    Ok((tensors, Some(parameters)))
}

pub fn plan(_workspace: &Path, path: &Path, context: usize) -> Result<EnginePlan> {
    let model_bytes =
        if path.is_dir() { model::open_source(path)?.1.total_bytes() } else { std::fs::metadata(path)?.len() };
    let hw = crate::hardware::detect();
    let vram = hw.gpu.as_ref().map(|x| x.vram_bytes).unwrap_or(0);
    let vram_free = hw.gpu.as_ref().map(|x| x.vram_free_bytes).unwrap_or(0);
    let fast = plan::derive(
        model_bytes,
        vram_free,
        hw.ram_available_bytes,
        context,
        hw.cpu_threads,
        vram > 0,
        EngineMode::Interactive,
    );
    let (device, residency, disk_streaming) = match fast.residency {
        plan::Residency::Vram => ("gpu", "vram-resident", false),
        plan::Residency::Ram => ("cpu-ram", "ram-resident", false),
        plan::Residency::Hybrid => ("hybrid-stream", "vram-hot-ram-warm-nvme-cold", true),
    };
    let double_buffer = matches!(fast.tuning.transfer, plan::TransferPolicy::DoubleBuffered);
    let prefetch = if double_buffer { 2 } else { 1 };
    Ok(EnginePlan {
        device: device.into(),
        residency: residency.into(),
        vram_bytes: vram,
        vram_available_bytes: vram_free,
        ram_bytes: hw.ram_bytes,
        ram_available_bytes: hw.ram_available_bytes,
        model_bytes,
        context,
        prefetch,
        double_buffer,
        priority: fast.priority,
        disk_streaming,
    })
}

/// `cascade engine mcp`: local generation for an agent. The last model used stays loaded between calls.
#[cfg(feature = "native")]
fn mcp() -> Result<()> {
    use extras::mcp::{Tool, capped, serve_stdio, text};
    use serde_json::{Value, json};
    let path = json!({ "type": "string", "description": "A model file (GGUF)." });
    let tools = [
        Tool {
            name: "generate",
            description: "Generate text with a local model. The prompt goes through the model's chat template unless raw is true.",
            schema: json!({ "type": "object", "properties": {
                "path": path, "prompt": { "type": "string" }, "system": { "type": "string" },
                "max_tokens": { "type": "integer", "minimum": 1, "maximum": 8192 }, "context": { "type": "integer", "minimum": 256 },
                "temperature": { "type": "number", "minimum": 0 }, "raw": { "type": "boolean" },
            }, "required": ["path", "prompt"] }),
        },
        Tool {
            name: "describe",
            description: "What a model file holds: architecture, size, quantization and context.",
            schema: json!({ "type": "object", "properties": { "path": path }, "required": ["path"] }),
        },
        Tool {
            name: "devices",
            description: "The processors and GPUs the engine can use on this machine.",
            schema: json!({ "type": "object", "properties": {} }),
        },
    ];
    let mut loaded: Option<(PathBuf, model::LoadedModel)> = None;
    serve_stdio("cascade-engine", env!("CARGO_PKG_VERSION"), &tools, |tool, arguments: &Value| {
        if tool == "devices" {
            return serde_json::to_string_pretty(&machdep::attach_report()).map_err(|e| e.to_string());
        }
        let wanted = PathBuf::from(text(arguments, "path")?);
        if loaded.as_ref().map(|(p, _)| p != &wanted).unwrap_or(true) {
            loaded = None;
            loaded = Some((wanted.clone(), model::LoadedModel::open(&wanted).map_err(|e| format!("{e:#}"))?));
        }
        let model = &loaded.as_ref().expect("loaded above").1;
        if tool == "describe" {
            return Ok(model.describe());
        }
        let number = |k: &str| arguments.get(k).and_then(Value::as_f64);
        let options = local::GenerateOptions {
            max_tokens: number("max_tokens").unwrap_or(256.0).clamp(1.0, 8192.0) as usize,
            context: number("context").map(|c| c.max(256.0) as usize).unwrap_or(8192),
            sampling: sampler::SamplingParams {
                temperature: number("temperature").unwrap_or(0.7).max(0.0) as f32,
                ..Default::default()
            },
            system: arguments.get("system").and_then(Value::as_str).map(str::to_string),
            apply_template: !arguments.get("raw").and_then(Value::as_bool).unwrap_or(false),
            ..Default::default()
        };
        let mut out = String::new();
        local::generate(model, text(arguments, "prompt")?, &options, |chunk| out.push_str(chunk))
            .map_err(|e| format!("{e:#}"))?;
        Ok(capped(out, 256 << 10))
    })?;
    Ok(())
}
