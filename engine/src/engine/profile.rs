//! Profiling: time per stage of a step, shares, and the chip the engine runs on.

use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Embedding,
    Quantization,
    Projections,
    Rope,
    Attention,
    AttentionOutput,
    FeedForward,
    DeviceBlocks,
    Output,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StageTimes {
    pub steps: u64,
    pub embedding_seconds: f64,
    pub quantization_seconds: f64,
    pub projections_seconds: f64,
    pub rope_seconds: f64,
    pub attention_seconds: f64,
    pub attention_output_seconds: f64,
    pub feed_forward_seconds: f64,
    pub device_blocks_seconds: f64,
    pub output_seconds: f64,
}

impl StageTimes {
    pub fn total_seconds(&self) -> f64 {
        self.embedding_seconds
            + self.quantization_seconds
            + self.projections_seconds
            + self.rope_seconds
            + self.attention_seconds
            + self.attention_output_seconds
            + self.feed_forward_seconds
            + self.device_blocks_seconds
            + self.output_seconds
    }

    pub fn shares(&self) -> Vec<(&'static str, f64, f64)> {
        let total = self.total_seconds().max(f64::MIN_POSITIVE);
        let rows = [
            ("device blocks", self.device_blocks_seconds),
            ("feed-forward", self.feed_forward_seconds),
            ("output projection", self.output_seconds),
            ("qkv projections", self.projections_seconds),
            ("attention", self.attention_seconds),
            ("activation quantization", self.quantization_seconds),
            ("embedding lookup", self.embedding_seconds),
            ("rope and head norms", self.rope_seconds),
            ("attention output", self.attention_output_seconds),
        ];
        let mut out: Vec<(&'static str, f64, f64)> =
            rows.iter().map(|(name, seconds)| (*name, *seconds, seconds / total * 100.0)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }
}

#[derive(Debug, Default)]
pub struct Profiler {
    enabled: bool,
    times: StageTimes,
}

impl Profiler {
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn enable(&mut self) {
        self.enabled = true;
    }

    pub fn reset(&mut self) {
        self.times = StageTimes::default();
    }

    pub fn times(&self) -> &StageTimes {
        &self.times
    }

    #[inline]
    pub fn mark(&self) -> Option<Instant> {
        if self.enabled { Some(Instant::now()) } else { None }
    }

    #[inline]
    pub fn add(&mut self, stage: Stage, mark: Option<Instant>) {
        let Some(mark) = mark else { return };
        let elapsed = mark.elapsed().as_secs_f64();
        let slot = match stage {
            Stage::Embedding => &mut self.times.embedding_seconds,
            Stage::Quantization => &mut self.times.quantization_seconds,
            Stage::Projections => &mut self.times.projections_seconds,
            Stage::Rope => &mut self.times.rope_seconds,
            Stage::Attention => &mut self.times.attention_seconds,
            Stage::AttentionOutput => &mut self.times.attention_output_seconds,
            Stage::FeedForward => &mut self.times.feed_forward_seconds,
            Stage::DeviceBlocks => &mut self.times.device_blocks_seconds,
            Stage::Output => &mut self.times.output_seconds,
        };
        *slot += elapsed;
    }

    #[inline]
    pub fn count_step(&mut self) {
        if self.enabled {
            self.times.steps += 1;
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendReport {
    pub forward_pass: String,
    pub matmul_kernel: String,
    pub cuda_feature_compiled: bool,
    pub kernel_backend: String,
    pub kernel_backend_available: bool,
    pub cpu_features: Vec<String>,
    pub rayon_threads: usize,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TransferReport {
    pub host_to_device_seconds: f64,
    pub device_to_host_seconds: f64,
    pub device_kernel_seconds: f64,
    pub synchronize_seconds: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CpuReport {
    pub logical_threads: usize,
    pub rayon_threads: usize,
    pub wall_seconds: f64,
    pub process_cpu_seconds: f64,
    pub average_busy_threads: f64,
    pub utilization_percent: f64,
    /// The chip, its core clusters and its neural accelerator.
    pub soc: crate::hardware::soc::Soc,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryReport {
    pub model_file_bytes: u64,
    pub mapped_tensor_bytes: u64,
    pub kv_cache_bytes: usize,
    pub scratch_buffer_bytes: usize,
    pub resident_bytes_after_decode: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuReport {
    pub name: Option<String>,
    pub vram_bytes: u64,
    pub vram_free_before_bytes: u64,
    pub vram_free_after_bytes: u64,
    pub vram_delta_bytes: i64,
    pub utilization_percent_during_decode: Option<u32>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimingReport {
    pub model_open_seconds: f64,
    pub graph_resolve_seconds: f64,
    pub tokenize_seconds: f64,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub sampling_seconds: f64,
    pub detokenize_seconds: f64,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_tokens_per_second: f64,
    pub decode_tokens_per_second: f64,
    pub milliseconds_per_token: f64,
    /// The CPU kernel the tuner picked for each weight format this run used.
    pub kernels: Vec<(String, super::quant::Kernel)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageShare {
    pub stage: String,
    pub seconds: f64,
    pub percent: f64,
    pub milliseconds_per_token: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BandwidthReport {
    pub weight_bytes_per_token: u64,
    pub effective_gigabytes_per_second: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileReport {
    pub model: String,
    pub description: String,
    pub quantization: Option<String>,
    pub backend: BackendReport,
    pub timing: TimingReport,
    pub decode_stages: Vec<StageShare>,
    pub decode_stage_totals: StageTimes,
    pub prefill_stage_totals: StageTimes,
    pub transfers: TransferReport,
    pub cpu: CpuReport,
    pub pool: crate::engine::pool::PoolReport,
    pub memory: MemoryReport,
    pub gpu: GpuReport,
    pub device: Option<crate::engine::device::DeviceStats>,
    pub stream: Option<crate::engine::stream::StreamReport>,
    pub bandwidth: BandwidthReport,
}

#[cfg(feature = "native")]
fn cpu_features() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(target_arch = "x86_64")]
    for (name, present) in [
        ("sse2", std::arch::is_x86_feature_detected!("sse2")),
        ("avx", std::arch::is_x86_feature_detected!("avx")),
        ("avx2", std::arch::is_x86_feature_detected!("avx2")),
        ("fma", std::arch::is_x86_feature_detected!("fma")),
        ("f16c", std::arch::is_x86_feature_detected!("f16c")),
        ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
    ] {
        if present {
            out.push(name.to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    out.extend(crate::hardware::soc::detect().features.iter().cloned());
    out
}

#[cfg(feature = "native")]
fn matmul_kernel_name() -> String {
    #[cfg(target_arch = "x86_64")]
    if super::quant::avx2_available() {
        return "cpu avx2 integer block dot".to_string();
    }
    "cpu scalar integer block dot".to_string()
}

#[cfg(feature = "native")]
fn cpu_seconds(system: &mut sysinfo::System, pid: sysinfo::Pid) -> f64 {
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    system.process(pid).map(|process| process.accumulated_cpu_time() as f64 / 1000.0).unwrap_or(0.0)
}

#[cfg(feature = "native")]
fn resident_bytes(system: &mut sysinfo::System, pid: sysinfo::Pid) -> u64 {
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    system.process(pid).map(|process| process.memory()).unwrap_or(0)
}

#[cfg(feature = "native")]
pub fn run(
    path: &std::path::Path,
    prompt_tokens: usize,
    tokens: usize,
    context: usize,
) -> anyhow::Result<ProfileReport> {
    use std::time::Instant;

    let mut system = sysinfo::System::new();
    let pid = sysinfo::Pid::from_u32(std::process::id());
    let cpu_before = cpu_seconds(&mut system, pid);
    let before = crate::hardware::refresh();

    let open_start = Instant::now();
    let model = super::model::LoadedModel::open(path)?;
    let model_open_seconds = open_start.elapsed().as_secs_f64();

    let seed = "the quick brown fox jumps over the lazy dog and then keeps running through the quiet field ";
    let tokenize_start = Instant::now();
    let mut prompt = String::new();
    while model.tokenizer.encode(&prompt, false).len() < prompt_tokens {
        prompt.push_str(seed);
    }
    let prompt_ids = model.tokenizer.encode(&prompt, true);
    let tokenize_seconds = tokenize_start.elapsed().as_secs_f64();
    anyhow::ensure!(!prompt_ids.is_empty(), "profiling prompt produced no tokens");

    let context = context.min(model.context_limit()).max(prompt_ids.len() + tokens + 1);
    let resolve_start = Instant::now();
    let mut runtime = super::forward::Runtime::new(&model, context)?;
    let graph_resolve_seconds = resolve_start.elapsed().as_secs_f64();
    runtime.enable_profiling();

    let prefill_start = Instant::now();
    if prompt_ids.len() > 1 {
        runtime.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
    }
    let prefill_seconds = prefill_start.elapsed().as_secs_f64();
    let prefill_stage_totals = runtime.stage_times().clone();
    runtime.reset_profile();
    runtime.reset_device_stats();

    let mut sampler = super::sampler::Sampler::new(super::sampler::SamplingParams::greedy());
    let mut history = prompt_ids.clone();
    let mut generated: Vec<u32> = Vec::new();
    let mut next = *prompt_ids.last().expect("prompt is not empty");
    let mut sampling_seconds = 0.0f64;
    let mut detokenize_seconds = 0.0f64;
    let (sender, receiver) = std::sync::mpsc::channel::<u32>();
    let sampler_handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(25));
        if let Some(gpu) = crate::hardware::refresh().gpu
            && let Some(load) = gpu.utilization_percent
        {
            let _ = sender.send(load);
        }
    });

    let decode_start = Instant::now();
    for index in 0..tokens {
        if runtime.position() + 1 >= runtime.context() {
            break;
        }
        let logits = runtime.forward(next)?;
        let sample_start = Instant::now();
        let sampled = sampler.sample(logits, &history);
        sampling_seconds += sample_start.elapsed().as_secs_f64();
        history.push(sampled);
        generated.push(sampled);
        let detokenize_start = Instant::now();
        let _ = model.tokenizer.decode(&generated);
        detokenize_seconds += detokenize_start.elapsed().as_secs_f64();
        next = sampled;
        let _ = index;
    }
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    let _ = sampler_handle.join();
    let gpu_samples: Vec<u32> = receiver.try_iter().collect();
    let decode_stage_totals = runtime.stage_times().clone();
    let device_stats = runtime.device_stats().cloned();

    let process_cpu_seconds = (cpu_seconds(&mut system, pid) - cpu_before).max(0.0);
    let resident = resident_bytes(&mut system, pid);
    let after = crate::hardware::refresh();

    let counted = generated.len().max(1);
    let per_token = decode_seconds / counted as f64;
    let decode_stages = decode_stage_totals
        .shares()
        .into_iter()
        .map(|(stage, seconds, percent)| StageShare {
            stage: stage.to_string(),
            seconds,
            percent,
            milliseconds_per_token: seconds / counted as f64 * 1000.0,
        })
        .collect();

    let weight_bytes = model.weights.total_bytes();
    let effective = if per_token > 0.0 { weight_bytes as f64 / per_token } else { 0.0 };

    let cuda_compiled = cfg!(any(feature = "cuda", feature = "rocm"));
    let kernels = crate::kernels::preferred_backend();
    let kernel_available = kernels.available();
    let mut notes = Vec::new();
    let offloaded = device_stats.as_ref().map(|stats| stats.offloaded_rows).unwrap_or(0);
    if offloaded > 0 {
        notes.push(format!(
            "projections run on the GPU: {offloaded} output rows were computed by cascade_cuda_quant_gemv and {} rows fell back to the CPU",
            device_stats.as_ref().map(|stats| stats.host_rows).unwrap_or(0)
        ));
    } else {
        notes.push("the forward pass runs entirely on the CPU: engine::forward calls engine::quant block dot products directly".to_string());
    }
    if decode_stage_totals.device_blocks_seconds > 0.0 {
        notes.push(
            "the device stream is active: every block runs on the GPU and the residual never leaves VRAM, so the stage times are enqueue costs and the wait for the GPU is charged to the output stage and to device_to_host_seconds"
                .to_string(),
        );
    }
    if !cuda_compiled {
        notes.push("this binary was built without the cuda feature, so no CUDA code is linked".to_string());
    } else if !kernel_available {
        notes.push("the cuda feature is compiled in but no usable CUDA device or stream was found".to_string());
    }

    let wall = model_open_seconds + graph_resolve_seconds + tokenize_seconds + prefill_seconds + decode_seconds;
    let vram_free_before = before.gpu.as_ref().map(|gpu| gpu.vram_free_bytes).unwrap_or(0);
    let vram_free_after = after.gpu.as_ref().map(|gpu| gpu.vram_free_bytes).unwrap_or(0);

    Ok(ProfileReport {
        model: path.display().to_string(),
        description: model.describe(),
        quantization: model.quantization.clone(),
        backend: BackendReport {
            forward_pass: if decode_stage_totals.device_blocks_seconds > 0.0 {
            "cuda, residual stream resident on the device".to_string()
        } else if offloaded > 0 {
            "cuda projections with cpu attention and norms".to_string()
        } else {
            "cpu".to_string()
        },
            matmul_kernel: matmul_kernel_name(),
            cuda_feature_compiled: cuda_compiled,
            kernel_backend: kernels.name().to_string(),
            kernel_backend_available: kernel_available,
            cpu_features: cpu_features(),
            rayon_threads: rayon::current_num_threads(),
            notes,
        },
        timing: TimingReport {
            model_open_seconds,
            graph_resolve_seconds,
            tokenize_seconds,
            prefill_seconds,
            decode_seconds,
            sampling_seconds,
            detokenize_seconds,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
            prefill_tokens_per_second: if prefill_seconds > 0.0 { prompt_ids.len().saturating_sub(1) as f64 / prefill_seconds } else { 0.0 },
            decode_tokens_per_second: if decode_seconds > 0.0 { generated.len() as f64 / decode_seconds } else { 0.0 },
            milliseconds_per_token: per_token * 1000.0,
            kernels: super::quant::chosen_kernels(),
        },
        decode_stages,
        decode_stage_totals,
        prefill_stage_totals,
        transfers: TransferReport {
            host_to_device_seconds: device_stats.as_ref().map(|stats| stats.upload_seconds).unwrap_or(0.0),
            device_to_host_seconds: device_stats.as_ref().map(|stats| stats.download_seconds).unwrap_or(0.0),
            device_kernel_seconds: device_stats.as_ref().map(|stats| stats.launch_seconds).unwrap_or(0.0),
            synchronize_seconds: device_stats.as_ref().map(|stats| stats.synchronize_seconds).unwrap_or(0.0),
            note: if offloaded > 0 {
                "launch time is the host cost of issuing the kernel; the device work itself is charged to synchronization, which is where the stream is waited on".to_string()
            } else {
                "zero because no device work is issued: the forward pass performs no host to device copies, no kernel launches and no stream synchronization".to_string()
            },
        },
        cpu: CpuReport {
            logical_threads: before.cpu_threads,
            rayon_threads: rayon::current_num_threads(),
            wall_seconds: wall,
            process_cpu_seconds,
            average_busy_threads: if wall > 0.0 { process_cpu_seconds / wall } else { 0.0 },
            utilization_percent: if wall > 0.0 && before.cpu_threads > 0 {
                process_cpu_seconds / wall / before.cpu_threads as f64 * 100.0
            } else {
                0.0
            },
            soc: crate::hardware::soc::detect().clone(),
        },
        pool: super::pool::report(),
        memory: MemoryReport {
            model_file_bytes: std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0),
            mapped_tensor_bytes: weight_bytes,
            kv_cache_bytes: runtime.cache_bytes().max(device_stats.as_ref().map(|stats| stats.kv_cache_bytes as usize).unwrap_or(0)),
            scratch_buffer_bytes: runtime.buffer_bytes(),
            resident_bytes_after_decode: resident,
        },
        gpu: GpuReport {
            name: after.gpu.as_ref().map(|gpu| gpu.name.clone()),
            vram_bytes: after.gpu.as_ref().map(|gpu| gpu.vram_bytes).unwrap_or(0),
            vram_free_before_bytes: vram_free_before,
            vram_free_after_bytes: vram_free_after,
            vram_delta_bytes: vram_free_before as i64 - vram_free_after as i64,
            utilization_percent_during_decode: gpu_samples.iter().copied().max(),
            note: if offloaded > 0 {
                "Cascade holds its projection weights in VRAM and launches kernels on them, so the VRAM delta and utilization reflect Cascade's own work plus whatever else is running".to_string()
            } else if after.gpu.is_some() {
                "a GPU is present but Cascade allocates no VRAM and launches no kernels, so any utilization shown belongs to other processes".to_string()
            } else {
                "no GPU was reported by nvidia-smi or the environment override".to_string()
            },
        },
        device: device_stats,
        stream: runtime.stream_report(),
        bandwidth: BandwidthReport {
            weight_bytes_per_token: weight_bytes,
            effective_gigabytes_per_second: effective / 1e9,
            note: "decode reads every weight once per token, so this is the rate the CPU sustains against the memory subsystem".to_string(),
        },
    })
}
