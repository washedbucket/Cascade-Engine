//! A run plan derived from the hardware: where weights live, how they move, and which kernels to use.

use super::Priority;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    Vram,
    Ram,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferPolicy {
    None,
    Prefetch,
    DoubleBuffered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    Local,
    Interactive,
    Server,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelPolicy {
    Conservative,
    FusedGpu,
    GraphReadyGpu,
}

#[derive(Debug, Clone, Copy)]
pub struct RuntimeTuning {
    pub kv_watermark: f32,
    pub max_batched_tokens: usize,
    pub prefill_chunk: usize,
    pub max_sequences: usize,
    pub prefix_cache_entries: usize,
    pub transfer: TransferPolicy,
    pub engine_mode: EngineMode,
    pub kernel_policy: KernelPolicy,
    pub speculative: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct FastPlan {
    pub residency: Residency,
    pub tuning: RuntimeTuning,
    pub priority: Priority,
}

pub fn derive(
    model_bytes: u64,
    vram_free: u64,
    ram_free: u64,
    context: usize,
    cpu_threads: usize,
    has_gpu: bool,
    mode: EngineMode,
) -> FastPlan {
    let weight_fraction = if context >= 65536 {
        0.72
    } else if context >= 32768 {
        0.76
    } else if context >= 16384 {
        0.80
    } else {
        0.84
    };
    let vram_budget = ((vram_free as f64) * weight_fraction) as u64;
    let ram_budget = ((ram_free as f64) * 0.88) as u64;
    let residency = if has_gpu && model_bytes <= vram_budget {
        Residency::Vram
    } else if model_bytes <= ram_budget {
        Residency::Ram
    } else {
        Residency::Hybrid
    };
    let context = context.max(512);
    let cpu_threads = cpu_threads.max(1);
    let base = match mode {
        EngineMode::Local => (context / 12).clamp(64, 2048),
        EngineMode::Interactive => (context / 8).clamp(128, 4096),
        EngineMode::Server => (context / 4).clamp(256, 8192),
    };
    let max_batched_tokens = match residency {
        Residency::Vram => base,
        Residency::Ram => base.min(1536),
        Residency::Hybrid => base.min(512),
    };
    let prefill_chunk = match residency {
        Residency::Vram => 512.min(max_batched_tokens),
        Residency::Ram => 256.min(max_batched_tokens),
        Residency::Hybrid => 128.min(max_batched_tokens),
    }
    .max(32.min(context));
    let mode_sequences = match mode {
        EngineMode::Local => 1,
        EngineMode::Interactive => 1,
        EngineMode::Server => (cpu_threads / 2).clamp(1, 32),
    };
    let max_sequences = match residency {
        Residency::Vram => mode_sequences,
        Residency::Ram => mode_sequences.min(8),
        Residency::Hybrid => 1,
    };
    let transfer = match residency {
        Residency::Vram => TransferPolicy::Prefetch,
        Residency::Ram => TransferPolicy::Prefetch,
        Residency::Hybrid => TransferPolicy::DoubleBuffered,
    };
    let prefix_cache_entries = match mode {
        EngineMode::Local => 16,
        EngineMode::Interactive => 128,
        EngineMode::Server => 512,
    };
    let kernel_policy = if has_gpu {
        match mode {
            EngineMode::Server => KernelPolicy::GraphReadyGpu,
            _ => KernelPolicy::FusedGpu,
        }
    } else {
        KernelPolicy::Conservative
    };
    let speculative = false;
    FastPlan {
        residency,
        tuning: RuntimeTuning {
            kv_watermark: match residency {
                Residency::Vram => 0.06,
                Residency::Ram => 0.03,
                Residency::Hybrid => 0.10,
            },
            max_batched_tokens,
            prefill_chunk,
            max_sequences,
            prefix_cache_entries,
            transfer,
            engine_mode: mode,
            kernel_policy,
            speculative,
        },
        priority: Priority::Interactive,
    }
}
