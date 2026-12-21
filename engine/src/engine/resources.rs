//! Engine settings from the app: threads, memory share, GPU use, VRAM, cache compression, long context, weight
//! streaming and helper models.

use serde::{Deserialize, Serialize};
use std::sync::RwLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Resources {
    pub threads: usize,
    pub memory_percent: u8,
    pub gpu: bool,
    pub vram_mb: u64,
    pub boost_priority: bool,
    pub kv_bits: u8,
    pub long_context: bool,
    /// Weight streaming for models that do not fit: `None` decides from free memory, `Some(true)` always streams,
    /// `Some(false)` never does.
    pub stream: Option<bool>,
    /// Pair a local model with a smaller one of its family that drafts tokens for it to check (speculative decoding).
    pub helper: bool,
    /// Let a model's own multi-token prediction head draft tokens (DeepSeek V3, GLM-4.5 and later, MiMo).
    pub mtp: bool,
}

impl Default for Resources {
    fn default() -> Self {
        Self {
            threads: 0,
            memory_percent: 60,
            gpu: true,
            vram_mb: 0,
            boost_priority: true,
            kv_bits: 16,
            long_context: true,
            stream: None,
            helper: true,
            mtp: true,
        }
    }
}

impl Resources {
    pub fn clamped(self) -> Self {
        let logical = std::thread::available_parallelism().map_or(1, |v| v.get());
        Self {
            threads: self.threads.min(logical * 2),
            memory_percent: self.memory_percent.clamp(10, 90),
            gpu: self.gpu,
            vram_mb: self.vram_mb.min(1 << 22),
            boost_priority: self.boost_priority,
            kv_bits: if matches!(self.kv_bits, 4 | 8) { self.kv_bits } else { 16 },
            long_context: self.long_context,
            stream: self.stream,
            helper: self.helper,
            mtp: self.mtp,
        }
    }
}

static ACTIVE: RwLock<Option<Resources>> = RwLock::new(None);

pub fn apply(resources: Resources) {
    *ACTIVE.write().unwrap_or_else(|e| e.into_inner()) = Some(resources.clamped());
}

pub fn current() -> Option<Resources> {
    *ACTIVE.read().unwrap_or_else(|e| e.into_inner())
}

pub fn threads() -> Option<usize> {
    current().map(|r| r.threads).filter(|t| *t > 0)
}

pub fn memory_fraction() -> f64 {
    current().map_or(0.6, |r| f64::from(r.memory_percent) / 100.0)
}

pub fn gpu_disabled() -> bool {
    current().is_some_and(|r| !r.gpu)
}

pub fn vram_bytes() -> Option<u64> {
    current().map(|r| r.vram_mb).filter(|v| *v > 0).map(|mb| mb * 1024 * 1024)
}

/// `CASCADE_KV_BITS` (16, 8 or 4) overrides the setting, so the modes can be compared in one binary.
pub fn kv_bits() -> u8 {
    std::env::var("CASCADE_KV_BITS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| current().map_or(16, |r| r.kv_bits))
}

pub fn long_context() -> bool {
    current().is_none_or(|r| r.long_context)
}

pub fn boost() -> Option<bool> {
    current().map(|r| r.boost_priority)
}

pub fn stream() -> Option<bool> {
    current().and_then(|r| r.stream)
}
