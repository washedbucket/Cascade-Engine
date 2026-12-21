//! Engine counters: tokens, prefill and decode, tool calls and cache hits, with snapshots.

use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Debug, Default)]
pub struct EngineTelemetry {
    pub tokens: AtomicU64,
    pub prefill_tokens: AtomicU64,
    pub decode_tokens: AtomicU64,
    pub tool_calls: AtomicU64,
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
    pub bytes_read: AtomicU64,
    pub batches: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TelemetrySnapshot {
    pub tokens: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub tool_calls: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub bytes_read: u64,
    pub batches: u64,
    pub cache_hit_rate: f64,
}

impl EngineTelemetry {
    pub fn snapshot(&self) -> TelemetrySnapshot {
        let hits = self.cache_hits.load(Ordering::Relaxed);
        let misses = self.cache_misses.load(Ordering::Relaxed);
        let total = hits.saturating_add(misses);
        TelemetrySnapshot {
            tokens: self.tokens.load(Ordering::Relaxed),
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
            tool_calls: self.tool_calls.load(Ordering::Relaxed),
            cache_hits: hits,
            cache_misses: misses,
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            batches: self.batches.load(Ordering::Relaxed),
            cache_hit_rate: if total == 0 { 0.0 } else { hits as f64 / total as f64 },
        }
    }

    pub fn timed<F, T>(&self, _name: &str, f: F) -> T
    where
        F: FnOnce() -> T,
    {
        let start = Instant::now();
        let value = f();
        let _elapsed = start.elapsed();
        value
    }
}
