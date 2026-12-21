//! Whether a model fits: its size against free RAM and VRAM with headroom.

use anyhow::Result;
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct MemoryHealth {
    pub model_bytes: u64,
    pub ram_available_bytes: u64,
    pub vram_available_bytes: u64,
    pub ram_headroom_bytes: u64,
    pub vram_headroom_bytes: u64,
    pub residency: String,
    pub context: usize,
    pub reject_reason: Option<String>,
}

pub fn doctor(_workspace: &Path, path: &Path, context: usize) -> Result<MemoryHealth> {
    let model_bytes = std::fs::metadata(path)?.len();
    let hw = crate::hardware::detect();
    let vram_available = hw.gpu.as_ref().map(|x| x.vram_free_bytes).unwrap_or(0);
    let ram_available = hw.ram_available_bytes;
    let vram_headroom = vram_available.saturating_sub(model_bytes);
    let ram_headroom = ram_available.saturating_sub(model_bytes);
    let vram_budget = ((vram_available as f64) * 0.82) as u64;
    let ram_budget = ((ram_available as f64) * 0.86) as u64;
    let residency = if vram_budget >= model_bytes && vram_available > 0 {
        "vram"
    } else if ram_budget >= model_bytes {
        "ram"
    } else {
        "stream"
    };
    let reject_reason = if ram_budget < model_bytes && vram_budget < model_bytes {
        Some("model exceeds conservative VRAM and RAM budgets; hybrid streaming required".into())
    } else {
        None
    };
    Ok(MemoryHealth {
        model_bytes,
        ram_available_bytes: ram_available,
        vram_available_bytes: vram_available,
        ram_headroom_bytes: ram_headroom,
        vram_headroom_bytes: vram_headroom,
        residency: residency.into(),
        context,
        reject_reason,
    })
}
