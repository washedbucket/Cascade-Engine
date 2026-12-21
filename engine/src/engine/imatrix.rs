//! `cascade engine imatrix`: an importance matrix like llama.cpp's `llama-imatrix`. A calibration text runs through
//! the model while every matrix product records the mean square of each input column; columns that carry large
//! activations matter more, and the quantizer (`requantize`) spends its precision there. The result is written in
//! llama.cpp's `imatrix.dat` format, so either tool can use it.
//!
//! Recording costs nothing when off: the forward pass checks one atomic flag. Weights are recognized by the address
//! of their bytes, which is unique per tensor in the mapped file, and named at the end.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};

use super::model::LoadedModel;
use super::requantize::Imatrix;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static SUMS: Mutex<Option<HashMap<usize, (Vec<f64>, u64)>>> = Mutex::new(None);

pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Records the input rows of one matrix product with `weight`.
pub fn observe<'a>(weight: &[u8], rows: impl IntoIterator<Item = &'a [f32]>) {
    let mut guard = SUMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(sums) = guard.as_mut() else { return };
    let (columns, count) = sums.entry(weight.as_ptr() as usize).or_insert_with(|| (Vec::new(), 0));
    for row in rows {
        if columns.len() != row.len() {
            if !columns.is_empty() {
                continue;
            }
            columns.resize(row.len(), 0.0);
        }
        for (sum, value) in columns.iter_mut().zip(row) {
            *sum += (*value as f64) * (*value as f64);
        }
        *count += 1;
    }
}

/// Runs `text` through the model and returns the importance of each weight's input columns.
pub fn compute(model: &LoadedModel, text: &str, context: usize) -> Result<Imatrix> {
    *SUMS.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashMap::new());
    ACTIVE.store(true, Ordering::Relaxed);
    let run = super::local::perplexity(model, text, context);
    ACTIVE.store(false, Ordering::Relaxed);
    let sums = SUMS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let report = run?;
    let names: HashMap<usize, String> = model
        .weights
        .names()
        .filter_map(|name| model.weights.get(name).ok().map(|t| (t.bytes.as_ptr() as usize, name.to_string())))
        .collect();
    let mut out = Imatrix { chunks: (report.tokens / context.max(1)) as u64 + 1, ..Imatrix::default() };
    for (address, (columns, count)) in sums {
        if let Some(name) = names.get(&address)
            && count > 0
        {
            out.entries.insert(name.clone(), columns.iter().map(|s| (s / count as f64) as f32).collect());
        }
    }
    ensure!(!out.entries.is_empty(), "no matrix products were recorded; the calibration text may be too short");
    Ok(out)
}

/// Writes llama.cpp's legacy `imatrix.dat`: entries with values multiplied by the call count, then the chunk count
/// and the dataset name.
pub fn save_dat(imatrix: &Imatrix, path: &std::path::Path, dataset: &str) -> Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(&(imatrix.entries.len() as i32).to_le_bytes());
    let calls = imatrix.chunks.max(1) as i32;
    for (name, values) in &imatrix.entries {
        out.extend_from_slice(&(name.len() as i32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&calls.to_le_bytes());
        out.extend_from_slice(&(values.len() as i32).to_le_bytes());
        for value in values {
            out.extend_from_slice(&(value * calls as f32).to_le_bytes());
        }
    }
    out.extend_from_slice(&calls.to_le_bytes());
    out.extend_from_slice(&(dataset.len() as i32).to_le_bytes());
    out.extend_from_slice(dataset.as_bytes());
    std::fs::write(path, out).with_context(|| format!("could not write {}", path.display()))
}
