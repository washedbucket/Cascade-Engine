//! The safetensors header, read once for everything that opens these files: language models from Hugging Face,
//! picture and video models, the image-to-3D models and the translator. The header is a length and a JSON object
//! of tensor names with their element type, shape and byte range; every size in it comes from the file, so every
//! product and sum is checked before a range is handed out.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value as Json;

/// The largest header any real file has (a few MB for models with tens of thousands of tensors).
const MAX_HEADER: u64 = 128 << 20;

/// One tensor: its element type as written (`F32`, `BF16`, `F8_E4M3`...), its shape, and where its bytes lie in the
/// whole file (already past the header).
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl Entry {
    pub fn bytes(&self) -> usize {
        self.end - self.start
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct Header {
    pub tensors: Vec<Entry>,
    /// The `__metadata__` object, empty when the file has none.
    pub metadata: serde_json::Map<String, Json>,
}

/// Bytes per element of a safetensors type, or None for a type whose size is not fixed here.
pub fn width(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8" | "BOOL" => 1,
        _ => return None,
    })
}

/// Reads the header of a safetensors file held in `data` (usually a memory map of the whole file).
pub fn parse(data: &[u8]) -> Result<Header> {
    ensure!(data.len() >= 8, "the safetensors file is truncated");
    let len = u64::from_le_bytes(data[..8].try_into()?);
    ensure!(len <= MAX_HEADER && 8 + len <= data.len() as u64, "the safetensors header is too large or truncated");
    let header: Json =
        serde_json::from_slice(&data[8..8 + len as usize]).context("the safetensors header is not valid JSON")?;
    let base = 8 + len as usize;
    let mut tensors = Vec::new();
    let mut metadata = serde_json::Map::new();
    for (name, item) in header.as_object().context("the safetensors header is not an object")? {
        if name == "__metadata__" {
            if let Some(object) = item.as_object() {
                metadata = object.clone();
            }
            continue;
        }
        let dtype =
            item.get("dtype").and_then(Json::as_str).with_context(|| format!("{name} has no dtype"))?.to_string();
        let shape: Vec<usize> = item
            .get("shape")
            .and_then(Json::as_array)
            .with_context(|| format!("{name} has no shape"))?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<_>>()
            .with_context(|| format!("{name} has a bad shape"))?;
        let offsets =
            item.get("data_offsets").and_then(Json::as_array).with_context(|| format!("{name} has no data offsets"))?;
        let (Some(a), Some(b)) = (offsets.first().and_then(Json::as_u64), offsets.get(1).and_then(Json::as_u64)) else {
            bail!("{name} has malformed data offsets")
        };
        let (start, end) = (
            (base as u64).checked_add(a).and_then(|v| usize::try_from(v).ok()),
            (base as u64).checked_add(b).and_then(|v| usize::try_from(v).ok()),
        );
        let (Some(start), Some(end)) = (start, end) else { bail!("{name} points outside its file") };
        ensure!(start <= end && end <= data.len(), "{name} points outside its file");
        let elements =
            shape.iter().try_fold(1usize, |t, d| t.checked_mul(*d)).with_context(|| format!("{name} is too large"))?;
        if let Some(width) = width(&dtype) {
            ensure!(elements.checked_mul(width) == Some(end - start), "{name} has {} bytes for its shape", end - start);
        }
        tensors.push(Entry { name: name.clone(), dtype, shape, start, end });
    }
    Ok(Header { tensors, metadata })
}
