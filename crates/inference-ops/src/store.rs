//! Weights for picture models: any mix of safetensors (F32, F16, BF16, FP8) and GGUF files, merged into one name space.
//! FP8 tensors become Q8_0 (or F16 when a row does not split into 32-value blocks) the first time they are read, with
//! the `scale_weight` (or `weight_scale`) of scaled FP8 checkpoints folded in; everything else stays memory-mapped.

use crate::engine::gguf::{GgmlType, Gguf};
use crate::engine::loader::MappedModel;
use crate::engine::model::Tensor;
use crate::engine::quant;
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;

enum Source {
    Map {
        map: usize,
        start: usize,
        end: usize,
    },
    /// FP8 values, widened (and requantized) the first time the tensor is read.
    Fp8 {
        map: usize,
        start: usize,
        end: usize,
        e4m3: bool,
        scale: f32,
        cell: std::sync::OnceLock<Vec<u8>>,
    },
    /// Values computed here (a weight with a LoRA merged into it), as F16.
    Owned(Vec<u8>),
}

struct Entry {
    kind: GgmlType,
    /// Outermost first, like PyTorch.
    shape: Vec<usize>,
    source: Source,
}

enum Backing {
    Mmap(Mmap),
    Model(MappedModel),
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m,
            Backing::Model(m) => m.as_slice(),
        }
    }
}

#[derive(Default)]
pub struct Store {
    maps: Vec<Backing>,
    entries: HashMap<String, Entry>,
    /// The JSON `config` some files carry in their metadata (LTX's single files, GGUF conversions of them).
    configs: Vec<serde_json::Value>,
}

impl Drop for Store {
    /// The GPU's copies of these weights go with them (see `ops::release_gpu`).
    fn drop(&mut self) {
        super::ops::release_gpu();
    }
}

fn fp8_e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let man = (b & 0x07) as f32;
    if exp == 0x0f && b & 0x07 == 0x07 {
        return 0.0;
    }
    if exp == 0 { sign * man / 8.0 * 2f32.powi(-6) } else { sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7) }
}

fn fp8_e5m2(b: u8) -> f32 {
    crate::engine::quant::f16_to_f32((b as u16) << 8)
}

impl Store {
    pub fn open(paths: &[&Path]) -> Result<Self> {
        let mut store = Store::default();
        for path in paths {
            store.add(path)?;
        }
        Ok(store)
    }

    pub fn add(&mut self, path: &Path) -> Result<()> {
        let name = path.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".gguf") { self.add_gguf(path) } else { self.add_safetensors(path) }
            .with_context(|| format!("could not read {}", path.display()))
    }

    fn add_gguf(&mut self, path: &Path) -> Result<()> {
        let (map, model) = Gguf::open(path)?;
        if let Some(config) = model.get("config").and_then(|v| v.as_str()).and_then(|t| serde_json::from_str(t).ok()) {
            self.configs.push(config);
        }
        let index = self.maps.len();
        let base = model.data_offset as usize;
        let len = map.as_slice().len();
        for info in &model.tensors {
            let start = base + info.offset as usize;
            let end = start + info.bytes as usize;
            ensure!(end <= len, "tensor {} is outside the file", info.name);
            let shape: Vec<usize> = info.dimensions.iter().rev().map(|&d| d as usize).collect();
            self.entries.insert(
                info.name.clone(),
                Entry { kind: info.kind, shape, source: Source::Map { map: index, start, end } },
            );
        }
        self.maps.push(Backing::Model(map));
        Ok(())
    }

    fn add_safetensors(&mut self, path: &Path) -> Result<()> {
        let file = std::fs::File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        let header = crate::engine::safetensors::parse(&map)?;
        if let Some(config) =
            header.metadata.get("config").and_then(|v| v.as_str()).and_then(|t| serde_json::from_str(t).ok())
        {
            self.configs.push(config);
        }
        let index = self.maps.len();
        let mut fp8 = Vec::new();
        for tensor in header.tensors {
            let crate::engine::safetensors::Entry { name, dtype, shape, start, end } = tensor;
            let count: usize = shape.iter().product();
            let kind = match dtype.as_str() {
                "F32" => GgmlType::F32,
                "F16" => GgmlType::F16,
                "BF16" => GgmlType::Bf16,
                "F8_E4M3" | "F8_E5M2" => {
                    fp8.push((name, dtype == "F8_E4M3", shape, start, end));
                    continue;
                }
                _ => continue,
            };
            ensure!(end - start == count * if kind == GgmlType::F32 { 4 } else { 2 }, "{name} has the wrong size");
            self.entries.insert(name, Entry { kind, shape, source: Source::Map { map: index, start, end } });
        }
        self.maps.push(Backing::Mmap(map));
        for (name, e4m3, shape, start, end) in fp8 {
            let scale = name
                .strip_suffix(".weight")
                .and_then(|base| {
                    self.scalar(&format!("{base}.scale_weight"))
                        .or_else(|| self.scalar(&format!("{base}.weight_scale")))
                })
                .unwrap_or(1.0);
            let cols: usize = if shape.len() > 1 { shape[1..].iter().product() } else { shape.iter().product() };
            let kind = if cols.is_multiple_of(32) { GgmlType::Q8_0 } else { GgmlType::F16 };
            self.entries.insert(
                name,
                Entry {
                    kind,
                    shape,
                    source: Source::Fp8 { map: index, start, end, e4m3, scale, cell: std::sync::OnceLock::new() },
                },
            );
        }
        Ok(())
    }

    fn raw<'s>(&'s self, entry: &'s Entry) -> &'s [u8] {
        match entry.source {
            Source::Map { map, start, end } => &self.maps[map].bytes()[start..end],
            Source::Owned(ref bytes) => bytes,
            Source::Fp8 { map, start, end, e4m3, scale, ref cell } => cell.get_or_init(|| {
                let raw = &self.maps[map].bytes()[start..end];
                let values: Vec<f32> =
                    raw.par_iter().map(|&b| scale * if e4m3 { fp8_e4m3(b) } else { fp8_e5m2(b) }).collect();
                let cols = if entry.shape.len() > 1 { entry.shape[1..].iter().product() } else { values.len() };
                if entry.kind == GgmlType::Q8_0 {
                    values
                        .par_chunks(cols)
                        .map(|chunk| {
                            let mut row = Vec::new();
                            quant::quantize_q8_0(chunk, &mut row);
                            row
                        })
                        .collect::<Vec<_>>()
                        .concat()
                } else {
                    values.iter().flat_map(|v| quant::f32_to_f16_bits(*v).to_le_bytes()).collect()
                }
            }),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Renames every tensor under `prefix` to the rest of its name; tensors outside it are left alone.
    pub fn strip(&mut self, prefix: &str) {
        let keys: Vec<String> = self.entries.keys().filter(|k| k.starts_with(prefix)).cloned().collect();
        for key in keys {
            let entry = self.entries.remove(&key).unwrap();
            self.entries.insert(key[prefix.len()..].to_string(), entry);
        }
    }

    pub fn rename(&mut self, from: &str, to: &str) {
        if let Some(entry) = self.entries.remove(from) {
            self.entries.insert(to.to_string(), entry);
        }
    }

    /// A tensor as rows: the outermost dimension is the row count, the rest one row.
    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        let entry = self.entries.get(name).with_context(|| format!("the model has no {name}"))?;
        let rows = if entry.shape.len() > 1 { entry.shape[0] } else { 1 };
        let cols: usize = if entry.shape.len() > 1 {
            entry.shape[1..].iter().product()
        } else {
            entry.shape.first().copied().unwrap_or(1)
        };
        ensure!(
            quant::is_supported(entry.kind),
            "{name} uses {} values, which this engine does not read",
            entry.kind.name()
        );
        Ok(Tensor { kind: entry.kind, dimensions: vec![cols as u64, rows as u64], bytes: self.raw(entry), scale: 1.0 })
    }

    /// Rows `first..first + count` of a tensor (for fused projections stored as one matrix).
    pub fn rows(&self, name: &str, first: usize, count: usize) -> Result<Tensor<'_>> {
        let t = self.tensor(name)?;
        let stride = t.row_bytes()?;
        ensure!(first + count <= t.rows(), "{name} has {} rows, not {}", t.rows(), first + count);
        Ok(Tensor {
            kind: t.kind,
            dimensions: vec![t.row_length() as u64, count as u64],
            bytes: &t.bytes[first * stride..(first + count) * stride],
            scale: 1.0,
        })
    }

    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        self.tensor(name)?.to_vec()
    }

    pub fn optional(&self, name: &str) -> Result<Option<Vec<f32>>> {
        if self.has(name) { Ok(Some(self.vector(name)?)) } else { Ok(None) }
    }

    fn scalar(&self, name: &str) -> Option<f32> {
        let v = self.vector(name).ok()?;
        (v.len() == 1).then(|| v[0])
    }

    /// How many numbered children `prefix<n>.` has.
    pub fn count(&self, prefix: &str) -> usize {
        self.entries
            .keys()
            .filter_map(|k| k.strip_prefix(prefix))
            .filter_map(|rest| rest.split('.').next()?.parse::<usize>().ok())
            .collect::<HashSet<_>>()
            .len()
    }

    /// The `key` section of the first metadata config that has one.
    pub fn config(&self, key: &str) -> Option<&serde_json::Value> {
        self.configs.iter().find_map(|c| c.get(key))
    }

    pub fn any_prefix(&self, prefix: &str) -> bool {
        self.entries.keys().any(|k| k.starts_with(prefix))
    }

    /// Merges a LoRA (kohya `lora_down`/`lora_up`/`alpha`, or PEFT `lora_A`/`lora_B`) into the weights it names, at
    /// `strength`: W += strength · alpha/rank · up·down. Names are matched with prefixes such as
    /// `model.diffusion_model.` or `lora_unet_` removed and dots read as underscores, so a LoRA must use the same
    /// layer naming as the checkpoint (kohya's diffusers-style names on an original-layout file do not match).
    /// Returns how many LoRA layers were merged and how many the file has.
    pub fn apply_lora(&mut self, path: &Path, strength: f32) -> Result<(usize, usize)> {
        let lora = Store::open(&[path])?;
        const PREFIXES: [&str; 10] = [
            "model.diffusion_model.",
            "diffusion_model.",
            "base_model.model.",
            "transformer.",
            "unet.",
            "model.",
            "lora_unet_",
            "lora_transformer_",
            "lora_",
            "",
        ];
        let normalize = |name: &str| -> String {
            let rest = PREFIXES.iter().find_map(|p| name.strip_prefix(p)).unwrap_or(name);
            rest.replace('.', "_")
        };
        let index: HashMap<String, String> = self
            .entries
            .keys()
            .filter_map(|k| k.strip_suffix(".weight").map(|base| (normalize(base), k.clone())))
            .collect();
        const DOWN: [&str; 3] = [".lora_down.weight", ".lora_A.weight", ".lora.down.weight"];
        const UP: [&str; 3] = [".lora_up.weight", ".lora_B.weight", ".lora.up.weight"];
        let modules: Vec<(String, usize)> = lora
            .names()
            .filter_map(|n| DOWN.iter().enumerate().find_map(|(i, s)| n.strip_suffix(s).map(|b| (b.to_string(), i))))
            .collect();
        let total = modules.len();
        let mut merged = 0;
        for (base, kind) in modules {
            let up_name = format!("{base}{}", UP[kind]);
            let Some(target) = index.get(&normalize(&base)).cloned() else { continue };
            if !lora.has(&up_name) {
                continue;
            }
            let (down_shape, up_shape) = (
                lora.shape(&format!("{base}{}", DOWN[kind])).unwrap_or(&[]).to_vec(),
                lora.shape(&up_name).unwrap_or(&[]).to_vec(),
            );
            let rank = down_shape.first().copied().unwrap_or(0);
            let inner: usize = down_shape.iter().skip(1).product();
            let out = up_shape.first().copied().unwrap_or(0);
            let target_shape = self.shape(&target).unwrap_or(&[]).to_vec();
            if rank == 0
                || out * inner != target_shape.iter().product::<usize>()
                || up_shape.iter().skip(1).product::<usize>() != rank
            {
                continue;
            }
            let down = lora.vector(&format!("{base}{}", DOWN[kind]))?;
            let up = lora.vector(&up_name)?;
            let alpha =
                lora.optional(&format!("{base}.alpha"))?.and_then(|v| v.first().copied()).unwrap_or(rank as f32);
            let scale = strength * alpha / rank as f32;
            let mut weight = self.tensor(&target)?.to_vec()?;
            weight.par_chunks_mut(inner).enumerate().for_each(|(o, row)| {
                for r in 0..rank {
                    let u = up[o * rank + r] * scale;
                    if u != 0.0 {
                        row.iter_mut().zip(&down[r * inner..(r + 1) * inner]).for_each(|(w, d)| *w += u * d);
                    }
                }
            });
            let bytes: Vec<u8> = weight.iter().flat_map(|v| quant::f32_to_f16_bits(*v).to_le_bytes()).collect();
            self.entries
                .insert(target, Entry { kind: GgmlType::F16, shape: target_shape, source: Source::Owned(bytes) });
            merged += 1;
        }
        Ok((merged, total))
    }

    pub fn view<'a>(&'a self, prefix: &str) -> View<'a> {
        View { store: self, prefix: prefix.to_string() }
    }
}

/// The tensors under one prefix.
#[derive(Clone)]
pub struct View<'a> {
    pub store: &'a Store,
    pub prefix: String,
}

impl<'a> View<'a> {
    pub fn at(&self, sub: &str) -> View<'a> {
        View { store: self.store, prefix: format!("{}{sub}", self.prefix) }
    }
    pub fn name(&self, n: &str) -> String {
        format!("{}{n}", self.prefix)
    }
    pub fn has(&self, n: &str) -> bool {
        self.store.has(&self.name(n))
    }
    pub fn tensor(&self, n: &str) -> Result<Tensor<'a>> {
        self.store.tensor(&self.name(n))
    }
    pub fn vector(&self, n: &str) -> Result<Vec<f32>> {
        self.store.vector(&self.name(n))
    }
    pub fn optional(&self, n: &str) -> Result<Option<Vec<f32>>> {
        self.store.optional(&self.name(n))
    }
    pub fn shape(&self, n: &str) -> Option<&'a [usize]> {
        self.store.shape(&self.name(n))
    }
    pub fn count(&self, n: &str) -> usize {
        self.store.count(&self.name(n))
    }
    pub fn rows(&self, n: &str, first: usize, count: usize) -> Result<Tensor<'a>> {
        self.store.rows(&self.name(n), first, count)
    }
    pub fn config(&self, key: &str) -> Option<&'a serde_json::Value> {
        self.store.config(key)
    }
    pub fn require(&self, n: &str) -> Result<()> {
        if !self.has(n) {
            bail!("the model has no {}", self.name(n));
        }
        Ok(())
    }
}
