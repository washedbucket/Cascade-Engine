//! Vision: projector files, the encoders of supported vision models, and image embeddings fed into the language model.

pub mod encoder;
#[cfg(feature = "native")]
pub mod media;
#[cfg(feature = "native")]
pub mod watch;

use crate::engine::device::DeviceModel;
use crate::engine::gguf::{Gguf, Value};
use crate::engine::model::{Tensor, Weights};
use anyhow::{Context, Result, bail, ensure};
use clap::Subcommand;
use encoder::{Activation, Matrix};
use serde::Serialize;
use std::path::{Path, PathBuf};
#[cfg(feature = "native")]
use std::time::Instant;

pub const MAX_GRID: usize = 64;
const ACTIVATION_BUDGET_BYTES: usize = 512 << 20;
const PROJECTOR_NORM_EPSILON: f32 = 1e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Projector {
    Mlp,
    Idefics3,
    InternVl,
}

impl Projector {
    fn parse(value: &str) -> Result<Self> {
        Ok(match value {
            "mlp" => Self::Mlp,
            "idefics3" => Self::Idefics3,
            "internvl" => Self::InternVl,
            other => bail!(
                "vision projector {other} is not supported yet; supported projectors are mlp (LLaVA), idefics3 (SmolVLM) and internvl"
            ),
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VisionConfig {
    pub projector: Projector,
    pub hidden: usize,
    pub heads: usize,
    pub blocks: usize,
    pub blocks_used: usize,
    pub epsilon: f32,
    pub image_size: usize,
    pub patch_size: usize,
    pub grid: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub merge: usize,
    #[serde(skip)]
    pub activation: Activation,
    pub class_token: bool,
    pub output_dim: usize,
    pub tokens_per_image: usize,
}

pub struct VisionModel {
    pub config: VisionConfig,
    weights: Weights,
}

fn number(model: &Gguf, key: &str) -> Result<usize> {
    let value = model.get(key).and_then(Value::as_u64).with_context(|| format!("vision projector has no {key}"))?;
    usize::try_from(value)
        .ok()
        .filter(|v| *v > 0 && *v <= 1 << 20)
        .with_context(|| format!("{key} = {value} is out of range"))
}

fn triple(model: &Gguf, key: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    let Some(values) = model.get(key).and_then(Value::as_array) else { return Ok(default) };
    ensure!(values.len() == 3, "{key} must have 3 values");
    let mut out = [0.0f32; 3];
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = value.as_f32().with_context(|| format!("{key} is not numeric"))?;
        ensure!(slot.is_finite(), "{key} is not finite");
    }
    Ok(out)
}

impl VisionModel {
    pub fn open(path: &Path) -> Result<Self> {
        let (map, model) = Gguf::open(path)?;
        ensure!(
            model.architecture() == Some("clip"),
            "{} is not a vision projector (architecture {:?})",
            path.display(),
            model.architecture()
        );
        ensure!(
            model.get("clip.has_vision_encoder").and_then(Value::as_bool).unwrap_or(true),
            "{} has no vision encoder",
            path.display()
        );
        let projector_name = model
            .get("clip.vision.projector_type")
            .or_else(|| model.get("clip.projector_type"))
            .and_then(Value::as_str)
            .context("vision projector has no projector type")?;
        let projector = Projector::parse(projector_name)?;
        let hidden = number(&model, "clip.vision.embedding_length")?;
        let heads = number(&model, "clip.vision.attention.head_count")?;
        let blocks = number(&model, "clip.vision.block_count")?;
        let image_size = number(&model, "clip.vision.image_size")?;
        let patch_size = number(&model, "clip.vision.patch_size")?;
        ensure!(hidden.is_multiple_of(heads), "vision width {hidden} is not divisible by {heads} heads");
        ensure!(
            image_size.is_multiple_of(patch_size),
            "image size {image_size} is not divisible by patch size {patch_size}"
        );
        let grid = image_size / patch_size;
        ensure!(grid <= MAX_GRID, "a {grid}x{grid} patch grid exceeds the {MAX_GRID}x{MAX_GRID} limit");
        let epsilon = model.get("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f32).unwrap_or(1e-6);
        let use_gelu = model.get("clip.use_gelu").and_then(Value::as_bool).unwrap_or(false);
        let use_silu = model.get("clip.use_silu").and_then(Value::as_bool).unwrap_or(false);
        ensure!(!(use_gelu && use_silu), "vision projector sets both gelu and silu");
        let activation = if use_gelu {
            Activation::Gelu
        } else if use_silu {
            Activation::Silu
        } else {
            Activation::QuickGelu
        };
        let merge = match projector {
            Projector::Mlp => 1,
            Projector::Idefics3 | Projector::InternVl => {
                number(&model, "clip.vision.projector.scale_factor").unwrap_or(2)
            }
        };
        ensure!(grid.is_multiple_of(merge), "patch grid {grid} is not divisible by merge factor {merge}");
        let weights = Weights::from_gguf(map, &model);
        let class_token = weights.contains("v.class_embd");
        let blocks_used = if projector == Projector::Mlp { blocks - 1 } else { blocks };
        ensure!(blocks_used > 0, "vision encoder has no usable blocks");
        let config = VisionConfig {
            projector,
            hidden,
            heads,
            blocks,
            blocks_used,
            epsilon,
            image_size,
            patch_size,
            grid,
            mean: triple(&model, "clip.vision.image_mean", [0.5; 3])?,
            std: triple(&model, "clip.vision.image_std", [0.5; 3])?,
            merge,
            activation,
            class_token,
            output_dim: 0,
            tokens_per_image: (grid / merge) * (grid / merge),
        };
        ensure!(config.std.iter().all(|x| *x > 0.0), "image standard deviation must be positive");
        let mut vision = Self { config, weights };
        vision.config.output_dim = vision.validate()?;
        Ok(vision)
    }

    fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        self.weights.get(name)
    }

    fn vector(&self, name: &str, length: usize) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        let values = tensor.to_vec()?;
        ensure!(values.len() == length, "{name} has {} values, expected {length}", values.len());
        Ok(values)
    }

    fn optional_vector(&self, name: &str, length: usize) -> Result<Option<Vec<f32>>> {
        if !self.weights.contains(name) {
            return Ok(None);
        }
        self.vector(name, length).map(Some)
    }

    fn matrix_shape(&self, name: &str) -> Result<(usize, usize)> {
        let tensor = self.tensor(name)?;
        ensure!(tensor.dimensions.len() == 2, "{name} is not a matrix");
        Ok((tensor.rows(), tensor.row_length()))
    }

    fn ffn_names(&self, layer: usize) -> Result<(String, String)> {
        let up = format!("v.blk.{layer}.ffn_up.weight");
        let down = format!("v.blk.{layer}.ffn_down.weight");
        let (_, down_columns) = self.matrix_shape(&down)?;
        if down_columns == self.config.hidden {
            return Ok((down, up));
        }
        Ok((up, down))
    }

    fn validate(&self) -> Result<usize> {
        let c = &self.config;
        let patch = self.tensor("v.patch_embd.weight")?;
        ensure!(
            patch.dimensions == [c.patch_size as u64, c.patch_size as u64, 3, c.hidden as u64],
            "v.patch_embd.weight has shape {:?}",
            patch.dimensions
        );
        let positions = c.grid * c.grid + usize::from(c.class_token);
        let position = self.tensor("v.position_embd.weight")?;
        ensure!(
            position.row_length() == c.hidden && position.rows() == positions,
            "v.position_embd.weight has shape {:?}, expected {positions} rows of {}",
            position.dimensions,
            c.hidden
        );
        for layer in 0..c.blocks_used {
            for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                let shape = self.matrix_shape(&format!("v.blk.{layer}.{name}.weight"))?;
                ensure!(shape == (c.hidden, c.hidden), "v.blk.{layer}.{name}.weight has shape {shape:?}");
            }
            for name in ["ln1", "ln2"] {
                self.vector(&format!("v.blk.{layer}.{name}.weight"), c.hidden)?;
            }
            let (first, second) = self.ffn_names(layer)?;
            let (ff, columns) = self.matrix_shape(&first)?;
            ensure!(columns == c.hidden, "{first} does not read the {} wide stream", c.hidden);
            ensure!(self.matrix_shape(&second)? == (c.hidden, ff), "{second} does not map {ff} back to {}", c.hidden);
        }
        let merged_width = c.hidden * c.merge * c.merge;
        let output = match c.projector {
            Projector::Mlp => {
                ensure!(
                    !self.weights.contains("mm.3.weight"),
                    "LLaVA projectors with normalization layers are not supported yet"
                );
                let (inner, columns) = self.matrix_shape("mm.0.weight")?;
                ensure!(columns == c.hidden, "mm.0.weight reads {columns} values, expected {}", c.hidden);
                if self.weights.contains("mm.2.weight") {
                    let (rows, columns) = self.matrix_shape("mm.2.weight")?;
                    ensure!(columns == inner, "mm.2.weight reads {columns} values, expected {inner}");
                    rows
                } else {
                    inner
                }
            }
            Projector::Idefics3 => {
                let (rows, columns) = self.matrix_shape("mm.model.fc.weight")?;
                ensure!(columns == merged_width, "mm.model.fc.weight reads {columns} values, expected {merged_width}");
                rows
            }
            Projector::InternVl => {
                self.vector("mm.model.mlp.0.weight", merged_width)?;
                let (inner, columns) = self.matrix_shape("mm.model.mlp.1.weight")?;
                ensure!(
                    columns == merged_width,
                    "mm.model.mlp.1.weight reads {columns} values, expected {merged_width}"
                );
                let (rows, columns) = self.matrix_shape("mm.model.mlp.3.weight")?;
                ensure!(columns == inner, "mm.model.mlp.3.weight reads {columns} values, expected {inner}");
                rows
            }
        };
        Ok(output)
    }

    pub fn encode(&self, images: &[Vec<f32>]) -> Result<Vec<f32>> {
        let mut device = crate::engine::device::open();
        self.encode_with(images, &mut device)
    }

    pub fn encode_on_host(&self, images: &[Vec<f32>]) -> Result<Vec<f32>> {
        self.encode_with(images, &mut None)
    }

    fn encode_with(&self, images: &[Vec<f32>], device: &mut Option<DeviceModel>) -> Result<Vec<f32>> {
        let c = &self.config;
        let pixels = 3 * c.image_size * c.image_size;
        ensure!(images.iter().all(|image| image.len() == pixels), "every image must be {pixels} normalized values");
        let tokens = c.grid * c.grid + usize::from(c.class_token);
        let ff = (0..c.blocks_used)
            .map(|layer| self.ffn_names(layer).and_then(|(first, _)| self.matrix_shape(&first)).map(|shape| shape.0))
            .try_fold(c.hidden, |peak, value| value.map(|v| peak.max(v)))?;
        let per_image = tokens * ff.max(c.hidden * 4) * std::mem::size_of::<f32>() * 2;
        let chunk = (ACTIVATION_BUDGET_BYTES / per_image.max(1)).max(1);
        let mut out = Vec::with_capacity(images.len() * c.tokens_per_image * c.output_dim);
        for group in images.chunks(chunk) {
            out.extend(self.encode_group(group, device)?);
        }
        Ok(out)
    }

    fn encode_group(&self, images: &[Vec<f32>], device: &mut Option<DeviceModel>) -> Result<Vec<f32>> {
        let c = &self.config;
        let count = images.len();
        let width = c.hidden;
        let patches = c.grid * c.grid;
        let tokens = patches + usize::from(c.class_token);
        let area = c.patch_size * c.patch_size;
        let patch = Matrix::dense(self.tensor("v.patch_embd.weight")?.to_vec()?, width, 3 * area)?;
        let mut flattened = vec![0.0f32; count * patches * 3 * area];
        for (index, image) in images.iter().enumerate() {
            for y in 0..c.grid {
                for x in 0..c.grid {
                    let target = (index * patches + y * c.grid + x) * 3 * area;
                    for channel in 0..3 {
                        for ky in 0..c.patch_size {
                            let row = (y * c.patch_size + ky) * c.image_size;
                            let source = channel * c.image_size * c.image_size + row + x * c.patch_size;
                            let slot = target + (channel * c.patch_size + ky) * c.patch_size;
                            flattened[slot..slot + c.patch_size].copy_from_slice(&image[source..source + c.patch_size]);
                        }
                    }
                }
            }
        }
        let bias = self.optional_vector("v.patch_embd.bias", width)?;
        let embedded = patch.apply(&flattened, bias.as_deref())?;
        drop(flattened);
        let position = self.tensor("v.position_embd.weight")?.to_vec()?;
        let class = if c.class_token { Some(self.vector("v.class_embd", width)?) } else { None };
        let mut states = vec![0.0f32; count * tokens * width];
        for index in 0..count {
            let base = index * tokens;
            let offset = usize::from(c.class_token);
            if let Some(class) = &class {
                states[base * width..(base + 1) * width].copy_from_slice(class);
            }
            for p in 0..patches {
                let target = (base + offset + p) * width;
                states[target..target + width]
                    .copy_from_slice(&embedded[(index * patches + p) * width..(index * patches + p + 1) * width]);
            }
            for t in 0..tokens {
                for (value, add) in states[(base + t) * width..(base + t + 1) * width]
                    .iter_mut()
                    .zip(&position[t * width..(t + 1) * width])
                {
                    *value += add;
                }
            }
        }
        drop(embedded);
        if let (Some(weight), Some(bias)) =
            (self.optional_vector("v.pre_ln.weight", width)?, self.optional_vector("v.pre_ln.bias", width)?)
        {
            encoder::layer_norm(&mut states, width, &weight, &bias, c.epsilon);
        }
        for layer in 0..c.blocks_used {
            self.block(layer, &mut states, count, tokens, device)?;
        }
        if let (Some(weight), Some(bias)) =
            (self.optional_vector("v.post_ln.weight", width)?, self.optional_vector("v.post_ln.bias", width)?)
        {
            encoder::layer_norm(&mut states, width, &weight, &bias, c.epsilon);
        }
        let patch_states = if c.class_token {
            let mut kept = Vec::with_capacity(count * patches * width);
            for index in 0..count {
                let base = index * tokens + 1;
                kept.extend_from_slice(&states[base * width..(base + patches) * width]);
            }
            kept
        } else {
            states
        };
        self.project(patch_states, count, device)
    }

    fn linear(
        &self,
        name: &str,
        input: &[f32],
        bias_name: Option<&str>,
        device: &mut Option<DeviceModel>,
    ) -> Result<Vec<f32>> {
        let mut outputs = self.linears(&[(name, bias_name)], input, device)?;
        Ok(outputs.remove(0))
    }

    fn linears(
        &self,
        layers: &[(&str, Option<&str>)],
        input: &[f32],
        device: &mut Option<DeviceModel>,
    ) -> Result<Vec<Vec<f32>>> {
        let tensors = layers.iter().map(|(name, _)| self.tensor(name)).collect::<Result<Vec<_>>>()?;
        let biases = layers
            .iter()
            .zip(&tensors)
            .map(|((_, bias), tensor)| match bias {
                Some(bias) => self.optional_vector(bias, tensor.rows()),
                None => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let offloaded = match device.as_mut() {
            Some(unit) => encoder::project_on_device(unit, &tensors.iter().collect::<Vec<_>>(), input)?,
            None => None,
        };
        let mut outputs = match offloaded {
            Some(outputs) => outputs,
            None => {
                let mut outputs = Vec::with_capacity(tensors.len());
                for tensor in tensors {
                    outputs.push(Matrix::load(tensor)?.apply(input, None)?);
                }
                outputs
            }
        };
        for (output, bias) in outputs.iter_mut().zip(&biases) {
            if let Some(bias) = bias {
                encoder::add_rows(output, bias);
            }
        }
        Ok(outputs)
    }

    fn norm(&self, prefix: &str, states: &mut [f32], width: usize, epsilon: f32) -> Result<()> {
        let weight = self.vector(&format!("{prefix}.weight"), width)?;
        let bias = self.optional_vector(&format!("{prefix}.bias"), width)?.unwrap_or_else(|| vec![0.0; width]);
        encoder::layer_norm(states, width, &weight, &bias, epsilon);
        Ok(())
    }

    fn block(
        &self,
        layer: usize,
        states: &mut [f32],
        images: usize,
        tokens: usize,
        device: &mut Option<DeviceModel>,
    ) -> Result<()> {
        let c = &self.config;
        let width = c.hidden;
        let prefix = format!("v.blk.{layer}");
        let mut normed = states.to_vec();
        self.norm(&format!("{prefix}.ln1"), &mut normed, width, c.epsilon)?;
        let names = ["attn_q", "attn_k", "attn_v"]
            .map(|name| (format!("{prefix}.{name}.weight"), format!("{prefix}.{name}.bias")));
        let layers: Vec<(&str, Option<&str>)> =
            names.iter().map(|(weight, bias)| (weight.as_str(), Some(bias.as_str()))).collect();
        let mut projected = self.linears(&layers, &normed, device)?;
        drop(normed);
        let value = projected.pop().context("value projection is missing")?;
        let key = projected.pop().context("key projection is missing")?;
        let query = projected.pop().context("query projection is missing")?;
        let attended = encoder::attention(&query, &key, &value, images, tokens, c.heads, width / c.heads);
        drop((query, key, value));
        let output = self.linear(
            &format!("{prefix}.attn_out.weight"),
            &attended,
            Some(&format!("{prefix}.attn_out.bias")),
            device,
        )?;
        for (state, add) in states.iter_mut().zip(&output) {
            *state += add;
        }
        let mut normed = states.to_vec();
        self.norm(&format!("{prefix}.ln2"), &mut normed, width, c.epsilon)?;
        let (first, second) = self.ffn_names(layer)?;
        let mut hidden = self.linear(&first, &normed, Some(&first.replace(".weight", ".bias")), device)?;
        drop(normed);
        encoder::activate(&mut hidden, c.activation);
        let output = self.linear(&second, &hidden, Some(&second.replace(".weight", ".bias")), device)?;
        for (state, add) in states.iter_mut().zip(&output) {
            *state += add;
        }
        Ok(())
    }

    fn project(&self, states: Vec<f32>, images: usize, device: &mut Option<DeviceModel>) -> Result<Vec<f32>> {
        let c = &self.config;
        match c.projector {
            Projector::Mlp => {
                let mut hidden = self.linear("mm.0.weight", &states, Some("mm.0.bias"), device)?;
                drop(states);
                if !self.weights.contains("mm.2.weight") {
                    return Ok(hidden);
                }
                encoder::activate(&mut hidden, Activation::Gelu);
                self.linear("mm.2.weight", &hidden, Some("mm.2.bias"), device)
            }
            Projector::Idefics3 => {
                let merged = encoder::pixel_shuffle(&states, images, c.grid, c.hidden, c.merge)?;
                drop(states);
                self.linear("mm.model.fc.weight", &merged, None, device)
            }
            Projector::InternVl => {
                let mut merged = encoder::pixel_shuffle(&states, images, c.grid, c.hidden, c.merge)?;
                drop(states);
                let width = c.hidden * c.merge * c.merge;
                self.norm("mm.model.mlp.0", &mut merged, width, PROJECTOR_NORM_EPSILON)?;
                let mut hidden = self.linear("mm.model.mlp.1.weight", &merged, Some("mm.model.mlp.1.bias"), device)?;
                drop(merged);
                encoder::activate(&mut hidden, Activation::Gelu);
                self.linear("mm.model.mlp.3.weight", &hidden, Some("mm.model.mlp.3.bias"), device)
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EncodeReport {
    pub config: VisionConfig,
    pub images: usize,
    pub decode_seconds: f64,
    pub encode_seconds: f64,
    pub tokens: usize,
    pub embedding_rms: f32,
    pub frames_skipped_as_duplicates: usize,
}

#[derive(Subcommand, Debug)]
pub enum VisionCommand {
    Inspect {
        mmproj: PathBuf,
    },
    Encode {
        mmproj: PathBuf,
        media: Vec<PathBuf>,
        #[arg(long, default_value_t = 8)]
        frames: usize,
    },
}

#[cfg(feature = "native")]
pub fn handle(command: VisionCommand) -> Result<()> {
    match command {
        VisionCommand::Inspect { mmproj } => {
            let model = VisionModel::open(&mmproj)?;
            println!("{}", serde_json::to_string_pretty(&model.config)?);
        }
        VisionCommand::Encode { mmproj, media: paths, frames } => {
            let model = VisionModel::open(&mmproj)?;
            let started = Instant::now();
            let mut pixels = Vec::new();
            let mut skipped = 0;
            for path in &paths {
                let loaded = media::load(path, frames)?;
                skipped += loaded.skipped_duplicates;
                for frame in &loaded.frames {
                    pixels.push(media::preprocess(&frame.image, &model.config));
                }
            }
            let decode_seconds = started.elapsed().as_secs_f64();
            let started = Instant::now();
            let embeddings = model.encode(&pixels)?;
            let encode_seconds = started.elapsed().as_secs_f64();
            let rms = (embeddings.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
                / embeddings.len().max(1) as f64)
                .sqrt() as f32;
            let report = EncodeReport {
                images: pixels.len(),
                decode_seconds,
                encode_seconds,
                tokens: embeddings.len() / model.config.output_dim.max(1),
                embedding_rms: rms,
                frames_skipped_as_duplicates: skipped,
                config: model.config,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct MediaReport {
    pub images: usize,
    pub frames_skipped_as_duplicates: usize,
    pub vision_tokens: usize,
    pub decode_seconds: f64,
    pub encode_seconds: f64,
}

#[cfg(feature = "native")]
pub fn generate<F: FnMut(&str)>(
    model: &crate::engine::model::LoadedModel,
    vision: &VisionModel,
    prompt: &str,
    media_paths: &[PathBuf],
    frames: usize,
    options: &crate::engine::local::GenerateOptions,
    on_text: F,
) -> Result<(crate::engine::local::GenerateStats, MediaReport)> {
    use crate::engine::local::{MEDIA_MARK, chat_prompt, run_pieces};
    use rayon::prelude::*;
    let c = &vision.config;
    ensure!(
        c.output_dim == model.config.embedding,
        "the vision projector produces {}-wide embeddings but the language model expects {}; use the mmproj file made for this model",
        c.output_dim,
        model.config.embedding
    );
    ensure!(!media_paths.is_empty(), "no images or videos were given");
    let started = Instant::now();
    let mut frames_out = Vec::new();
    let mut labels: Vec<Option<String>> = Vec::new();
    let mut skipped = 0;
    for (index, path) in media_paths.iter().enumerate() {
        let loaded = media::load(path, frames)?;
        skipped += loaded.skipped_duplicates;
        let count = loaded.frames.len();
        for (position, frame) in loaded.frames.into_iter().enumerate() {
            let label = loaded.video.then(|| {
                let seconds = frame.timestamp_ms / 1000;
                format!(
                    "{}frame {} of {count} at {:02}:{:02}: ",
                    if media_paths.len() > 1 { format!("Video {} ", index + 1) } else { String::new() },
                    position + 1,
                    seconds / 60,
                    seconds % 60
                )
            });
            labels.push(label);
            frames_out.push(frame.image);
        }
    }
    let pixels: Vec<Vec<f32>> =
        crate::engine::pool::install(|| frames_out.par_iter().map(|image| media::preprocess(image, c)).collect());
    drop(frames_out);
    let decode_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let embeddings = vision.encode(&pixels)?;
    drop(pixels);
    let encode_seconds = started.elapsed().as_secs_f64();

    let user = format!("{}{prompt}", MEDIA_MARK.repeat(labels.len()));
    let text = if options.apply_template { chat_prompt(model, options.system.as_deref(), &user) } else { user };
    let pieces = pieces(model, c, &text, &embeddings, &labels);
    let report = MediaReport {
        images: labels.len(),
        frames_skipped_as_duplicates: skipped,
        vision_tokens: labels.len() * c.tokens_per_image,
        decode_seconds,
        encode_seconds,
    };
    drop(embeddings);
    let stats = run_pieces(model, pieces, options, on_text)?;
    Ok((stats, report))
}

pub fn pieces(
    model: &crate::engine::model::LoadedModel,
    c: &VisionConfig,
    text: &str,
    embeddings: &[f32],
    labels: &[Option<String>],
) -> Vec<crate::engine::local::Piece> {
    use crate::engine::local::{MEDIA_MARK, Piece};
    let width = c.output_dim;
    let (open, close) = match c.projector {
        Projector::Mlp => ("", "\n"),
        Projector::Idefics3 => ("<fake_token_around_image><global-img>", "<fake_token_around_image>"),
        Projector::InternVl => ("<img>", "</img>\n"),
    };
    let tokenizer = &model.tokenizer;
    let mut out = Vec::new();
    let mut segments = text.split(MEDIA_MARK);
    out.push(Piece::Tokens(tokenizer.encode(segments.next().unwrap_or(""), true)));
    for (index, segment) in segments.enumerate() {
        let mut before = labels.get(index).cloned().flatten().unwrap_or_default();
        before.push_str(open);
        if !before.is_empty() {
            out.push(Piece::Tokens(tokenizer.encode(&before, false)));
        }
        let rows = index * c.tokens_per_image..(index + 1) * c.tokens_per_image;
        out.push(Piece::Embeddings(embeddings[rows.start * width..rows.end * width].to_vec()));
        out.push(Piece::Tokens(tokenizer.encode(&format!("{close}{segment}"), false)));
    }
    out
}

pub fn projector_for(model_path: &Path, embedding: usize) -> Result<Option<VisionModel>> {
    let Some(directory) = model_path.parent() else { return Ok(None) };
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(directory)?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
            name.contains("mmproj") && name.ends_with(".gguf")
        })
        .collect();
    candidates.sort();
    let stem = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    candidates.sort_by_key(|path| {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        std::cmp::Reverse(name.chars().zip(stem.chars()).take_while(|(a, b)| a == b).count())
    });
    for candidate in candidates {
        if let Ok(vision) = VisionModel::open(&candidate)
            && vision.config.output_dim == embedding
        {
            return Ok(Some(vision));
        }
    }
    Ok(None)
}

#[cfg(feature = "native")]
pub fn run_local(
    path: &Path,
    projector: &Path,
    prompt: &str,
    media_paths: &[PathBuf],
    frames: usize,
    options: &crate::engine::local::GenerateOptions,
) -> Result<(crate::engine::local::GenerateStats, MediaReport)> {
    use std::io::Write;
    let model = crate::engine::model::LoadedModel::open(path)?;
    let vision = VisionModel::open(projector)?;
    eprintln!("{}", model.describe());
    let mut out = std::io::stdout().lock();
    let result = generate(&model, &vision, prompt, media_paths, frames, options, |chunk| {
        let _ = out.write_all(chunk.as_bytes());
        let _ = out.flush();
    })?;
    let _ = out.write_all(b"\n");
    Ok(result)
}
