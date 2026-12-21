//! Vision encoder layers: dense projections, layer norm and activations, on the processor or the GPU.

use crate::engine::device::{self, DeviceModel};
use crate::engine::gguf::GgmlType;
use crate::engine::model::Tensor;
use crate::engine::{pool, quant};
use anyhow::{Result, ensure};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    QuickGelu,
    Silu,
}

pub enum Matrix<'a> {
    Dense { values: Vec<f32>, rows: usize, columns: usize },
    Quantized { tensor: Tensor<'a>, rows: usize, columns: usize },
}

impl<'a> Matrix<'a> {
    pub fn load(tensor: Tensor<'a>) -> Result<Self> {
        let columns = tensor.row_length();
        let rows = tensor.rows();
        ensure!(columns > 0 && rows > 0, "matrix has an empty shape");
        if matches!(tensor.kind, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
            let values = tensor.to_vec()?;
            return Ok(Self::Dense { values, rows, columns });
        }
        Ok(Self::Quantized { tensor, rows, columns })
    }

    pub fn dense(values: Vec<f32>, rows: usize, columns: usize) -> Result<Self> {
        ensure!(values.len() == rows * columns, "dense matrix has {} values for {rows}x{columns}", values.len());
        Ok(Self::Dense { values, rows, columns })
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Dense { rows, .. } | Self::Quantized { rows, .. } => *rows,
        }
    }

    pub fn columns(&self) -> usize {
        match self {
            Self::Dense { columns, .. } | Self::Quantized { columns, .. } => *columns,
        }
    }

    pub fn apply(&self, input: &[f32], bias: Option<&[f32]>) -> Result<Vec<f32>> {
        let columns = self.columns();
        let rows = self.rows();
        ensure!(
            input.len().is_multiple_of(columns),
            "input of {} values does not match a {columns}-wide matrix",
            input.len()
        );
        if let Some(bias) = bias {
            ensure!(bias.len() == rows, "bias has {} values for {rows} rows", bias.len());
        }
        let tokens = input.len() / columns;
        let mut out = vec![0.0f32; tokens * rows];
        pool::install(|| -> Result<()> {
            out.par_chunks_mut(rows).zip(input.par_chunks(columns)).try_for_each_init(
                quant::Activation::new,
                |activation, (slot, x)| -> Result<()> {
                    match self {
                        Self::Dense { values, .. } => {
                            for (row, target) in slot.iter_mut().enumerate() {
                                *target = dot(&values[row * columns..(row + 1) * columns], x);
                            }
                        }
                        Self::Quantized { tensor, .. } => {
                            activation.fill(x);
                            let stride = tensor.row_bytes()?;
                            for (row, target) in slot.iter_mut().enumerate() {
                                *target = quant::dot_quantized(
                                    tensor.kind,
                                    &tensor.bytes[row * stride..(row + 1) * stride],
                                    activation,
                                )?;
                            }
                        }
                    }
                    if let Some(bias) = bias {
                        for (target, offset) in slot.iter_mut().zip(bias) {
                            *target += offset;
                        }
                    }
                    Ok(())
                },
            )
        })?;
        Ok(out)
    }
}

pub fn project_on_device(
    device: &mut DeviceModel,
    tensors: &[&Tensor<'_>],
    input: &[f32],
) -> Result<Option<Vec<Vec<f32>>>> {
    let Some(first) = tensors.first() else { return Ok(Some(Vec::new())) };
    let columns = first.row_length();
    if columns == 0
        || !input.len().is_multiple_of(columns)
        || tensors.iter().any(|tensor| tensor.row_length() != columns || !device::usable(tensor))
    {
        return Ok(None);
    }
    device.plan(tensors)?;
    if tensors.iter().any(|tensor| device.resident_rows(tensor) < tensor.rows()) {
        return Ok(None);
    }
    let tokens = input.len() / columns;
    let mut outputs: Vec<Vec<f32>> = tensors.iter().map(|tensor| vec![0.0f32; tokens * tensor.rows()]).collect();
    let plan: Vec<(usize, &Tensor<'_>)> = tensors.iter().map(|tensor| (tensor.rows(), *tensor)).collect();
    let mut start = 0;
    while start < tokens {
        let count = (tokens - start).min(device::BATCH_TOKENS);
        if !device.launch_split_batch(&plan, &input[start * columns..(start + count) * columns], count)? {
            return Ok(None);
        }
        let mut slots: Vec<&mut [f32]> = outputs
            .iter_mut()
            .zip(tensors)
            .map(|(out, tensor)| &mut out[start * tensor.rows()..(start + count) * tensor.rows()])
            .collect();
        device.collect_split(&mut slots)?;
        start += count;
    }
    Ok(Some(outputs))
}

pub fn dot(left: &[f32], right: &[f32]) -> f32 {
    let length = left.len().min(right.len());
    let (left_chunks, left_rest) = left[..length].as_chunks::<8>();
    let (right_chunks, right_rest) = right[..length].as_chunks::<8>();
    let mut lanes = [0.0f32; 8];
    for (a, b) in left_chunks.iter().zip(right_chunks) {
        for lane in 0..8 {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    let mut sum: f32 = lanes.iter().sum();
    for (a, b) in left_rest.iter().zip(right_rest) {
        sum += a * b;
    }
    sum
}

pub fn add_rows(values: &mut [f32], bias: &[f32]) {
    pool::install(|| {
        values.par_chunks_mut(bias.len()).for_each(|row| {
            for (value, offset) in row.iter_mut().zip(bias) {
                *value += offset;
            }
        });
    });
}

pub fn layer_norm(states: &mut [f32], width: usize, weight: &[f32], bias: &[f32], epsilon: f32) {
    pool::install(|| {
        states.par_chunks_mut(width).for_each(|row| {
            let length = row.len() as f32;
            let mean = row.iter().sum::<f32>() / length;
            let variance = row.iter().map(|value| (value - mean) * (value - mean)).sum::<f32>() / length;
            let scale = 1.0 / (variance + epsilon).sqrt();
            for ((value, w), b) in row.iter_mut().zip(weight).zip(bias) {
                *value = (*value - mean) * scale * w + b;
            }
        });
    });
}

pub fn activate(values: &mut [f32], kind: Activation) {
    pool::install(|| {
        values.par_chunks_mut(4096).for_each(|chunk| {
            for value in chunk {
                *value = match kind {
                    Activation::Gelu => gelu(*value),
                    Activation::QuickGelu => *value / (1.0 + (-1.702 * *value).exp()),
                    Activation::Silu => *value / (1.0 + (-*value).exp()),
                };
            }
        });
    });
}

pub fn gelu(x: f32) -> f32 {
    if x <= -10.0 {
        return 0.0;
    }
    if x >= 10.0 {
        return x;
    }
    0.5 * x * (1.0 + erf(x as f64 * std::f64::consts::FRAC_1_SQRT_2) as f32)
}

pub fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.5 * x);
    let polynomial = -x * x - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    sign * (1.0 - t * polynomial.exp())
}

pub fn attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    images: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let width = heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; images * tokens * width];
    pool::install(|| {
        out.par_chunks_mut(width).enumerate().for_each_init(
            || vec![0.0f32; tokens],
            |scores, (flat, slot)| {
                let image = flat / tokens;
                let base = image * tokens;
                for head in 0..heads {
                    let offset = head * head_dim;
                    let q = &query[flat * width + offset..flat * width + offset + head_dim];
                    let mut peak = f32::NEG_INFINITY;
                    for (other, score) in scores.iter_mut().enumerate() {
                        let k = &key[(base + other) * width + offset..(base + other) * width + offset + head_dim];
                        *score = dot(q, k) * scale;
                        peak = peak.max(*score);
                    }
                    let mut total = 0.0f32;
                    for score in scores.iter_mut() {
                        *score = (*score - peak).exp();
                        total += *score;
                    }
                    let target = &mut slot[offset..offset + head_dim];
                    target.fill(0.0);
                    for (other, score) in scores.iter().enumerate() {
                        let weight = score / total;
                        let v = &value[(base + other) * width + offset..(base + other) * width + offset + head_dim];
                        for (t, v) in target.iter_mut().zip(v) {
                            *t += weight * v;
                        }
                    }
                }
            },
        );
    });
    out
}

pub fn pixel_shuffle(states: &[f32], images: usize, grid: usize, width: usize, factor: usize) -> Result<Vec<f32>> {
    ensure!(
        factor >= 1 && grid.is_multiple_of(factor),
        "patch grid {grid} is not divisible by the merge factor {factor}"
    );
    ensure!(
        states.len() == images * grid * grid * width,
        "patch states do not match {images} images of {grid}x{grid} patches"
    );
    let merged = grid / factor;
    let out_width = width * factor * factor;
    let mut out = vec![0.0f32; images * merged * merged * out_width];
    for image in 0..images {
        for y in 0..merged {
            for x in 0..merged {
                let target = (image * merged * merged + y * merged + x) * out_width;
                for i in 0..factor {
                    for j in 0..factor {
                        let source = (image * grid * grid + (y * factor + i) * grid + (x * factor + j)) * width;
                        let slot = target + (i * factor + j) * width;
                        out[slot..slot + width].copy_from_slice(&states[source..source + width]);
                    }
                }
            }
        }
    }
    Ok(out)
}
