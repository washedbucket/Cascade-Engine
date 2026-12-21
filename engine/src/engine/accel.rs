//! The GPU fast path of the generic graph. The native path runs Llama, Qwen and Gemma layouts as whole GPU programs;
//! every other architecture goes through `generic.rs`, whose layers mix attention variants, experts, recurrences and
//! state-space scans that no single GPU program covers. What they all share is that most of their time goes into
//! matrix products against the model's weights, so this module takes exactly those: each projection the generic
//! graph asks for runs on a CUDA or ROCm device when the build has one (with the native path's quantized GEMV and
//! GEMM kernels), else on any GPU wgpu reaches (Vulkan, Metal, DirectX 12, OpenGL ES), and on the processor when the
//! weight is not on the device. The results are the same products, summed in a different order.
//!
//! The device is lent to the generic graph for the length of one step (`with`), on the thread that runs the step;
//! products that run on other threads (inside parallel loops) stay on the processor. `CASCADE_GENERIC_GPU=off` keeps
//! the generic path on the processor.

use super::model::{LoadedModel, Tensor};
use anyhow::Result;
use std::cell::RefCell;

/// The most tokens one batched device product takes; longer prompts are split.
const DEVICE_BATCH: usize = 64;

pub enum Accelerator {
    /// A CUDA or ROCm device, with the weights placed by the same planner the native path uses.
    Device(Box<super::device::DeviceModel>),
    #[cfg(feature = "gpu")]
    Wgpu(Box<super::gpu::Projector>),
}

impl Accelerator {
    /// A GPU for `model`'s projections, or None when there is none, the user turned the GPU off, or nothing fits.
    pub fn open(model: &LoadedModel) -> Option<Self> {
        if super::resources::gpu_disabled()
            || ["CASCADE_GPU", "CASCADE_GENERIC_GPU"].iter().any(|k| std::env::var(k).is_ok_and(|v| v.trim() == "off"))
        {
            return None;
        }
        if let Some(mut device) = super::device::open() {
            let (dense, experts) = projections(model);
            // Dense weights first: every token uses them. Experts get what is left, a share of each.
            let placed = device.plan(&dense.iter().collect::<Vec<_>>()).unwrap_or(0.0);
            if placed >= 1.0 && !experts.is_empty() {
                let _ = device.plan(&experts.iter().collect::<Vec<_>>());
            }
            if placed > 0.0 {
                return Some(Self::Device(Box::new(device)));
            }
        }
        #[cfg(feature = "gpu")]
        if let Some(projector) = super::gpu::Projector::open() {
            return Some(Self::Wgpu(Box::new(projector)));
        }
        None
    }

    /// A GPU for weights that do not come from a `LoadedModel` (picture, video and sound models): nothing is placed
    /// ahead of time, each weight is uploaded the first time it is multiplied, while it fits.
    pub fn standalone() -> Option<Self> {
        if super::resources::gpu_disabled()
            || ["CASCADE_GPU", "CASCADE_GENERIC_GPU"].iter().any(|k| std::env::var(k).is_ok_and(|v| v.trim() == "off"))
        {
            return None;
        }
        if let Some(device) = super::device::open() {
            return Some(Self::Device(Box::new(device)));
        }
        #[cfg(feature = "gpu")]
        if let Some(projector) = super::gpu::Projector::open() {
            return Some(Self::Wgpu(Box::new(projector)));
        }
        None
    }

    pub fn name(&self) -> String {
        match self {
            Self::Device(device) => device.stats().name.clone(),
            #[cfg(feature = "gpu")]
            Self::Wgpu(projector) => projector.name().to_string(),
        }
    }

    /// Rows `first..first + count` of `weight` times each input in `xs` (one row per token), token-major. None hands
    /// the product back to the processor.
    pub fn apply(
        &mut self,
        weight: &Tensor<'_>,
        first: usize,
        count: usize,
        xs: &[&[f32]],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let tokens = xs.len();
        if tokens == 0 || count == 0 || xs.iter().any(|x| x.len() != weight.row_length()) {
            return Ok(None);
        }
        match self {
            Self::Device(device) => {
                if tokens == 1 {
                    let mut out = vec![0.0f32; count];
                    return Ok(device.project(&mut out, weight, xs[0], first)?.then(|| vec![out]));
                }
                // A weight not on the device yet goes up whole when it fits (the planner's share when it does not).
                if first == 0 && device.resident_rows(weight) == 0 {
                    let _ = device.plan(&[weight]);
                }
                // The batched kernels start at the weight's first row; a slice further in (one expert of a stacked
                // tensor) runs as one product per token instead.
                if first != 0 || device.resident_rows(weight) < count {
                    let mut rows = Vec::with_capacity(tokens);
                    for x in xs {
                        let mut out = vec![0.0f32; count];
                        if !device.project(&mut out, weight, x, first)? {
                            return Ok(None);
                        }
                        rows.push(out);
                    }
                    return Ok(Some(rows));
                }
                let mut rows = Vec::with_capacity(tokens);
                for chunk in xs.chunks(DEVICE_BATCH) {
                    let input: Vec<f32> = chunk.iter().flat_map(|x| x.iter().copied()).collect();
                    if !device.launch_split_batch(&[(count, weight)], &input, chunk.len())? {
                        return Ok(None);
                    }
                    let mut out = vec![0.0f32; count * chunk.len()];
                    device.collect_split(&mut [&mut out[..]])?;
                    rows.extend(out.chunks(count).map(<[f32]>::to_vec));
                }
                Ok(Some(rows))
            }
            #[cfg(feature = "gpu")]
            Self::Wgpu(projector) => {
                let input: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
                Ok(projector
                    .project(weight, first, count, &input, tokens)?
                    .map(|out| out.chunks(count).map(<[f32]>::to_vec).collect()))
            }
        }
    }
}

/// The weights the generic graph multiplies by, split into dense ones and stacked experts. Lookup tables (token,
/// position and per-layer embeddings), convolution kernels and vectors are left out: they are read, not multiplied.
fn projections(model: &LoadedModel) -> (Vec<Tensor<'_>>, Vec<Tensor<'_>>) {
    let tied = !model.weights.contains("output.weight");
    let lookups = [
        "position_embd",
        "per_layer_token_embd",
        "token_types",
        "conv1d",
        "ssm_conv",
        "rope_freqs",
        "_norm",
        "altup",
        "laurel_l",
    ];
    let mut names: Vec<&str> = model
        .weights
        .names()
        .filter(|n| {
            n.ends_with(".weight") && !lookups.iter().any(|l| n.contains(l)) && (*n != "token_embd.weight" || tied)
        })
        .collect();
    names.sort_unstable();
    let (mut dense, mut experts) = (Vec::new(), Vec::new());
    for name in names {
        let Ok(tensor) = model.weights.get(name) else { continue };
        if tensor.dimensions.len() < 2 || tensor.rows() < 64 || !tensor.row_length().is_multiple_of(32) {
            continue;
        }
        if name.contains("_exps") { experts.push(tensor) } else { dense.push(tensor) }
    }
    (dense, experts)
}

thread_local! {
    static LENT: RefCell<Option<Accelerator>> = const { RefCell::new(None) };
}

/// Lends `accelerator` to this thread while `work` runs and hands it back afterwards with the result.
pub fn with<R>(accelerator: Option<Accelerator>, work: impl FnOnce() -> R) -> (R, Option<Accelerator>) {
    let previous = LENT.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), accelerator));
    let result = work();
    let returned = LENT.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), previous));
    (result, returned)
}

/// Runs a product on the lent device, if this thread has one and the device takes it.
pub fn apply(weight: &Tensor<'_>, first: usize, count: usize, xs: &[&[f32]]) -> Result<Option<Vec<Vec<f32>>>> {
    // An importance-matrix run records every product's inputs on the processor path.
    if super::imatrix::active() {
        return Ok(None);
    }
    LENT.with(|slot| {
        // A product inside another one (none today) would find the slot borrowed and use the processor.
        let Ok(mut lent) = slot.try_borrow_mut() else { return Ok(None) };
        match lent.as_mut() {
            Some(accelerator) => accelerator.apply(weight, first, count, xs),
            None => Ok(None),
        }
    })
}
