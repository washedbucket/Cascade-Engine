//! wgpu tests: the GPU path, every kernel, a split model and the compressed cache match the processor.

#![cfg(feature = "gpu")]
use inference_engine::engine::forward::Runtime;
use inference_engine::engine::model::LoadedModel;
use std::path::Path;

fn logits(model: &LoadedModel, ids: &[u32], gpu: bool) -> (Option<String>, Vec<Vec<f32>>) {
    let mut settings = inference_engine::engine::resources::Resources::default();
    settings.gpu = gpu;
    inference_engine::engine::resources::apply(settings);
    let mut runtime = Runtime::new(model, 64).unwrap();
    let name = runtime.gpu_name().map(str::to_string);
    let rows = ids.iter().map(|id| runtime.forward(*id).unwrap().to_vec()).collect();
    (name, rows)
}

/// Runs a model on the GPU and on the CPU and compares every position's logits. With no hardware GPU it uses a
/// software Vulkan driver when `CASCADE_GPU_ALLOW_CPU=1`; without any adapter it says so and passes.
#[test]
fn the_gpu_path_matches_the_cpu_path() {
    let path = std::env::var_os("CASCADE_GPU_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    });
    if !path.exists() {
        eprintln!("skipped: {} is not present", path.display());
        return;
    }
    let model = LoadedModel::open(&path).unwrap();
    let ids = model.tokenizer.encode("The quick brown fox jumps over the lazy dog because", true);
    let (name, gpu) = logits(&model, &ids, true);
    let Some(name) = name else {
        eprintln!("skipped: no GPU adapter is available");
        return;
    };
    let (none, cpu) = logits(&model, &ids, false);
    assert!(none.is_none());
    // The CPU rounds activations to 8 bits for quantized weights while the GPU keeps them in float, so for quantized
    // models the two agree closely but not exactly; float models must agree on every next token.
    let float = model
        .weights
        .names()
        .all(|n| model.weights.get(n).is_ok_and(|t| matches!(t.kind.name(), "F32" | "F16" | "BF16")));
    let mut worst = 0.0f32;
    let mut lowest = 1.0f64;
    for (g, c) in gpu.iter().zip(&cpu) {
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        if float {
            assert_eq!(argmax(g), argmax(c), "the GPU picks a different next token");
        }
        let dot: f64 = g.iter().zip(c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
        let norm = |v: &[f32]| v.iter().map(|a| f64::from(*a) * f64::from(*a)).sum::<f64>().sqrt();
        lowest = lowest.min(dot / (norm(g) * norm(c)));
        for (a, b) in g.iter().zip(c) {
            worst = worst.max((a - b).abs());
        }
    }
    eprintln!(
        "{name}: largest logit difference {worst}, lowest cosine similarity {lowest:.6} over {} positions",
        ids.len()
    );
    assert!(
        if float { worst < 0.05 } else { lowest > 0.995 },
        "GPU logits differ from the CPU: {worst}, cosine {lowest}"
    );
}

#[test]
fn every_kernel_matches_the_cpu_dot_product() {
    let path = std::env::var_os("CASCADE_GPU_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    });
    if !path.exists() {
        return;
    }
    let model = LoadedModel::open(&path).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<&str> = model.weights.names().collect();
    names.sort();
    for name in names {
        let tensor = model.weights.get(name).unwrap();
        if tensor.dimensions.len() < 2 || !seen.insert(tensor.kind.name()) && !name.starts_with("token_embd") {
            continue;
        }
        let x: Vec<f32> = (0..tensor.row_length()).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
        let Some(gpu) = inference_engine::engine::gpu::project(&tensor, &x).unwrap() else { return };
        let mut row = vec![0.0f32; tensor.row_length()];
        let mut worst = (0.0f32, 0usize);
        for (r, g) in gpu.iter().enumerate() {
            inference_engine::engine::quant::dequantize(tensor.kind, tensor.row(r).unwrap(), &mut row).unwrap();
            let want: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            if (g - want).abs() > worst.0 {
                worst = ((g - want).abs(), r);
            }
        }
        eprintln!(
            "{name} {}: {} rows, largest difference {} at row {}",
            tensor.kind.name(),
            gpu.len(),
            worst.0,
            worst.1
        );
        assert!(worst.0 < 1e-2, "{name} differs on the GPU");
    }
}

/// A model split between the GPU (the leading layers) and the CPU (the rest, streamed from RAM and the SSD) gives the
/// same logits as the CPU alone, and the streamer counts the device's layers out of its RAM plan.
#[test]
fn a_model_split_between_the_gpu_and_the_cpu_matches_the_cpu() {
    let path = std::env::var_os("CASCADE_GPU_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    });
    if !path.exists() {
        eprintln!("skipped: {} is not present", path.display());
        return;
    }
    let model = LoadedModel::open(&path).unwrap();
    let blocks = model.config.blocks;
    let half = (blocks / 2).max(1);
    if half >= blocks {
        eprintln!("skipped: the model has a single layer");
        return;
    }
    let ids = model.tokenizer.encode("The quick brown fox jumps over the lazy dog because", true);
    // SAFETY: the variable is only read when a runtime opens the GPU, in this test.
    unsafe { std::env::set_var("CASCADE_GPU_LAYERS", half.to_string()) };
    let mut settings = inference_engine::engine::resources::Resources::default();
    settings.gpu = true;
    settings.stream = Some(true);
    inference_engine::engine::resources::apply(settings);
    let mut runtime = Runtime::new(&model, 64).unwrap();
    unsafe { std::env::remove_var("CASCADE_GPU_LAYERS") };
    let Some(name) = runtime.gpu_name().map(str::to_string) else {
        eprintln!("skipped: no GPU adapter is available");
        return;
    };
    let split: Vec<Vec<f32>> = ids.iter().map(|id| runtime.forward(*id).unwrap().to_vec()).collect();
    if let Some(report) = runtime.stream_report() {
        assert_eq!(report.device_layers, half, "the streamer does not know which layers the GPU holds");
        assert!(report.device_bytes > 0);
    }
    drop(runtime);
    let (_, cpu) = logits(&model, &ids, false);
    let float = model
        .weights
        .names()
        .all(|n| model.weights.get(n).is_ok_and(|t| matches!(t.kind.name(), "F32" | "F16" | "BF16")));
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let mut lowest = 1.0f64;
    let mut same = 0;
    for (g, c) in split.iter().zip(&cpu) {
        if float {
            assert_eq!(argmax(g), argmax(c), "the split model picks a different next token");
        }
        same += usize::from(argmax(g) == argmax(c));
        let dot: f64 = g.iter().zip(c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
        let norm = |v: &[f32]| v.iter().map(|a| f64::from(*a) * f64::from(*a)).sum::<f64>().sqrt();
        lowest = lowest.min(dot / (norm(g) * norm(c)));
    }
    eprintln!(
        "{name}: {half} of {blocks} layers on the GPU, lowest cosine similarity {lowest:.6}, same next token at {same} of {} positions",
        ids.len()
    );
    // As above, quantized weights see 8-bit activations on the CPU and float ones on the GPU, so they agree closely
    // rather than exactly.
    assert!(lowest > if float { 0.9999 } else { 0.99 }, "split logits differ from the CPU: cosine {lowest}");
    assert!(
        same * 10 >= ids.len() * 8,
        "the split model picks other tokens at {} of {} positions",
        ids.len() - same,
        ids.len()
    );
}

/// The compressed cache on the GPU: a prompt long enough to push rows out of the half-precision window must give
/// nearly the logits of the half-precision cache, and a cache cut back and refilled must not read rows written after
/// the cut.
#[test]
fn the_compressed_gpu_cache_stays_close_to_half_precision() {
    let path = std::env::var_os("CASCADE_GPU_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    });
    if !path.exists() {
        return;
    }
    let model = LoadedModel::open(&path).unwrap();
    let text = "Cascade keeps the first rows of the attention cache exact and packs the older ones. ".repeat(12);
    let ids = model.tokenizer.encode(&text, true);
    assert!(ids.len() > 160, "{} tokens", ids.len());
    let run = |bits: u8, ids: &[u32]| -> Option<Vec<f32>> {
        let mut settings = inference_engine::engine::resources::Resources::default();
        settings.kv_bits = bits;
        inference_engine::engine::resources::apply(settings);
        let mut runtime = Runtime::new(&model, 512).unwrap();
        runtime.gpu_name()?;
        let mut last = Vec::new();
        for id in ids {
            last = runtime.forward(*id).unwrap().to_vec();
        }
        Some(last)
    };
    let cosine = |a: &[f32], b: &[f32]| {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
        let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
        dot / (norm(a) * norm(b))
    };
    let Some(half) = run(16, &ids) else {
        eprintln!("skipped: no GPU adapter is available");
        return;
    };
    for bits in [8, 4] {
        let packed = run(bits, &ids).unwrap();
        let similarity = cosine(&half, &packed);
        eprintln!("{bits}-bit cache: cosine {similarity:.6} against half precision over {} tokens", ids.len());
        assert!(similarity > if bits == 8 { 0.9995 } else { 0.995 }, "{bits}-bit: {similarity}");
    }

    // Cut back past rows the window had already reused, then continue: rows written after the cut must not be read.
    let cut = ids.len() - 40;
    let mut settings = inference_engine::engine::resources::Resources::default();
    settings.kv_bits = 4;
    inference_engine::engine::resources::apply(settings);
    let mut runtime = Runtime::new(&model, 512).unwrap();
    for id in &ids {
        runtime.forward(*id).unwrap();
    }
    runtime.truncate(cut).unwrap();
    let resumed = runtime.forward(ids[cut]).unwrap().to_vec();
    let fresh = run(4, &ids[..=cut]).unwrap();
    let similarity = cosine(&resumed, &fresh);
    eprintln!("after a cut: cosine {similarity:.6}");
    assert!(similarity > 0.995, "after a cut: {similarity}");
}

/// Every format the GPU kernels read, on rows quantized here (no model needed): the GPU's products match the CPU's
/// dequantized rows. Covers the formats a model file may not contain, such as NVFP4, MXFP4, FP8 and the ternary ones.
#[test]
fn every_format_kernel_matches_the_cpu_on_synthetic_rows() {
    use inference_engine::engine::gguf::GgmlType;
    use inference_engine::engine::model::Tensor;
    let (rows, cols) = (24usize, 512usize);
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 7919) % 1013) as f32 / 506.0 - 1.0) * (1.0 + (i / cols) as f32 * 0.1))
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 97) as f32 / 48.0) - 1.0).collect();
    let kinds = [
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Tq1_0,
        GgmlType::Tq2_0,
        GgmlType::Mxfp4,
        GgmlType::Nvfp4,
        GgmlType::Q1_0,
        GgmlType::Q2_0,
        GgmlType::F8E4m3,
        GgmlType::Bf16,
    ];
    for kind in kinds {
        assert!(inference_engine::engine::gpu_shaders::supported(kind), "{} has no GPU kernel", kind.name());
        let bytes = inference_engine::engine::quantize::quantize(kind, &values, cols, None).unwrap();
        let tensor = Tensor { kind, dimensions: vec![cols as u64, rows as u64], bytes: &bytes, scale: 1.0 };
        let Some(gpu) = inference_engine::engine::gpu::project(&tensor, &x).unwrap() else {
            eprintln!("skipped: no GPU adapter is available");
            return;
        };
        let mut row = vec![0.0f32; cols];
        let mut worst = 0.0f32;
        for (r, g) in gpu.iter().enumerate() {
            inference_engine::engine::quant::dequantize(kind, tensor.row(r).unwrap(), &mut row).unwrap();
            let want: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            worst = worst.max((g - want).abs() / want.abs().max(1.0));
        }
        eprintln!("{}: largest relative difference {worst}", kind.name());
        assert!(worst < 1e-3, "{} differs on the GPU", kind.name());
    }
}
