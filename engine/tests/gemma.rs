//! Gemma 3 on the fast path: the CPU fast path must match the generic graph it replaces, and the GPU path (wgpu)
//! must predict the text as well as the CPU. Skips when `.cascade/models/gemma-3-1b-it-Q4_K_M.gguf` is missing; the
//! GPU half also skips without an adapter (`CASCADE_GPU_ALLOW_CPU=1` allows a software Vulkan driver).

use inference_engine::engine::forward::Runtime;
use inference_engine::engine::model::LoadedModel;
use std::path::Path;

#[allow(clippy::field_reassign_with_default)]
fn rows(model: &LoadedModel, ids: &[u32], gpu: bool) -> (bool, Vec<Vec<f32>>) {
    let mut settings = inference_engine::engine::resources::Resources::default();
    settings.gpu = gpu;
    inference_engine::engine::resources::apply(settings);
    let mut runtime = Runtime::new(model, 128).unwrap();
    let on_gpu = runtime.gpu_name().is_some();
    (on_gpu, ids.iter().map(|id| runtime.forward(*id).unwrap().to_vec()).collect())
}

fn lowest_cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let dot: f64 = x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
            let norm = |v: &[f32]| v.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
            dot / (norm(x) * norm(y))
        })
        .fold(1.0, f64::min)
}

fn perplexity(rows: &[Vec<f32>], next: &[u32]) -> f64 {
    let total: f64 = rows
        .iter()
        .zip(next)
        .map(|(row, n)| {
            let peak = row.iter().copied().fold(f32::MIN, f32::max) as f64;
            let sum: f64 = row.iter().map(|v| (f64::from(*v) - peak).exp()).sum();
            peak + sum.ln() - f64::from(row[*n as usize])
        })
        .sum();
    (total / rows.len() as f64).exp()
}

#[test]
fn gemma_runs_on_the_fast_path_and_matches_the_generic_graph() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/gemma-3-1b-it-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!("skipped: {} is not present", path.display());
        return;
    }
    let fast = LoadedModel::open(&path).unwrap();
    assert!(fast.recipe.is_none(), "Gemma 3 should load on the fast path");
    assert!(fast.config.variant.local_rope.is_some() && fast.config.variant.layers.iter().any(|l| l.window > 0));
    let text = "Rust is a systems programming language that runs blazingly fast, prevents segfaults and guarantees thread safety. It accomplishes these goals by being memory safe without using garbage collection.";
    let ids = fast.tokenizer.encode(text, true);
    let (_, cpu) = rows(&fast, &ids, false);

    unsafe { std::env::set_var("CASCADE_GEMMA_FAST", "off") };
    let generic_model = LoadedModel::open(&path).unwrap();
    unsafe { std::env::remove_var("CASCADE_GEMMA_FAST") };
    assert!(generic_model.recipe.is_some());
    let (_, generic) = rows(&generic_model, &ids, false);
    let agreement = lowest_cosine(&cpu, &generic);
    eprintln!("fast path against the generic graph: lowest cosine {agreement:.6}");
    assert!(agreement > 0.995, "the fast path drifted from the generic graph: {agreement}");

    let (on_gpu, gpu) = rows(&fast, &ids, true);
    if !on_gpu {
        eprintln!("skipped the GPU half: no adapter");
        return;
    }
    // The CPU rounds activations to 8 bits and the GPU keeps them in float, so their logits differ slightly; what
    // must hold is that the GPU predicts the text at least about as well.
    let (cpu_ppl, gpu_ppl) =
        (perplexity(&cpu[..ids.len() - 1], &ids[1..]), perplexity(&gpu[..ids.len() - 1], &ids[1..]));
    eprintln!("perplexity: CPU {cpu_ppl:.3}, GPU {gpu_ppl:.3}; lowest cosine {:.6}", lowest_cosine(&cpu, &gpu));
    assert!(gpu_ppl < cpu_ppl * 1.03, "the GPU predicts worse than the CPU: {gpu_ppl} against {cpu_ppl}");
}
