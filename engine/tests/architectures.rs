//! Every architecture against llama.cpp. `CASCADE_ARCH_FIXTURES` names a folder of the random models llama.cpp's
//! `test-llama-archs -o` saves, each `<arch>-<dense|moe>.gguf` with a `.gguf.json` of its token ids and llama.cpp's
//! logits for them (`scripts/arch_fixtures.sh` builds them). The test runs each one through the engine token by token and
//! compares with the normalized mean squared error, as llama.cpp's own backend test does (1e-4).
//! `CASCADE_ARCH_FILTER` keeps only names containing it.

use inference_engine::engine::forward::Runtime;
use inference_engine::engine::model::LoadedModel;
use std::path::Path;

/// mse(a, b) / mse(a, 0)
fn nmse(a: &[f32], b: &[f32]) -> f64 {
    let (mut diff, mut base) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        diff += f64::from(x - y) * f64::from(x - y);
        base += f64::from(*x) * f64::from(*x);
    }
    diff / base.max(f64::MIN_POSITIVE)
}

fn run(path: &Path) -> Result<f64, String> {
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.with_extension("gguf.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let ids: Vec<u32> =
        reference["ids"].as_array().ok_or("no ids")?.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect();
    let expected: Vec<f32> = reference["logits"]
        .as_array()
        .ok_or("no logits")?
        .iter()
        .flat_map(|r| r.as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(f64::NAN) as f32))
        .collect();
    let model = LoadedModel::open(path).map_err(|e| format!("{e:#}"))?;
    let mut runtime = Runtime::new(&model, 64).map_err(|e| format!("{e:#}"))?;
    let mut got = Vec::with_capacity(expected.len());
    if model.recipe.as_ref().is_some_and(|r| r.bidirectional) {
        // Diffusion models see the whole sequence at once, as llama.cpp decodes it in one batch.
        runtime.verify(&ids).map_err(|e| format!("{e:#}"))?;
        for index in 0..ids.len() {
            got.extend_from_slice(runtime.verified_logits(index).map_err(|e| format!("{e:#}"))?);
        }
    } else {
        for id in &ids {
            got.extend_from_slice(runtime.forward(*id).map_err(|e| format!("{e:#}"))?);
        }
    }
    if got.len() != expected.len() {
        return Err(format!("{} logits, llama.cpp has {}", got.len(), expected.len()));
    }
    if std::env::var_os("CASCADE_ARCH_VERBOSE").is_some() {
        let vocab = got.len() / ids.len().max(1);
        for (i, (a, b)) in expected.chunks(vocab).zip(got.chunks(vocab)).enumerate() {
            eprintln!("  position {i}: nmse {:.2e}  llama.cpp {:?}  cascade {:?}", nmse(a, b), &a[..3], &b[..3]);
        }
    }
    if got.iter().any(|v| !v.is_finite()) {
        return Err("non-finite logits".into());
    }
    Ok(nmse(&expected, &got))
}

#[test]
fn every_architecture_matches_llama_cpp() {
    let Some(root) = std::env::var_os("CASCADE_ARCH_FIXTURES") else { return };
    let filter = std::env::var("CASCADE_ARCH_FILTER").unwrap_or_default();
    let mut paths: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "gguf") && p.with_extension("gguf.json").is_file())
        .collect();
    paths.sort();
    let mut failures = Vec::new();
    for path in paths {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        if !name.contains(&filter) {
            continue;
        }
        let outcome = std::panic::catch_unwind(|| run(&path)).unwrap_or_else(|e| {
            Err(format!(
                "panicked: {}",
                e.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default()
            ))
        });
        match outcome {
            Ok(error) if error <= 1e-4 => eprintln!("ok    {name:<28} nmse {error:.2e}"),
            Ok(error) => {
                eprintln!("FAIL  {name:<28} nmse {error:.2e}");
                failures.push(name);
            }
            Err(error) => {
                eprintln!("ERROR {name:<28} {}", error.lines().next().unwrap_or(""));
                failures.push(name);
            }
        }
    }
    assert!(failures.is_empty(), "{} architectures differ from llama.cpp: {}", failures.len(), failures.join(", "));
}
