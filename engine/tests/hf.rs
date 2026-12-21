//! Hugging Face folders and tokenizer.json match the transformers and tokenizers reference outputs.

use inference_engine::engine::forward::Runtime;
use inference_engine::engine::model::LoadedModel;
use std::path::Path;

fn compare(dir: &Path) -> f32 {
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("reference.json")).unwrap()).unwrap();
    let ids: Vec<u32> = reference["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let expected: Vec<Vec<f32>> = reference["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
        .collect();
    let model = LoadedModel::open(dir).unwrap();
    let mut runtime = Runtime::new(&model, 64).unwrap();
    let mut worst = 0.0f32;
    for (position, id) in ids.iter().enumerate() {
        let logits = runtime.forward(*id).unwrap();
        for (a, b) in logits.iter().zip(&expected[position]) {
            worst = worst.max((a - b).abs());
        }
    }
    worst
}

#[test]
fn hugging_face_folders_match_transformers() {
    let Some(root) = std::env::var_os("CASCADE_HF_REFERENCE") else { return };
    for entry in std::fs::read_dir(root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("reference.json").is_file() {
            continue;
        }
        let worst = compare(&dir);
        eprintln!("{}: largest logit difference {worst}", dir.display());
        assert!(worst < 2e-3, "{} differs from transformers by {worst}", dir.display());
    }
}

#[test]
fn tokenizer_json_matches_hugging_face_tokenizers() {
    let Some(root) = std::env::var_os("CASCADE_HF_TOKENIZERS") else { return };
    for entry in std::fs::read_dir(root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("tokens.json").is_file() {
            continue;
        }
        let keys =
            inference_engine::engine::hf::tokenizer_keys(&dir, 0, dir.file_name().unwrap().to_str().unwrap()).unwrap();
        let gguf = inference_engine::engine::gguf::Gguf {
            version: 3,
            alignment: 32,
            metadata: keys.into_iter().collect(),
            tensors: Vec::new(),
            data_offset: 0,
            file_bytes: 0,
        };
        let tokenizer = inference_engine::engine::tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
        let cases: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("tokens.json")).unwrap()).unwrap();
        let mut failures = 0;
        for case in cases.as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let got = tokenizer.encode(text, false);
            // SentencePiece models whose Metaspace prepends only when the text does not already start with a space
            // differ here, as they do in llama.cpp; the engine always adds the prefix space.
            let metaspace_first = tokenizer.family() == inference_engine::engine::tokenizer::Family::SentencePiece
                && text.starts_with(' ');
            if got != want && !metaspace_first {
                failures += 1;
                eprintln!("{}: {text:?}\n  want {want:?}\n  got  {got:?}", dir.display());
            }
            if !text.contains("<|") {
                assert_eq!(tokenizer.decode(&got), text, "{} does not round-trip {text:?}", dir.display());
            }
        }
        assert_eq!(failures, 0, "{} tokenizes differently", dir.display());
    }
}
