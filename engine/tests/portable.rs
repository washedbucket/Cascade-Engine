//! The same model must score the same text alike on every processor: run on a big-endian machine (s390x under qemu)
//! this catches byte-order mistakes in the GGUF reader and the kernels, and with `CASCADE_CPU=generic` it checks the
//! portable kernels that uncommon processors use against the SIMD ones. Skips when the test model is missing.

use inference_engine::engine::{local, model::LoadedModel};
use std::path::PathBuf;

const TEXT: &str = "The quick brown fox jumps over the lazy dog. Portable software runs on many kinds of machines.";

#[test]
fn perplexity_matches_the_reference_on_every_processor() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!("skipping: {} is missing", path.display());
        return;
    }
    let model = LoadedModel::open(&path).unwrap();
    let report = local::perplexity(&model, TEXT, 128).unwrap();
    eprintln!("{} perplexity {:.4} over {} tokens", std::env::consts::ARCH, report.perplexity, report.tokens);
    // Measured on x86_64 with AVX-512 VNNI. Each kernel family rounds activations to 8 bits a little differently, which
    // moves 19 tokens' perplexity by up to 10% (on 673 tokens the families agree within 1%); a byte-order or kernel
    // bug moves it by orders of magnitude.
    let reference = REFERENCE;
    assert!(
        (report.perplexity / reference - 1.0).abs() < 0.15,
        "perplexity {} is far from {reference}",
        report.perplexity
    );
}

const REFERENCE: f64 = 94.507;
