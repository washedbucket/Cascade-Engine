//! Tests of tokenizers against reference token ids, and Gemma 4 thought channels read as think tags.

use inference_engine::engine::gguf::Gguf;
use inference_engine::engine::tokenizer::Tokenizer;
use std::path::PathBuf;

const SEPARATOR: &str = "\n__ggml_vocab_test__\n";

fn fixtures() -> Option<PathBuf> {
    let dir = std::env::var_os("CASCADE_VOCAB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target").join("vocab"));
    dir.is_dir().then_some(dir)
}

struct Outcome {
    name: String,
    passed: usize,
    total: usize,
    failure: Option<String>,
}

fn check(dir: &std::path::Path, name: &str) -> Outcome {
    let model = dir.join(format!("ggml-vocab-{name}.gguf"));
    let inputs = std::fs::read_to_string(model.with_extension("gguf.inp")).unwrap();
    let outputs = std::fs::read_to_string(model.with_extension("gguf.out")).unwrap();
    let mut texts: Vec<&str> = inputs.split(SEPARATOR).collect();
    if texts.last().is_some_and(|t| t.is_empty()) {
        texts.pop();
    }
    let expected: Vec<Vec<u32>> =
        outputs.lines().map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect()).collect();
    let mut outcome = Outcome { name: name.to_string(), passed: 0, total: texts.len(), failure: None };
    let tokenizer = match Gguf::parse(&std::fs::read(&model).unwrap()).and_then(|g| Tokenizer::from_gguf(&g)) {
        Ok(t) => t,
        Err(error) => {
            outcome.failure = Some(format!("unsupported: {error:#}"));
            return outcome;
        }
    };
    for (text, want) in texts.iter().zip(expected.iter()) {
        let got = tokenizer.encode(text, false);
        if &got == want {
            outcome.passed += 1;
        } else if outcome.failure.is_none() || std::env::var_os("CASCADE_VOCAB_VERBOSE").is_some() {
            let line = format!("{text:?}\n   want {want:?}\n   got  {got:?}");
            outcome.failure = Some(match outcome.failure.take() {
                Some(before) => format!("{before}\n {line}"),
                None => line,
            });
        }
    }
    outcome
}

const MUST_PASS: &[&str] = &[
    "command-r",
    "deepseek-coder",
    "deepseek-llm",
    "falcon",
    "gemma-4",
    "gpt-2",
    "llama-bpe",
    "llama-spm",
    "mpt",
    "phi-3",
    "qwen2",
    "qwen35",
    "refact",
    "starcoder",
];

#[test]
fn gemma4_thought_channels_read_as_think_tags() {
    let Some(dir) = fixtures() else { return };
    let model = Gguf::parse(&std::fs::read(dir.join("ggml-vocab-gemma-4.gguf")).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_gguf(&model).unwrap();
    assert!(tokenizer.adds_bos());
    let ids = tokenizer.encode("<|channel>thought\nWeigh both options.<channel|>Take the train.", false);
    assert_eq!(ids[0], tokenizer.token_id("<|channel>").unwrap());
    assert_eq!(tokenizer.decode(&ids), "<think>Weigh both options.</think>Take the train.");
    let turn = tokenizer.encode("<|turn>user\nMerhaba dünya<turn|>\n", true);
    assert_eq!(turn[0], tokenizer.bos().unwrap());
    assert_eq!(tokenizer.decode(&turn[2..turn.len() - 2]), "user\nMerhaba dünya");
}

#[test]
fn tokenizers_match_the_reference_token_ids() {
    let Some(dir) = fixtures() else {
        eprintln!("skipped: run scripts/fetch_vocab.sh to download the reference vocabularies");
        return;
    };
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_prefix("ggml-vocab-")?.strip_suffix(".gguf.inp").map(str::to_string))
        .collect();
    names.sort();
    let outcomes: Vec<Outcome> = names.iter().map(|n| check(&dir, n)).collect();
    for o in &outcomes {
        eprintln!("{:<16} {:>3}/{:<3} {}", o.name, o.passed, o.total, o.failure.as_deref().unwrap_or(""));
    }
    let broken: Vec<&str> = outcomes
        .iter()
        .filter(|o| MUST_PASS.contains(&o.name.as_str()) && o.passed != o.total)
        .map(|o| o.name.as_str())
        .collect();
    assert!(broken.is_empty(), "tokenizers that must match exactly do not: {broken:?}");
}
