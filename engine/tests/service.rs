//! Tests of the engine service: cache reuse, cancellation, and a helper model drafting without changing the greedy
//! answer.

use inference_engine::engine::local::{self, GenerateOptions, Turn};
use inference_engine::engine::model::LoadedModel;
use inference_engine::engine::sampler::SamplingParams;
use inference_engine::engine::service::{self, Message, Request, Settings};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn model_path() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    if path.exists() {
        Some(path)
    } else {
        eprintln!("skipped: {} is not present", path.display());
        None
    }
}

fn settings(max_tokens: usize) -> Settings {
    Settings {
        context: 1024,
        max_tokens,
        sampling: SamplingParams::greedy(),
        draft: 0,
        think: None,
        helper: None,
        mtp: false,
        preserve_thinking: false,
        think_budget: None,
    }
}

fn ask(path: &Path, messages: Vec<Message>, max_tokens: usize, cancel: Arc<AtomicBool>) -> (service::Outcome, String) {
    let streamed = Arc::new(Mutex::new(String::new()));
    let sink_target = streamed.clone();
    let request = Request {
        images: Vec::new(),
        model: path.to_path_buf(),
        system: "Answer briefly.".into(),
        messages,
        settings: settings(max_tokens),
        cancel,
        sink: Box::new(move |chunk| sink_target.lock().unwrap().push_str(chunk)),
    };
    let outcome = service::submit(request).unwrap().recv().unwrap().unwrap();
    let text = streamed.lock().unwrap().clone();
    (outcome, text)
}

fn fresh(model: &LoadedModel, messages: &[Message], max_tokens: usize) -> String {
    let turns: Vec<Turn<'_>> =
        messages.iter().map(|m| Turn { assistant: m.assistant, content: m.content.as_str() }).collect();
    let transcript = local::chat_transcript(model, Some("Answer briefly."), &turns);
    let options = GenerateOptions {
        max_tokens,
        context: 1024,
        sampling: SamplingParams::greedy(),
        system: None,
        apply_template: false,
        draft: 0,
        helper: None,
        mtp: false,
    };
    let mut text = String::new();
    local::generate(model, &transcript, &options, |chunk| text.push_str(chunk)).unwrap();
    text
}

#[test]
fn the_engine_service_reuses_the_cache_and_stops_when_cancelled() {
    let Some(path) = model_path() else { return };
    follow_up_reuses_the_cache_and_matches_a_fresh_run(&path);
    cancelled_request_stops_before_the_token_budget(&path);
}

fn follow_up_reuses_the_cache_and_matches_a_fresh_run(path: &Path) {
    let first = vec![Message { assistant: false, content: "Name three colors of the rainbow.".into() }];
    let (outcome, streamed) = ask(path, first.clone(), 24, Arc::new(AtomicBool::new(false)));
    assert_eq!(outcome.text, streamed);
    assert!(!outcome.text.is_empty());

    let mut second = first.clone();
    second.push(Message { assistant: true, content: outcome.text.clone() });
    second.push(Message { assistant: false, content: "Now name one more.".into() });
    let (follow_up, _) = ask(path, second.clone(), 16, Arc::new(AtomicBool::new(false)));
    assert!(
        follow_up.reused_tokens > outcome.prompt_tokens / 2,
        "reused {} of {} prompt tokens",
        follow_up.reused_tokens,
        follow_up.prompt_tokens
    );
    assert_eq!(follow_up.load_seconds, 0.0);

    let model = LoadedModel::open(path).unwrap();
    assert_eq!(outcome.text, fresh(&model, &first, 24));
    assert_eq!(follow_up.text, fresh(&model, &second, 16));
}

fn cancelled_request_stops_before_the_token_budget(path: &Path) {
    let cancel = Arc::new(AtomicBool::new(false));
    let trigger = cancel.clone();
    let count = Arc::new(Mutex::new(0usize));
    let seen = count.clone();
    let request = Request {
        images: Vec::new(),
        model: path.to_path_buf(),
        system: String::new(),
        messages: vec![Message { assistant: false, content: "Count from one to one hundred.".into() }],
        settings: settings(200),
        cancel,
        sink: Box::new(move |_| {
            let mut value = seen.lock().unwrap();
            *value += 1;
            if *value == 3 {
                trigger.store(true, Ordering::Relaxed);
            }
        }),
    };
    let outcome = service::submit(request).unwrap().recv().unwrap().unwrap();
    assert_eq!(outcome.stop_reason, "cancelled");
    assert!(outcome.generated_tokens < 10, "generated {} tokens after cancelling", outcome.generated_tokens);
}

#[test]
fn a_helper_model_drafts_without_changing_the_greedy_answer() {
    let Some(path) = model_path() else { return };
    let model = LoadedModel::open(&path).unwrap();
    let transcript = local::chat_prompt(&model, Some("Answer briefly."), "Count from one to twelve in words.");
    let run = |helper: Option<PathBuf>| {
        let options = GenerateOptions {
            max_tokens: 40,
            context: 1024,
            sampling: SamplingParams::greedy(),
            system: None,
            apply_template: false,
            draft: 4,
            helper,
            mtp: false,
        };
        let mut text = String::new();
        let stats = local::generate(&model, &transcript, &options, |chunk| text.push_str(chunk)).unwrap();
        (text, stats)
    };
    let (alone, _) = run(None);
    let (paired, stats) = run(Some(path.clone()));
    assert_eq!(alone, paired);
    assert!(stats.drafted_tokens > 0 && stats.accepted_tokens > 0, "{stats:?}");
}
