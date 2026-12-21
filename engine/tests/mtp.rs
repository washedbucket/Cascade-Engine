//! Tests of multi-token prediction: drafting leaves greedy answers unchanged, and Preserve Thinking keeps earlier
//! reasoning in the prompt.

use inference_engine::engine::draft::Drafter;
use inference_engine::engine::forward::Runtime;
use inference_engine::engine::local;
use inference_engine::engine::model::LoadedModel;
use inference_engine::engine::sampler::{Sampler, SamplingParams};

mod common;
use common::tiny_mtp_model;

fn greedy(model: &LoadedModel, prompt: &[u32], mtp: bool) -> local::Decoded {
    let mut runtime = Runtime::new(model, 192).unwrap();
    let mut drafter = if mtp { Drafter::mtp(model, &mut runtime) } else { None };
    assert_eq!(drafter.is_some(), mtp, "the model's MTP head should load");
    runtime.prefill(&prompt[..prompt.len() - 1]).unwrap();
    let mut history = prompt.to_vec();
    let mut sampler = Sampler::new(SamplingParams::greedy());
    local::decode_with(model, &mut runtime, &mut sampler, &mut history, 60, 3, drafter.as_mut(), &|| false, &mut |_| {})
        .unwrap()
}

#[test]
fn mtp_head_drafts_and_greedy_answers_stay_exactly_the_same() {
    let dir = extras::tmp::tempdir().unwrap();
    let path = dir.path().join("tiny-mtp.gguf");
    tiny_mtp_model(&path);
    let model = LoadedModel::open(&path).unwrap();
    assert_eq!(
        model.recipe.as_ref().map(|r| (r.layers.len(), r.nextn)),
        Some((1, 1)),
        "the MTP block is not a layer of the model"
    );
    let prompt: Vec<u32> = vec![1, 5, 9, 14, 22, 31, 7, 18, 40, 12];
    let plain = greedy(&model, &prompt, false);
    let drafted = greedy(&model, &prompt, true);
    assert_eq!(drafted.generated, plain.generated, "MTP drafting changed the greedy answer");
    assert!(drafted.drafted > 0, "the MTP head never drafted");
    assert!(drafted.passes > 0);
    assert!(drafted.accepted <= drafted.drafted);
}

#[test]
fn preserve_thinking_keeps_earlier_reasoning_in_the_prompt() {
    let dir = extras::tmp::tempdir().unwrap();
    let path = dir.path().join("tiny-chat.gguf");
    tiny_mtp_model(&path);
    let model = LoadedModel::open(&path).unwrap();
    let turns = [
        local::Turn { assistant: false, content: "What is 2 + 2?" },
        local::Turn { assistant: true, content: "<think>Two and two make four.</think>\n\n4" },
        local::Turn { assistant: false, content: "And times 3?" },
    ];
    let dropped = local::chat_transcript_keeping(&model, None, &turns, Some(true), false);
    let kept = local::chat_transcript_keeping(&model, None, &turns, Some(true), true);
    assert!(!dropped.contains("Two and two make four") && dropped.contains("4"), "{dropped}");
    assert!(kept.contains("<think>Two and two make four.</think>"), "{kept}");
    assert_eq!(local::chat_transcript_with(&model, None, &turns, Some(true)), dropped);
}
