//! Tests of speculative decoding: prompt-repeat drafts, the draft budget, sampling the same distribution, and
//! verification with rollback.

use inference_engine::engine::draft::{Budget, propose};
use inference_engine::engine::sampler::{Judgement, Sampler, SamplingParams, softmax};
use std::path::Path;

#[test]
fn drafts_continue_the_most_recent_repeat_of_the_longest_suffix() {
    let history = [1, 2, 3, 9, 9, 1, 2, 3, 7, 8, 4, 1, 2, 3];
    assert_eq!(propose(&history, 2), vec![7, 8]);
    assert_eq!(propose(&history, 10), vec![7, 8, 4, 1, 2, 3]);
    assert!(propose(&history, 0).is_empty());
    assert!(propose(&[5, 6, 7, 8], 4).is_empty());
    assert!(propose(&[4, 4], 4).is_empty());
    assert_eq!(propose(&[4, 4, 4], 4), vec![4]);
    let longer = [9, 3, 1, 2, 6, 8, 1, 2, 7, 3, 1, 2];
    assert_eq!(propose(&longer, 1), vec![6]);
}

#[test]
fn draft_budget_grows_on_full_acceptance_and_halves_on_a_miss() {
    let mut budget = Budget::new(6);
    assert_eq!(budget.current(), 6);
    budget.record(6, 0);
    assert_eq!(budget.current(), 3);
    budget.record(3, 1);
    assert_eq!(budget.current(), 3);
    budget.record(3, 3);
    assert_eq!(budget.current(), 4);
    for _ in 0..4 {
        budget.record(1, 0);
    }
    assert_eq!(budget.current(), 1);
    for _ in 0..20 {
        budget.record(1, 1);
    }
    assert_eq!(budget.current(), 6);
}

fn empirical(params: SamplingParams, logits: &[f32], draft: u32, trials: usize) -> Vec<f64> {
    let mut sampler = Sampler::new(params);
    let mut counts = vec![0usize; logits.len()];
    for _ in 0..trials {
        let token = match sampler.judge(logits, &[], draft) {
            Judgement::Accept => draft,
            Judgement::Replace(token) => token,
        };
        counts[token as usize] += 1;
    }
    counts.iter().map(|count| *count as f64 / trials as f64).collect()
}

fn reference(params: SamplingParams, logits: &[f32], trials: usize) -> Vec<f64> {
    let mut sampler = Sampler::new(params);
    let mut counts = vec![0usize; logits.len()];
    for _ in 0..trials {
        counts[sampler.sample(logits, &[]) as usize] += 1;
    }
    counts.iter().map(|count| *count as f64 / trials as f64).collect()
}

#[test]
fn accepting_or_replacing_a_draft_samples_the_same_distribution_as_plain_sampling() {
    let logits = [2.0f32, 0.5, 1.5, -1.0, 0.0, 1.0];
    let trials = 200_000;
    let plain = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_window: 0,
        seed: 11,
        min_p: 0.0,
        presence_penalty: 0.0,
        ..Default::default()
    };
    let mut expected: Vec<f32> = logits.to_vec();
    softmax(&mut expected);
    for draft in [0u32, 3, 5] {
        let observed = empirical(SamplingParams { seed: 13 + draft as u64, ..plain.clone() }, &logits, draft, trials);
        for (seen, wanted) in observed.iter().zip(&expected) {
            assert!((seen - *wanted as f64).abs() < 0.006, "draft {draft}: {observed:?} against {expected:?}");
        }
    }
    let truncated = SamplingParams {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.9,
        repeat_penalty: 1.0,
        repeat_window: 0,
        seed: 17,
        min_p: 0.0,
        presence_penalty: 0.0,
        ..Default::default()
    };
    let baseline = reference(truncated.clone(), &logits, trials);
    for draft in [0u32, 2, 3] {
        let observed =
            empirical(SamplingParams { seed: 19 + draft as u64, ..truncated.clone() }, &logits, draft, trials);
        for (seen, wanted) in observed.iter().zip(&baseline) {
            assert!((seen - wanted).abs() < 0.006, "draft {draft}: {observed:?} against {baseline:?}");
        }
    }
}

#[test]
fn greedy_judgement_accepts_only_the_argmax() {
    let logits = [0.1f32, 3.0, 2.9, -4.0];
    let mut sampler = Sampler::new(SamplingParams::greedy());
    assert_eq!(sampler.judge(&logits, &[], 1), Judgement::Accept);
    assert_eq!(sampler.judge(&logits, &[], 2), Judgement::Replace(1));
    assert_eq!(sampler.sample(&logits, &[]), 1);
    let penalized = SamplingParams { repeat_penalty: 2.0, repeat_window: 8, ..SamplingParams::greedy() };
    let mut sampler = Sampler::new(penalized);
    assert_eq!(sampler.judge(&logits, &[1], 2), Judgement::Accept);
}

#[test]
fn verified_rows_match_one_token_steps_and_rollback_restores_the_cache() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!("skipped: {} is not present", path.display());
        return;
    }
    let model = inference_engine::engine::model::LoadedModel::open(&path).unwrap();
    let tokens = model.tokenizer.encode("fn add(left: u64, right: u64) -> u64 { left + right } fn add(left", true);
    let (prompt, tail) = tokens.split_at(tokens.len() - 5);
    let mut stepped = inference_engine::engine::forward::Runtime::new(&model, 128).unwrap();
    stepped.prefill(prompt).unwrap();
    let mut expected = Vec::new();
    for token in tail {
        expected.push(stepped.forward(*token).unwrap().to_vec());
    }

    let mut verified = inference_engine::engine::forward::Runtime::new(&model, 128).unwrap();
    verified.prefill(prompt).unwrap();
    let base = verified.position();
    verified.verify(tail).unwrap();
    assert_eq!(verified.position(), base + tail.len());
    for (index, wanted) in expected.iter().enumerate() {
        assert_eq!(verified.verified_logits(index).unwrap(), &wanted[..], "row {index}");
    }
    assert!(verified.verified_logits(tail.len()).is_err());

    verified.truncate(base + 2).unwrap();
    assert!(verified.truncate(base + 3).is_err());
    let replayed = verified.forward(tail[2]).unwrap().to_vec();
    assert_eq!(replayed, expected[2]);
}
