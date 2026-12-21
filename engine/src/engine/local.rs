//! Local generation: options, chat prompts and transcripts with each model's thinking style, and the generate loop the
//! service and the command line use.

use super::draft;
use super::forward::Runtime;
use super::model::LoadedModel;
use super::sampler::{Judgement, Sampler, SamplingParams, log_softmax_at};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub context: usize,
    pub sampling: SamplingParams,
    pub system: Option<String>,
    pub apply_template: bool,
    pub draft: usize,
    /// A smaller model of the same family that drafts tokens for this one to check.
    pub helper: Option<std::path::PathBuf>,
    /// Let the model's own multi-token prediction head draft tokens when it has one and no helper is set.
    pub mtp: bool,
}

pub const DEFAULT_DRAFT: usize = 4;

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            context: 4096,
            sampling: SamplingParams::default(),
            system: None,
            apply_template: true,
            draft: DEFAULT_DRAFT,
            helper: None,
            mtp: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub prefill_tokens_per_second: f64,
    pub decode_tokens_per_second: f64,
    pub context_used: usize,
    pub kv_cache_bytes: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub verify_passes: usize,
    pub stop_reason: String,
}

pub fn chat_prompt(model: &LoadedModel, system: Option<&str>, user: &str) -> String {
    chat_transcript(model, system, &[Turn { assistant: false, content: user }])
}

#[derive(Debug, Clone, Copy)]
pub struct Turn<'a> {
    pub assistant: bool,
    pub content: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingStyle {
    Tags,
    Channel,
    Harmony,
    Instructed,
}

pub fn thinking_style(model: &LoadedModel) -> ThinkingStyle {
    let tokenizer = &model.tokenizer;
    if tokenizer.token_id("<|channel>").is_some()
        && tokenizer.token_id("<channel|>").is_some()
        && tokenizer.token_id("<|turn>").is_some()
    {
        ThinkingStyle::Channel
    } else if tokenizer.harmony() {
        ThinkingStyle::Harmony
    } else if tokenizer.token_id("<think>").is_some() && tokenizer.token_id("</think>").is_some() {
        ThinkingStyle::Tags
    } else {
        ThinkingStyle::Instructed
    }
}

fn without_thinking(text: &str) -> &str {
    match text.find("</think>") {
        Some(end) if text.trim_start().starts_with("<think>") => text[end + "</think>".len()..].trim_start(),
        _ => text,
    }
}

pub fn chat_transcript(model: &LoadedModel, system: Option<&str>, turns: &[Turn<'_>]) -> String {
    chat_transcript_with(model, system, turns, None)
}

/// Earlier answers' reasoning, kept or left out of the prompt.
fn past(text: &str, keep_thinking: bool) -> &str {
    if keep_thinking { text } else { without_thinking(text) }
}

pub fn chat_transcript_with(
    model: &LoadedModel,
    system: Option<&str>,
    turns: &[Turn<'_>],
    think: Option<bool>,
) -> String {
    chat_transcript_keeping(model, system, turns, think, false)
}

/// `chat_transcript_with`, keeping the reasoning of earlier answers when `keep_thinking` is set (Preserve Thinking):
/// the model sees how it got to what it said before, and the prompt stays a prefix of what it generated, so its cache
/// is reused instead of read again.
pub fn chat_transcript_keeping(
    model: &LoadedModel,
    system: Option<&str>,
    turns: &[Turn<'_>],
    think: Option<bool>,
    keep_thinking: bool,
) -> String {
    let tokenizer = &model.tokenizer;
    let system = system.filter(|value| !value.trim().is_empty());
    let mut prompt = String::new();
    if thinking_style(model) == ThinkingStyle::Channel {
        let thinking = think == Some(true);
        if thinking || system.is_some() {
            prompt.push_str("<|turn>system\n");
            if thinking {
                prompt.push_str("<|think|>");
            }
            prompt.push_str(system.unwrap_or("").trim());
            prompt.push_str("<turn|>\n");
        }
        for turn in turns {
            prompt.push_str(if turn.assistant { "<|turn>model\n" } else { "<|turn>user\n" });
            prompt.push_str(if turn.assistant {
                past(turn.content, keep_thinking).trim()
            } else {
                turn.content.trim()
            });
            prompt.push_str("<turn|>\n");
        }
        prompt.push_str("<|turn>model\n");
        if !thinking {
            prompt.push_str("<|channel>thought\n<channel|>");
        }
        return prompt;
    }
    if let Some(template) = model
        .chat_template
        .filter(|t| *t != super::chat::Template::Smolvlm || tokenizer.token_id("<end_of_utterance>").is_none())
    {
        let mut chat: Vec<super::chat::Message<'_>> = Vec::with_capacity(turns.len() + 1);
        if let Some(system) = system {
            chat.push(super::chat::Message { role: "system", content: system });
        }
        for turn in turns {
            chat.push(super::chat::Message {
                role: if turn.assistant { "assistant" } else { "user" },
                content: if turn.assistant { past(turn.content, keep_thinking) } else { turn.content },
            });
        }
        return super::chat::apply(template, &chat, true);
    }
    if tokenizer.token_id("<start_of_turn>").is_some() && tokenizer.token_id("<end_of_turn>").is_some() {
        for (index, turn) in turns.iter().enumerate() {
            prompt.push_str(if turn.assistant { "<start_of_turn>model\n" } else { "<start_of_turn>user\n" });
            if index == 0
                && !turn.assistant
                && let Some(system) = system
            {
                prompt.push_str(system.trim());
                prompt.push_str("\n\n");
            }
            prompt.push_str(if turn.assistant {
                past(turn.content, keep_thinking).trim()
            } else {
                turn.content.trim()
            });
            prompt.push_str("<end_of_turn>\n");
        }
        prompt.push_str("<start_of_turn>model\n");
        return prompt;
    }
    if tokenizer.token_id("<end_of_utterance>").is_some() {
        prompt.push_str("<|im_start|>");
        if let Some(system) = system {
            prompt.push_str("System: ");
            prompt.push_str(system);
            prompt.push_str("<end_of_utterance>\n");
        }
        for turn in turns {
            if turn.assistant {
                prompt.push_str("Assistant: ");
            } else {
                prompt.push_str(if turn.content.starts_with(MEDIA_MARK) { "User:" } else { "User: " });
            }
            prompt.push_str(turn.content);
            prompt.push_str("<end_of_utterance>\n");
        }
        prompt.push_str("Assistant:");
        return prompt;
    }
    if tokenizer.token_id("<|start_header_id|>").is_some() {
        if let Some(system) = system {
            prompt.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            prompt.push_str(system);
            prompt.push_str("<|eot_id|>");
        }
        for turn in turns {
            prompt.push_str(if turn.assistant {
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            } else {
                "<|start_header_id|>user<|end_header_id|>\n\n"
            });
            prompt.push_str(turn.content);
            prompt.push_str("<|eot_id|>");
        }
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        return prompt;
    }
    if tokenizer.token_id("<|im_start|>").is_some() {
        if let Some(system) = system {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(system);
            prompt.push_str("<|im_end|>\n");
        }
        for turn in turns {
            prompt.push_str(if turn.assistant { "<|im_start|>assistant\n" } else { "<|im_start|>user\n" });
            prompt.push_str(turn.content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
        return prompt;
    }
    if turns.len() == 1 && system.is_none() && !turns[0].assistant {
        return turns[0].content.to_string();
    }
    if let Some(system) = system {
        prompt.push_str(system);
        prompt.push_str("\n\n");
    }
    for turn in turns {
        prompt.push_str(if turn.assistant { "Assistant: " } else { "User: " });
        prompt.push_str(turn.content);
        prompt.push('\n');
    }
    prompt.push_str("Assistant:");
    prompt
}

fn stop_tokens(model: &LoadedModel) -> Vec<u32> {
    let tokenizer = &model.tokenizer;
    let mut stops = Vec::new();
    if let Some(eos) = tokenizer.eos() {
        stops.push(eos);
    }
    let harmony = tokenizer.token_id("<|return|>").is_some();
    for name in super::chat::END_MARKERS.iter().copied().chain((!harmony).then_some("<|end|>")) {
        if let Some(id) = tokenizer.token_id(name)
            && !stops.contains(&id)
        {
            stops.push(id);
        }
    }
    stops
}

pub const NUMERIC_FAULT: &str = "the model produced invalid numbers, so the answer was stopped and the engine state was reset; a different quantization or a smaller context may help";

pub const MEDIA_MARK: &str = "\u{1}cascade-media\u{1}";

pub enum Piece {
    Tokens(Vec<u32>),
    Embeddings(Vec<f32>),
}

pub fn generate<F: FnMut(&str)>(
    model: &LoadedModel,
    prompt: &str,
    options: &GenerateOptions,
    on_text: F,
) -> Result<GenerateStats> {
    let text =
        if options.apply_template { chat_prompt(model, options.system.as_deref(), prompt) } else { prompt.to_string() };
    let tokens = model.tokenizer.encode(&text, true);
    ensure!(!tokens.is_empty(), "prompt produced no tokens");
    run_pieces(model, vec![Piece::Tokens(tokens)], options, on_text)
}

pub fn run_pieces<F: FnMut(&str)>(
    model: &LoadedModel,
    mut pieces: Vec<Piece>,
    options: &GenerateOptions,
    mut on_text: F,
) -> Result<GenerateStats> {
    let width = model.config.embedding;
    let positions: usize = pieces
        .iter()
        .map(|piece| match piece {
            Piece::Tokens(tokens) => tokens.len(),
            Piece::Embeddings(rows) => rows.len() / width,
        })
        .sum();
    let Some(Piece::Tokens(tail)) = pieces.last_mut() else { anyhow::bail!("a prompt must end with text tokens") };
    let next = tail.pop().ok_or_else(|| anyhow::anyhow!("prompt produced no tokens"))?;
    let context = options.context.min(model.context_limit()).max(positions + 1);
    let mut runtime = Runtime::new(model, context)?;
    ensure!(
        positions < runtime.context(),
        "prompt of {positions} positions does not fit in a context of {}",
        runtime.context()
    );

    let mut sampler = Sampler::new(options.sampling.clone());
    let mut history: Vec<u32> = pieces
        .iter()
        .filter_map(|piece| match piece {
            Piece::Tokens(tokens) => Some(tokens.as_slice()),
            Piece::Embeddings(_) => None,
        })
        .flatten()
        .copied()
        .collect();
    history.push(next);

    // Diffusion language models do not decode left to right: the whole answer is filled in over a number of steps.
    if let Some(spec) = model.recipe.as_ref().and_then(|r| r.diffusion.clone())
        && pieces.iter().all(|p| matches!(p, Piece::Tokens(_)))
    {
        let params = super::diffusion::Params::for_model(
            &spec,
            options.max_tokens.min(context - positions).max(1),
            &options.sampling,
        );
        let started = Instant::now();
        let answer = super::diffusion::generate(model, &mut runtime, &history, &params, &mut |_, _, _| true)?;
        let stops = stop_tokens(model);
        let end = answer.iter().position(|t| stops.contains(t) || *t == spec.mask).unwrap_or(answer.len());
        on_text(&model.tokenizer.decode(&answer[..end]));
        let seconds = started.elapsed().as_secs_f64();
        return Ok(GenerateStats {
            prompt_tokens: positions,
            generated_tokens: end,
            prefill_seconds: 0.0,
            decode_seconds: seconds,
            prefill_tokens_per_second: 0.0,
            decode_tokens_per_second: if seconds > 0.0 { end as f64 / seconds } else { 0.0 },
            context_used: positions + params.length,
            kv_cache_bytes: runtime.cache_bytes(),
            drafted_tokens: 0,
            accepted_tokens: 0,
            verify_passes: params.steps,
            stop_reason: if end < answer.len() { "stop".into() } else { "length".into() },
        });
    }

    let helper_model = match &options.helper {
        Some(path) if options.draft > 0 => Some(LoadedModel::open(path)?),
        _ => None,
    };
    // A helper model drafts when one is set; otherwise the model's own MTP head does, if its file has one. The head
    // reads the prompt's hidden states, so it is set up before the prefill.
    let mut helper = match &helper_model {
        Some(small) => Some(draft::Drafter::Model(draft::Helper::new(model, small, context)?)),
        None if options.mtp && options.draft > 0 => draft::Drafter::mtp(model, &mut runtime),
        None => None,
    };
    let prefill_start = Instant::now();
    for piece in &pieces {
        match piece {
            Piece::Tokens(tokens) if !tokens.is_empty() => runtime.prefill(tokens)?,
            Piece::Tokens(_) => {}
            Piece::Embeddings(rows) => runtime.prefill_embeddings(rows)?,
        }
    }
    let prefill_seconds = prefill_start.elapsed().as_secs_f64();

    let decoded = decode_with(
        model,
        &mut runtime,
        &mut sampler,
        &mut history,
        options.max_tokens,
        options.draft,
        helper.as_mut(),
        &|| false,
        &mut on_text,
    )?;

    Ok(GenerateStats {
        prompt_tokens: positions,
        generated_tokens: decoded.generated.len(),
        prefill_seconds,
        decode_seconds: decoded.seconds,
        prefill_tokens_per_second: if prefill_seconds > 0.0 {
            (positions.saturating_sub(1)) as f64 / prefill_seconds
        } else {
            0.0
        },
        decode_tokens_per_second: if decoded.seconds > 0.0 {
            decoded.generated.len() as f64 / decoded.seconds
        } else {
            0.0
        },
        context_used: runtime.position(),
        kv_cache_bytes: runtime.cache_bytes(),
        drafted_tokens: decoded.drafted,
        accepted_tokens: decoded.accepted,
        verify_passes: decoded.passes,
        stop_reason: decoded.stop_reason,
    })
}

pub struct Decoded {
    pub generated: Vec<u32>,
    pub text: String,
    pub stop_reason: String,
    pub drafted: usize,
    pub accepted: usize,
    pub passes: usize,
    pub seconds: f64,
}

pub fn stops_for(model: &LoadedModel) -> Vec<u32> {
    stop_tokens(model)
}

#[allow(clippy::too_many_arguments)]
pub fn decode(
    model: &LoadedModel,
    runtime: &mut Runtime<'_>,
    sampler: &mut Sampler,
    history: &mut Vec<u32>,
    max_tokens: usize,
    draft_limit: usize,
    cancelled: &dyn Fn() -> bool,
    on_text: &mut dyn FnMut(&str),
) -> Result<Decoded> {
    decode_with(model, runtime, sampler, history, max_tokens, draft_limit, None, cancelled, on_text)
}

/// `decode` with an optional helper model drafting the guesses; without one, guesses come from repeats in the text,
/// which only pays off where a batched check is cheap (the device path).
#[allow(clippy::too_many_arguments)]
pub fn decode_with(
    model: &LoadedModel,
    runtime: &mut Runtime<'_>,
    sampler: &mut Sampler,
    history: &mut Vec<u32>,
    max_tokens: usize,
    draft_limit: usize,
    mut helper: Option<&mut draft::Drafter<'_>>,
    cancelled: &dyn Fn() -> bool,
    on_text: &mut dyn FnMut(&str),
) -> Result<Decoded> {
    let stops = stop_tokens(model);
    let mut next = *history.last().ok_or_else(|| anyhow::anyhow!("decoding needs at least one token"))?;
    let mut generated: Vec<u32> = Vec::new();
    let mut emitted = 0usize;
    let mut text = String::new();
    let mut stop_reason = "length".to_string();
    let drafting = draft_limit > 0 && (helper.is_some() || runtime.device_stream());
    let mut budget = draft::Budget::new(draft_limit.min(super::forward::VERIFY_LIMIT - 1));
    let mut drafted = 0usize;
    let mut accepted_total = 0usize;
    let mut passes = 0usize;
    let started = Instant::now();
    while generated.len() < max_tokens {
        if cancelled() {
            stop_reason = "cancelled".to_string();
            break;
        }
        if runtime.position() + 1 >= runtime.context() {
            stop_reason = "context".to_string();
            break;
        }
        let room = runtime.context() - runtime.position() - 1;
        let limit = budget.current().min(max_tokens - generated.len() - 1).min(room);
        let proposal = match helper.as_deref_mut() {
            _ if !drafting => Vec::new(),
            Some(small) => match small.propose(history, runtime, limit) {
                Ok(guesses) => guesses,
                Err(_) => {
                    // A helper that fails stops drafting for this answer; the large model goes on alone.
                    helper = None;
                    Vec::new()
                }
            },
            None => draft::propose(history, limit),
        };
        let mut chosen: Vec<u32> = Vec::with_capacity(proposal.len() + 1);
        let mut stopped = false;
        if proposal.is_empty() {
            let logits = runtime.forward(next)?;
            ensure!(logits.iter().all(|v| v.is_finite()), "{NUMERIC_FAULT}");
            let sampled = sampler.sample(logits, history);
            if stops.contains(&sampled) {
                stopped = true;
            } else {
                chosen.push(sampled);
            }
        } else {
            let base = runtime.position();
            let mut batch = Vec::with_capacity(proposal.len() + 1);
            batch.push(next);
            batch.extend_from_slice(&proposal);
            runtime.verify(&batch)?;
            passes += 1;
            drafted += proposal.len();
            let mut context = history.clone();
            let mut accepted = 0usize;
            for index in 0..batch.len() {
                let row = runtime.verified_logits(index)?;
                ensure!(row.iter().all(|v| v.is_finite()), "{NUMERIC_FAULT}");
                let token = match proposal.get(index) {
                    Some(guess) => match sampler.judge(row, &context, *guess) {
                        Judgement::Accept => *guess,
                        Judgement::Replace(token) => token,
                    },
                    None => sampler.sample(row, &context),
                };
                if stops.contains(&token) {
                    stopped = true;
                    break;
                }
                chosen.push(token);
                context.push(token);
                if proposal.get(index) != Some(&token) {
                    break;
                }
                accepted += 1;
            }
            accepted_total += accepted;
            budget.record(proposal.len(), accepted);
            runtime.truncate(base + 1 + accepted)?;
            // A recurrent model lands on the anchor at the batch's start; run the accepted part again.
            let position = runtime.position();
            if position < base + 1 + accepted {
                ensure!(position >= base, "the model could not return to the start of its draft");
                runtime.prefill(&batch[position - base..1 + accepted])?;
            }
        }
        for token in chosen {
            history.push(token);
            generated.push(token);
            let decoded = model.tokenizer.decode(&generated);
            if decoded.len() > emitted {
                let chunk = decoded[emitted..].to_string();
                if !chunk.contains('\u{fffd}') {
                    on_text(&chunk);
                    text.push_str(&chunk);
                    emitted = decoded.len();
                }
            }
            next = token;
        }
        if stopped {
            stop_reason = "stop-token".to_string();
            break;
        }
    }
    let tail = model.tokenizer.decode(&generated);
    if tail.len() > emitted {
        let chunk = tail[emitted..].replace('\u{fffd}', "");
        on_text(&chunk);
        text.push_str(&chunk);
    }
    Ok(Decoded {
        generated,
        text,
        stop_reason,
        drafted,
        accepted: accepted_total,
        passes,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct PerplexityReport {
    pub tokens: usize,
    pub scored_tokens: usize,
    pub mean_negative_log_likelihood: f64,
    pub perplexity: f64,
    pub seconds: f64,
    pub tokens_per_second: f64,
}

/// Tokens scored per batched pass; the runtime's own batch limit caps it.
const PERPLEXITY_CHUNK: usize = 64;

pub fn perplexity(model: &LoadedModel, text: &str, context: usize) -> Result<PerplexityReport> {
    let tokens = model.tokenizer.encode(text, true);
    ensure!(tokens.len() >= 2, "perplexity needs at least two tokens");
    let context = context.min(model.context_limit()).max(tokens.len());
    let mut runtime = Runtime::new(model, context)?;
    let start = Instant::now();
    let mut total = 0.0f64;
    let mut scored = 0usize;
    // Scoring runs the text through the batched verification path a chunk at a time, so the weights are read once
    // per chunk rather than once per token; this is what makes perplexity and imatrix runs fast.
    let inputs = &tokens[..tokens.len() - 1];
    for (chunk_index, chunk) in inputs.chunks(PERPLEXITY_CHUNK).enumerate() {
        runtime.verify(chunk)?;
        for row in 0..chunk.len() {
            let target = tokens[chunk_index * PERPLEXITY_CHUNK + row + 1] as usize;
            total -= log_softmax_at(runtime.verified_logits(row)?, target) as f64;
            scored += 1;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let mean = total / scored as f64;
    Ok(PerplexityReport {
        tokens: tokens.len(),
        scored_tokens: scored,
        mean_negative_log_likelihood: mean,
        perplexity: mean.exp(),
        seconds,
        tokens_per_second: if seconds > 0.0 { scored as f64 / seconds } else { 0.0 },
    })
}
