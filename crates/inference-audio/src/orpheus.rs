//! Orpheus speech: a Llama-3 model (run by Cascade's engine, any GGUF or safetensors quantization) that writes SNAC
//! codes, seven tokens per 12 ms frame group, decoded to 24 kHz audio. The fine-tuned models speak in named voices
//! ("tara", "leo"…); the pretrained model continues the voice of a short reference clip and its transcript.

use super::snac::Snac;
use crate::engine::forward::Runtime;
use crate::engine::model::LoadedModel;
use crate::engine::sampler::{Sampler, SamplingParams};
use crate::imagegen::Watch;
use anyhow::{Result, bail, ensure};
use std::path::Path;

const START_HUMAN: u32 = 128259;
const END_TEXT: u32 = 128009;
const END_HUMAN: u32 = 128260;
const START_AI: u32 = 128261;
const START_SPEECH: u32 = 128257;
const END_SPEECH: u32 = 128258;
const END_AI: u32 = 128262;
const AUDIO: u32 = 128266;
const CODES: u32 = 4096;

/// The voices the fine-tuned English model knows.
pub const VOICES: [&str; 8] = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"];

pub struct Request<'a> {
    pub text: &'a str,
    /// A named voice for fine-tuned models; empty for none.
    pub voice: &'a str,
    /// A clip to clone (24 kHz samples) and what it says, for the pretrained model.
    pub reference: Option<(&'a [f32], &'a str)>,
    pub temperature: f32,
    pub seed: u64,
}

/// Seven audio tokens per frame group to the three SNAC levels (1, 2 and 4 codes per group).
pub fn codes_from_tokens(tokens: &[u32]) -> Result<Vec<Vec<u32>>> {
    let groups = tokens.len() / 7;
    let mut levels = vec![Vec::with_capacity(groups), Vec::with_capacity(groups * 2), Vec::with_capacity(groups * 4)];
    for g in 0..groups {
        let code = |i: usize| -> Result<u32> {
            let t = tokens[g * 7 + i];
            let c = t.checked_sub(AUDIO + i as u32 * CODES).filter(|c| *c < CODES);
            c.ok_or_else(|| anyhow::anyhow!("the model wrote a token that is not audio"))
        };
        levels[0].push(code(0)?);
        levels[1].extend([code(1)?, code(4)?]);
        levels[2].extend([code(2)?, code(3)?, code(5)?, code(6)?]);
    }
    Ok(levels)
}

/// The inverse of [`codes_from_tokens`].
pub fn tokens_from_codes(levels: &[Vec<u32>]) -> Vec<u32> {
    let groups = levels[0].len();
    let mut out = Vec::with_capacity(groups * 7);
    for g in 0..groups {
        let parts = [
            levels[0][g],
            levels[1][2 * g],
            levels[2][4 * g],
            levels[2][4 * g + 1],
            levels[1][2 * g + 1],
            levels[2][4 * g + 2],
            levels[2][4 * g + 3],
        ];
        out.extend(parts.iter().enumerate().map(|(i, c)| AUDIO + i as u32 * CODES + c));
    }
    out
}

/// Text split at sentence ends into pieces of at most `limit` characters, so long text keeps a steady voice.
pub fn pieces(text: &str, limit: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    for sentence in text.split_inclusive(['.', '!', '?', '\n']) {
        if !current.is_empty() && current.len() + sentence.len() > limit {
            out.push(std::mem::take(&mut current).trim().to_string());
        }
        current.push_str(sentence);
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_string());
    }
    out.retain(|p| !p.is_empty());
    out
}

fn turn(model: &LoadedModel, text: &str) -> Vec<u32> {
    let mut t = vec![START_HUMAN];
    t.extend(model.tokenizer.encode(text, true));
    t.extend([END_TEXT, END_HUMAN]);
    t
}

/// Speaks `request.text` and returns 24 kHz samples.
pub fn speak(model_path: &Path, codec: &Snac, request: &Request<'_>, watch: &dyn Watch) -> Result<Vec<f32>> {
    watch.stage("Loading the voice model");
    let model = LoadedModel::open(model_path)?;
    let mut prefix: Vec<u32> = Vec::new();
    if let Some((clip, transcript)) = request.reference {
        watch.stage("Listening to the voice");
        prefix = turn(&model, transcript);
        prefix.extend([START_AI, START_SPEECH]);
        prefix.extend(tokens_from_codes(&codec.encode(clip)?));
        prefix.extend([END_SPEECH, END_AI]);
    }
    let parts = pieces(request.text, 240);
    ensure!(!parts.is_empty(), "there is nothing to say");
    let mut samples = Vec::new();
    for (n, part) in parts.iter().enumerate() {
        if watch.cancelled() {
            bail!("stopped");
        }
        watch.stage(&format!("Speaking part {} of {}", n + 1, parts.len()));
        let text = if request.voice.is_empty() { part.clone() } else { format!("{}: {part}", request.voice) };
        let mut prompt = prefix.clone();
        prompt.extend(turn(&model, &text));
        prompt.extend([START_AI, START_SPEECH]);
        // About 85 audio tokens a second; a generous budget for the text's length.
        let budget = (part.chars().count() * 14 + 350).min(8000) / 7 * 7;
        let mut runtime = Runtime::new(&model, (prompt.len() + budget + 8).min(model.context_limit().max(4096)))?;
        let last = *prompt.last().unwrap_or(&START_SPEECH);
        runtime.prefill(&prompt[..prompt.len() - 1])?;
        let mut logits = runtime.forward(last)?.to_vec();
        let mut sampler = Sampler::new(SamplingParams {
            temperature: request.temperature,
            top_k: 0,
            top_p: 0.8,
            repeat_penalty: 1.1,
            repeat_window: 64,
            seed: request.seed.wrapping_add(n as u64),
            min_p: 0.0,
            presence_penalty: 0.0,
            ..Default::default()
        });
        let mut history = prompt.clone();
        let mut audio = Vec::new();
        for step in 0..budget {
            if watch.cancelled() {
                bail!("stopped");
            }
            let token = sampler.sample(&logits, &history);
            if token == END_SPEECH || token == END_AI || token == END_TEXT {
                break;
            }
            history.push(token);
            if token >= AUDIO {
                audio.push(token);
            }
            if step % 70 == 0 {
                watch.step(step, budget);
            }
            logits = runtime.forward(token)?.to_vec();
        }
        audio.truncate(audio.len() / 7 * 7);
        // A token in the wrong place of its group breaks the whole group; keep the groups that read cleanly.
        let groups: Vec<u32> = audio.chunks(7).filter(|g| codes_from_tokens(g).is_ok()).flatten().copied().collect();
        if groups.is_empty() {
            continue;
        }
        watch.stage("Turning codes into sound");
        samples.extend(codec.decode(&codes_from_tokens(&groups)?, Some(request.seed ^ 0x5eed))?);
    }
    ensure!(!samples.is_empty(), "the model wrote no audio; try another voice or a shorter text");
    Ok(samples)
}
