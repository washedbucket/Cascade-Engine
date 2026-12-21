//! The engine service the apps use: one resident model, queued chat requests with cancellation, cache reuse between
//! turns, drafting, and fitting the context into memory.

use super::forward::Runtime;
use super::local::{self, Turn};
use super::model::LoadedModel;
use super::sampler::{Sampler, SamplingParams};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Settings {
    pub context: usize,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub draft: usize,
    pub think: Option<bool>,
    /// A smaller model of the same family that drafts tokens for the main one to check.
    pub helper: Option<PathBuf>,
    /// Without a helper, the model's own multi-token prediction head drafts tokens when its file has one.
    pub mtp: bool,
    /// Keep earlier answers' reasoning in the prompt.
    pub preserve_thinking: bool,
    /// The most tokens the model may think for before its thinking is closed and it answers (the effort level).
    pub think_budget: Option<usize>,
}

pub const THINK_INSTRUCTION: &str = "Before answering, reason step by step inside <think> and </think> tags, then write the final answer after the closing tag.";

#[derive(Debug, Clone)]
pub struct Message {
    pub assistant: bool,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Outcome {
    pub text: String,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub decode_tokens_per_second: f64,
    pub load_seconds: f64,
    pub stop_reason: String,
    pub context: usize,
}

pub type Sink = Box<dyn FnMut(&str) + Send>;

pub struct Request {
    pub images: Vec<Vec<u8>>,
    pub model: PathBuf,
    pub system: String,
    pub messages: Vec<Message>,
    pub settings: Settings,
    pub cancel: Arc<AtomicBool>,
    pub sink: Sink,
}

struct Job {
    request: Request,
    reply: Sender<Result<Outcome>>,
}

#[allow(clippy::large_enum_variant)]
enum Work {
    Chat(Job),
    /// Let go of the resident model.
    Unload,
}

struct Service {
    jobs: Mutex<Sender<Work>>,
}

/// The model the engine keeps in memory between answers.
#[derive(Debug, Clone, Serialize)]
pub struct Resident {
    pub path: PathBuf,
    pub helper: Option<PathBuf>,
    pub context: usize,
    pub bytes: u64,
    /// Seconds since the Unix epoch.
    pub since: u64,
    pub answers: usize,
}

static RESIDENT: Mutex<Option<Resident>> = Mutex::new(None);

/// The model held in memory, if any.
pub fn resident() -> Option<Resident> {
    RESIDENT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Asks the engine to free the resident model once its current answer ends.
pub fn unload() -> Result<()> {
    let jobs = service().jobs.lock().unwrap_or_else(|e| e.into_inner());
    jobs.send(Work::Unload).map_err(|_| anyhow::anyhow!("the engine worker has stopped"))
}

#[allow(clippy::large_enum_variant)]
/// What the worker does after a model's turn: run this job, wait for one with no model held, or stop.
enum Next {
    Job(Job),
    Idle,
    Closed,
}

fn set_resident(value: Option<Resident>) {
    *RESIDENT.lock().unwrap_or_else(|e| e.into_inner()) = value;
}

/// The next chat job; an unload request on the way frees the model (`None` when the channel closed).
fn next_job(receiver: &Receiver<Work>) -> Option<Job> {
    loop {
        match receiver.recv() {
            Ok(Work::Chat(job)) => return Some(job),
            Ok(Work::Unload) => set_resident(None),
            Err(_) => return None,
        }
    }
}

static SERVICE: OnceLock<Service> = OnceLock::new();

fn service() -> &'static Service {
    SERVICE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<Work>();
        std::thread::Builder::new()
            .name("cascade-engine".into())
            .spawn(move || worker(receiver))
            .expect("the engine worker thread starts");
        Service { jobs: Mutex::new(sender) }
    })
}

pub fn submit(request: Request) -> Result<Receiver<Result<Outcome>>> {
    ensure!(!request.messages.is_empty(), "a local chat needs at least one message");
    ensure!(
        !request.messages.last().is_some_and(|m| m.assistant),
        "the last message of a local chat must come from the user"
    );
    let (reply, receiver) = mpsc::channel();
    let jobs = service().jobs.lock().unwrap_or_else(|e| e.into_inner());
    jobs.send(Work::Chat(Job { request, reply })).map_err(|_| anyhow::anyhow!("the engine worker has stopped"))?;
    Ok(receiver)
}

const MAX_QUEUED: usize = 8;
static QUEUED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct Slot;

impl Drop for Slot {
    fn drop(&mut self) {
        QUEUED.fetch_sub(1, Ordering::Relaxed);
    }
}

pub fn queued() -> usize {
    QUEUED.load(Ordering::Relaxed)
}

pub fn fit_context(model: &LoadedModel, wanted: usize) -> usize {
    let values: usize = match &model.recipe {
        Some(recipe) => recipe
            .layers
            .iter()
            .enumerate()
            .filter(|(i, l)| !l.recurrent && l.kv_source == *i)
            .map(|(_, l)| l.heads_kv * (l.head_k + l.head_v))
            .sum(),
        None => model.config.blocks * model.config.heads_kv * model.config.head_dim * 2,
    };
    let per_token = values
        * match super::resources::kv_bits() {
            8 => 18,
            4 => 10,
            _ => 32,
        }
        / 16;
    if per_token == 0 {
        return wanted;
    }
    let budget = (crate::hardware::detect().ram_available_bytes as f64 * super::resources::memory_fraction()) as usize;
    wanted.min((budget / per_token).max(512))
}

pub async fn chat(request: Request) -> Result<Outcome> {
    if QUEUED.fetch_add(1, Ordering::Relaxed) >= MAX_QUEUED {
        QUEUED.fetch_sub(1, Ordering::Relaxed);
        bail!("the local engine already has {MAX_QUEUED} answers waiting; try again when one finishes");
    }
    let _slot = Slot;
    let receiver = submit(request)?;
    tokio::task::spawn_blocking(move || {
        receiver
            .recv()
            .map_err(|_| anyhow::anyhow!("the local engine failed while answering and has recovered; try again"))?
    })
    .await
    .context("the engine wait task failed")?
}

fn worker(receiver: Receiver<Work>) {
    let mut pending: Option<Job> = None;
    loop {
        let job = match pending.take() {
            Some(job) => job,
            None => match next_job(&receiver) {
                Some(job) => job,
                None => return,
            },
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cycle(job, &receiver)));
        set_resident(None);
        match outcome {
            Ok(Next::Job(next)) => pending = Some(next),
            Ok(Next::Idle) => {}
            Ok(Next::Closed) => return,
            Err(_) => {
                RECOVERIES.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

static RECOVERIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn recoveries() -> usize {
    RECOVERIES.load(Ordering::Relaxed)
}

fn cycle(job: Job, receiver: &Receiver<Work>) -> Next {
    let path = job.request.model.clone();
    let started = Instant::now();
    let model = match LoadedModel::open(&path).with_context(|| format!("could not open {}", path.display())) {
        Ok(model) => model,
        Err(error) => {
            let _ = job.reply.send(Err(error));
            return Next::Idle;
        }
    };
    let helper_path = job.request.settings.helper.clone();
    // A helper that cannot be opened or does not share the vocabulary is left out; answers come from the main model alone.
    let helper = helper_path
        .as_ref()
        .and_then(|p| LoadedModel::open(p).ok())
        .filter(|small| super::draft::same_vocabulary(&model, small).is_ok());
    let load_seconds = started.elapsed().as_secs_f64();
    serve(&model, &path, helper.as_ref(), helper_path.as_deref(), job, load_seconds, receiver)
}

fn serve<'m>(
    model: &'m LoadedModel,
    path: &Path,
    helper_model: Option<&'m LoadedModel>,
    helper_path: Option<&Path>,
    first: Job,
    load_seconds: f64,
    receiver: &Receiver<Work>,
) -> Next {
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
        + helper_path.and_then(|h| std::fs::metadata(h).ok()).map_or(0, |m| m.len());
    let mut answers = 0usize;
    let mut runtime: Option<Runtime<'_>> = None;
    let mut helper: Option<super::draft::Drafter<'_>> = None;
    let mut made_for = 0usize;
    let mut fed: Vec<u32> = Vec::new();
    let mut job = first;
    let mut load_seconds = load_seconds;
    loop {
        let requested = job.request.settings.context.clamp(512, model.context_limit().max(512));
        if runtime.is_some() && made_for != requested {
            runtime = None;
            helper = None;
            fed.clear();
        }
        if runtime.is_none() {
            made_for = requested;
            match Runtime::new(model, fit_context(model, requested)) {
                Ok(mut created) => {
                    helper = match helper_model {
                        Some(small) => super::draft::Helper::new(model, small, created.context())
                            .ok()
                            .map(super::draft::Drafter::Model),
                        None => super::draft::Drafter::mtp(model, &mut created),
                    };
                    runtime = Some(created)
                }
                Err(error) => {
                    let _ = job.reply.send(Err(error));
                    return Next::Idle;
                }
            }
        }
        answers += 1;
        set_resident(Some(Resident {
            path: path.to_path_buf(),
            helper: helper_path.map(Path::to_path_buf),
            context: made_for,
            bytes,
            since,
            answers,
        }));
        let active = runtime.as_mut().expect("runtime exists");
        // The MTP head drafts only when the request asks for it; a helper model was asked for by name.
        let drafter =
            helper.as_mut().filter(|d| job.request.settings.mtp || matches!(d, super::draft::Drafter::Model(_)));
        let result = answer(model, active, drafter, &mut fed, &mut job.request, load_seconds);
        if result.is_err() {
            active.reset();
            fed.clear();
        }
        let _ = job.reply.send(result);
        load_seconds = 0.0;
        match receiver.recv() {
            Ok(Work::Chat(next))
                if next.request.model == path && next.request.settings.helper.as_deref() == helper_path =>
            {
                job = next
            }
            Ok(Work::Chat(next)) => return Next::Job(next),
            Ok(Work::Unload) => return Next::Idle,
            Err(_) => return Next::Closed,
        }
    }
}

/// Whether the end of a text is the same passage said three times over (checked on the last 1600 characters).
fn repeating(text: &str) -> bool {
    let tail: Vec<char> = text.chars().rev().take(1600).collect();
    if tail.len() < 1200 {
        return false;
    }
    // Any period from 40 to 400 characters that repeats exactly three times at the end.
    (40..=400).any(|p| 3 * p <= tail.len() && (0..2 * p).all(|i| tail[i] == tail[i + p]))
}

/// Whether an answer opened `<think>` and has not closed it.
fn still_thinking(text: &str) -> bool {
    text.trim_start().starts_with("<think>") && !text.contains("</think>")
}

pub fn native_thinking(model: &LoadedModel) -> bool {
    local::thinking_style(model) != local::ThinkingStyle::Instructed
}

fn answer(
    model: &LoadedModel,
    runtime: &mut Runtime<'_>,
    helper: Option<&mut super::draft::Drafter<'_>>,
    fed: &mut Vec<u32>,
    request: &mut Request,
    load_seconds: f64,
) -> Result<Outcome> {
    let turns: Vec<Turn<'_>> =
        request.messages.iter().map(|m| Turn { assistant: m.assistant, content: m.content.as_str() }).collect();
    let native = native_thinking(model);
    let think = request.settings.think;
    let mut system_text = request.system.trim().to_string();
    if think == Some(true) && !native {
        if !system_text.is_empty() {
            system_text.push_str("\n\n");
        }
        system_text.push_str(THINK_INSTRUCTION);
    }
    let suffix = if think == Some(false) && local::thinking_style(model) == local::ThinkingStyle::Tags {
        "<think>\n\n</think>\n\n"
    } else {
        ""
    };
    let system = (!system_text.is_empty()).then_some(system_text.as_str());
    let transcript =
        local::chat_transcript_keeping(model, system, &turns, think, request.settings.preserve_thinking) + suffix;
    let mut tokens = model.tokenizer.encode(&transcript, true);
    if !request.images.is_empty() {
        return answer_with_images(model, runtime, fed, request, &system_text, suffix, load_seconds);
    }
    let settings = &request.settings;
    let room = runtime.context().saturating_sub(settings.max_tokens.min(runtime.context() / 2)).max(1);
    if tokens.len() > room {
        tokens =
            trim_to_fit(model, system, &request.messages, room, suffix, think, request.settings.preserve_thinking)?;
    }
    ensure!(!tokens.is_empty(), "the conversation produced no tokens");
    ensure!(
        tokens.len() < runtime.context(),
        "the conversation of {} tokens does not fit in a context of {}",
        tokens.len(),
        runtime.context()
    );
    let shared =
        fed.iter().zip(&tokens).take_while(|(a, b)| a == b).count().min(tokens.len() - 1).min(runtime.position());
    runtime.truncate(shared)?;
    let common = runtime.position().min(shared);
    fed.truncate(common);
    let prefill_started = Instant::now();
    let unfed = &tokens[common..tokens.len() - 1];
    if !unfed.is_empty() {
        if request.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        runtime.prefill(unfed)?;
    }
    fed.extend_from_slice(unfed);
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();
    let mut history = tokens.clone();
    let mut sampler = Sampler::new(settings.sampling.clone());
    let cancel = request.cancel.clone();
    let sink = &mut request.sink;
    let mut helper = helper;
    // Thinking that keeps repeating itself (a known failure of heavily quantized reasoning models) is cut short.
    let looping = AtomicBool::new(false);
    let mut seen = String::new();
    // The effort level caps the thinking: the first pass may only run that long, then thinking is closed below.
    let limit = match settings.think_budget {
        Some(budget) if think != Some(false) => budget.clamp(256, settings.max_tokens.max(256)),
        _ => settings.max_tokens,
    };
    let decoded = local::decode_with(
        model,
        runtime,
        &mut sampler,
        &mut history,
        limit,
        settings.draft,
        helper.as_deref_mut(),
        &|| cancel.load(Ordering::Relaxed) || looping.load(Ordering::Relaxed),
        &mut |chunk| {
            sink(chunk);
            seen.push_str(chunk);
            if still_thinking(&seen) && repeating(&seen) {
                looping.store(true, Ordering::Relaxed);
            }
        },
    )?;
    let (mut text, mut generated, mut seconds, mut stop_reason) =
        (decoded.text, decoded.generated.len(), decoded.seconds, decoded.stop_reason);
    if looping.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
        stop_reason = "length".to_string();
    }
    // A thinking model can spend the whole budget reasoning (Qwen 3.x on a hard question) and never answer. Close its
    // thinking and give the answer room of its own.
    if stop_reason == "length"
        && (still_thinking(&text) || (transcript.trim_end().ends_with("<think>") && !text.contains("</think>")))
        && !cancel.load(Ordering::Relaxed)
    {
        let close = "\n</think>\n\n";
        let close_tokens = model.tokenizer.encode(close, false);
        let room = runtime.context().saturating_sub(runtime.position() + close_tokens.len() + 2);
        let budget = if limit < settings.max_tokens {
            settings.max_tokens.saturating_sub(generated).max(1024)
        } else {
            (settings.max_tokens / 2).max(1024)
        }
        .min(room);
        if budget > 16 && !close_tokens.is_empty() {
            sink(close);
            text.push_str(close);
            let mut pending: Vec<u32> = history[runtime.position().min(history.len())..].to_vec();
            pending.extend_from_slice(&close_tokens);
            runtime.prefill(&pending[..pending.len() - 1])?;
            history.extend_from_slice(&close_tokens);
            let more = local::decode_with(
                model,
                runtime,
                &mut sampler,
                &mut history,
                budget,
                settings.draft,
                helper.as_deref_mut(),
                &|| cancel.load(Ordering::Relaxed),
                &mut |chunk| sink(chunk),
            )?;
            text.push_str(&more.text);
            generated += more.generated.len();
            seconds += more.seconds;
            stop_reason = more.stop_reason;
        }
    }
    // Thinking ended inside the budget and the answer was cut by it: the answer goes on with the rest of max_tokens.
    if stop_reason == "length"
        && limit < settings.max_tokens
        && generated < settings.max_tokens
        && !still_thinking(&text)
        && !(transcript.trim_end().ends_with("<think>") && !text.contains("</think>"))
        && !cancel.load(Ordering::Relaxed)
    {
        let room = runtime.context().saturating_sub(runtime.position() + 2);
        let more = local::decode_with(
            model,
            runtime,
            &mut sampler,
            &mut history,
            (settings.max_tokens - generated).min(room),
            settings.draft,
            helper,
            &|| cancel.load(Ordering::Relaxed),
            &mut |chunk| sink(chunk),
        )?;
        text.push_str(&more.text);
        generated += more.generated.len();
        seconds += more.seconds;
        stop_reason = more.stop_reason;
    }
    let position = runtime.position();
    fed.clear();
    fed.extend_from_slice(&history[..position.min(history.len())]);
    Ok(Outcome {
        text,
        prompt_tokens: tokens.len(),
        reused_tokens: common,
        generated_tokens: generated,
        prefill_seconds,
        decode_seconds: seconds,
        decode_tokens_per_second: if seconds > 0.0 { generated as f64 / seconds } else { 0.0 },
        load_seconds,
        stop_reason,
        context: runtime.context(),
    })
}

fn answer_with_images(
    model: &LoadedModel,
    runtime: &mut Runtime<'_>,
    fed: &mut Vec<u32>,
    request: &mut Request,
    system_text: &str,
    suffix: &str,
    load_seconds: f64,
) -> Result<Outcome> {
    use crate::vision::{self, media};
    ensure!(request.images.len() <= MAX_IMAGES, "at most {MAX_IMAGES} images can be attached to one message");
    let vision_model = vision::projector_for(&request.model, model.config.embedding)?.ok_or_else(|| {
        anyhow::anyhow!("this local model has no matching vision projector; put its mmproj GGUF file next to the model")
    })?;
    let started = Instant::now();
    let mut pixels = Vec::with_capacity(request.images.len());
    for bytes in &request.images {
        pixels.push(media::preprocess(&media::decode_image(bytes)?, &vision_model.config));
    }
    let embeddings = vision_model.encode(&pixels)?;
    drop(pixels);
    let count = request.images.len();
    let mut messages = request.messages.clone();
    if let Some(last) = messages.last_mut() {
        last.content = format!("{}{}", local::MEDIA_MARK.repeat(count), last.content);
    }
    let turns: Vec<Turn<'_>> =
        messages.iter().map(|m| Turn { assistant: m.assistant, content: m.content.as_str() }).collect();
    let system = (!system_text.is_empty()).then_some(system_text);
    let transcript = local::chat_transcript_keeping(
        model,
        system,
        &turns,
        request.settings.think,
        request.settings.preserve_thinking,
    ) + suffix;
    let labels = vec![None; count];
    let mut pieces = vision::pieces(model, &vision_model.config, &transcript, &embeddings, &labels);
    drop(embeddings);
    let width = model.config.embedding;
    let positions: usize = pieces
        .iter()
        .map(|piece| match piece {
            local::Piece::Tokens(t) => t.len(),
            local::Piece::Embeddings(r) => r.len() / width,
        })
        .sum();
    ensure!(
        positions < runtime.context(),
        "the conversation with {count} images needs {positions} positions and does not fit in a context of {}",
        runtime.context()
    );
    let Some(local::Piece::Tokens(tail)) = pieces.last_mut() else { bail!("the image prompt must end with text") };
    let next = tail.pop().context("the image prompt produced no text tokens")?;
    runtime.reset();
    fed.clear();
    let mut history: Vec<u32> = Vec::new();
    for piece in &pieces {
        if request.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        match piece {
            local::Piece::Tokens(tokens) if !tokens.is_empty() => {
                runtime.prefill(tokens)?;
                history.extend_from_slice(tokens);
            }
            local::Piece::Tokens(_) => {}
            local::Piece::Embeddings(rows) => runtime.prefill_embeddings(rows)?,
        }
    }
    history.push(next);
    let prefill_seconds = started.elapsed().as_secs_f64();
    let settings = request.settings.clone();
    let mut sampler = Sampler::new(settings.sampling.clone());
    let cancel = request.cancel.clone();
    let sink = &mut request.sink;
    let decoded = local::decode(
        model,
        runtime,
        &mut sampler,
        &mut history,
        settings.max_tokens,
        settings.draft,
        &|| cancel.load(Ordering::Relaxed),
        &mut |chunk| sink(chunk),
    )?;
    runtime.reset();
    Ok(Outcome {
        text: decoded.text,
        prompt_tokens: positions,
        reused_tokens: 0,
        generated_tokens: decoded.generated.len(),
        prefill_seconds,
        decode_seconds: decoded.seconds,
        decode_tokens_per_second: if decoded.seconds > 0.0 {
            decoded.generated.len() as f64 / decoded.seconds
        } else {
            0.0
        },
        load_seconds,
        stop_reason: decoded.stop_reason,
        context: runtime.context(),
    })
}

pub const MAX_IMAGES: usize = 8;

fn trim_to_fit(
    model: &LoadedModel,
    system: Option<&str>,
    messages: &[Message],
    room: usize,
    suffix: &str,
    think: Option<bool>,
    keep_thinking: bool,
) -> Result<Vec<u32>> {
    let mut first = 0;
    while first < messages.len() {
        let kept = &messages[first..];
        if kept.first().is_some_and(|m| m.assistant) {
            first += 1;
            continue;
        }
        let turns: Vec<Turn<'_>> =
            kept.iter().map(|m| Turn { assistant: m.assistant, content: m.content.as_str() }).collect();
        let tokens = model
            .tokenizer
            .encode(&(local::chat_transcript_keeping(model, system, &turns, think, keep_thinking) + suffix), true);
        if tokens.len() <= room {
            return Ok(tokens);
        }
        first += 1;
    }
    bail!("the last message alone does not fit in the context window; raise the context size or shorten the message")
}
