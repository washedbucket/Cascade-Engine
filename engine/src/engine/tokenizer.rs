//! Tokenizers from GGUF: BPE and SentencePiece families, special tokens, encoding and decoding, and reasoning markers
//! read as think tags.

use super::gguf::{Gguf, Value};
use super::pretokenize::Pretokenizer;
use anyhow::{Result, bail};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const SPACE_MARK: char = '\u{2581}';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Bpe,
    SentencePiece,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenKind {
    fn from_id(id: u64) -> Self {
        match id {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    family: Family,
    pre: Pretokenizer,
    tokens: Vec<String>,
    scores: Vec<f32>,
    kinds: Vec<TokenKind>,
    index: HashMap<String, u32>,
    merges: HashMap<(u32, u32), u32>,
    byte_encoder: Vec<char>,
    byte_decoder: HashMap<char, u8>,
    specials: Vec<(String, u32)>,
    bos: Option<u32>,
    eos: Option<u32>,
    unknown: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    channel: Option<(u32, u32)>,
    harmony: Option<[u32; 4]>,
}

fn byte_to_unicode() -> Vec<char> {
    let mut mapping = vec!['\0'; 256];
    let mut extra = 0u32;
    for value in 0..256u32 {
        let byte = value as u8;
        let printable = (0x21..=0x7e).contains(&byte) || (0xa1..=0xac).contains(&byte) || (0xae..=0xff).contains(&byte);
        if printable {
            mapping[value as usize] = char::from_u32(value).unwrap_or('\u{fffd}');
        } else {
            mapping[value as usize] = char::from_u32(256 + extra).unwrap_or('\u{fffd}');
            extra += 1;
        }
    }
    mapping
}

fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().map(|x| x.as_str().unwrap_or_default().to_string()).collect())
        .unwrap_or_default()
}

struct Symbol {
    start: usize,
    end: usize,
    id: Option<u32>,
    prev: Option<usize>,
    next: Option<usize>,
}

impl Symbol {
    fn dead(&self) -> bool {
        self.start == self.end
    }
}

fn symbols(text: &str, id: impl Fn(&str) -> Option<u32>) -> Vec<Symbol> {
    let mut out: Vec<Symbol> = Vec::with_capacity(text.len());
    for (start, ch) in text.char_indices() {
        let end = start + ch.len_utf8();
        let at = out.len();
        out.push(Symbol { start, end, id: id(&text[start..end]), prev: at.checked_sub(1), next: None });
        if at > 0 {
            out[at - 1].next = Some(at);
        }
    }
    out
}

fn unlink(syms: &mut [Symbol], left: usize, right: usize) {
    syms[left].end = syms[right].end;
    syms[left].next = syms[right].next;
    syms[right].end = syms[right].start;
    if let Some(after) = syms[right].next {
        syms[after].prev = Some(left);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Score(f32);

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Tokenizer {
    pub fn from_gguf(model: &Gguf) -> Result<Self> {
        let pre_name = model.get("tokenizer.ggml.pre").and_then(Value::as_str).filter(|p| !p.is_empty());
        let pre_alias = pre_name.and_then(super::extend::pretokenizer);
        let pre_name = pre_alias.as_deref().or(pre_name);
        let bpe_pre = || {
            Pretokenizer::named(pre_name).or_else(|error| match pre_name {
                Some(name) => Pretokenizer::named(Some(super::extend::guess_pretokenizer(
                    name,
                    &strings(model.get("tokenizer.ggml.tokens")),
                ))),
                None => Err(error),
            })
        };
        let (family, pre) = match model.get("tokenizer.ggml.model").and_then(Value::as_str) {
            Some("gpt2") | Some("bpe") => (Family::Bpe, bpe_pre()?),
            Some("gemma4") => (Family::Bpe, Pretokenizer::named(Some("gemma4"))?),
            Some("llama") | Some("spm") => (Family::SentencePiece, Pretokenizer::named(Some("gpt-2"))?),
            Some(other) => bail!("unsupported tokenizer model: {other}"),
            None => bail!("model does not embed a tokenizer"),
        };
        let tokens = strings(model.get("tokenizer.ggml.tokens"));
        if tokens.is_empty() {
            bail!("tokenizer vocabulary is empty");
        }
        let scores: Vec<f32> = model
            .get("tokenizer.ggml.scores")
            .and_then(Value::as_array)
            .map(|items| items.iter().map(|x| x.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0; tokens.len()]);
        let kinds: Vec<TokenKind> = model
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .map(|items| items.iter().map(|x| TokenKind::from_id(x.as_u64().unwrap_or(1))).collect())
            .unwrap_or_else(|| vec![TokenKind::Normal; tokens.len()]);
        let mut index = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            index.entry(token.clone()).or_insert(id as u32);
        }
        let mut merges = HashMap::new();
        for (rank, merge) in strings(model.get("tokenizer.ggml.merges")).into_iter().enumerate() {
            let Some(split) = merge.as_bytes().iter().skip(1).position(|b| *b == b' ').map(|at| at + 1) else {
                continue;
            };
            let (Some(left), Some(right)) = (index.get(&merge[..split]), index.get(&merge[split + 1..])) else {
                continue;
            };
            merges.entry((*left, *right)).or_insert(rank as u32);
        }
        let byte_encoder = byte_to_unicode();
        let byte_decoder: HashMap<char, u8> =
            byte_encoder.iter().enumerate().map(|(byte, ch)| (*ch, byte as u8)).collect();
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(id, _)| matches!(kinds.get(*id), Some(TokenKind::Control) | Some(TokenKind::UserDefined)))
            .map(|(id, token)| (token.clone(), id as u32))
            .filter(|(token, _)| token.len() > 1)
            .collect();
        specials.sort_by_key(|entry| Reverse(entry.0.len()));
        let vocab = tokens.len();
        let special = |key: &str| {
            model.get(key).and_then(Value::as_u64).and_then(|x| u32::try_from(x).ok()).filter(|x| (*x as usize) < vocab)
        };
        let flag = |key: &str, default: bool| model.get(key).and_then(Value::as_bool).unwrap_or(default);
        let spm = family == Family::SentencePiece;
        let gemma4 = pre.escape_spaces && pre.newline_words;
        let channel = match (index.get("<|channel>"), index.get("<channel|>"), index.contains_key("<|turn>")) {
            (Some(open), Some(close), true) => Some((*open, *close)),
            _ => None,
        };
        let harmony = match (
            index.get("<|start|>"),
            index.get("<|channel|>"),
            index.get("<|message|>"),
            index.get("<|end|>"),
            index.contains_key("<|return|>"),
        ) {
            (Some(start), Some(channel), Some(message), Some(end), true) => Some([*start, *channel, *message, *end]),
            _ => None,
        };
        // Without an id in the file, SentencePiece vocabularies fall back to their `<unk>` piece, as llama.cpp does,
        // so text the vocabulary cannot spell still becomes tokens instead of vanishing.
        let unknown =
            special("tokenizer.ggml.unknown_token_id").or_else(|| if spm { index.get("<unk>").copied() } else { None });
        Ok(Self {
            channel,
            harmony,
            family,
            tokens,
            scores,
            kinds,
            index,
            merges,
            byte_encoder,
            byte_decoder,
            specials,
            bos: special("tokenizer.ggml.bos_token_id"),
            eos: special("tokenizer.ggml.eos_token_id"),
            unknown,
            add_bos: flag("tokenizer.ggml.add_bos_token", spm) || gemma4,
            add_eos: flag("tokenizer.ggml.add_eos_token", false),
            add_space_prefix: spm && flag("tokenizer.ggml.add_space_prefix", true),
            pre,
        })
    }

    pub fn family(&self) -> Family {
        self.family
    }
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }
    pub fn adds_bos(&self) -> bool {
        self.add_bos
    }
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.index.get(text).copied()
    }
    pub fn kind(&self, id: u32) -> Option<TokenKind> {
        self.kinds.get(id as usize).copied()
    }
    pub fn is_end_of_generation(&self, id: u32) -> bool {
        self.eos == Some(id)
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special
            && self.add_bos
            && let Some(bos) = self.bos
        {
            out.push(bos);
        }
        self.encode_with_specials(text, &mut out);
        if add_special
            && self.add_eos
            && let Some(eos) = self.eos
        {
            out.push(eos);
        }
        out
    }

    fn encode_with_specials(&self, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        let mut after_special = true;
        while !rest.is_empty() {
            let found = self
                .specials
                .iter()
                .filter_map(|(token, id)| rest.find(token.as_str()).map(|at| (at, token.len(), *id)))
                .min_by_key(|(at, length, _)| (*at, usize::MAX - *length));
            match found {
                Some((at, length, id)) => {
                    if at > 0 {
                        self.encode_text(&rest[..at], after_special, out);
                    }
                    out.push(id);
                    after_special = true;
                    rest = &rest[at + length..];
                }
                None => {
                    self.encode_text(rest, after_special, out);
                    return;
                }
            }
        }
    }

    fn encode_text(&self, text: &str, after_special: bool, out: &mut Vec<u32>) {
        match self.family {
            Family::Bpe => self.encode_bpe(text, out),
            Family::SentencePiece => {
                let mut escaped = String::with_capacity(text.len() + 3);
                if self.add_space_prefix && after_special {
                    escaped.push(SPACE_MARK);
                }
                escaped.extend(text.chars().map(|c| if c == ' ' { SPACE_MARK } else { c }));
                self.encode_spm(&escaped, out);
            }
        }
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let escaped;
        let text = if self.pre.escape_spaces {
            escaped = text.replace(' ', "\u{2581}");
            escaped.as_str()
        } else {
            text
        };
        let mut encoded = String::new();
        for word in self.pre.split(text) {
            let word = if self.pre.byte_encode {
                encoded.clear();
                encoded.extend(word.bytes().map(|b| self.byte_encoder[b as usize]));
                encoded.as_str()
            } else {
                word
            };
            if self.pre.ignore_merges
                && let Some(id) = self.index.get(word)
            {
                out.push(*id);
                continue;
            }
            if self.pre.newline_words
                && word.bytes().all(|b| b == b'\n')
                && let Some(id) = self.index.get(word)
            {
                out.push(*id);
                continue;
            }
            self.merge_word(word, out);
        }
    }

    fn merge_word(&self, word: &str, out: &mut Vec<u32>) {
        let mut syms = symbols(word, |piece| self.index.get(piece).copied());
        let mut queue: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::new();
        let push = |queue: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>, syms: &[Symbol], left: usize| {
            let Some(right) = syms[left].next else { return };
            let (Some(a), Some(b)) = (syms[left].id, syms[right].id) else { return };
            if let Some(rank) = self.merges.get(&(a, b)) {
                queue.push(Reverse((*rank, left, a, b)));
            }
        };
        for left in 0..syms.len() {
            push(&mut queue, &syms, left);
        }
        while let Some(Reverse((_, left, a, b))) = queue.pop() {
            let Some(right) = syms[left].next else { continue };
            if syms[left].dead() || syms[left].id != Some(a) || syms[right].id != Some(b) {
                continue;
            }
            unlink(&mut syms, left, right);
            syms[left].id = self.index.get(&word[syms[left].start..syms[left].end]).copied();
            if let Some(before) = syms[left].prev {
                push(&mut queue, &syms, before);
            }
            push(&mut queue, &syms, left);
        }
        let mut at = (!syms.is_empty()).then_some(0);
        while let Some(i) = at {
            match syms[i].id {
                Some(id) => out.push(id),
                None => {
                    for byte in word[syms[i].start..syms[i].end].bytes() {
                        let key =
                            if self.pre.byte_encode { (byte as char).to_string() } else { format!("<0x{byte:02X}>") };
                        if let Some(id) = self.index.get(&key) {
                            out.push(*id);
                        }
                    }
                }
            }
            at = syms[i].next;
        }
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        let mut syms = symbols(text, |_| None);
        let mut queue: BinaryHeap<(Score, Reverse<usize>, usize)> = BinaryHeap::new();
        let push = |queue: &mut BinaryHeap<(Score, Reverse<usize>, usize)>, syms: &[Symbol], left: usize| {
            let Some(right) = syms[left].next else { return };
            let piece = &text[syms[left].start..syms[right].end];
            if let Some(id) = self.index.get(piece) {
                queue.push((Score(self.scores.get(*id as usize).copied().unwrap_or(0.0)), Reverse(left), piece.len()));
            }
        };
        for left in 0..syms.len() {
            push(&mut queue, &syms, left);
        }
        while let Some((_, Reverse(left), size)) = queue.pop() {
            let Some(right) = syms[left].next else { continue };
            if syms[left].dead() || syms[right].dead() || syms[right].end - syms[left].start != size {
                continue;
            }
            unlink(&mut syms, left, right);
            if let Some(before) = syms[left].prev {
                push(&mut queue, &syms, before);
            }
            push(&mut queue, &syms, left);
        }
        let mut at = (!syms.is_empty()).then_some(0);
        while let Some(i) = at {
            let piece = &text[syms[i].start..syms[i].end];
            match self.index.get(piece) {
                Some(id) => out.push(*id),
                None => {
                    for byte in piece.bytes() {
                        if let Some(id) = self.index.get(&format!("<0x{byte:02X}>")).copied().or(self.unknown) {
                            out.push(id);
                        }
                    }
                }
            }
            at = syms[i].next;
        }
    }

    pub fn harmony(&self) -> bool {
        self.harmony.is_some()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let raw = self.family == Family::SentencePiece || !self.pre.byte_encode;
        let mut label = 0u8;
        let mut route = String::new();
        let mut reasoning = false;
        for id in ids {
            let Some(text) = self.token_text(*id) else { continue };
            if let Some([start, channel, message, end]) = self.harmony {
                if *id == start {
                    label = 10;
                    continue;
                }
                if *id == channel {
                    label = 11;
                    route.clear();
                    continue;
                }
                if *id == message {
                    if label == 11 && route.trim().starts_with("analysis") && !reasoning {
                        bytes.extend_from_slice(b"<think>");
                        reasoning = true;
                    }
                    label = 0;
                    continue;
                }
                if *id == end {
                    if reasoning {
                        bytes.extend_from_slice(b"</think>");
                        reasoning = false;
                    }
                    label = 0;
                    continue;
                }
                if label == 10 {
                    continue;
                }
                if label == 11 {
                    route.push_str(text);
                    continue;
                }
            }
            if let Some((open, close)) = self.channel {
                if *id == open {
                    bytes.extend_from_slice(b"<think>");
                    label = 1;
                    continue;
                }
                if *id == close {
                    bytes.extend_from_slice(b"</think>");
                    label = 0;
                    continue;
                }
                if label == 1 && text == "thought" {
                    label = 2;
                    continue;
                }
                if label == 2 && text == "\n" {
                    label = 0;
                    continue;
                }
                label = 0;
            }
            // Other families mark their reasoning with their own tokens; the app reads one spelling.
            if let Some(tag) = thinking_marker(text) {
                bytes.extend_from_slice(tag);
                continue;
            }
            if matches!(self.kind(*id), Some(TokenKind::Control)) {
                continue;
            }
            if let Some(byte) = text
                .strip_prefix("<0x")
                .and_then(|x| x.strip_suffix('>'))
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
            {
                bytes.push(byte);
                continue;
            }
            for ch in text.chars() {
                let mapped = if raw { (ch == SPACE_MARK).then_some(b' ') } else { self.byte_decoder.get(&ch).copied() };
                match mapped {
                    Some(byte) => bytes.push(byte),
                    None => {
                        let mut buffer = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if self.family == Family::SentencePiece && self.add_space_prefix {
            return text.strip_prefix(' ').map(str::to_string).unwrap_or(text);
        }
        text
    }
}

/// Reasoning markers of Magistral, Seed-OSS and Kimi, as the `<think>` tags the rest of the app reads.
fn thinking_marker(text: &str) -> Option<&'static [u8]> {
    match text {
        "[THINK]" | "<seed:think>" | "\u{25c1}think\u{25b7}" => Some(b"<think>"),
        "[/THINK]" | "</seed:think>" | "\u{25c1}/think\u{25b7}" => Some(b"</think>"),
        _ => None,
    }
}
