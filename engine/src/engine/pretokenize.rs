//! Pre-tokenization: each tokenizer family's rules for splitting text into words, numbers and punctuation before BPE.

use super::unicode as u;
use anyhow::{Result, bail};

const WS: u16 = 0x100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Number,
    Letter,
    Punct,
    Newline,
    Cjk,
    HanKana,
    PunctOps,
    PunctOpsTick,
    DeepseekLetter,
    DeepseekPunct,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prefix {
    NotLetterNumber,
    NotLetterPunctSymbol,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Trail {
    None,
    Newlines,
    NewlinesSlash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Alt {
    Contraction { ci: bool },
    Word { prefix: Prefix, marks: bool },
    CaseWord { upper_first: bool, contraction: bool },
    AsciiPunctLetters,
    Digits(usize),
    NonWord { space: bool, punct_symbol: bool, no_newline: bool, marks: bool, trail: Trail },
    NewlineRun,
    OneNewline,
    SpaceNotBefore,
    Spaces,
    Viking,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    Gpt2,
    Llama3 { digits: usize, marks: bool },
    Alts(Vec<Alt>),
    Run { class: Class, max: usize },
    Spaced(Class),
    Triples,
    TrailingSpace,
    Lines,
    NonSpace,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pretokenizer {
    steps: Vec<Step>,
    pub byte_encode: bool,
    pub ignore_merges: bool,
    pub escape_spaces: bool,
    pub newline_words: bool,
}

const LLAMA3: Step = Step::Llama3 { digits: 3, marks: false };
const QWEN2: Step = Step::Llama3 { digits: 1, marks: false };

fn case_words(digits: usize, contraction: bool) -> Step {
    Step::Alts(vec![
        Alt::CaseWord { upper_first: false, contraction },
        Alt::CaseWord { upper_first: true, contraction },
        Alt::Digits(digits),
        Alt::NonWord { space: true, punct_symbol: false, no_newline: false, marks: false, trail: Trail::NewlinesSlash },
        Alt::NewlineRun,
        Alt::SpaceNotBefore,
        Alt::Spaces,
    ])
}

fn deepseek3_words(newline_trail: bool) -> Step {
    let mut alts = vec![
        Alt::AsciiPunctLetters,
        Alt::Word { prefix: Prefix::NotLetterPunctSymbol, marks: true },
        Alt::NonWord {
            space: true,
            punct_symbol: true,
            no_newline: false,
            marks: false,
            trail: if newline_trail { Trail::Newlines } else { Trail::None },
        },
    ];
    if newline_trail {
        alts.push(Alt::NewlineRun);
    } else {
        alts.push(Alt::OneNewline);
    }
    alts.extend([Alt::SpaceNotBefore, Alt::Spaces]);
    Step::Alts(alts)
}

impl Pretokenizer {
    pub fn named(pre: Option<&str>) -> Result<Self> {
        let mut out = Self {
            steps: Vec::new(),
            byte_encode: true,
            ignore_merges: false,
            escape_spaces: false,
            newline_words: false,
        };
        let name = pre.unwrap_or("default");
        out.steps = match name {
            "default" => vec![
                Step::Run { class: Class::PunctOps, max: usize::MAX },
                Step::Gpt2,
                Step::Run { class: Class::Number, max: usize::MAX },
                Step::Triples,
            ],
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0" | "lfm2"
            | "jina-v5-nano" => {
                out.ignore_merges = true;
                vec![LLAMA3]
            }
            "dbrx" | "smaug-bpe" | "glm4" | "chatglm-bpe" => vec![LLAMA3],
            "minicpm5" => {
                out.ignore_merges = true;
                vec![Step::Run { class: Class::Number, max: 3 }, Step::Llama3 { digits: usize::MAX, marks: false }]
            }
            "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "stablelm2" | "hunyuan" | "solar-open" | "megrez"
            | "grok-2" => vec![QWEN2],
            "qwen35" => vec![Step::Llama3 { digits: 1, marks: true }],
            "laguna" => vec![Step::Lines, QWEN2],
            "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de" | "a.x-4.0"
            | "mellum" | "modern-bert" | "jina-v1-en" | "jina-v2-code" | "roberta-bpe" | "mpt" | "olmo" | "jais"
            | "trillion" | "granite-docling" | "exaone4" => vec![Step::Gpt2],
            "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone" | "minerva-7b" | "mellum2" => {
                vec![Step::Run { class: Class::Number, max: 1 }, Step::Gpt2]
            }
            "falcon" => vec![Step::Run { class: Class::PunctOpsTick, max: usize::MAX }, Step::Gpt2, Step::Triples],
            "deepseek-coder" => vec![
                Step::Run { class: Class::Newline, max: 1 },
                Step::Spaced(Class::Letter),
                Step::Spaced(Class::Punct),
                Step::Run { class: Class::Cjk, max: usize::MAX },
                Step::Run { class: Class::Number, max: 1 },
            ],
            "deepseek-llm" => vec![
                Step::Run { class: Class::Newline, max: 1 },
                Step::Spaced(Class::DeepseekLetter),
                Step::Spaced(Class::DeepseekPunct),
                Step::TrailingSpace,
                Step::Run { class: Class::Cjk, max: usize::MAX },
                Step::Run { class: Class::Number, max: usize::MAX },
            ],
            "deepseek-v3" | "hunyuan-dense" | "joyai-llm" | "hy_v4" => vec![
                Step::Run { class: Class::Number, max: 3 },
                Step::Run { class: Class::HanKana, max: usize::MAX },
                deepseek3_words(true),
            ],
            "spark2_5" => vec![
                Step::Run { class: Class::Number, max: 3 },
                Step::Run { class: Class::HanKana, max: usize::MAX },
                deepseek3_words(false),
                Step::Run { class: Class::Number, max: 1 },
            ],
            "tekken" => {
                out.ignore_merges = true;
                vec![case_words(1, false)]
            }
            "gpt-4o" | "llama4" | "kanana2" | "talkie" | "minimax-m2" | "inkling2" => vec![case_words(3, true)],
            "seed-coder" => vec![Step::Alts(vec![
                Alt::Contraction { ci: true },
                Alt::Word { prefix: Prefix::NotLetterNumber, marks: false },
                Alt::Digits(1),
                Alt::NonWord { space: true, punct_symbol: false, no_newline: true, marks: false, trail: Trail::None },
                Alt::NewlineRun,
                Alt::SpaceNotBefore,
                Alt::Spaces,
            ])],
            "bailingmoe" | "bailingmoe2" | "llada-moe" => vec![Step::Alts(vec![
                Alt::Contraction { ci: true },
                Alt::Word { prefix: Prefix::NotLetterNumber, marks: false },
                Alt::Digits(1),
                Alt::NonWord {
                    space: true,
                    punct_symbol: false,
                    no_newline: false,
                    marks: false,
                    trail: Trail::Newlines,
                },
                Alt::NewlineRun,
                Alt::SpaceNotBefore,
                Alt::Spaces,
            ])],
            "ufakzeka" => vec![Step::Alts(vec![
                Alt::Word { prefix: Prefix::NotLetterNumber, marks: false },
                Alt::Digits(1),
                Alt::NonWord {
                    space: true,
                    punct_symbol: false,
                    no_newline: false,
                    marks: false,
                    trail: Trail::Newlines,
                },
                Alt::NewlineRun,
                Alt::SpaceNotBefore,
                Alt::Spaces,
            ])],
            "poro-chat" | "bloom" | "gpt3-finnish" => vec![Step::Alts(vec![Alt::Viking])],
            "viking" => vec![Step::Alts(vec![Alt::Viking]), Step::Run { class: Class::Number, max: 1 }],
            "whitespace" => {
                out.byte_encode = false;
                vec![Step::NonSpace]
            }
            "gemma4" | "granite-embed-multi-311m" | "sarvam-moe" => {
                out.byte_encode = false;
                out.escape_spaces = true;
                out.newline_words = name != "sarvam-moe";
                vec![Step::Lines]
            }
            other => bail!("the {other} pre-tokenizer is not supported yet"),
        };
        Ok(out)
    }

    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let chars: Vec<char> = text.chars().collect();
        let mut bytes = Vec::with_capacity(chars.len() + 1);
        let mut at = 0usize;
        for c in &chars {
            bytes.push(at);
            at += c.len_utf8();
        }
        bytes.push(at);
        let mut pieces = vec![(0usize, chars.len())];
        for step in &self.steps {
            let mut next = Vec::with_capacity(pieces.len() * 2);
            for (lo, hi) in pieces {
                if lo < hi {
                    split_piece(step, &chars, lo, hi, &mut next);
                }
            }
            pieces = next;
        }
        pieces.into_iter().filter(|(lo, hi)| lo < hi).map(|(lo, hi)| &text[bytes[lo]..bytes[hi]]).collect()
    }
}

struct View<'a> {
    chars: &'a [char],
    lo: usize,
    hi: usize,
}

impl View<'_> {
    fn get(&self, i: usize) -> Option<char> {
        (self.lo <= i && i < self.hi).then(|| self.chars[i])
    }

    fn flags(&self, i: usize) -> u16 {
        match self.get(i) {
            Some(c) => u::category(c) as u16 | if u::is_whitespace(c) { WS } else { 0 },
            None => 0,
        }
    }

    fn letter(&self, i: usize) -> bool {
        self.flags(i) & u::LETTER as u16 != 0
    }

    fn number(&self, i: usize) -> bool {
        self.flags(i) & u::NUMBER as u16 != 0
    }

    fn mark(&self, i: usize) -> bool {
        self.flags(i) & u::MARK as u16 != 0
    }

    fn space(&self, i: usize) -> bool {
        self.flags(i) & WS != 0
    }

    fn is(&self, i: usize, c: char) -> bool {
        self.get(i) == Some(c)
    }

    fn newline(&self, i: usize) -> bool {
        matches!(self.get(i), Some('\r' | '\n'))
    }
}

fn lower(c: Option<char>) -> Option<char> {
    c.map(|c| c.to_lowercase().next().unwrap_or(c))
}

fn contraction(v: &View, pos: usize, ci: bool) -> Option<usize> {
    if !v.is(pos, '\'') || pos + 1 >= v.hi {
        return None;
    }
    let fold = |c: Option<char>| if ci { lower(c) } else { c };
    let next = fold(v.get(pos + 1));
    if matches!(next, Some('s' | 't' | 'm' | 'd')) {
        return Some(2);
    }
    if pos + 2 < v.hi {
        let after = fold(v.get(pos + 2));
        if matches!((next, after), (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))) {
            return Some(3);
        }
    }
    None
}

fn emit(out: &mut Vec<(usize, usize)>, prev: &mut usize, end: usize) -> usize {
    let length = end - *prev;
    if length > 0 {
        out.push((*prev, end));
    }
    *prev = end;
    length
}

fn gpt2(v: &View, out: &mut Vec<(usize, usize)>) {
    let mut prev = v.lo;
    let mut pos = v.lo;
    while pos < v.hi {
        if let Some(length) = contraction(v, pos, false) {
            pos += emit(out, &mut prev, pos + length);
            continue;
        }
        let space = v.is(pos, ' ');
        let probe = if space { pos + 1 } else { pos };
        let flags = v.flags(probe);
        let letter = u::LETTER as u16;
        let number = u::NUMBER as u16;
        if flags & letter != 0 || flags & number != 0 {
            let want = if flags & letter != 0 { letter } else { number };
            pos = probe;
            while v.flags(pos) & want != 0 {
                pos += 1;
            }
            emit(out, &mut prev, pos);
            continue;
        }
        let other = |f: u16| f & (WS | letter | number) == 0 && f != 0;
        if other(flags) {
            pos = probe;
            while other(v.flags(pos)) {
                pos += 1;
            }
            emit(out, &mut prev, pos);
            continue;
        }
        let mut spaces = 0;
        while v.space(pos + spaces) {
            spaces += 1;
        }
        if spaces > 1 && v.get(pos + spaces).is_some() {
            pos += spaces - 1;
            emit(out, &mut prev, pos);
            continue;
        }
        if spaces > 0 {
            pos += spaces;
            emit(out, &mut prev, pos);
            continue;
        }
        pos += 1;
        emit(out, &mut prev, pos);
    }
}

fn llama3(v: &View, digits: usize, marks: bool, out: &mut Vec<(usize, usize)>) {
    let mut prev = v.lo;
    let mut pos = v.lo;
    let wordish = |i: usize| v.letter(i) || (marks && v.mark(i));
    while pos < v.hi {
        if let Some(length) = contraction(v, pos, true) {
            pos += emit(out, &mut prev, pos + length);
            continue;
        }
        if !(v.newline(pos) || v.number(pos)) && (wordish(pos) || wordish(pos + 1)) {
            pos += 1;
            while wordish(pos) {
                pos += 1;
            }
            emit(out, &mut prev, pos);
            continue;
        }
        if v.number(pos) {
            let mut start = pos;
            while v.number(pos) {
                pos += 1;
                if pos - start >= digits {
                    emit(out, &mut prev, pos);
                    start = pos;
                }
            }
            emit(out, &mut prev, pos);
            continue;
        }
        let space = v.is(pos, ' ');
        let excluded = WS | u::LETTER as u16 | u::NUMBER as u16 | if marks { u::MARK as u16 } else { 0 };
        let mut probe = v.flags(if space { pos + 1 } else { pos });
        if probe & excluded == 0 && v.flags(pos) != 0 {
            pos += space as usize;
            while probe & excluded == 0 && probe != 0 {
                pos += 1;
                probe = v.flags(pos);
            }
            while v.newline(pos) {
                pos += 1;
            }
            emit(out, &mut prev, pos);
            continue;
        }
        let mut spaces = 0;
        let mut last_newline = 0;
        while v.space(pos + spaces) {
            if v.newline(pos + spaces) {
                last_newline = pos + spaces + 1;
            }
            spaces += 1;
        }
        if last_newline > 0 {
            pos = last_newline;
            emit(out, &mut prev, pos);
            continue;
        }
        if spaces > 1 && v.get(pos + spaces).is_some() {
            pos += spaces - 1;
            emit(out, &mut prev, pos);
            continue;
        }
        if spaces > 0 {
            pos += spaces;
            emit(out, &mut prev, pos);
            continue;
        }
        pos += 1;
        emit(out, &mut prev, pos);
    }
}

fn in_class(c: char, class: Class) -> bool {
    let code = c as u32;
    match class {
        Class::Number => u::is_number(c),
        Class::Letter => u::is_letter(c),
        Class::Punct => u::is_punctuation(c),
        Class::Newline => matches!(c, '\r' | '\n'),
        Class::Cjk => {
            (0x4E00..=0x9FA5).contains(&code) || (0x0800..=0x4E00).contains(&code) || (0xAC00..=0xD7FF).contains(&code)
        }
        Class::HanKana => {
            (0x4E00..=0x9FA5).contains(&code) || (0x3040..=0x309F).contains(&code) || (0x30A0..=0x30FF).contains(&code)
        }
        Class::PunctOps => u::is_punctuation(c) || matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|'),
        Class::PunctOpsTick => u::is_punctuation(c) || matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|' | '`'),
        Class::DeepseekLetter => DEEPSEEK_LETTERS.iter().any(|(a, b)| (*a..=*b).contains(&code)),
        Class::DeepseekPunct => DEEPSEEK_PUNCT.iter().any(|(a, b)| (*a..=*b).contains(&code)),
    }
}

fn upperish(v: &View, i: usize) -> bool {
    v.letter(i) && !v.get(i).is_some_and(|c| c.is_ascii_lowercase())
}

fn lowerish(v: &View, i: usize) -> bool {
    v.letter(i) && !v.get(i).is_some_and(|c| c.is_ascii_uppercase())
}

fn case_word(v: &View, pos: usize, upper_first: bool, with_contraction: bool) -> Option<usize> {
    let body = |start: usize| -> Option<usize> {
        let mut run = start;
        while upperish(v, run) {
            run += 1;
        }
        if upper_first {
            if run == start {
                return None;
            }
            let mut end = run;
            while lowerish(v, end) {
                end += 1;
            }
            return Some(end);
        }
        let mut split = run;
        loop {
            if lowerish(v, split) {
                let mut end = split;
                while lowerish(v, end) {
                    end += 1;
                }
                return Some(end);
            }
            if split == start {
                return None;
            }
            split -= 1;
        }
    };
    let prefixed = !v.newline(pos) && !v.letter(pos) && !v.number(pos) && v.get(pos).is_some();
    let end = match prefixed.then(|| body(pos + 1)).flatten() {
        Some(end) => end,
        None => body(pos)?,
    };
    let extra = if with_contraction { contraction(v, end, true).unwrap_or(0) } else { 0 };
    Some(end + extra - pos)
}

fn alt_match(v: &View, pos: usize, alt: Alt) -> Option<usize> {
    match alt {
        Alt::Contraction { ci } => contraction(v, pos, ci),
        Alt::Word { prefix, marks } => {
            let body = |i: usize| v.letter(i) || (marks && v.mark(i));
            let takes_prefix = match prefix {
                Prefix::NotLetterNumber => v.get(pos).is_some() && !v.newline(pos) && !v.letter(pos) && !v.number(pos),
                Prefix::NotLetterPunctSymbol => {
                    let f = v.flags(pos);
                    v.get(pos).is_some() && !v.newline(pos) && f & (u::LETTER | u::PUNCTUATION | u::SYMBOL) as u16 == 0
                }
            };
            let start = if takes_prefix && body(pos + 1) { pos + 1 } else { pos };
            if !body(start) {
                return None;
            }
            let mut end = start;
            while body(end) {
                end += 1;
            }
            Some(end - pos)
        }
        Alt::CaseWord { upper_first, contraction } => case_word(v, pos, upper_first, contraction),
        Alt::AsciiPunctLetters => {
            if !v.get(pos).is_some_and(|c| c.is_ascii_punctuation())
                || !v.get(pos + 1).is_some_and(|c| c.is_ascii_alphabetic())
            {
                return None;
            }
            let mut end = pos + 1;
            while v.get(end).is_some_and(|c| c.is_ascii_alphabetic()) {
                end += 1;
            }
            Some(end - pos)
        }
        Alt::OneNewline => v.newline(pos).then_some(1),
        Alt::Digits(max) => {
            let mut end = pos;
            while end - pos < max && v.number(end) {
                end += 1;
            }
            (end > pos).then_some(end - pos)
        }
        Alt::NonWord { space, punct_symbol, no_newline, marks, trail } => {
            let member = |i: usize| {
                let f = v.flags(i);
                if f == 0 || (no_newline && v.newline(i)) {
                    return false;
                }
                if punct_symbol {
                    f & (u::PUNCTUATION | u::SYMBOL) as u16 != 0
                } else {
                    f & (WS | u::LETTER as u16 | u::NUMBER as u16 | if marks { u::MARK as u16 } else { 0 }) == 0
                }
            };
            let start = if space && v.is(pos, ' ') && member(pos + 1) { pos + 1 } else { pos };
            if !member(start) {
                return None;
            }
            let mut end = start;
            while member(end) {
                end += 1;
            }
            match trail {
                Trail::None => {}
                Trail::Newlines => {
                    while v.newline(end) {
                        end += 1;
                    }
                }
                Trail::NewlinesSlash => {
                    while v.newline(end) || v.is(end, '/') {
                        end += 1;
                    }
                }
            }
            Some(end - pos)
        }
        Alt::NewlineRun => {
            let mut end = pos;
            let mut last = None;
            while v.space(end) {
                if v.newline(end) {
                    last = Some(end + 1);
                }
                end += 1;
            }
            last.map(|l| l - pos)
        }
        Alt::SpaceNotBefore => {
            let mut end = pos;
            while v.space(end) {
                end += 1;
            }
            let run = end - pos;
            if run == 0 {
                None
            } else if v.get(end).is_none() {
                Some(run)
            } else {
                (run > 1).then_some(run - 1)
            }
        }
        Alt::Spaces => {
            let mut end = pos;
            while v.space(end) {
                end += 1;
            }
            (end > pos).then_some(end - pos)
        }
        Alt::Viking => {
            let member = |i: usize| {
                v.get(i).is_some_and(|c| {
                    !u::is_whitespace(c)
                        && !matches!(
                            c,
                            '(' | '|' | '.' | ',' | '!' | '?' | '…' | '。' | '，' | '、' | '।' | '۔' | '،' | ')'
                        )
                })
            };
            let start = if v.is(pos, ' ') && member(pos + 1) { pos + 1 } else { pos };
            if !member(start) {
                return None;
            }
            let mut end = start;
            while member(end) {
                end += 1;
            }
            Some(end - pos)
        }
    }
}

fn split_piece(step: &Step, chars: &[char], lo: usize, hi: usize, out: &mut Vec<(usize, usize)>) {
    let v = View { chars, lo, hi };
    match step {
        Step::Gpt2 => gpt2(&v, out),
        Step::Llama3 { digits, marks } => llama3(&v, *digits, *marks, out),
        Step::Lines => {
            let mut pos = lo;
            while pos < hi {
                let newline = chars[pos] == '\n';
                let start = pos;
                while pos < hi && (chars[pos] == '\n') == newline {
                    pos += 1;
                }
                out.push((start, pos));
            }
        }
        _ => {
            let mut gap = lo;
            let mut pos = lo;
            while pos < hi {
                let found = match step {
                    Step::Alts(alts) => alts.iter().find_map(|alt| alt_match(&v, pos, *alt)),
                    Step::Run { class, max } => {
                        let mut end = pos;
                        while end < hi && end - pos < *max && in_class(chars[end], *class) {
                            end += 1;
                        }
                        (end > pos).then_some(end - pos)
                    }
                    Step::Spaced(class) => {
                        let start = if u::is_whitespace(chars[pos]) && pos + 1 < hi && in_class(chars[pos + 1], *class)
                        {
                            pos + 1
                        } else {
                            pos
                        };
                        let mut end = start;
                        while end < hi && in_class(chars[end], *class) {
                            end += 1;
                        }
                        (end > start).then_some(end - pos)
                    }
                    Step::Triples => {
                        (pos + 3 <= hi && chars[pos..pos + 3].iter().all(|c| c.is_ascii_digit())).then_some(3)
                    }
                    Step::TrailingSpace => (u::is_whitespace(chars[pos])
                        && chars[pos..hi].iter().all(|c| u::is_whitespace(*c)))
                    .then_some(hi - pos),
                    Step::NonSpace => {
                        let mut end = pos;
                        while end < hi && !u::is_whitespace(chars[end]) {
                            end += 1;
                        }
                        (end > pos).then_some(end - pos)
                    }
                    Step::Gpt2 | Step::Llama3 { .. } | Step::Lines => None,
                };
                match found {
                    Some(length) => {
                        if gap < pos {
                            out.push((gap, pos));
                        }
                        out.push((pos, pos + length));
                        pos += length;
                        gap = pos;
                    }
                    None => pos += 1,
                }
            }
            if gap < hi {
                out.push((gap, hi));
            }
        }
    }
}

static DEEPSEEK_LETTERS: &[(u32, u32)] = &[
    (0x41, 0x5A),
    (0x61, 0x7A),
    (0xB5, 0xB5),
    (0xC0, 0xD6),
    (0xD8, 0xF6),
    (0xF8, 0x1BA),
    (0x1BC, 0x1BF),
    (0x1C4, 0x293),
    (0x295, 0x2AF),
    (0x370, 0x373),
    (0x376, 0x376),
    (0x377, 0x377),
    (0x37B, 0x37D),
    (0x37F, 0x37F),
    (0x386, 0x386),
    (0x388, 0x38A),
    (0x38C, 0x38C),
    (0x38E, 0x3A1),
    (0x3A3, 0x3F5),
    (0x3F7, 0x481),
    (0x48A, 0x52F),
    (0x531, 0x556),
    (0x10A0, 0x10C5),
    (0x13A0, 0x13F5),
    (0x13F8, 0x13FD),
    (0x1C90, 0x1CBA),
    (0x1CBD, 0x1CBF),
    (0x1D00, 0x1D2B),
    (0x1D6B, 0x1D77),
    (0x1D79, 0x1D9A),
    (0x1E00, 0x1F15),
    (0x1F18, 0x1F1D),
    (0x1F20, 0x1F45),
    (0x1F48, 0x1F4D),
    (0x1F50, 0x1F57),
    (0x1F59, 0x1F59),
    (0x1F5B, 0x1F5B),
    (0x1F5D, 0x1F5D),
    (0x1F5F, 0x1F7D),
    (0x1F80, 0x1FB4),
    (0x1FB6, 0x1FBC),
    (0x1FBE, 0x1FBE),
    (0x1FC2, 0x1FC4),
    (0x1FC6, 0x1FCC),
    (0x1FD0, 0x1FD3),
    (0x1FD6, 0x1FDB),
    (0x1FE0, 0x1FEC),
    (0x1FF2, 0x1FF4),
    (0x1FF6, 0x1FFC),
    (0x2102, 0x2102),
    (0x2107, 0x2107),
    (0x210A, 0x2113),
    (0x2115, 0x2115),
    (0x2119, 0x211D),
    (0x2124, 0x2124),
    (0x2126, 0x2126),
    (0x2128, 0x2128),
    (0x212A, 0x212D),
    (0x212F, 0x2134),
    (0x2139, 0x2139),
    (0x213C, 0x213F),
    (0x2145, 0x2149),
    (0x214E, 0x214E),
    (0x2183, 0x2183),
    (0x2184, 0x2184),
    (0x2C00, 0x2C7B),
    (0x2C7E, 0x2CE4),
    (0x2CEB, 0x2CEE),
    (0x2CF2, 0x2CF2),
    (0x2CF3, 0x2CF3),
    (0xA640, 0xA66D),
    (0xA680, 0xA69B),
    (0xA722, 0xA76F),
    (0xA771, 0xA787),
    (0xA78B, 0xA78E),
    (0xAB70, 0xABBF),
    (0xFB00, 0xFB06),
    (0xFB13, 0xFB17),
    (0xFF21, 0xFF3A),
    (0xFF41, 0xFF5A),
    (0x10400, 0x1044F),
    (0x104B0, 0x104D3),
    (0x104D8, 0x104FB),
    (0x10C80, 0x10CB2),
    (0x10CC0, 0x10CF2),
    (0x118A0, 0x118DF),
    (0x1E900, 0x1E943),
];

static DEEPSEEK_PUNCT: &[(u32, u32)] =
    &[(0x21, 0x2F), (0x3A, 0x7E), (0xFF01, 0xFF0F), (0xFF1A, 0xFF5E), (0x2018, 0x201F), (0x3000, 0x3002)];
