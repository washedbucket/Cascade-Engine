//! Tests of tokenizers: BPE round trips, merge order, spaces, and number splitting.

use inference_engine::engine::gguf::Gguf;
use inference_engine::engine::tokenizer::{Family, Tokenizer};

fn string_bytes(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

struct Meta {
    payload: Vec<u8>,
    count: u64,
}

impl Meta {
    fn new() -> Self {
        Self { payload: Vec::new(), count: 0 }
    }

    fn add(&mut self, key: &str, type_id: u32, value: &[u8]) {
        self.payload.extend_from_slice(&string_bytes(key));
        self.payload.extend_from_slice(&type_id.to_le_bytes());
        self.payload.extend_from_slice(value);
        self.count += 1;
    }

    fn string(&mut self, key: &str, value: &str) {
        self.add(key, 8, &string_bytes(value));
    }

    fn u32(&mut self, key: &str, value: u32) {
        self.add(key, 4, &value.to_le_bytes());
    }

    fn bool(&mut self, key: &str, value: bool) {
        self.add(key, 7, &[value as u8]);
    }

    fn string_array(&mut self, key: &str, values: &[String]) {
        let mut payload = 8u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            payload.extend_from_slice(&string_bytes(value));
        }
        self.add(key, 9, &payload);
    }

    fn f32_array(&mut self, key: &str, values: &[f32]) {
        let mut payload = 6u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            payload.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        self.add(key, 9, &payload);
    }

    fn u32_array(&mut self, key: &str, values: &[u32]) {
        let mut payload = 4u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        self.add(key, 9, &payload);
    }

    fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&self.payload);
        let padding = (32 - (out.len() % 32)) % 32;
        out.resize(out.len() + padding, 0);
        out
    }
}

fn byte_token(byte: u8) -> String {
    let printable = (0x21..=0x7e).contains(&byte) || (0xa1..=0xac).contains(&byte) || (0xae..=0xff).contains(&byte);
    if printable {
        char::from_u32(byte as u32).unwrap().to_string()
    } else {
        let mut extra = 0u32;
        for value in 0..256u32 {
            let candidate = value as u8;
            let candidate_printable = (0x21..=0x7e).contains(&candidate)
                || (0xa1..=0xac).contains(&candidate)
                || (0xae..=0xff).contains(&candidate);
            if candidate_printable {
                continue;
            }
            if candidate == byte {
                return char::from_u32(256 + extra).unwrap().to_string();
            }
            extra += 1;
        }
        unreachable!()
    }
}

fn bpe_tokenizer(pre: &str, merges: &[&str]) -> Tokenizer {
    let mut tokens: Vec<String> = (0..256u32).map(|b| byte_token(b as u8)).collect();
    tokens.push("<|endoftext|>".to_string());
    let eos = (tokens.len() - 1) as u32;
    for merge in merges {
        let (left, right) = merge.split_once(' ').unwrap();
        tokens.push(format!("{left}{right}"));
    }
    let mut kinds: Vec<u32> = vec![1; tokens.len()];
    kinds[eos as usize] = 3;
    let mut meta = Meta::new();
    meta.string("general.architecture", "llama");
    meta.string("tokenizer.ggml.model", "gpt2");
    meta.string("tokenizer.ggml.pre", pre);
    meta.string_array("tokenizer.ggml.tokens", &tokens);
    meta.u32_array("tokenizer.ggml.token_type", &kinds);
    meta.string_array("tokenizer.ggml.merges", &merges.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    meta.u32("tokenizer.ggml.eos_token_id", eos);
    meta.bool("tokenizer.ggml.add_bos_token", false);
    let bytes = meta.build();
    Tokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap()
}

fn spm_tokenizer() -> Tokenizer {
    let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let mut scores = vec![0.0f32, 0.0, 0.0];
    let mut kinds = vec![2u32, 3, 3];
    for byte in 0..256u32 {
        tokens.push(format!("<0x{:02X}>", byte as u8));
        scores.push(0.0);
        kinds.push(6);
    }
    for (piece, score) in [
        ("\u{2581}", -1.0f32),
        ("h", -2.0),
        ("e", -2.0),
        ("l", -2.0),
        ("o", -2.0),
        ("\u{2581}h", -0.9),
        ("\u{2581}he", -0.8),
        ("\u{2581}hel", -0.7),
        ("\u{2581}hell", -0.6),
        ("\u{2581}hello", -0.5),
        ("el", -4.0),
        ("ll", -5.0),
    ] {
        tokens.push(piece.to_string());
        scores.push(score);
        kinds.push(1);
    }
    let mut meta = Meta::new();
    meta.string("general.architecture", "llama");
    meta.string("tokenizer.ggml.model", "llama");
    meta.string_array("tokenizer.ggml.tokens", &tokens);
    meta.f32_array("tokenizer.ggml.scores", &scores);
    meta.u32_array("tokenizer.ggml.token_type", &kinds);
    meta.u32("tokenizer.ggml.bos_token_id", 1);
    meta.u32("tokenizer.ggml.eos_token_id", 2);
    meta.u32("tokenizer.ggml.unknown_token_id", 0);
    meta.bool("tokenizer.ggml.add_bos_token", true);
    let bytes = meta.build();
    Tokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap()
}

#[test]
fn bpe_round_trips_every_input_it_encodes() {
    let tokenizer =
        bpe_tokenizer("gpt-2", &["h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"]);
    assert_eq!(tokenizer.family(), Family::Bpe);
    for text in [
        "hello world",
        "Hello, World! 123",
        "  leading and   inner   spaces  ",
        "tabs\tand\nnewlines\r\n",
        "unicode: çğüöşı 日本語 🚀 ",
        "mixed123numbers456789",
        "it's a test, isn't it? I'd say I'll try",
        "",
        "\u{0}\u{1}control",
    ] {
        let ids = tokenizer.encode(text, true);
        assert_eq!(tokenizer.decode(&ids), text, "round trip failed for {text:?}");
    }
}

#[test]
fn bpe_applies_merges_by_rank_and_reaches_the_longest_token() {
    let tokenizer = bpe_tokenizer("gpt-2", &["h e", "he l", "hel l", "hell o"]);
    let ids = tokenizer.encode("hello", false);
    assert_eq!(ids.len(), 1);
    assert_eq!(tokenizer.token_text(ids[0]), Some("hello"));
    let split = tokenizer.encode("helloo", false);
    assert_eq!(split.iter().filter_map(|id| tokenizer.token_text(*id)).collect::<String>(), "helloo");
}

#[test]
fn bpe_keeps_leading_space_with_the_following_word() {
    let tokenizer = bpe_tokenizer("gpt-2", &["Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"]);
    let ids = tokenizer.encode(" world", false);
    assert_eq!(ids.len(), 1);
    assert_eq!(tokenizer.token_text(ids[0]), Some("Ġworld"));
}

#[test]
fn digit_grouped_pretokenizer_splits_long_numbers() {
    let grouped = bpe_tokenizer("llama-bpe", &["1 2", "12 3", "4 5", "45 6"]);
    let ids = grouped.encode("123456", false);
    let pieces: Vec<&str> = ids.iter().filter_map(|id| grouped.token_text(*id)).collect();
    assert_eq!(pieces, vec!["123", "456"]);
    let ungrouped = bpe_tokenizer("gpt-2", &["1 2", "12 3", "123 4", "1234 5", "12345 6"]);
    assert_eq!(ungrouped.encode("123456", false).len(), 1);
}

#[test]
fn special_tokens_are_matched_before_byte_encoding() {
    let tokenizer = bpe_tokenizer("gpt-2", &["h e", "he l", "hel l", "hell o"]);
    let eos = tokenizer.eos().unwrap();
    let ids = tokenizer.encode("hello<|endoftext|>hello", false);
    assert!(ids.contains(&eos));
    assert_eq!(ids.iter().filter(|id| **id == eos).count(), 1);
    assert_eq!(tokenizer.decode(&ids), "hellohello");
}

#[test]
fn bpe_adds_specials_only_when_requested() {
    let tokenizer = bpe_tokenizer("gpt-2", &[]);
    assert!(!tokenizer.adds_bos());
    assert_eq!(tokenizer.encode("a", true), tokenizer.encode("a", false));
}

#[test]
fn sentencepiece_merges_by_score_and_prefixes_a_space() {
    let tokenizer = spm_tokenizer();
    assert_eq!(tokenizer.family(), Family::SentencePiece);
    let ids = tokenizer.encode("hello", true);
    assert_eq!(ids.first(), tokenizer.bos().as_ref());
    let pieces: Vec<&str> = ids[1..].iter().filter_map(|id| tokenizer.token_text(*id)).collect();
    assert_eq!(pieces, vec!["\u{2581}hello"]);
    assert_eq!(tokenizer.decode(&ids), "hello");
}

#[test]
fn sentencepiece_falls_back_to_byte_tokens_for_unknown_characters() {
    let tokenizer = spm_tokenizer();
    let ids = tokenizer.encode("hé", false);
    assert_eq!(tokenizer.decode(&ids), "hé");
    let ids = tokenizer.encode("日", false);
    assert_eq!(tokenizer.token_text(ids[0]), Some("\u{2581}"));
    assert!(ids[1..].iter().all(|id| tokenizer.token_text(*id).unwrap().starts_with("<0x")));
    assert_eq!(tokenizer.decode(&ids), "日");
}

#[test]
fn tokenizer_requires_an_embedded_vocabulary() {
    let mut meta = Meta::new();
    meta.string("general.architecture", "llama");
    let bytes = meta.build();
    let error = Tokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap_err().to_string();
    assert!(error.contains("tokenizer"), "{error}");

    let mut unsupported = Meta::new();
    unsupported.string("tokenizer.ggml.model", "rwkv");
    unsupported.string_array("tokenizer.ggml.tokens", &["a".to_string()]);
    let bytes = unsupported.build();
    assert!(Tokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).is_err());
}
