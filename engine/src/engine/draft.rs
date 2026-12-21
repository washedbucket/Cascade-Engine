//! Drafting tokens ahead: repeats from the prompt, a smaller helper model of the same family, or the model's own multi-
//! token prediction head, with a budget that grows on success.

const LONGEST_PATTERN: usize = 4;
const SHORTEST_PATTERN: usize = 2;
const SEARCH_WINDOW: usize = 32_768;

pub fn propose(history: &[u32], limit: usize) -> Vec<u32> {
    let length = history.len();
    if limit == 0 {
        return Vec::new();
    }
    for size in (SHORTEST_PATTERN..=LONGEST_PATTERN).rev() {
        if length <= size {
            continue;
        }
        let pattern = &history[length - size..];
        let floor = length.saturating_sub(SEARCH_WINDOW);
        let mut start = length - size;
        while start > floor {
            start -= 1;
            if &history[start..start + size] == pattern {
                let from = start + size;
                let to = (from + limit).min(length);
                if to > from {
                    return history[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

pub struct Budget {
    ceiling: usize,
    current: usize,
}

impl Budget {
    pub fn new(ceiling: usize) -> Self {
        Self { ceiling, current: ceiling }
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        if accepted == drafted {
            self.current = (self.current + 1).min(self.ceiling);
        } else if accepted == 0 {
            self.current = (self.current / 2).max(1);
        }
    }
}

/// A smaller model of the same family drafts the next tokens and the large one checks them all in one batched pass,
/// the way Strata pairs a helper with its large model. The large model only verifies token ids, so this works for every
/// architecture the engine runs (dense, mixture-of-experts, recurrent or hybrid): the two only need one vocabulary.
pub struct Helper<'a> {
    runtime: super::forward::Runtime<'a>,
    fed: Vec<u32>,
    vocab: usize,
}

impl<'a> Helper<'a> {
    pub fn new(
        target: &super::model::LoadedModel,
        helper: &'a super::model::LoadedModel,
        context: usize,
    ) -> anyhow::Result<Self> {
        same_vocabulary(target, helper)?;
        let context = context.min(helper.context_limit()).max(64);
        Ok(Self {
            runtime: super::forward::Runtime::new(helper, context)?,
            fed: Vec::new(),
            vocab: target.config.vocab,
        })
    }

    /// Up to `limit` greedy guesses that follow `history`, whose last token is the one the large model runs next. The
    /// helper keeps its cache between calls and only runs what changed since the previous guess.
    pub fn propose(&mut self, history: &[u32], limit: usize) -> anyhow::Result<Vec<u32>> {
        let Some(last) = history.len().checked_sub(1) else { return Ok(Vec::new()) };
        if limit == 0 || history.len() + limit >= self.runtime.context() {
            return Ok(Vec::new());
        }
        let shared =
            self.fed.iter().zip(history).take_while(|(a, b)| a == b).count().min(last).min(self.runtime.position());
        self.runtime.truncate(shared)?;
        // A recurrent helper lands on its last anchor, short of what was asked.
        let shared = shared.min(self.runtime.position());
        self.fed.truncate(shared);
        if last > shared {
            self.runtime.prefill(&history[shared..last])?;
            self.fed.extend_from_slice(&history[shared..last]);
        }
        let mut token = history[last];
        let mut out = Vec::with_capacity(limit);
        while out.len() < limit {
            let logits = self.runtime.forward(token)?;
            self.fed.push(token);
            let best = logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i);
            match best {
                Some(best) if best < self.vocab => {
                    token = best as u32;
                    out.push(token);
                }
                _ => break,
            }
        }
        Ok(out)
    }
}

#[allow(clippy::large_enum_variant)]
/// What drafts the guesses the large model checks: a smaller model of the same family, or the model's own
/// multi-token prediction head.
pub enum Drafter<'a> {
    Model(Helper<'a>),
    Mtp(super::generic::Mtp<'a>),
}

impl<'a> Drafter<'a> {
    /// The model's own MTP head, when its file has one; the runtime starts keeping the hidden states it reads.
    pub fn mtp(model: &'a super::model::LoadedModel, runtime: &mut super::forward::Runtime<'_>) -> Option<Self> {
        let head = super::generic::Mtp::new(model, runtime.context()).ok().flatten()?;
        runtime.keep_finals(true).then_some(Self::Mtp(head))
    }

    pub fn propose(
        &mut self,
        history: &[u32],
        runtime: &mut super::forward::Runtime<'_>,
        limit: usize,
    ) -> anyhow::Result<Vec<u32>> {
        match self {
            Self::Model(helper) => helper.propose(history, limit),
            Self::Mtp(head) => {
                let finals = runtime.take_finals();
                head.propose(history, runtime.position(), finals, limit)
            }
        }
    }
}

/// Whether the helper's token ids mean the same text as the large model's; special tokens added at the end may differ.
pub fn same_vocabulary(target: &super::model::LoadedModel, helper: &super::model::LoadedModel) -> anyhow::Result<()> {
    let (a, b) = (&target.tokenizer, &helper.tokenizer);
    let shared = a.vocab_size().min(b.vocab_size());
    anyhow::ensure!(
        shared > 0 && a.vocab_size().abs_diff(b.vocab_size()) <= 1024,
        "the helper has {} tokens and the main model {}; pick a smaller model of the same family",
        b.vocab_size(),
        a.vocab_size()
    );
    let step = (shared / 509).max(1);
    let differ = (0..shared).step_by(step).filter(|&id| a.token_text(id as u32) != b.token_text(id as u32)).count();
    anyhow::ensure!(
        differ == 0,
        "the helper's vocabulary differs from the main model's ({differ} sampled tokens do not match); pick a smaller model of the same family"
    );
    Ok(())
}

/// The smallest other installed GGUF model of the same family as `target`, at most a quarter of its size. The family is
/// the name up to its first size or version mark ("qwen3-32b" and "qwen3-0.6b" share "qwen3"), so the pairing works for
/// any family without a list; the vocabulary check above still has the last word.
pub fn find_helper(target: &std::path::Path, installed: &[(std::path::PathBuf, u64)]) -> Option<std::path::PathBuf> {
    let family = |path: &std::path::Path| -> String {
        let name = path.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        name.split(['-', '_', '.', ' ']).next().unwrap_or("").to_string()
    };
    let size = std::fs::metadata(target).map(|m| m.len()).ok()?;
    let wanted = family(target);
    if wanted.is_empty() {
        return None;
    }
    installed
        .iter()
        .filter(|(path, bytes)| path != target && *bytes > 0 && *bytes * 4 <= size && family(path) == wanted)
        .min_by_key(|(_, bytes)| *bytes)
        .map(|(path, _)| path.clone())
}

/// A small model that drafts for a family: Magnitude ships one with every model; Cascade keeps a catalog of the
/// smallest official model of each family with the same tokenizer and fetches it on request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct CatalogDrafter {
    /// The GGUF architecture names it drafts for.
    pub architectures: &'static [&'static str],
    /// The vocabulary size it shares with them (the vocabulary check still has the last word).
    pub vocabulary: usize,
    pub repo: &'static str,
    pub file: &'static str,
    /// Size of the file, roughly: drafting only pays when the target is several times larger.
    pub bytes: u64,
}

impl CatalogDrafter {
    pub fn url(&self) -> String {
        format!("https://huggingface.co/{}/resolve/main/{}", self.repo, self.file)
    }
}

pub const DRAFTERS: &[CatalogDrafter] = &[
    CatalogDrafter {
        architectures: &["llama"],
        vocabulary: 128_256,
        repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
        file: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        bytes: 808_000_000,
    },
    CatalogDrafter {
        architectures: &["qwen3", "qwen3moe"],
        vocabulary: 151_936,
        repo: "Qwen/Qwen3-0.6B-GGUF",
        file: "Qwen3-0.6B-Q8_0.gguf",
        bytes: 639_000_000,
    },
    CatalogDrafter {
        architectures: &["qwen2"],
        vocabulary: 151_936,
        repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        file: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        bytes: 398_000_000,
    },
    CatalogDrafter {
        architectures: &["gemma3"],
        vocabulary: 262_144,
        repo: "ggml-org/gemma-3-270m-it-GGUF",
        file: "gemma-3-270m-it-Q8_0.gguf",
        bytes: 292_000_000,
    },
];

/// The catalog drafter for a model, when its family has one and the model is clearly larger than the drafter.
pub fn recommended_drafter(model: &super::model::LoadedModel, model_bytes: u64) -> Option<&'static CatalogDrafter> {
    let vocab = model.tokenizer.vocab_size();
    DRAFTERS.iter().find(|d| {
        d.architectures.contains(&model.architecture_name.as_str())
            && vocab.abs_diff(d.vocabulary) <= 1024
            // A model is never its own drafter, and a drafter of similar size costs as much as it saves.
            && model_bytes > 3 * d.bytes
    })
}

#[cfg(test)]
mod helper_tests {
    use super::*;

    #[test]
    fn finds_the_smallest_model_of_the_same_family() {
        let dir = std::env::temp_dir().join(format!("cascade-helper-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let big = dir.join("Qwen3-32B-Q4_K_M.gguf");
        std::fs::write(&big, vec![0u8; 4000]).unwrap();
        let installed = vec![
            (big.clone(), 4000),
            (dir.join("Qwen3-4B-Q4_K_M.gguf"), 900),
            (dir.join("Qwen3-0.6B-Q8_0.gguf"), 300),
            (dir.join("Llama-3.2-1B.gguf"), 100),
            (dir.join("Qwen3-14B.gguf"), 2000),
        ];
        assert_eq!(find_helper(&big, &installed), Some(dir.join("Qwen3-0.6B-Q8_0.gguf")));
        let llama = dir.join("Llama-3.1-70B.gguf");
        std::fs::write(&llama, vec![0u8; 4000]).unwrap();
        assert_eq!(find_helper(&llama, &installed), Some(dir.join("Llama-3.2-1B.gguf")));
        let alone = dir.join("Mistral-7B.gguf");
        std::fs::write(&alone, vec![0u8; 4000]).unwrap();
        assert_eq!(find_helper(&alone, &installed), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
