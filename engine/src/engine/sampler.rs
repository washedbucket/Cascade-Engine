//! Sampling: penalties (repeat, frequency, presence, DRY), logit bias, top-n-sigma, top-k, typical, top-p, min-p,
//! XTC, temperature (fixed or entropy-driven) and Mirostat 2, and judging drafted tokens so speculative decoding keeps
//! the same distribution. The newer methods follow llama.cpp's `llama-sampler.cpp` (DRY from KoboldCpp) and are off
//! unless their parameter is set.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_window: usize,
    pub seed: u64,
    /// Drops tokens whose probability is below this share of the most likely token's (0 turns it off).
    #[serde(default)]
    pub min_p: f32,
    /// Subtracted once from the logit of every token already in the recent history (0 turns it off).
    #[serde(default)]
    pub presence_penalty: f32,
    /// Subtracted from a token's logit once per time it appears in the recent history (0 turns it off).
    #[serde(default)]
    pub frequency_penalty: f32,
    /// Locally typical sampling: keeps the tokens whose surprise is closest to the distribution's entropy until
    /// they hold this much probability (1 turns it off).
    #[serde(default = "one")]
    pub typical_p: f32,
    /// Keeps tokens within this many standard deviations of the top logit (0 turns it off).
    #[serde(default)]
    pub top_n_sigma: f32,
    /// Exclude Top Choices: with probability `xtc_probability`, every token above `xtc_threshold` except the least
    /// likely of them is removed, steering away from the most predictable words (0 turns it off).
    #[serde(default)]
    pub xtc_probability: f32,
    #[serde(default = "tenth")]
    pub xtc_threshold: f32,
    /// Dynamic temperature: the temperature moves within ± this range with the distribution's normalized entropy,
    /// raised to `dynatemp_exponent` (0 turns it off).
    #[serde(default)]
    pub dynatemp_range: f32,
    #[serde(default = "one")]
    pub dynatemp_exponent: f32,
    /// Mirostat 2: target surprise in bits (0 turns it off; it then replaces top-k, top-p and the other filters).
    #[serde(default)]
    pub mirostat_tau: f32,
    #[serde(default = "tenth")]
    pub mirostat_eta: f32,
    /// DRY ("don't repeat yourself"): a token that would extend a repeat of `dry_allowed_length` or more tokens
    /// loses `dry_multiplier × dry_base^(length − allowed)` (0 turns it off).
    #[serde(default)]
    pub dry_multiplier: f32,
    #[serde(default = "dry_base")]
    pub dry_base: f32,
    #[serde(default = "two")]
    pub dry_allowed_length: usize,
    /// Tokens of history DRY looks at (0 for all of it).
    #[serde(default)]
    pub dry_window: usize,
    /// Tokens that end a repeat for DRY (newlines, colons, quotes): repeats never run across them.
    #[serde(default)]
    pub dry_breakers: Vec<u32>,
    /// Added to the logits of these tokens (negative infinity bans one).
    #[serde(default)]
    pub logit_bias: Vec<(u32, f32)>,
}

fn one() -> f32 {
    1.0
}
fn two() -> usize {
    2
}
fn tenth() -> f32 {
    0.1
}
fn dry_base() -> f32 {
    1.75
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.1,
            repeat_window: 64,
            seed: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            typical_p: 1.0,
            top_n_sigma: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            mirostat_tau: 0.0,
            mirostat_eta: 0.1,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_window: 0,
            dry_breakers: Vec::new(),
            logit_bias: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, repeat_penalty: 1.0, repeat_window: 0, ..Self::default() }
    }

    /// Whether drawing changes state (Mirostat's target, XTC's coin), so a drafted token is judged by drawing one.
    fn stateful(&self) -> bool {
        self.mirostat_tau > 0.0 || self.xtc_probability > 0.0
    }
}

pub struct Sampler {
    params: SamplingParams,
    state: u64,
    candidates: Vec<(u32, f32)>,
    settled: bool,
    /// Mirostat 2's running surprise limit.
    mu: f32,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = if params.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|x| x.as_nanos() as u64)
                .unwrap_or(0x2545_f491_4f6c_dd1d)
                | 1
        } else {
            params.seed
        };
        let mu = 2.0 * params.mirostat_tau;
        Self { params, state: seed, candidates: Vec::new(), settled: false, mu }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    fn next_random(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 11) as f32) / ((1u64 << 53) as f32)
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let Some(total) = self.prepare(logits, history) else { return 0 };
        let token = self.draw(total);
        if self.params.mirostat_tau > 0.0 && !self.settled {
            // Mirostat 2 moves its limit toward the target surprise after every draw.
            let p = self.candidates.iter().find(|c| c.0 == token).map_or(1.0, |c| c.1 / total);
            self.mu -= self.params.mirostat_eta * (-p.max(f32::MIN_POSITIVE).log2() - self.params.mirostat_tau);
        }
        token
    }

    pub fn judge(&mut self, logits: &[f32], history: &[u32], draft: u32) -> Judgement {
        if self.params.stateful() && self.params.temperature > 0.0 {
            // Drawing a token and keeping the draft only when they match samples exactly the same distribution.
            let token = self.sample(logits, history);
            return if token == draft { Judgement::Accept } else { Judgement::Replace(token) };
        }
        let Some(total) = self.prepare(logits, history) else { return Judgement::Replace(0) };
        let position = self.candidates.iter().position(|candidate| candidate.0 == draft);
        if self.params.temperature <= 0.0 {
            let best = self.candidates[0].0;
            return if best == draft { Judgement::Accept } else { Judgement::Replace(best) };
        }
        let Some(position) = position else { return Judgement::Replace(self.draw(total)) };
        let share = self.candidates[position].1 / total;
        if self.next_random() < share {
            return Judgement::Accept;
        }
        let removed = self.candidates.remove(position).1;
        let rest = total - removed;
        if self.candidates.is_empty() || rest <= 0.0 {
            return Judgement::Accept;
        }
        Judgement::Replace(self.draw(rest))
    }

    /// Repeat, frequency and presence penalties as llama.cpp applies them: once per distinct token in the window,
    /// the frequency part scaled by how often it appears.
    fn penalize(&mut self, history: &[u32]) {
        let p = &self.params;
        if p.repeat_window == 0 || (p.repeat_penalty == 1.0 && p.frequency_penalty == 0.0 && p.presence_penalty == 0.0)
        {
            return;
        }
        let start = history.len().saturating_sub(p.repeat_window);
        let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for token in &history[start..] {
            *counts.entry(*token).or_default() += 1;
        }
        for (token, count) in counts {
            let Some(slot) = self.candidates.get_mut(token as usize) else { continue };
            if p.repeat_penalty > 0.0 && p.repeat_penalty != 1.0 {
                slot.1 = if slot.1 > 0.0 { slot.1 / p.repeat_penalty } else { slot.1 * p.repeat_penalty };
            }
            slot.1 -= count as f32 * p.frequency_penalty + p.presence_penalty;
        }
    }

    /// DRY, after KoboldCpp and llama.cpp: for each token that would extend a repeated run of at least the allowed
    /// length, a penalty growing exponentially with the run. Runs stop at breaker tokens.
    fn dry(&mut self, history: &[u32]) {
        let p = &self.params;
        if p.dry_multiplier == 0.0 || p.dry_base < 1.0 {
            return;
        }
        let window = if p.dry_window == 0 { history.len() } else { p.dry_window.min(history.len()) };
        let tail = &history[history.len() - window..];
        let n = tail.len();
        if n <= p.dry_allowed_length {
            return;
        }
        // The newest breaker limits how long a repeat ending at the end can be.
        let limit = tail.iter().rev().position(|t| p.dry_breakers.contains(t)).unwrap_or(n);
        if limit < p.dry_allowed_length {
            return;
        }
        // For each earlier position j, the length of the match between the run ending at j and the run ending at
        // the end of the history (reverse Z-function); the token after j would extend that match.
        let rat = |i: usize| tail[n - 1 - i];
        let mut z = vec![0usize; n];
        let (mut lt, mut rt) = (0usize, 0usize);
        for k in 1..n {
            let mut len = 0;
            if k <= rt && rt > 0 {
                len = z[k - lt].min(rt - k + 1);
            }
            while k + len < n && rat(len) == rat(k + len) {
                len += 1;
            }
            if len > 0 && k + len - 1 > rt {
                lt = k;
                rt = k + len - 1;
            }
            z[k] = len.min(limit);
        }
        let mut longest: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for (k, &len) in z.iter().enumerate().skip(1) {
            if len >= p.dry_allowed_length {
                // The run ends k tokens before the newest one; the token right after it would continue the repeat.
                let next = tail[n - k];
                let entry = longest.entry(next).or_default();
                *entry = (*entry).max(len);
            }
        }
        let max_exponent = if p.dry_base > 1.000_001 { (88.722_84 / p.dry_base.ln()) as usize } else { 0 };
        for (token, len) in longest {
            if p.dry_breakers.contains(&token) {
                continue;
            }
            let Some(slot) = self.candidates.get_mut(token as usize) else { continue };
            let mut exponent = len - p.dry_allowed_length;
            if max_exponent > 0 {
                exponent = exponent.min(max_exponent);
            }
            slot.1 -= p.dry_multiplier * p.dry_base.powi(exponent as i32);
        }
    }

    fn prepare(&mut self, logits: &[f32], history: &[u32]) -> Option<f32> {
        if logits.is_empty() {
            return None;
        }
        self.settled = true;
        self.candidates.clear();
        self.candidates.extend(logits.iter().copied().enumerate().map(|(id, value)| (id as u32, value)));
        for (token, bias) in self.params.logit_bias.clone() {
            if let Some(slot) = self.candidates.get_mut(token as usize) {
                slot.1 += bias;
            }
        }
        self.penalize(history);
        self.dry(history);

        if self.params.temperature <= 0.0 {
            let best = self
                .candidates
                .iter()
                .copied()
                .fold((0u32, f32::NEG_INFINITY), |best, item| if item.1 > best.1 { item } else { best });
            self.candidates.clear();
            self.candidates.push((best.0, 1.0));
            return Some(1.0);
        }

        // Top-n-sigma on the raw logits: tokens far below the top, measured in standard deviations, are dropped.
        if self.params.top_n_sigma > 0.0 && self.candidates.len() > 1 {
            let finite: Vec<f32> = self.candidates.iter().map(|c| c.1).filter(|v| v.is_finite()).collect();
            if !finite.is_empty() {
                let mean = finite.iter().sum::<f32>() / finite.len() as f32;
                let deviation = (finite.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / finite.len() as f32).sqrt();
                let top = finite.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let floor = top - self.params.top_n_sigma * deviation;
                self.candidates.retain(|c| c.1 >= floor);
            }
        }
        self.candidates.retain(|c| c.1 > f32::NEG_INFINITY);
        if self.candidates.is_empty() {
            return None;
        }

        let mirostat = self.params.mirostat_tau > 0.0;
        let limit = if self.params.top_k == 0 || mirostat {
            self.candidates.len()
        } else {
            self.params.top_k.min(self.candidates.len())
        };
        if limit < self.candidates.len() {
            self.candidates.select_nth_unstable_by(limit - 1, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(limit);
        }
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let peak = self.candidates[0].1;
        let temperature = self.temperature();
        let inverse_temperature = 1.0 / temperature;
        let mut total = 0.0f32;
        for candidate in self.candidates.iter_mut() {
            candidate.1 = ((candidate.1 - peak) * inverse_temperature).exp();
            total += candidate.1;
        }
        self.settled = false;
        if total <= 0.0 {
            self.settled = true;
            self.candidates.truncate(1);
            self.candidates[0].1 = 1.0;
            return Some(1.0);
        }

        if mirostat {
            // Mirostat 2: drop tokens more surprising than the running limit.
            let keep = self
                .candidates
                .iter()
                .take_while(|c| -(c.1 / total).max(f32::MIN_POSITIVE).log2() <= self.mu)
                .count()
                .max(1);
            self.candidates.truncate(keep);
            return Some(self.candidates.iter().map(|x| x.1).sum());
        }

        let typical = self.params.typical_p;
        if typical < 1.0 && self.candidates.len() > 1 {
            let entropy: f32 =
                self.candidates.iter().map(|c| c.1 / total).filter(|q| *q > 0.0).map(|q| -q * q.ln()).sum();
            let mut order: Vec<(usize, f32)> = self
                .candidates
                .iter()
                .enumerate()
                .map(|(i, c)| (i, (-(c.1 / total).max(f32::MIN_POSITIVE).ln() - entropy).abs()))
                .collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut running = 0.0;
            let mut kept = Vec::new();
            for (index, _) in order {
                running += self.candidates[index].1 / total;
                kept.push(self.candidates[index]);
                if running > typical {
                    break;
                }
            }
            kept.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            self.candidates = kept;
            total = self.candidates.iter().map(|x| x.1).sum();
        }

        let min_p = self.params.min_p.clamp(0.0, 1.0);
        if min_p > 0.0 {
            let peak = self.candidates[0].1;
            let keep = self.candidates.iter().take_while(|candidate| candidate.1 >= min_p * peak).count().max(1);
            self.candidates.truncate(keep);
            total = self.candidates.iter().map(|x| x.1).sum();
        }

        let top_p = self.params.top_p.clamp(0.0, 1.0);
        if top_p < 1.0 {
            let mut running = 0.0f32;
            let mut keep = 0usize;
            for candidate in self.candidates.iter() {
                running += candidate.1 / total;
                keep += 1;
                if running >= top_p {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
            total = self.candidates.iter().map(|x| x.1).sum();
        }

        if self.params.xtc_probability > 0.0
            && self.params.xtc_threshold <= 0.5
            && self.candidates.len() > 1
            && self.next_random() < self.params.xtc_probability
        {
            // Every token above the threshold but the least likely of them goes.
            let above = self.candidates.iter().take_while(|c| c.1 / total >= self.params.xtc_threshold).count();
            if above > 1 {
                self.candidates.drain(..above - 1);
                total = self.candidates.iter().map(|x| x.1).sum();
            }
        }
        Some(total)
    }

    /// The fixed temperature, or llama.cpp's dynamic one: higher when the candidates are spread out, lower when one
    /// stands out, measured by their normalized entropy at temperature 1.
    fn temperature(&self) -> f32 {
        let p = &self.params;
        if p.dynatemp_range <= 0.0 || self.candidates.len() < 2 {
            return p.temperature.max(1e-6);
        }
        let peak = self.candidates[0].1;
        let weights: Vec<f32> = self.candidates.iter().map(|c| (c.1 - peak).exp()).collect();
        let total: f32 = weights.iter().sum();
        let entropy: f32 = weights.iter().map(|w| w / total).filter(|q| *q > 0.0).map(|q| -q * q.ln()).sum();
        let normalized = entropy / (self.candidates.len() as f32).ln();
        let (low, high) = ((p.temperature - p.dynatemp_range).max(0.0), p.temperature + p.dynatemp_range);
        (low + (high - low) * normalized.powf(p.dynatemp_exponent)).max(1e-6)
    }

    fn draw(&mut self, total: f32) -> u32 {
        if self.settled {
            return self.candidates[0].0;
        }
        let threshold = self.next_random() * total;
        let mut running = 0.0f32;
        for candidate in self.candidates.iter() {
            running += candidate.1;
            if running >= threshold {
                return candidate.0;
            }
        }
        self.candidates.last().map(|x| x.0).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Judgement {
    Accept,
    Replace(u32),
}

pub fn softmax(values: &mut [f32]) {
    let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - peak).exp();
        total += *value;
    }
    if total > 0.0 {
        for value in values.iter_mut() {
            *value /= total;
        }
    }
}

pub fn log_softmax_at(values: &[f32], index: usize) -> f32 {
    let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = values.iter().map(|value| (value - peak).exp()).sum();
    values.get(index).copied().unwrap_or(f32::NEG_INFINITY) - peak - total.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_penalizes_the_token_that_would_extend_a_repeat() {
        // History "a b c x a b": emitting c would repeat "a b c"; DRY must push c below d.
        let params = SamplingParams { dry_multiplier: 2.0, ..SamplingParams::greedy() };
        let mut sampler = Sampler::new(params);
        let logits = [0.0, 0.0, 1.0, 0.5, 0.0];
        assert_eq!(sampler.sample(&logits, &[0, 1, 2, 4, 0, 1]), 3);
        // A breaker in the run lifts the penalty.
        let mut broken =
            Sampler::new(SamplingParams { dry_multiplier: 2.0, dry_breakers: vec![1], ..SamplingParams::greedy() });
        assert_eq!(broken.sample(&logits, &[0, 1, 2, 4, 0, 1]), 2);
    }

    #[test]
    fn penalties_count_each_token_once_and_frequency_by_count() {
        let mut sampler = Sampler::new(SamplingParams {
            repeat_penalty: 2.0,
            frequency_penalty: 0.3,
            repeat_window: 8,
            ..SamplingParams::greedy()
        });
        // Token 0 seen three times: 3.0 / 2 - 0.9 = 0.6 < token 1's 0.7.
        assert_eq!(sampler.sample(&[3.0, 0.7], &[0, 0, 0]), 1);
    }

    #[test]
    fn top_n_sigma_and_xtc_and_typical_keep_sensible_sets() {
        let logits = [10.0, 9.5, 2.0, 1.0, 0.0, -1.0];
        let mut sigma = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            top_n_sigma: 1.0,
            seed: 3,
            ..SamplingParams::default()
        });
        // Tokens 0 and 1 are both above 10%; XTC removes token 0 every time.
        for _ in 0..50 {
            assert!(sigma.sample(&logits, &[]) <= 1);
        }
        let mut xtc = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            xtc_probability: 1.0,
            xtc_threshold: 0.1,
            seed: 5,
            ..SamplingParams::default()
        });
        for _ in 0..50 {
            assert_ne!(xtc.sample(&logits, &[]), 0);
        }
        let mut typical = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            typical_p: 0.5,
            seed: 7,
            ..SamplingParams::default()
        });
        for _ in 0..50 {
            assert!(typical.sample(&logits, &[]) <= 1);
        }
    }

    #[test]
    fn mirostat_and_dynamic_temperature_draw_valid_tokens() {
        let logits: Vec<f32> = (0..50).map(|i| -(i as f32) * 0.3).collect();
        let mut mirostat = Sampler::new(SamplingParams {
            temperature: 1.0,
            repeat_penalty: 1.0,
            mirostat_tau: 3.0,
            seed: 9,
            ..SamplingParams::default()
        });
        let mut dynamic = Sampler::new(SamplingParams {
            temperature: 0.8,
            repeat_penalty: 1.0,
            dynatemp_range: 0.5,
            seed: 11,
            ..SamplingParams::default()
        });
        for _ in 0..100 {
            assert!(mirostat.sample(&logits, &[]) < 50);
            assert!(dynamic.sample(&logits, &[]) < 50);
        }
        assert!(mirostat.mu.is_finite());
    }
}
