//! Text generation for diffusion language models (Dream, LLaDA, LLaDA-MoE, RND1), following llama.cpp's diffusion
//! example: the answer starts as mask tokens after the prompt, every step runs the whole sequence with attention
//! that sees both ways, and the masked positions the model is surest about are filled in, until none are left.

use super::forward::Runtime;
use super::model::LoadedModel;
use anyhow::{Context, Result, ensure};

/// How a step scores its candidates; the surest ones are unmasked first (llama.cpp's algorithm numbers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// Unmask a random share of positions, each with its sampled token (Dream's "origin").
    Origin,
    /// Highest probability of the sampled token.
    Confidence,
    /// Lowest entropy of the distribution.
    Entropy,
    /// Largest gap between the two most likely tokens.
    Margin,
    Random,
}

/// How many positions a step unmasks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Schedule {
    /// Dream: a share of what is left that grows as the noise level falls from 1 to `eps`.
    Timestep { eps: f32 },
    /// LLaDA: the answer is filled block by block (left to right), an even number of tokens per step.
    Blocks { length: usize },
}

#[derive(Debug, Clone)]
pub struct Params {
    pub length: usize,
    pub steps: usize,
    pub schedule: Schedule,
    pub algorithm: Algorithm,
    /// Above 0, positions are picked at random weighted by confidence instead of strictly by rank.
    pub algorithm_temperature: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Classifier-free guidance against the same sequence with the prompt masked; 0 turns it off.
    pub guidance: f32,
    pub seed: u64,
}

impl Params {
    /// llama.cpp's defaults for the model: Dream-style models (logits shifted by one) take the timestep schedule,
    /// LLaDA-style ones blocks of 32; one step per answer token.
    pub fn for_model(
        spec: &super::recipe::DiffusionSpec,
        answer: usize,
        sampling: &super::sampler::SamplingParams,
    ) -> Self {
        // The answer never grows past `answer` (it has to fit the context), so blocks round down.
        let answer = answer.max(1);
        let schedule = if spec.shift_logits {
            Schedule::Timestep { eps: 1e-3 }
        } else {
            Schedule::Blocks { length: 32.min(answer) }
        };
        let length = match schedule {
            Schedule::Blocks { length } => answer / length * length,
            Schedule::Timestep { .. } => answer,
        };
        Self {
            length,
            steps: length,
            schedule,
            algorithm: Algorithm::Confidence,
            algorithm_temperature: 0.0,
            temperature: sampling.temperature,
            top_k: sampling.top_k,
            top_p: sampling.top_p,
            guidance: 0.0,
            seed: sampling.seed,
        }
    }
}

/// A small fast generator (SplitMix64); diffusion sampling only needs uniform draws.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// One position's choice: the sampled token and the distribution it came from (after top-k, top-p, temperature).
struct Choice {
    token: u32,
    probability: f32,
    /// The two largest probabilities and the entropy, for the margin and entropy scores.
    first: f32,
    second: f32,
    entropy: f32,
}

fn choose(logits: &[f32], params: &Params, random: &mut Random) -> Choice {
    let mut order: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
    let k = if params.top_k > 0 { params.top_k.min(order.len()) } else { order.len() };
    if k < order.len() {
        order.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        order.truncate(k);
    }
    order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let temperature = if params.temperature > 0.0 { params.temperature } else { 1.0 };
    let top = order[0].1;
    let mut probs: Vec<f32> = order.iter().map(|(_, l)| ((l - top) / temperature).exp()).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    if params.top_p < 1.0 {
        let mut running = 0.0;
        let keep = probs
            .iter()
            .position(|p| {
                running += p;
                running >= params.top_p
            })
            .map_or(probs.len(), |i| i + 1);
        probs.truncate(keep);
        order.truncate(keep);
        let total: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= total);
    }
    // Greedy at temperature 0, as llama.cpp's chain without a temperature stage still samples but from a
    // near-one-hot distribution; a fixed choice keeps runs reproducible.
    let pick = if params.temperature <= 0.0 {
        0
    } else {
        let draw = random.next();
        let mut running = 0.0;
        probs
            .iter()
            .position(|p| {
                running += p;
                draw < running
            })
            .unwrap_or(probs.len() - 1)
    };
    let entropy = -probs.iter().map(|&p| p * (p + 1e-10).ln()).sum::<f32>();
    Choice {
        token: order[pick].0,
        probability: probs[pick],
        first: probs[0],
        second: probs.get(1).copied().unwrap_or(0.0),
        entropy,
    }
}

fn score(choice: &Choice, algorithm: Algorithm, random: &mut Random) -> f32 {
    match algorithm {
        Algorithm::Confidence | Algorithm::Origin => choice.probability,
        // llama.cpp ranks by the negated sum of p·ln p, so more spread distributions rank higher.
        Algorithm::Entropy => choice.entropy,
        Algorithm::Margin => choice.first - choice.second,
        Algorithm::Random => random.next(),
    }
}

fn transfer_count(step: usize, steps: usize, masked: usize, schedule: Schedule, per_step: &[usize]) -> usize {
    match schedule {
        Schedule::Timestep { eps } => {
            let t = 1.0 - step as f32 / steps as f32 * (1.0 - eps);
            let s = 1.0 - (step + 1) as f32 / steps as f32 * (1.0 - eps);
            let share = if step + 1 < steps { 1.0 - s / t } else { 1.0 };
            (masked as f32 * share) as usize
        }
        Schedule::Blocks { .. } => per_step.get(step).copied().unwrap_or(masked / (steps - step).max(1)),
    }
}

/// The logits that predict position `pos`: Dream-style models predict each token from the position before it.
fn row(runtime: &mut Runtime<'_>, pos: usize, shift: bool) -> Result<Vec<f32>> {
    let index = if shift { pos.saturating_sub(1) } else { pos };
    Ok(runtime.verified_logits(index)?.to_vec())
}

/// Logits for every position of `tokens`, run from an empty cache (a diffusion step sees the whole sequence).
fn run(runtime: &mut Runtime<'_>, tokens: &[u32]) -> Result<()> {
    runtime.reset();
    runtime.verify(tokens)
}

/// Fills `params.length` masked positions after `prompt`; `on_step(step, steps, tokens)` returns false to stop.
pub fn generate(
    model: &LoadedModel,
    runtime: &mut Runtime<'_>,
    prompt: &[u32],
    params: &Params,
    on_step: &mut dyn FnMut(usize, usize, &[u32]) -> bool,
) -> Result<Vec<u32>> {
    let spec = model
        .recipe
        .as_ref()
        .and_then(|r| r.diffusion.clone())
        .context("this model is not a diffusion language model")?;
    ensure!(!prompt.is_empty(), "the prompt produced no tokens");
    ensure!(params.length > 0 && params.steps > 0, "a diffusion run needs at least one token and one step");
    let n = prompt.len();
    let total = n + params.length;
    ensure!(
        total <= runtime.context(),
        "the prompt and answer ({total} tokens) do not fit in a context of {}",
        runtime.context()
    );
    let mut tokens: Vec<u32> = prompt.iter().copied().chain(std::iter::repeat_n(spec.mask, params.length)).collect();
    let mut random = Random(params.seed);
    let (blocks, steps_per_block) = match params.schedule {
        Schedule::Blocks { length } => {
            ensure!(
                params.length.is_multiple_of(length),
                "the answer length must be a whole number of blocks of {length}"
            );
            let blocks = params.length / length;
            (blocks, params.steps.div_ceil(blocks).max(1))
        }
        Schedule::Timestep { .. } => (1, params.steps),
    };
    let total_steps = blocks * steps_per_block;
    for block in 0..blocks {
        let (start, end) = match params.schedule {
            Schedule::Blocks { length } => (n + block * length, (n + (block + 1) * length).min(total)),
            Schedule::Timestep { .. } => (0, total),
        };
        let per_step = if matches!(params.schedule, Schedule::Blocks { .. }) {
            let masked = tokens[start..end].iter().filter(|&&t| t == spec.mask).count();
            (0..steps_per_block).map(|i| masked / steps_per_block + usize::from(i < masked % steps_per_block)).collect()
        } else {
            Vec::new()
        };
        for step in 0..steps_per_block {
            if !on_step(block * steps_per_block + step, total_steps, &tokens) {
                return Ok(tokens[n..].to_vec());
            }
            let masked: Vec<usize> = (start..end).filter(|&i| tokens[i] == spec.mask).collect();
            if masked.is_empty() {
                break;
            }
            // Rows for the masked positions, guided against the same sequence with the prompt masked when asked.
            run(runtime, &tokens)?;
            let mut rows: Vec<Vec<f32>> =
                masked.iter().map(|&pos| row(runtime, pos, spec.shift_logits)).collect::<Result<_>>()?;
            if params.guidance > 0.0 {
                let mut free = tokens.clone();
                free[..n].iter_mut().for_each(|t| *t = spec.mask);
                run(runtime, &free)?;
                for (r, &pos) in rows.iter_mut().zip(&masked) {
                    let u = row(runtime, pos, spec.shift_logits)?;
                    r.iter_mut().zip(&u).for_each(|(c, u)| *c = u + (params.guidance + 1.0) * (*c - u));
                }
            }
            let count =
                transfer_count(step, steps_per_block, masked.len(), params.schedule, &per_step).min(masked.len());
            if params.algorithm == Algorithm::Origin {
                let share = count as f32 / masked.len() as f32;
                for (r, &pos) in rows.iter().zip(&masked) {
                    if random.next() < share {
                        tokens[pos] = choose(r, params, &mut random).token;
                    }
                }
                continue;
            }
            let choices: Vec<Choice> = rows.iter().map(|r| choose(r, params, &mut random)).collect();
            let mut ranked: Vec<(f32, usize)> =
                choices.iter().enumerate().map(|(i, c)| (score(c, params.algorithm, &mut random), i)).collect();
            if params.algorithm_temperature <= 0.0 {
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for &(_, i) in ranked.iter().take(count) {
                    tokens[masked[i]] = choices[i].token;
                }
            } else {
                // Draw positions one at a time, weighted by softmax(confidence / temperature), without repeats.
                let top = ranked.iter().map(|r| r.0).fold(f32::MIN, f32::max);
                let mut weights: Vec<f32> =
                    ranked.iter().map(|r| ((r.0 - top) / params.algorithm_temperature).exp()).collect();
                for _ in 0..count {
                    let total: f32 = weights.iter().sum();
                    if total <= 0.0 {
                        break;
                    }
                    let draw = random.next() * total;
                    let mut running = 0.0;
                    let pick = weights
                        .iter()
                        .position(|w| {
                            running += w;
                            draw < running
                        })
                        .unwrap_or(weights.len() - 1);
                    let i = ranked[pick].1;
                    tokens[masked[i]] = choices[i].token;
                    weights[pick] = 0.0;
                }
            }
        }
    }
    Ok(tokens[n..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_unmask_everything_by_the_last_step() {
        // The timestep schedule hands over whatever is left on its last step.
        let mut left = 100;
        for step in 0..10 {
            left -= transfer_count(step, 10, left, Schedule::Timestep { eps: 1e-3 }, &[]);
        }
        assert_eq!(left, 0);
        let per: Vec<usize> = (0..4).map(|i| 10 / 4 + usize::from(i < 10 % 4)).collect();
        assert_eq!(per.iter().sum::<usize>(), 10);
    }

    #[test]
    fn greedy_choice_takes_the_largest_logit() {
        let params = Params {
            length: 1,
            steps: 1,
            schedule: Schedule::Blocks { length: 1 },
            algorithm: Algorithm::Confidence,
            algorithm_temperature: 0.0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            guidance: 0.0,
            seed: 1,
        };
        let c = choose(&[0.1, 3.0, -1.0, 2.0], &params, &mut Random(1));
        assert_eq!(c.token, 1);
        assert!(c.probability > c.second && c.entropy > 0.0);
    }
}
