//! The Cascade adapter: a way to fine-tune a frozen (and possibly quantized) model by training a few small matrices
//! per projection, with the arithmetic its training and merging share.
//!
//! For a frozen projection `y = x Wᵀ` the adapter computes
//!
//! ```text
//! y = (1 + m) ⊙ (x Wᵀ) + s · (x Aᵀ) Bᵀ
//! ```
//!
//! - `m` (one value per output) rescales what the frozen weight already computes, which DoRA-style magnitude
//!   training shows carries much of what fine-tuning changes, at the cost of one vector.
//! - `A` (`rank x inputs`) and `B` (`outputs x rank`) are the low-rank path of LoRA. `B` starts at zero and learns
//!   [`B_RATE`] times faster than `A` (LoRA+), and the path is scaled by `alpha / sqrt(rank)` (rsLoRA) so larger
//!   ranks stay stable.
//!
//! Merged into the model it is `W' = diag(1 + m) W + s · B A`, exactly the trained function, so a merged model runs
//! at the base model's speed. Classic LoRA (`alpha / rank · B A`, no magnitude) is [`Method::Lora`].

use serde::{Deserialize, Serialize};

/// Which adapter trains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Method {
    /// The Cascade adapter: magnitude plus a low-rank path scaled by `alpha / sqrt(rank)` whose `B` learns
    /// [`B_RATE`] times faster than `A`.
    #[default]
    #[serde(alias = "cascade")]
    Cascade,
    /// Classic LoRA: `alpha / rank · B(A x)`.
    Lora,
}

/// How much faster the Cascade adapter's `B` matrix learns than `A`.
pub const B_RATE: f32 = 4.0;

impl Method {
    /// The low-rank path's scale for `alpha` and `rank`.
    pub fn scale(self, alpha: f32, rank: usize) -> f32 {
        match self {
            Method::Cascade => alpha / (rank.max(1) as f32).sqrt(),
            Method::Lora => alpha / rank.max(1) as f32,
        }
    }

    /// Whether the method trains a per-output magnitude.
    pub fn has_magnitude(self) -> bool {
        self == Method::Cascade
    }

    /// The learning-rate multiplier of `B` relative to `A`.
    pub fn b_rate(self) -> f32 {
        if self == Method::Cascade { B_RATE } else { 1.0 }
    }

    /// The name the adapter files carry (`adapter.type`). Cascade adapters keep the tag of the files written before
    /// the rename, so every adapter trained so far still merges.
    pub fn tag(self) -> &'static str {
        match self {
            Method::Cascade => "cascade",
            Method::Lora => "lora",
        }
    }
}

/// `A` is drawn uniformly from `[-bound, bound]` (Kaiming-uniform for its input width); `B` and `m` start at zero, so
/// a fresh adapter leaves the model unchanged.
pub fn a_bound(inputs: usize) -> f32 {
    1.0 / (inputs.max(1) as f32).sqrt()
}

/// Combines one row of outputs in place: `low` holds `(x Aᵀ) Bᵀ` and becomes `(1 + m) ⊙ base + scale · low`.
pub fn combine(low: &mut [f32], base: &[f32], magnitude: Option<&[f32]>, scale: f32) {
    match magnitude {
        Some(m) => low.iter_mut().zip(base).zip(m).for_each(|((y, w), m)| *y = (1.0 + m) * w + scale * *y),
        None => low.iter_mut().zip(base).for_each(|(y, w)| *y = w + scale * *y),
    }
}

/// The magnitude's gradient for one row: `grad ⊙ base`, added into `dm`.
pub fn magnitude_grad(dm: &mut [f32], grad: &[f32], base: &[f32]) {
    for ((d, g), b) in dm.iter_mut().zip(grad).zip(base) {
        *d += g * b;
    }
}

#[allow(clippy::too_many_arguments)]
/// Merges the adapter into row `output` of the weight (`inputs` values), at `strength` (0 is the base model, 1 the
/// trained one): `(1 + strength · m) w + strength · scale · Σ_r B[output, r] A[r]`.
pub fn merge_row(
    row: &mut [f32],
    output: usize,
    a: &[f32],
    b: &[f32],
    magnitude: Option<&[f32]>,
    rank: usize,
    scale: f32,
    strength: f32,
) {
    let inputs = row.len();
    let gain = 1.0 + strength * magnitude.map_or(0.0, |m| m[output]);
    if gain != 1.0 {
        row.iter_mut().for_each(|x| *x *= gain);
    }
    for r in 0..rank {
        let coefficient = b[output * rank + r] * scale * strength;
        if coefficient != 0.0 {
            for (x, av) in row.iter_mut().zip(&a[r * inputs..(r + 1) * inputs]) {
                *x += coefficient * av;
            }
        }
    }
}

/// The adapted projection of one input row, computed plainly: the reference the fused training kernels and the
/// merge are checked against. `w` is `outputs x inputs`.
pub fn reference(
    x: &[f32],
    w: &[f32],
    a: &[f32],
    b: &[f32],
    magnitude: Option<&[f32]>,
    rank: usize,
    scale: f32,
) -> Vec<f32> {
    let inputs = x.len();
    let outputs = w.len() / inputs;
    let dot = |row: &[f32]| row.iter().zip(x).map(|(p, q)| p * q).sum::<f32>();
    let base: Vec<f32> = (0..outputs).map(|o| dot(&w[o * inputs..(o + 1) * inputs])).collect();
    let low_a: Vec<f32> = (0..rank).map(|r| dot(&a[r * inputs..(r + 1) * inputs])).collect();
    let mut low: Vec<f32> = (0..outputs).map(|o| (0..rank).map(|r| b[o * rank + r] * low_a[r]).sum()).collect();
    combine(&mut low, &base, magnitude, scale);
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect()
    }

    #[test]
    fn merging_gives_exactly_the_trained_function() {
        let (inputs, outputs, rank) = (5, 4, 2);
        let (x, w, a, b, m) = (
            values(inputs, 1.0),
            values(inputs * outputs, 2.0),
            values(rank * inputs, 3.0),
            values(outputs * rank, 4.0),
            values(outputs, 5.0),
        );
        let scale = Method::Cascade.scale(8.0, rank);
        let adapted = reference(&x, &w, &a, &b, Some(&m), rank, scale);
        let mut merged = w.clone();
        for (o, row) in merged.chunks_mut(inputs).enumerate() {
            merge_row(row, o, &a, &b, Some(&m), rank, scale, 1.0);
        }
        let plain = reference(&x, &merged, &vec![0.0; rank * inputs], &vec![0.0; outputs * rank], None, rank, 0.0);
        for (p, q) in adapted.iter().zip(&plain) {
            assert!((p - q).abs() < 1e-5);
        }
    }

    #[test]
    fn a_fresh_adapter_changes_nothing_and_strength_zero_is_the_base_model() {
        let (inputs, outputs, rank) = (3, 2, 2);
        let (x, w, a) = (values(inputs, 1.0), values(inputs * outputs, 2.0), values(rank * inputs, 3.0));
        let fresh = reference(&x, &w, &a, &vec![0.0; outputs * rank], Some(&[0.0, 0.0]), rank, 1.0);
        let base = reference(&x, &w, &a, &vec![0.0; outputs * rank], None, rank, 0.0);
        assert_eq!(fresh, base);
        let mut row = w[..inputs].to_vec();
        merge_row(&mut row, 0, &a, &values(outputs * rank, 9.0), Some(&[0.5, 0.5]), rank, 2.0, 0.0);
        assert_eq!(row, w[..inputs]);
    }

    #[test]
    fn scales_follow_rslora_and_lora() {
        assert_eq!(Method::Cascade.scale(16.0, 16), 4.0);
        assert_eq!(Method::Lora.scale(16.0, 16), 1.0);
        assert_eq!(Method::Cascade.b_rate(), B_RATE);
    }
}
