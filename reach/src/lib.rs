//! Reach: the whole position system of a rotary model, and reading past the context it was trained on without
//! retraining.
//!
//! Models such as Llama, Qwen and Gemma were trained with rotary positions: their weights read a token's place from
//! how its query and key are turned. That turn cannot be left out at inference (the model would no longer see order),
//! so Reach owns it entirely: the per-pair frequencies ([`frequencies`]), the angles at a position ([`angles`]), the
//! turn itself ([`rotate`]), a file's own declared scaling reproduced exactly ([`Declared`]: linear, Llama 3 factors
//! and the ramp files call YaRN), and the stretch past the trained length. The engine has no rotary or YaRN code of
//! its own; every path (CPU, CUDA, wgpu, WebGPU) takes its angles from here.
//!
//! Each rotary pair is slowed by how many full turns it made during training: pairs that never finished a turn are
//! slowed by the whole factor, pairs that turned many times keep their speed, and pairs in between are slowed
//! geometrically along a smooth curve. Queries past the trained length are sharpened by the log of how far they
//! reach, so attention stays as focused as it was inside the trained window.
//!
//! ```text
//! use cascade_reach::Reach;
//! // A model trained on 4096 tokens, read at 16384.
//! let reach = Reach::for_lengths(4096, 16384).unwrap();
//! let mut freqs: Vec<f32> = (0..64).map(|i| 10000f32.powf(-(i as f32) / 64.0)).collect();
//! reach.apply(&mut freqs);
//! ```

/// How a model trained on `trained` tokens is stretched by `factor`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reach {
    pub factor: f32,
    pub trained: f32,
}

impl Reach {
    /// Pairs that turned at most this many times during training are slowed by the whole factor.
    const SLOW: f32 = 1.0;
    /// Pairs that turned at least this many times keep their trained speed.
    const KEEP: f32 = 32.0;

    /// The stretch that lets a model trained on `trained` tokens read `capacity`, or `None` when it already can.
    pub fn for_lengths(trained: usize, capacity: usize) -> Option<Self> {
        let trained = trained.max(1);
        (capacity > trained).then(|| Self { factor: capacity as f32 / trained as f32, trained: trained as f32 })
    }

    /// The share of the factor a pair turning at `freq` radians per token is slowed by, from 0 to 1.
    pub fn share(&self, freq: f32) -> f32 {
        let turns = self.trained * freq / std::f32::consts::TAU;
        if turns <= Self::SLOW {
            return 1.0;
        }
        if turns >= Self::KEEP {
            return 0.0;
        }
        let t = (turns.ln() - Self::SLOW.ln()) / (Self::KEEP.ln() - Self::SLOW.ln());
        1.0 - t * t * (3.0 - 2.0 * t)
    }

    /// The factor a pair turning at `freq` is multiplied by (1 for pairs that keep their speed).
    pub fn slowdown(&self, freq: f32) -> f32 {
        if self.factor <= 1.0 {
            return 1.0;
        }
        1.0 / self.factor.powf(self.share(freq))
    }

    /// Slows each rotary frequency (radians per token) by its share of the factor.
    pub fn apply(&self, freqs: &mut [f32]) {
        if self.factor <= 1.0 {
            return;
        }
        for f in freqs.iter_mut() {
            *f /= self.factor.powf(self.share(*f));
        }
    }

    /// Query sharpening as `(scale, floor, offset)`: 1 inside the trained length, then `1 + ln(k + 1) / ln(trained)`
    /// for positions `k` trained lengths further on. A query at position `p` is multiplied by
    /// `ln(floor((p + offset) / floor) + 1) * scale + 1`.
    pub fn temperature(&self) -> (f32, f32, f32) {
        (1.0 / self.trained.max(2.0).ln(), self.trained, 0.0)
    }

    /// The sharpening factor of a query at `position`, from [`Reach::temperature`].
    pub fn sharpening(&self, position: usize) -> f32 {
        let (scale, floor, offset) = self.temperature();
        (((position as f32 + offset) / floor).floor() + 1.0).ln() * scale + 1.0
    }
}

/// How the two values of a rotary pair are laid out in a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Pair i is (2i, 2i + 1): Llama's original layout.
    Pairs,
    /// Pair i is (i, i + half): GPT-NeoX's layout, used by Qwen, Gemma and most others.
    Halves,
}

/// The ramp a model file declares for itself (GGUF `rope.scaling.type = yarn`): the model was trained with it, so it is
/// reproduced exactly up to the length it declares. Past that length Reach takes over (see [`Rotary::new`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Declared {
    pub ext_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_context: f32,
}

impl Declared {
    /// The magnitude correction the declared ramp applies to every angle's sine and cosine.
    pub fn magnitude(&self, freq_scale: f32) -> f32 {
        if self.ext_factor == 0.0 {
            return 1.0;
        }
        1.0 + 0.1 * (1.0 / freq_scale).ln()
    }

    fn corrections(&self, dims: usize, base: f32) -> [f32; 2] {
        let corr =
            |beta: f32| dims as f32 * (self.original_context / (beta * std::f32::consts::TAU)).ln() / (2.0 * base.ln());
        [corr(self.beta_fast).floor().max(0.0), corr(self.beta_slow).ceil().min(dims as f32 - 1.0)]
    }
}

/// Rotary frequencies (radians per token) of `dims / 2` pairs at `base`, divided by per-pair `factors` when the file
/// carries them (Llama 3's `rope_freqs`).
pub fn frequencies(dims: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    (0..dims / 2)
        .map(|i| {
            let theta = base.powf(-2.0 * i as f32 / dims as f32);
            match factors.and_then(|f| f.get(i)) {
                Some(f) if *f != 0.0 => theta / *f,
                _ => theta,
            }
        })
        .collect()
}

/// Rotary angles for positions on a grid of axes (image and video models): token `t` sits at
/// `positions[t * axes.len() + a]` on axis `a` (fractions allowed), and axis `a` turns `axes[a]` values with the
/// frequencies of `base`. Returns cosines and sines per token, axis after axis, `sum(axes) / 2` pairs each.
pub fn grid_angles(positions: &[f32], axes: &[usize], base: f32) -> (Vec<f32>, Vec<f32>) {
    let freqs: Vec<Vec<f32>> = axes.iter().map(|d| frequencies(*d, base, None)).collect();
    let pairs: usize = axes.iter().sum::<usize>() / 2;
    let tokens = positions.len() / axes.len().max(1);
    let (mut cos, mut sin) = (Vec::with_capacity(tokens * pairs), Vec::with_capacity(tokens * pairs));
    for t in 0..tokens {
        for (a, f) in freqs.iter().enumerate() {
            let p = f64::from(positions[t * axes.len() + a]);
            for w in f {
                let (s, c) = (p * f64::from(*w)).sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }
    }
    (cos, sin)
}

/// `count` frequencies spread geometrically from pi/2 to `base * pi/2`, for positions given as fractions of the
/// largest one (LTX-2).
pub fn spread_frequencies(count: usize, base: f64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let lin = if count > 1 { i as f64 / (count - 1) as f64 } else { 0.0 };
            (base.powf(lin) * std::f64::consts::FRAC_PI_2) as f32
        })
        .collect()
}

/// Cosines and sines of every pair at `position`: `freq_scale` is a declared linear scale (1 for none), `magnitude`
/// multiplies both (a declared ramp's correction, or 1), and `declared` blends interpolated and extrapolated angles
/// along the file's ramp.
pub fn angles(
    freqs: &[f32],
    dims: usize,
    position: usize,
    freq_scale: f32,
    base: f32,
    magnitude: f32,
    declared: Option<Declared>,
) -> (Vec<f32>, Vec<f32>) {
    let half = dims / 2;
    let mut sin = vec![0.0f32; half];
    let mut cos = vec![0.0f32; half];
    let ramp = declared
        .filter(|d| d.ext_factor != 0.0)
        .map(|d| (d.ext_factor, d.corrections(dims, base), d.magnitude(freq_scale)));
    for i in 0..half.min(freqs.len()) {
        let extrap = position as f32 * freqs[i];
        let interp = freq_scale * extrap;
        let (angle, m) = match ramp {
            Some((ext, corr, extra)) => {
                let y = (i as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
                let blend = (1.0 - y.clamp(0.0, 1.0)) * ext;
                (interp * (1.0 - blend) + extrap * blend, magnitude * extra)
            }
            None => (interp, magnitude),
        };
        sin[i] = angle.sin() * m;
        cos[i] = angle.cos() * m;
    }
    (cos, sin)
}

/// Turns every head of `values` (heads of `head` values, the first `dims` of each rotated) by the angles; `back`
/// turns the other way (undoing a turn, as DeepSeek V4's compressed attention needs).
pub fn rotate(values: &mut [f32], head: usize, dims: usize, layout: Layout, cos: &[f32], sin: &[f32], back: bool) {
    let half = dims / 2;
    for chunk in values.chunks_mut(head) {
        for i in 0..half {
            let (a, b) = match layout {
                Layout::Pairs => (2 * i, 2 * i + 1),
                Layout::Halves => (i, i + half),
            };
            let s = if back { -sin[i] } else { sin[i] };
            let (x0, x1) = (chunk[a], chunk[b]);
            chunk[a] = x0 * cos[i] - x1 * s;
            chunk[b] = x0 * s + x1 * cos[i];
        }
    }
}

/// One rotary table: the frequencies a model was trained with, its declared scaling, and Reach's stretch when the
/// context is longer than the model was trained (or declared) for.
#[derive(Debug, Clone, PartialEq)]
pub struct Rotary {
    pub dims: usize,
    pub base: f32,
    pub freq_scale: f32,
    pub declared: Option<Declared>,
    pub reach: Option<Reach>,
    freqs: Vec<f32>,
}

impl Rotary {
    /// A table of `dims` rotated values at `base`. `trained` is the length the model reads as trained: its
    /// training length, or the length its declared scaling reaches (training length × 1 / `freq_scale`). A context
    /// longer than that is stretched by Reach on top of whatever the file declares, so neither a declared ramp nor
    /// a plain table ever runs past what it covers.
    pub fn new(
        dims: usize,
        base: f32,
        factors: Option<&[f32]>,
        freq_scale: f32,
        declared: Option<Declared>,
        trained: usize,
        capacity: usize,
    ) -> Self {
        let mut freqs = frequencies(dims, base, factors);
        let freq_scale = if freq_scale > 0.0 { freq_scale } else { 1.0 };
        let covered = match declared {
            Some(d) if d.ext_factor != 0.0 => (d.original_context / freq_scale) as usize,
            _ => (trained as f32 / freq_scale) as usize,
        }
        .max(trained);
        let reach = Reach::for_lengths(covered, capacity);
        if let Some(reach) = reach {
            // Reach slows pairs as the model sees them, after any declared linear scale.
            for f in freqs.iter_mut() {
                let seen = *f * freq_scale;
                *f *= reach.slowdown(seen);
            }
        }
        Self { dims, base, freq_scale, declared, reach, freqs }
    }

    pub fn frequencies(&self) -> &[f32] {
        &self.freqs
    }

    /// Fills `sin` and `cos` (`dims / 2` each) for `position`.
    pub fn fill(&self, position: usize, sin: &mut [f32], cos: &mut [f32]) {
        let (c, s) = angles(&self.freqs, self.dims, position, self.freq_scale, self.base, 1.0, self.declared);
        sin[..s.len()].copy_from_slice(&s);
        cos[..c.len()].copy_from_slice(&c);
    }

    /// How much a query at `position` is sharpened (1 inside the covered length).
    pub fn sharpening(&self, position: usize) -> f32 {
        self.reach.map_or(1.0, |r| r.sharpening(position))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotary_matches_the_plain_turn_inside_the_trained_length() {
        let rotary = Rotary::new(8, 10000.0, None, 1.0, None, 4096, 2048);
        assert!(rotary.reach.is_none());
        let (mut sin, mut cos) = (vec![0.0; 4], vec![0.0; 4]);
        rotary.fill(7, &mut sin, &mut cos);
        assert!((sin[0] - 7f32.sin()).abs() < 1e-6 && (cos[0] - 7f32.cos()).abs() < 1e-6);
        let mut head = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        rotate(&mut head, 8, 8, Layout::Halves, &cos, &sin, false);
        rotate(&mut head, 8, 8, Layout::Halves, &cos, &sin, true);
        assert!((head[0] - 1.0).abs() < 1e-6 && head[4].abs() < 1e-6);
    }

    #[test]
    fn reach_stacks_on_a_declared_scale_past_its_length() {
        // Linear scale 1/4 on a 4k model covers 16k: no stretch at 16k, Reach at 64k.
        assert!(Rotary::new(64, 10000.0, None, 0.25, None, 4096, 16384).reach.is_none());
        let far = Rotary::new(64, 10000.0, None, 0.25, None, 4096, 65536);
        assert_eq!(far.reach.unwrap().factor, 4.0);
        assert!(far.sharpening(70000) > 1.0 && far.sharpening(1000) == 1.0);
    }

    #[test]
    fn reach_slows_only_the_pairs_that_need_it() {
        let reach = Reach { factor: 4.0, trained: 4096.0 };
        let fast = 1.0f32;
        let slow = std::f32::consts::TAU / 8192.0;
        let mut f = vec![fast, slow];
        reach.apply(&mut f);
        assert_eq!(f[0], fast);
        assert!((f[1] - slow / 4.0).abs() < 1e-9);
        let mid = std::f32::consts::TAU * 6.0 / 4096.0;
        let share = reach.share(mid);
        assert!(share > 0.0 && share < 1.0);
        assert!(reach.share(mid * 2.0) < share);
    }

    #[test]
    fn reach_sharpens_queries_only_past_the_trained_length() {
        let reach = Reach { factor: 2.0, trained: 4096.0 };
        assert_eq!(reach.sharpening(4095), 1.0);
        assert!(reach.sharpening(5000) > 1.0);
    }

    #[test]
    fn no_stretch_is_needed_inside_the_trained_length() {
        assert!(Reach::for_lengths(4096, 4096).is_none());
        assert_eq!(Reach::for_lengths(4096, 8192).unwrap().factor, 2.0);
    }
}
