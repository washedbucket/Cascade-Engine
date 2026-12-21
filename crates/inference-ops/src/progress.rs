//! What a running generation reports to, and the random numbers it starts from.

/// Progress and cancellation.
pub trait Watch: Sync {
    fn stage(&self, _what: &str) {}
    fn step(&self, _done: usize, _total: usize) {}
    fn cancelled(&self) -> bool {
        false
    }
}

pub struct Silent;
impl Watch for Silent {}

/// A gaussian random stream (xorshift and Box-Muller), the same on every machine.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn fill(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let (a, b) = (self.uniform(), self.uniform());
            let r = (-2.0 * a.ln()).sqrt();
            out.push((r * (2.0 * std::f64::consts::PI * b).cos()) as f32);
            out.push((r * (2.0 * std::f64::consts::PI * b).sin()) as f32);
        }
        out.truncate(n);
        out
    }
}
