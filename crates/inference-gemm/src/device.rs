//! Training on NVIDIA and AMD GPUs (the `cuda` and `rocm` features): forward and gradient passes of dense projections
//! in a device session. Without those features the session does nothing and training stays on the processor.

use super::gemm::Source;
use anyhow::Result;
use std::sync::atomic::{AtomicU64, Ordering};

static GENERATION: AtomicU64 = AtomicU64::new(0);

const MIN_WORK: usize = 1 << 22;

pub fn advance() {
    GENERATION.fetch_add(1, Ordering::Relaxed);
}

pub struct Session(());

impl Drop for Session {
    fn drop(&mut self) {
        imp::finish();
    }
}

pub fn begin() -> Session {
    imp::begin();
    Session(())
}

pub fn status() -> Option<String> {
    imp::status()
}

fn worth(tokens: usize, rows: usize, cols: usize) -> bool {
    tokens.saturating_mul(rows).saturating_mul(cols) >= MIN_WORK
}

pub fn forward(w: &Source<'_>, x: &[f32], tokens: usize, cols: usize) -> Option<Result<Vec<f32>>> {
    let rows = w.rows(cols);
    if !worth(tokens, rows, cols) {
        return None;
    }
    imp::forward(w, x, tokens, rows, cols).map(Ok)
}

pub fn input_grad(w: &Source<'_>, g: &[f32], tokens: usize, cols: usize) -> Option<Result<Vec<f32>>> {
    let rows = w.rows(cols);
    if !worth(tokens, rows, cols) {
        return None;
    }
    imp::input_grad(w, g, tokens, rows, cols).map(Ok)
}

pub fn weight_grad(g: &[f32], x: &[f32], tokens: usize, rows: usize, cols: usize) -> Option<Vec<f32>> {
    if !worth(tokens, rows, cols) {
        return None;
    }
    imp::weight_grad(g, x, tokens, rows, cols)
}

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
mod imp {
    use super::Source;

    pub fn begin() {}

    pub fn finish() {}

    pub fn status() -> Option<String> {
        None
    }

    pub fn forward(_: &Source<'_>, _: &[f32], _: usize, _: usize, _: usize) -> Option<Vec<f32>> {
        None
    }

    pub fn input_grad(_: &Source<'_>, _: &[f32], _: usize, _: usize, _: usize) -> Option<Vec<f32>> {
        None
    }

    pub fn weight_grad(_: &[f32], _: &[f32], _: usize, _: usize, _: usize) -> Option<Vec<f32>> {
        None
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod imp {
    use super::{GENERATION, Source};
    use crate::engine::quant;
    use crate::kernels::cuda::{Buffer, Context, HostBuffer, TrainGemm};
    use anyhow::{Context as _, Result};
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    const RESERVE: u64 = 512 << 20;

    struct Resident {
        buffer: Buffer,
        half: bool,
        generation: u64,
        rows: usize,
        cols: usize,
    }

    struct Accel {
        ctx: Context,
        resident: HashMap<usize, Resident>,
        used: u64,
        budget: u64,
        work: [Option<Buffer>; 3],
        pinned: [Option<HostBuffer>; 3],
    }

    static ACCEL: Mutex<Option<Accel>> = Mutex::new(None);
    static USERS: Mutex<usize> = Mutex::new(0);

    fn lock() -> std::sync::MutexGuard<'static, Option<Accel>> {
        ACCEL.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn begin() {
        let mut users = USERS.lock().unwrap_or_else(|e| e.into_inner());
        *users += 1;
        let mut slot = lock();
        if slot.is_some() || crate::engine::resources::gpu_disabled() {
            return;
        }
        let Ok(ctx) = Context::new() else { return };
        let free = ctx.free_bytes().unwrap_or(0);
        let mut budget = (free as f64 * 0.85) as u64;
        budget = budget.saturating_sub(RESERVE);
        if let Some(cap) = crate::engine::resources::vram_bytes() {
            budget = budget.min(cap);
        }
        if budget == 0 {
            return;
        }
        *slot = Some(Accel {
            ctx,
            resident: HashMap::new(),
            used: 0,
            budget,
            work: [None, None, None],
            pinned: [None, None, None],
        });
    }

    pub fn finish() {
        let mut users = USERS.lock().unwrap_or_else(|e| e.into_inner());
        *users = users.saturating_sub(1);
        let mut slot = lock();
        if *users == 0 {
            *slot = None;
        } else if let Some(accel) = slot.as_mut() {
            accel.resident.clear();
            accel.used = 0;
        }
    }

    pub fn status() -> Option<String> {
        let slot = lock();
        let accel = slot.as_ref()?;
        Some(format!("GPU holds {} MB of weights", accel.used >> 20))
    }

    impl Accel {
        fn work(&mut self, index: usize, bytes: usize) -> Result<()> {
            if self.work[index].as_ref().is_none_or(|b| b.bytes() < bytes) {
                self.work[index] = None;
                self.work[index] = Some(self.ctx.alloc(bytes.next_power_of_two())?);
            }
            if self.pinned[index].as_ref().is_none_or(|b| b.bytes() < bytes) {
                self.pinned[index] = None;
                self.pinned[index] = Some(self.ctx.alloc_host(bytes.next_power_of_two())?);
            }
            Ok(())
        }

        fn stage(&mut self, index: usize, values: &[f32]) -> Result<()> {
            let bytes = std::mem::size_of_val(values);
            self.work(index, bytes)?;
            let host = self.pinned[index].as_mut().context("missing pinned buffer")?;
            host.write(values)?;
            let buffer = self.work[index].as_ref().context("missing device buffer")?;
            self.ctx.upload_pinned(buffer, self.pinned[index].as_ref().context("missing pinned buffer")?, bytes)
        }

        fn fetch(&mut self, index: usize, count: usize) -> Result<Vec<f32>> {
            let bytes = count * 4;
            let buffer = self.work[index].as_ref().context("missing device buffer")?;
            let host = self.pinned[index].as_mut().context("missing pinned buffer")?;
            self.ctx.download_pinned(host, buffer, bytes)?;
            self.ctx.sync()?;
            let mut out = vec![0.0f32; count];
            host.read(&mut out)?;
            Ok(out)
        }

        fn weights(&mut self, w: &Source<'_>, rows: usize, cols: usize) -> Result<Option<usize>> {
            let (key, half, generation) = match w {
                Source::Quant(t) => (t.bytes.as_ptr() as usize, true, 0),
                Source::Param(v) => (v.as_ptr() as usize, false, GENERATION.load(Ordering::Relaxed)),
                Source::Dense(_) => return Ok(None),
            };
            if let Some(r) = self.resident.get(&key) {
                if r.rows != rows || r.cols != cols || r.half != half {
                    return Ok(None);
                }
                if r.generation == generation {
                    return Ok(Some(key));
                }
            } else {
                let bytes = (rows * cols * if half { 2 } else { 4 }) as u64;
                if self.used + bytes > self.budget {
                    return Ok(None);
                }
                let buffer = self.ctx.alloc(bytes as usize)?;
                self.used += bytes;
                self.resident.insert(key, Resident { buffer, half, generation: u64::MAX, rows, cols });
            }
            let resident = self.resident.get_mut(&key).context("resident weight vanished")?;
            match w {
                Source::Quant(t) => {
                    let block = 256.min(rows);
                    let mut values = vec![0.0f32; block * cols];
                    let mut bits: Vec<u8> = Vec::with_capacity(rows * cols * 2);
                    let stride = t.row_bytes()?;
                    for first in (0..rows).step_by(block) {
                        let count = block.min(rows - first);
                        for r in 0..count {
                            quant::dequantize(
                                t.kind,
                                &t.bytes[(first + r) * stride..(first + r + 1) * stride],
                                &mut values[r * cols..(r + 1) * cols],
                            )?;
                        }
                        bits.extend(
                            values[..count * cols].iter().flat_map(|v| quant::f32_to_f16_bits(*v).to_le_bytes()),
                        );
                    }
                    self.ctx.upload(&resident.buffer, &bits)?;
                }
                Source::Param(v) => self.ctx.upload_f32(&resident.buffer, v)?,
                Source::Dense(_) => unreachable!(),
            }
            resident.generation = generation;
            Ok(Some(key))
        }

        fn project(
            &mut self,
            w: &Source<'_>,
            input: &[f32],
            tokens: usize,
            rows: usize,
            cols: usize,
            mode: TrainGemm,
        ) -> Result<Option<Vec<f32>>> {
            let Some(key) = self.weights(w, rows, cols)? else { return Ok(None) };
            self.stage(0, input)?;
            let (n, k, lda, out) = match mode {
                TrainGemm::Forward => (rows, cols, cols, tokens * rows),
                _ => (cols, rows, rows, tokens * cols),
            };
            self.work(2, out * 4)?;
            let r = &self.resident[&key];
            let (a, c) = (
                self.work[0].as_ref().context("missing input buffer")?,
                self.work[2].as_ref().context("missing output buffer")?,
            );
            self.ctx.train_gemm(mode, r.half, a, &r.buffer, c, tokens, n, k, lda, cols)?;
            Ok(Some(self.fetch(2, out)?))
        }

        fn weight_grad(&mut self, g: &[f32], x: &[f32], tokens: usize, rows: usize, cols: usize) -> Result<Vec<f32>> {
            self.stage(0, g)?;
            self.stage(1, x)?;
            self.work(2, rows * cols * 4)?;
            let (a, b, c) = (
                self.work[0].as_ref().context("missing buffer")?,
                self.work[1].as_ref().context("missing buffer")?,
                self.work[2].as_ref().context("missing buffer")?,
            );
            self.ctx.train_gemm(TrainGemm::WeightGrad, false, a, b, c, rows, cols, tokens, rows, cols)?;
            self.fetch(2, rows * cols)
        }
    }

    fn with<T>(work: impl FnOnce(&mut Accel) -> Result<Option<T>>) -> Option<T> {
        let mut slot = lock();
        let accel = slot.as_mut()?;
        match work(accel) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("cascade: GPU training path disabled after an error: {error:#}");
                *slot = None;
                None
            }
        }
    }

    pub fn forward(w: &Source<'_>, x: &[f32], tokens: usize, rows: usize, cols: usize) -> Option<Vec<f32>> {
        with(|a| a.project(w, x, tokens, rows, cols, TrainGemm::Forward))
    }

    pub fn input_grad(w: &Source<'_>, g: &[f32], tokens: usize, rows: usize, cols: usize) -> Option<Vec<f32>> {
        with(|a| a.project(w, g, tokens, rows, cols, TrainGemm::InputGrad))
    }

    pub fn weight_grad(g: &[f32], x: &[f32], tokens: usize, rows: usize, cols: usize) -> Option<Vec<f32>> {
        with(|a| a.weight_grad(g, x, tokens, rows, cols).map(Some))
    }
}
