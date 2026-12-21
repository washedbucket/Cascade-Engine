//! Encoders for the lattice quantisation formats IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M. The block layout is fixed by the file format; `lowbit.rs` is the decoder and `grids.rs` holds the codebooks both sides use.
//!
//! Method:
//!
//! Every format writes a block of 256 values as `d * (2 * code + 1) * sign * point`, where `point` is an entry of a codebook, `code` is shared by a unit of 16 or 32 values and `d` is stored once per block. One search serves all formats, described by `Layout`: codebook, groups per unit, factor applied to `d`, and number of scale codes.
//!
//! 1. `fold` turns values into magnitudes and sign bits. Formats that store seven sign bits for eight values need an even number of negatives; the value whose weighted magnitude is smallest is flipped and its target becomes negative, so the codebook search sees the real cost of that.
//! 2. `free_scale` finds the best unquantised scale of a unit: from a few starting scales it picks codewords, solves the least squares scale for them, and repeats.
//! 3. `encode` sets `d` from the largest scale of the block, rounds it to 16 bit floating point, then tries the nearest scale code of each unit and its two neighbours and keeps the one with the lowest weighted error.
//!
//! IQ1 formats have no sign bits. Their two codebooks are the grid shifted by `+0.125` and `-0.125`; IQ1_S picks one per unit and IQ1_M one per group of eight.
//!
//! `Book` precomputes, for every combination of nearest levels, the `CANDIDATES` closest codebook points, so a lookup compares that many points and not the whole codebook. Importance values, when given, are the error weights.

use super::grids::*;
use super::quant::{f16_to_f32, f32_to_f16_bits};
use std::sync::OnceLock;

const BLOCK: usize = 256;
const CANDIDATES: usize = 24;
const IQ1_DELTA: f32 = 0.125;
const STARTS: [f32; 5] = [0.65, 0.8, 1.0, 1.2, 1.5];
const REFINES: usize = 3;

struct Book {
    n: usize,
    points: Vec<[f32; 8]>,
    low: f32,
    step: f32,
    levels: usize,
    near: Vec<u16>,
}

impl Book {
    fn new<const N: usize>(values: impl Iterator<Item = [i8; N]>, shift: f32) -> Self {
        let points: Vec<[f32; 8]> = values
            .map(|v| {
                let mut p = [0.0f32; 8];
                for (slot, value) in p.iter_mut().zip(v) {
                    *slot = value as f32 + shift;
                }
                p
            })
            .collect();
        let mut distinct: Vec<f32> = points.iter().flat_map(|p| p[..N].iter().copied()).collect();
        distinct.sort_by(f32::total_cmp);
        distinct.dedup();
        let (low, step, levels) = (distinct[0], distinct[1] - distinct[0], distinct.len());
        let keep = CANDIDATES.min(points.len());
        let mut near = Vec::with_capacity(levels.pow(N as u32) * keep);
        let mut order: Vec<(f32, u16)> = Vec::with_capacity(points.len());
        for key in 0..levels.pow(N as u32) {
            let mut centre = [0.0f32; 8];
            let mut rest = key;
            for slot in centre.iter_mut().take(N) {
                *slot = low + step * (rest % levels) as f32;
                rest /= levels;
            }
            order.clear();
            order.extend(
                points
                    .iter()
                    .enumerate()
                    .map(|(i, p)| ((0..N).map(|j| (p[j] - centre[j]).powi(2)).sum::<f32>(), i as u16)),
            );
            if keep < order.len() {
                order.select_nth_unstable_by(keep, |a, b| a.0.total_cmp(&b.0));
            }
            near.extend(order[..keep].iter().map(|o| o.1));
        }
        Self { n: N, points, low, step, levels, near }
    }

    fn pick(&self, target: &[f32], weight: &[f32], scale: f32) -> Pick {
        let inverse = 1.0 / scale.max(1e-30);
        let mut key = 0;
        for j in (0..self.n).rev() {
            let level = ((target[j] * inverse - self.low) / self.step).round().max(0.0) as usize;
            key = key * self.levels + level.min(self.levels - 1);
        }
        let keep = self.near.len() / self.levels.pow(self.n as u32);
        let mut best = Pick { index: 0, variant: 0, score: f32::MAX, xq: 0.0, qq: 0.0 };
        for &index in &self.near[key * keep..(key + 1) * keep] {
            let point = &self.points[index as usize];
            let (mut xq, mut qq) = (0.0f32, 0.0f32);
            for j in 0..self.n {
                xq += weight[j] * target[j] * point[j];
                qq += weight[j] * point[j] * point[j];
            }
            let score = scale * (scale * qq - 2.0 * xq);
            if score < best.score {
                best = Pick { index, variant: 0, score, xq, qq };
            }
        }
        best
    }
}

#[derive(Clone, Copy)]
struct Pick {
    index: u16,
    variant: u8,
    score: f32,
    xq: f32,
    qq: f32,
}

struct Unit {
    code: u32,
    picks: Vec<Pick>,
}

impl Unit {
    fn sums(&self) -> (f32, f32) {
        self.picks.iter().fold((0.0, 0.0), |(xq, qq), p| (xq + p.xq, qq + p.qq))
    }

    fn score(&self) -> f32 {
        self.picks.iter().map(|p| p.score).sum()
    }
}

struct Layout<'a> {
    books: &'a [Book],
    groups: usize,
    shared: bool,
    step: f32,
    codes: u32,
}

impl Layout<'_> {
    fn choose(&self, target: &[f32], weight: &[f32], scale: f32) -> Unit {
        let n = self.books[0].n;
        let at = |g: usize, v: usize| {
            let mut pick = self.books[v].pick(&target[g * n..(g + 1) * n], &weight[g * n..(g + 1) * n], scale);
            pick.variant = v as u8;
            pick
        };
        let best = |a: Unit, b: Unit| if b.score() < a.score() { b } else { a };
        if self.shared {
            (0..self.books.len())
                .map(|v| Unit { code: 0, picks: (0..self.groups).map(|g| at(g, v)).collect() })
                .reduce(best)
                .unwrap()
        } else {
            let picks = (0..self.groups)
                .map(|g| (0..self.books.len()).map(|v| at(g, v)).min_by(|a, b| a.score.total_cmp(&b.score)).unwrap())
                .collect();
            Unit { code: 0, picks }
        }
    }

    fn free_scale(&self, target: &[f32], weight: &[f32]) -> f32 {
        let peak = target.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if peak <= 0.0 {
            return 0.0;
        }
        let book = &self.books[0];
        let top = book.low + book.step * (book.levels - 1) as f32;
        let mut best = (0.0f32, 0.0f32);
        for start in STARTS {
            let mut scale = peak / top * start;
            for _ in 0..REFINES {
                let (xq, qq) = self.choose(target, weight, scale).sums();
                if qq <= 0.0 || xq <= 0.0 {
                    break;
                }
                scale = xq / qq;
                if xq * scale > best.0 {
                    best = (xq * scale, scale);
                }
            }
        }
        best.1
    }

    fn encode(&self, target: &[f32], weight: &[f32]) -> (u16, Vec<Unit>) {
        let span = self.groups * self.books[0].n;
        let pairs = || target.chunks_exact(span).zip(weight.chunks_exact(span));
        let free: Vec<f32> = pairs().map(|(t, w)| self.free_scale(t, w)).collect();
        let largest = free.iter().copied().fold(0.0f32, f32::max);
        let bits = f32_to_f16_bits(largest / (self.step * (2 * self.codes - 1) as f32));
        let d = f16_to_f32(bits) * self.step;
        let units = pairs()
            .zip(&free)
            .map(|((t, w), &scale)| {
                let near = if d > 0.0 { ((scale / d - 1.0) * 0.5).round().max(0.0) as u32 } else { 0 };
                let near = near.min(self.codes - 1);
                (near.saturating_sub(1)..=(near + 1).min(self.codes - 1))
                    .map(|code| Unit { code, ..self.choose(t, w, d * (2 * code + 1) as f32) })
                    .reduce(|a, b| if b.score() < a.score() { b } else { a })
                    .unwrap()
            })
            .collect();
        (bits, units)
    }
}

fn weights(importance: Option<&[f32]>, block: usize) -> [f32; BLOCK] {
    let mut out = [1.0f32; BLOCK];
    if let Some(all) = importance {
        out.copy_from_slice(&all[block * BLOCK..(block + 1) * BLOCK]);
        if out.iter().all(|w| *w <= 0.0) {
            out = [1.0; BLOCK];
        }
    }
    out
}

fn fold(x: &[f32], weight: &[f32], parity: bool) -> ([f32; BLOCK], [u8; BLOCK / 8]) {
    let mut target = [0.0f32; BLOCK];
    let mut signs = [0u8; BLOCK / 8];
    #[allow(clippy::needless_range_loop)]
    for k in 0..BLOCK / 8 {
        let at = 8 * k..8 * k + 8;
        for i in at.clone() {
            target[i] = x[i].abs();
            if x[i] < 0.0 {
                signs[k] |= 1 << (i % 8);
            }
        }
        if parity && signs[k].count_ones() % 2 == 1 {
            let weakest = at.min_by(|&a, &b| (weight[a] * target[a]).total_cmp(&(weight[b] * target[b]))).unwrap();
            signs[k] ^= 1 << (weakest % 8);
            target[weakest] = -target[weakest];
        }
    }
    (target, signs)
}

fn packed(codes: &[Unit]) -> impl Iterator<Item = u8> + '_ {
    codes.chunks(2).map(|pair| (pair[0].code | (pair[1].code << 4)) as u8)
}

fn picks(units: &[Unit]) -> impl Iterator<Item = &Pick> {
    units.iter().flat_map(|u| u.picks.iter())
}

fn magnitude<const N: usize>(cell: &'static OnceLock<Book>, values: impl Iterator<Item = [i8; N]>) -> &'static [Book] {
    std::slice::from_ref(cell.get_or_init(|| Book::new(values, 0.0)))
}

fn iq2_xxs_book() -> &'static [Book] {
    static BOOK: OnceLock<Book> = OnceLock::new();
    magnitude(&BOOK, IQ2XXS_GRID.iter().map(|v| v.to_le_bytes().map(|b| b as i8)))
}

fn iq2_xs_book() -> &'static [Book] {
    static BOOK: OnceLock<Book> = OnceLock::new();
    magnitude(&BOOK, IQ2XS_GRID.iter().map(|v| v.to_le_bytes().map(|b| b as i8)))
}

fn iq2_s_book() -> &'static [Book] {
    static BOOK: OnceLock<Book> = OnceLock::new();
    magnitude(&BOOK, IQ2S_GRID.iter().map(|v| v.to_le_bytes().map(|b| b as i8)))
}

fn iq3_xxs_book() -> &'static [Book] {
    static BOOK: OnceLock<Book> = OnceLock::new();
    magnitude(&BOOK, IQ3XXS_GRID.iter().map(|v| v.to_le_bytes().map(|b| b as i8)))
}

fn iq3_s_book() -> &'static [Book] {
    static BOOK: OnceLock<Book> = OnceLock::new();
    magnitude(&BOOK, IQ3S_GRID.iter().map(|v| v.to_le_bytes().map(|b| b as i8)))
}

fn iq1_books() -> &'static [Book] {
    static BOOKS: OnceLock<[Book; 2]> = OnceLock::new();
    BOOKS.get_or_init(|| {
        [IQ1_DELTA, -IQ1_DELTA]
            .map(|delta| Book::new(IQ1S_GRID.iter().map(|v| v.to_le_bytes().map(|b| b as i8)), delta))
    })
}

pub fn iq2_xxs(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq2_xxs_book(), groups: 4, shared: true, step: 0.125, codes: 16 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let weight = weights(importance, b);
        let (target, signs) = fold(block, &weight, true);
        let (d, units) = layout.encode(&target, &weight);
        out.extend_from_slice(&d.to_le_bytes());
        for (unit, signs) in units.iter().zip(signs.as_chunks::<4>().0.iter()) {
            let indices: [u8; 4] = std::array::from_fn(|i| unit.picks[i].index as u8);
            let aux = (0..4).fold(unit.code << 28, |aux, i| aux | ((signs[i] as u32 & 127) << (7 * i)));
            out.extend_from_slice(&indices);
            out.extend_from_slice(&aux.to_le_bytes());
        }
    }
}

pub fn iq2_xs(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq2_xs_book(), groups: 2, shared: true, step: 0.125, codes: 16 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let weight = weights(importance, b);
        let (target, signs) = fold(block, &weight, true);
        let (d, units) = layout.encode(&target, &weight);
        out.extend_from_slice(&d.to_le_bytes());
        for (pick, signs) in picks(&units).zip(signs) {
            out.extend_from_slice(&(pick.index | ((signs as u16 & 127) << 9)).to_le_bytes());
        }
        out.extend(packed(&units));
    }
}

pub fn iq2_s(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq2_s_book(), groups: 2, shared: true, step: 0.125, codes: 16 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let weight = weights(importance, b);
        let (target, signs) = fold(block, &weight, false);
        let (d, units) = layout.encode(&target, &weight);
        let mut high = [0u8; 8];
        out.extend_from_slice(&d.to_le_bytes());
        for (g, pick) in picks(&units).enumerate() {
            out.push(pick.index as u8);
            high[g / 4] |= ((pick.index >> 8) as u8) << (2 * (g % 4));
        }
        out.extend_from_slice(&signs);
        out.extend_from_slice(&high);
        out.extend(packed(&units));
    }
}

pub fn iq3_xxs(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq3_xxs_book(), groups: 8, shared: true, step: 0.25, codes: 16 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let weight = weights(importance, b);
        let (target, signs) = fold(block, &weight, true);
        let (d, units) = layout.encode(&target, &weight);
        out.extend_from_slice(&d.to_le_bytes());
        out.extend(picks(&units).map(|p| p.index as u8));
        for (unit, signs) in units.iter().zip(signs.as_chunks::<4>().0.iter()) {
            let aux = (0..4).fold(unit.code << 28, |aux, i| aux | ((signs[i] as u32 & 127) << (7 * i)));
            out.extend_from_slice(&aux.to_le_bytes());
        }
    }
}

pub fn iq3_s(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq3_s_book(), groups: 8, shared: true, step: 1.0, codes: 16 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let weight = weights(importance, b);
        let (target, signs) = fold(block, &weight, false);
        let (d, units) = layout.encode(&target, &weight);
        let mut high = [0u8; 8];
        out.extend_from_slice(&d.to_le_bytes());
        for (g, pick) in picks(&units).enumerate() {
            out.push(pick.index as u8);
            high[g / 8] |= ((pick.index >> 8) as u8) << (g % 8);
        }
        out.extend_from_slice(&high);
        out.extend_from_slice(&signs);
        out.extend(packed(&units));
    }
}

fn whole(block: &[f32]) -> [f32; BLOCK] {
    let mut out = [0.0f32; BLOCK];
    out.copy_from_slice(block);
    out
}

pub fn iq1_s(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq1_books(), groups: 4, shared: true, step: 1.0, codes: 8 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let (d, units) = layout.encode(&whole(block), &weights(importance, b));
        out.extend_from_slice(&d.to_le_bytes());
        out.extend(picks(&units).map(|p| p.index as u8));
        for unit in &units {
            let start = (unit.code << 12) as u16 | ((unit.picks[0].variant as u16) << 15);
            let high = unit.picks.iter().enumerate().fold(start, |high, (i, p)| high | ((p.index >> 8) << (3 * i)));
            out.extend_from_slice(&high.to_le_bytes());
        }
    }
}

pub fn iq1_m(x: &[f32], importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let layout = Layout { books: iq1_books(), groups: 2, shared: false, step: 1.0, codes: 8 };
    for (b, block) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let (d, units) = layout.encode(&whole(block), &weights(importance, b));
        out.extend(picks(&units).map(|p| p.index as u8));
        for unit in &units {
            let (a, b) = (unit.picks[0], unit.picks[1]);
            out.push(((a.index >> 8) as u8) | (a.variant << 3) | (((b.index >> 8) as u8) << 4) | (b.variant << 7));
        }
        let mut scales = [d << 12, (d & 0x00f0) << 8, (d & 0x0f00) << 4, d & 0xf000];
        for (u, unit) in units.iter().enumerate() {
            scales[u / 4] |= (unit.code as u16) << (3 * (u % 4));
        }
        scales.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gguf::GgmlType;
    use crate::engine::quant::QK_K;

    fn row(n: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u: f32 = (0..4).map(|k| ((state >> (16 * k)) & 0xffff) as f32 / 65535.0).sum::<f32>() - 2.0;
                u * 0.05
            })
            .collect()
    }

    pub(crate) fn round_trip(kind: GgmlType, bytes: &[u8], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        crate::engine::quant::dequantize(kind, bytes, &mut out).unwrap();
        out
    }

    fn relative_error(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        let den: f32 = a.iter().map(|x| x * x).sum();
        (num / den).sqrt()
    }

    #[test]
    fn grid_formats_round_trip_with_the_expected_error() {
        let x = row(QK_K * 8);
        for (kind, write, limit) in [
            (GgmlType::Iq2Xxs, iq2_xxs as fn(&[f32], Option<&[f32]>, &mut Vec<u8>), 0.45),
            (GgmlType::Iq2Xs, iq2_xs, 0.40),
            (GgmlType::Iq3Xxs, iq3_xxs, 0.30),
            (GgmlType::Iq2S, iq2_s, 0.40),
            (GgmlType::Iq3S, iq3_s, 0.25),
            (GgmlType::Iq1S, iq1_s, 0.60),
            (GgmlType::Iq1M, iq1_m, 0.55),
        ] {
            let mut bytes = Vec::new();
            write(&x, None, &mut bytes);
            assert_eq!(bytes.len(), x.len() / QK_K * kind.block_bytes() as usize, "{}", kind.name());
            let back = round_trip(kind, &bytes, x.len());
            let error = relative_error(&x, &back);
            eprintln!("{}: relative error {error:.4}", kind.name());
            assert!(error < limit, "{}: {error}", kind.name());
        }
    }
}
