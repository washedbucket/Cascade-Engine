//! The attention cache's storage on the processor: rows in full precision or packed to 4 or 8 bits, with the first rows
//! and the newest ones kept in full precision.

use super::quant;

const GROUP: usize = 32;
/// The first rows stay full precision: attention leans on them hard on every step.
const SINKS: usize = 4;
/// The newest rows stay full precision until this many more pile up, then the oldest batch is packed.
const RECENT: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    #[default]
    F16,
    Q8,
    Q4,
}

impl Precision {
    pub fn from_bits(bits: u8) -> Self {
        match bits {
            8 => Self::Q8,
            4 => Self::Q4,
            _ => Self::F16,
        }
    }
}

/// Attention cache rows. Packed modes keep the first and newest rows in f16 and store the rest
/// rotated (a Walsh-Hadamard turn per group spreads outlier channels so no single value sets the
/// scale) with a per-group minimum and step, so 4 bits keep close to full-precision answers.
#[derive(Debug, Clone, Default)]
pub struct Store {
    precision: Precision,
    row: usize,
    groups: usize,
    len: usize,
    half: Vec<u16>,
    head: Vec<u16>,
    packed: Vec<u8>,
    scales: Vec<u16>,
    mins: Vec<u16>,
    tail: Vec<u16>,
}

/// Orthonormal Walsh-Hadamard transform of 32 values; applying it twice gives the input back.
fn rotate(values: &mut [f32; GROUP]) {
    let mut span = 1;
    while span < GROUP {
        for start in (0..GROUP).step_by(span * 2) {
            for i in start..start + span {
                let (a, b) = (values[i], values[i + span]);
                values[i] = a + b;
                values[i + span] = a - b;
            }
        }
        span *= 2;
    }
    let norm = 1.0 / (GROUP as f32).sqrt();
    for v in values.iter_mut() {
        *v *= norm;
    }
}

impl Store {
    pub fn new(precision: Precision) -> Self {
        Self { precision, ..Self::default() }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        (self.half.capacity()
            + self.head.capacity()
            + self.tail.capacity()
            + self.scales.capacity()
            + self.mins.capacity())
            * 2
            + self.packed.capacity()
    }

    fn per_group(&self) -> usize {
        match self.precision {
            Precision::Q4 => GROUP / 2,
            _ => GROUP,
        }
    }

    fn levels(&self) -> f32 {
        match self.precision {
            Precision::Q4 => 15.0,
            _ => 255.0,
        }
    }

    fn head_rows(&self) -> usize {
        self.head.len() / self.row.max(1)
    }

    fn packed_rows(&self) -> usize {
        self.scales.len() / self.groups.max(1)
    }

    fn tail_rows(&self) -> usize {
        self.tail.len() / self.row.max(1)
    }

    pub fn push(&mut self, values: &[f32]) {
        if values.is_empty() {
            return;
        }
        if self.precision == Precision::F16 {
            self.half.extend(values.iter().map(|v| quant::f32_to_f16_bits(*v)));
            self.len += values.len();
            return;
        }
        if self.row == 0 {
            self.row = values.len();
            self.groups = self.row.div_ceil(GROUP);
        }
        debug_assert!(values.len().is_multiple_of(self.row));
        // Row by row, so a batch of rows leaves the store exactly as the same rows pushed one at a time would.
        for row in values.chunks(self.row) {
            let bits = row.iter().map(|v| quant::f32_to_f16_bits(*v));
            if self.head_rows() < SINKS && self.packed_rows() == 0 && self.tail.is_empty() {
                self.head.extend(bits);
            } else {
                self.tail.extend(bits);
            }
            self.len += row.len();
            if self.tail_rows() >= RECENT * 2 {
                let moved: Vec<u16> = self.tail.drain(..RECENT * self.row).collect();
                let mut wide = vec![0.0f32; moved.len()];
                super::simd::widen(&moved, &mut wide);
                for row in wide.chunks(self.row) {
                    self.pack(row);
                }
            }
        }
    }

    /// How many of the next `wanted` rows a prompt batch may append (at least one) so that only its first row can
    /// make the store pack older rows. A batch writes all its rows before its first row attends; packing triggered
    /// by a later row would show the earlier rows packed rows that, one token at a time, they would see in half
    /// precision. With this split, every row of the batch sees exactly what it would have seen alone.
    pub fn batch_room(&self, wanted: usize) -> usize {
        if self.precision == Precision::F16 || wanted <= 1 {
            return wanted.max(1);
        }
        let (mut head, mut packed, mut tail) = (
            if self.row == 0 { 0 } else { self.head_rows() },
            if self.row == 0 { 0 } else { self.packed_rows() },
            if self.row == 0 { 0 } else { self.tail_rows() },
        );
        for taken in 0..wanted {
            if head < SINKS && packed == 0 && tail == 0 {
                head += 1;
                continue;
            }
            tail += 1;
            if tail >= RECENT * 2 {
                if taken > 0 {
                    return taken;
                }
                tail -= RECENT;
                packed += RECENT;
            }
        }
        wanted
    }

    fn pack(&mut self, row: &[f32]) {
        let width = self.per_group();
        let levels = self.levels();
        for chunk in row.chunks(GROUP) {
            let mut group = [0.0f32; GROUP];
            group[..chunk.len()].copy_from_slice(chunk);
            rotate(&mut group);
            let low = group.iter().copied().fold(f32::INFINITY, f32::min);
            let high = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let low = quant::f16_to_f32(quant::f32_to_f16_bits(low));
            let scale = quant::f16_to_f32(quant::f32_to_f16_bits((high - low) / levels));
            let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            self.scales.push(quant::f32_to_f16_bits(scale));
            self.mins.push(quant::f32_to_f16_bits(low));
            let start = self.packed.len();
            self.packed.resize(start + width, 0);
            for (i, v) in group.iter().enumerate() {
                let q = ((v - low) * inverse).round().clamp(0.0, levels) as u8;
                match self.precision {
                    Precision::Q4 => self.packed[start + i / 2] |= if i.is_multiple_of(2) { q } else { q << 4 },
                    _ => self.packed[start + i] = q,
                }
            }
        }
    }

    fn unpack(&self, group: usize, out: &mut [f32; GROUP]) {
        let width = self.per_group();
        let scale = quant::f16_to_f32(self.scales[group]);
        let low = quant::f16_to_f32(self.mins[group]);
        let bytes = &self.packed[group * width..(group + 1) * width];
        for (i, slot) in out.iter_mut().enumerate() {
            let q = match self.precision {
                Precision::Q4 => {
                    if i.is_multiple_of(2) {
                        bytes[i / 2] & 15
                    } else {
                        bytes[i / 2] >> 4
                    }
                }
                _ => bytes[i],
            };
            *slot = low + q as f32 * scale;
        }
        rotate(out);
    }

    pub fn widen(&self, offset: usize, out: &mut [f32]) {
        if self.precision == Precision::F16 {
            super::simd::widen(&self.half[offset..offset + out.len()], out);
            return;
        }
        let head = self.head.len();
        let packed = self.packed_rows() * self.row;
        let mut at = offset;
        let mut filled = 0;
        let mut group_values = [0.0f32; GROUP];
        while filled < out.len() {
            let left = out.len() - filled;
            if at < head {
                let take = (head - at).min(left);
                super::simd::widen(&self.head[at..at + take], &mut out[filled..filled + take]);
                filled += take;
                at += take;
                continue;
            }
            if at >= head + packed {
                let from = at - head - packed;
                super::simd::widen(&self.tail[from..from + left], &mut out[filled..]);
                return;
            }
            let inner = at - head;
            let row = inner / self.row;
            let within = inner % self.row;
            let inside = within % GROUP;
            let take = (GROUP - inside).min(self.row - within).min(left);
            self.unpack(row * self.groups + within / GROUP, &mut group_values);
            out[filled..filled + take].copy_from_slice(&group_values[inside..inside + take]);
            filled += take;
            at += take;
        }
    }

    pub fn truncate(&mut self, elements: usize) {
        if elements >= self.len {
            return;
        }
        if self.precision == Precision::F16 {
            self.half.truncate(elements);
            self.len = elements;
            return;
        }
        let mut rows = elements / self.row.max(1);
        let head = self.head_rows().min(rows);
        self.head.truncate(head * self.row);
        rows -= head;
        let packed = self.packed_rows().min(rows);
        self.scales.truncate(packed * self.groups);
        self.mins.truncate(packed * self.groups);
        self.packed.truncate(packed * self.groups * self.per_group());
        rows -= packed;
        self.tail.truncate(rows * self.row);
        self.len = elements;
    }

    pub fn drain_front(&mut self, elements: usize) {
        let elements = elements.min(self.len);
        if self.precision == Precision::F16 {
            self.half.drain(..elements);
            self.len -= elements;
            return;
        }
        let mut rows = elements / self.row.max(1);
        let head = self.head_rows().min(rows);
        self.head.drain(..head * self.row);
        rows -= head;
        let packed = self.packed_rows().min(rows);
        self.scales.drain(..packed * self.groups);
        self.mins.drain(..packed * self.groups);
        self.packed.drain(..packed * self.groups * self.per_group());
        rows -= packed;
        self.tail.drain(..rows * self.row);
        self.len -= elements;
    }

    pub fn clear(&mut self) {
        self.half.clear();
        self.head.clear();
        self.packed.clear();
        self.scales.clear();
        self.mins.clear();
        self.tail.clear();
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, width: usize) -> Vec<f32> {
        // Attention keys have a few loud channels; those are what make plain 4-bit lossy.
        (0..rows * width)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0 + if i % width == 5 { 40.0 } else { 0.0 })
            .collect()
    }

    fn mean_error(precision: Precision, rows: &[f32], width: usize) -> f32 {
        let mut store = Store::new(precision);
        for row in rows.chunks(width) {
            store.push(row);
        }
        let mut out = vec![0.0; rows.len()];
        store.widen(0, &mut out);
        out.iter().zip(rows).map(|(a, b)| (a - b).abs()).sum::<f32>() / rows.len() as f32
    }

    #[test]
    fn compressed_rows_round_trip_closely_and_shrink() {
        let width = 80;
        let rows = sample(600, width);
        for (precision, tolerance) in [(Precision::F16, 0.05), (Precision::Q8, 0.15), (Precision::Q4, 2.0)] {
            let mut store = Store::new(precision);
            for row in rows.chunks(width) {
                store.push(row);
            }
            let mut out = vec![0.0; 50];
            for start in [95, 200 * width + 13, 590 * width] {
                store.widen(start, &mut out);
                for (a, b) in out.iter().zip(&rows[start..start + 50]) {
                    assert!((a - b).abs() <= tolerance, "{precision:?} at {start}: {a} vs {b}");
                }
            }
            store.truncate(500 * width);
            assert_eq!(store.len(), 500 * width);
            store.drain_front(300 * width);
            let mut first = vec![0.0; 4];
            store.widen(0, &mut first);
            assert!(
                (first[0] - rows[300 * width]).abs() <= tolerance,
                "{precision:?}: {} vs {}",
                first[0],
                rows[300 * width]
            );
            store.push(&rows[..width]);
            store.widen(200 * width, &mut first);
            assert!((first[0] - rows[0]).abs() <= tolerance);
        }
        let mut big = Store::new(Precision::Q4);
        for _ in 0..4096 {
            big.push(&[1.0; 128]);
        }
        let held = (big.head.len() + big.tail.len() + big.scales.len() + big.mins.len()) * 2 + big.packed.len();
        assert!(held < 4096 * 128 * 2 * 2 / 5, "{held}");
    }

    #[test]
    fn rotation_keeps_four_bits_close() {
        let width = 128;
        let rows = sample(1024, width);
        let error = mean_error(Precision::Q4, &rows, width);
        let full = mean_error(Precision::F16, &rows, width);
        // Plain absmax 4-bit lands near 0.43 on this data.
        assert!(error < 0.2, "4-bit mean error {error} (f16 {full})");
    }
}
