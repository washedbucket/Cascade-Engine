//! Quantization: half and bfloat16 conversion, dequantizing and dot products for the GGUF block formats with SIMD
//! paths, and quantizing activations.

use super::gguf::GgmlType;
use anyhow::{Result, bail, ensure};

pub const QK: usize = 32;
const FLOAT_CHUNK: usize = 512;
pub const QK_K: usize = 256;

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let assembled = match exponent {
        0 => {
            if mantissa == 0 {
                sign << 31
            } else {
                let mut shifted = mantissa;
                let mut shift = 0u32;
                while shifted & 0x400 == 0 {
                    shifted <<= 1;
                    shift += 1;
                }
                let exponent = 113u32.wrapping_sub(shift);
                (sign << 31) | (exponent << 23) | ((shifted & 0x3ff) << 13)
            }
        }
        0x1f => (sign << 31) | 0x7f80_0000 | (mantissa << 13),
        _ => (sign << 31) | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(assembled)
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn read_f16(bytes: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// The 8 six-bit scales and 8 six-bit minimums of a Q4_K/Q5_K block, unpacked with whole-word masks.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn unpack_k4(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let word = |i: usize| u32::from_le_bytes([scales[i * 4], scales[i * 4 + 1], scales[i * 4 + 2], scales[i * 4 + 3]]);
    let (w0, w1, w2) = (word(0), word(1), word(2));
    let sc = [w0 & 0x3f3f_3f3f, (w2 & 0x0f0f_0f0f) | (((w0 >> 6) & 0x0303_0303) << 4)];
    let mn = [w1 & 0x3f3f_3f3f, ((w2 >> 4) & 0x0f0f_0f0f) | (((w1 >> 6) & 0x0303_0303) << 4)];
    let mut out = ([0u8; 8], [0u8; 8]);
    out.0[..4].copy_from_slice(&sc[0].to_le_bytes());
    out.0[4..].copy_from_slice(&sc[1].to_le_bytes());
    out.1[..4].copy_from_slice(&mn[0].to_le_bytes());
    out.1[4..].copy_from_slice(&mn[1].to_le_bytes());
    out
}

fn scale_min_k4(index: usize, scales: &[u8]) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 63, scales[index + 4] & 63)
    } else {
        let low = (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4);
        let high = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
        (low, high)
    }
}

pub fn is_supported(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
    ) || super::lowbit::handles(kind)
        || kind == GgmlType::LittleBit
}

pub fn dequantize(kind: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if kind == GgmlType::LittleBit {
        return super::littlebit::dequantize(bytes, out);
    }
    let block_elements = kind.block_elements() as usize;
    let block_bytes = kind.block_bytes() as usize;
    ensure!(
        out.len().is_multiple_of(block_elements),
        "output length {} is not a multiple of the {} block size",
        out.len(),
        kind.name()
    );
    let blocks = out.len() / block_elements;
    ensure!(bytes.len() >= blocks * block_bytes, "quantized buffer is too small for {} elements", out.len());
    for block in 0..blocks {
        let source = &bytes[block * block_bytes..(block + 1) * block_bytes];
        let target = &mut out[block * block_elements..(block + 1) * block_elements];
        dequantize_block(kind, source, target)?;
    }
    Ok(())
}

fn dequantize_block(kind: GgmlType, source: &[u8], target: &mut [f32]) -> Result<()> {
    match kind {
        GgmlType::F32 => {
            for (index, value) in target.iter_mut().enumerate() {
                *value = f32::from_le_bytes(source[index * 4..index * 4 + 4].try_into()?);
            }
        }
        GgmlType::F16 => target[0] = read_f16(source, 0),
        GgmlType::Bf16 => target[0] = bf16_to_f32(u16::from_le_bytes([source[0], source[1]])),
        GgmlType::Q8_0 => {
            let scale = read_f16(source, 0);
            for index in 0..QK {
                target[index] = scale * source[2 + index] as i8 as f32;
            }
        }
        GgmlType::Q4_0 => {
            let scale = read_f16(source, 0);
            let quantized = &source[2..18];
            for index in 0..QK / 2 {
                let byte = quantized[index];
                target[index] = scale * ((byte & 0x0f) as f32 - 8.0);
                target[index + QK / 2] = scale * ((byte >> 4) as f32 - 8.0);
            }
        }
        GgmlType::Q4_1 => {
            let scale = read_f16(source, 0);
            let minimum = read_f16(source, 2);
            let quantized = &source[4..20];
            for index in 0..QK / 2 {
                let byte = quantized[index];
                target[index] = scale * (byte & 0x0f) as f32 + minimum;
                target[index + QK / 2] = scale * (byte >> 4) as f32 + minimum;
            }
        }
        GgmlType::Q5_0 => {
            let scale = read_f16(source, 0);
            let high = u32::from_le_bytes(source[2..6].try_into()?);
            let quantized = &source[6..22];
            for index in 0..QK / 2 {
                let byte = quantized[index];
                let low_bit = ((high >> index) & 1) as u8;
                let high_bit = ((high >> (index + 16)) & 1) as u8;
                let low = (byte & 0x0f) | (low_bit << 4);
                let upper = (byte >> 4) | (high_bit << 4);
                target[index] = scale * (low as f32 - 16.0);
                target[index + QK / 2] = scale * (upper as f32 - 16.0);
            }
        }
        GgmlType::Q5_1 => {
            let scale = read_f16(source, 0);
            let minimum = read_f16(source, 2);
            let high = u32::from_le_bytes(source[4..8].try_into()?);
            let quantized = &source[8..24];
            for index in 0..QK / 2 {
                let byte = quantized[index];
                let low_bit = ((high >> index) & 1) as u8;
                let high_bit = ((high >> (index + 16)) & 1) as u8;
                let low = (byte & 0x0f) | (low_bit << 4);
                let upper = (byte >> 4) | (high_bit << 4);
                target[index] = scale * low as f32 + minimum;
                target[index + QK / 2] = scale * upper as f32 + minimum;
            }
        }
        GgmlType::Q4K => {
            let scale = read_f16(source, 0);
            let minimum = read_f16(source, 2);
            let scales = &source[4..16];
            let quantized = &source[16..144];
            let mut position = 0usize;
            for pair in 0..QK_K / 64 {
                let (scale_low, min_low) = scale_min_k4(pair * 2, scales);
                let (scale_high, min_high) = scale_min_k4(pair * 2 + 1, scales);
                let d1 = scale * scale_low as f32;
                let m1 = minimum * min_low as f32;
                let d2 = scale * scale_high as f32;
                let m2 = minimum * min_high as f32;
                let chunk = &quantized[pair * 32..pair * 32 + 32];
                for index in 0..32 {
                    target[position + index] = d1 * (chunk[index] & 0x0f) as f32 - m1;
                    target[position + 32 + index] = d2 * (chunk[index] >> 4) as f32 - m2;
                }
                position += 64;
            }
        }
        GgmlType::Q5K => {
            let scale = read_f16(source, 0);
            let minimum = read_f16(source, 2);
            let scales = &source[4..16];
            let high = &source[16..48];
            let quantized = &source[48..176];
            let mut position = 0usize;
            for pair in 0..QK_K / 64 {
                let (scale_low, min_low) = scale_min_k4(pair * 2, scales);
                let (scale_high, min_high) = scale_min_k4(pair * 2 + 1, scales);
                let d1 = scale * scale_low as f32;
                let m1 = minimum * min_low as f32;
                let d2 = scale * scale_high as f32;
                let m2 = minimum * min_high as f32;
                let chunk = &quantized[pair * 32..pair * 32 + 32];
                let low_mask = 1u8 << (pair * 2);
                let high_mask = 1u8 << (pair * 2 + 1);
                for index in 0..32 {
                    let low_extra = if high[index] & low_mask != 0 { 16.0 } else { 0.0 };
                    let high_extra = if high[index] & high_mask != 0 { 16.0 } else { 0.0 };
                    target[position + index] = d1 * ((chunk[index] & 0x0f) as f32 + low_extra) - m1;
                    target[position + 32 + index] = d2 * ((chunk[index] >> 4) as f32 + high_extra) - m2;
                }
                position += 64;
            }
        }
        GgmlType::Q6K => {
            let low = &source[0..128];
            let high = &source[128..192];
            let scales = &source[192..208];
            let scale = read_f16(source, 208);
            for half in 0..2 {
                let low = &low[half * 64..half * 64 + 64];
                let high = &high[half * 32..half * 32 + 32];
                let scales = &scales[half * 8..half * 8 + 8];
                let target = &mut target[half * 128..half * 128 + 128];
                for index in 0..32 {
                    let group = index / 16;
                    let q1 = ((low[index] & 0x0f) | ((high[index] & 3) << 4)) as i32 - 32;
                    let q2 = ((low[index + 32] & 0x0f) | (((high[index] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((low[index] >> 4) | (((high[index] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((low[index + 32] >> 4) | (((high[index] >> 6) & 3) << 4)) as i32 - 32;
                    target[index] = scale * scales[group] as i8 as f32 * q1 as f32;
                    target[index + 32] = scale * scales[group + 2] as i8 as f32 * q2 as f32;
                    target[index + 64] = scale * scales[group + 4] as i8 as f32 * q3 as f32;
                    target[index + 96] = scale * scales[group + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
        other if super::lowbit::dequantize_block(other, source, target) => {}
        other => bail!("dequantization for {} is not implemented", other.name()),
    }
    Ok(())
}

pub fn dot(kind: GgmlType, weight: &[u8], activation: &[f32]) -> Result<f32> {
    match kind {
        GgmlType::F32 => {
            ensure!(weight.len() >= activation.len() * 4, "weight row is too small");
            let mut buffer = [0.0f32; FLOAT_CHUNK];
            let mut sum = 0.0f32;
            for (chunk, values) in
                weight[..activation.len() * 4].chunks(FLOAT_CHUNK * 4).zip(activation.chunks(FLOAT_CHUNK))
            {
                let target = &mut buffer[..values.len()];
                for (slot, bytes) in target.iter_mut().zip(chunk.as_chunks::<4>().0) {
                    *slot = f32::from_le_bytes(*bytes);
                }
                sum += super::simd::dot(target, values);
            }
            Ok(sum)
        }
        GgmlType::F16 | GgmlType::Bf16 => {
            ensure!(weight.len() >= activation.len() * 2, "weight row is too small");
            let mut bits = [0u16; FLOAT_CHUNK];
            let mut buffer = [0.0f32; FLOAT_CHUNK];
            let mut sum = 0.0f32;
            for (chunk, values) in
                weight[..activation.len() * 2].chunks(FLOAT_CHUNK * 2).zip(activation.chunks(FLOAT_CHUNK))
            {
                let count = values.len();
                for (slot, pair) in bits[..count].iter_mut().zip(chunk.as_chunks::<2>().0) {
                    *slot = u16::from_le_bytes(*pair);
                }
                let target = &mut buffer[..count];
                if kind == GgmlType::F16 {
                    super::simd::widen(&bits[..count], target);
                } else {
                    for (slot, b) in target.iter_mut().zip(&bits[..count]) {
                        *slot = bf16_to_f32(*b);
                    }
                }
                sum += super::simd::dot(target, values);
            }
            Ok(sum)
        }
        GgmlType::Q8_0 => {
            let blocks = blocks_for(kind, activation.len())?;
            ensure!(weight.len() >= blocks * 34, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 34..block * 34 + 34];
                let scale = read_f16(source, 0);
                let values = &activation[block * QK..block * QK + QK];
                let mut partial = 0.0f32;
                for index in 0..QK {
                    partial += source[2 + index] as i8 as f32 * values[index];
                }
                sum += scale * partial;
            }
            Ok(sum)
        }
        GgmlType::Q4_0 => {
            let blocks = blocks_for(kind, activation.len())?;
            ensure!(weight.len() >= blocks * 18, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 18..block * 18 + 18];
                let scale = read_f16(source, 0);
                let values = &activation[block * QK..block * QK + QK];
                let mut partial = 0.0f32;
                for index in 0..QK / 2 {
                    let byte = source[2 + index];
                    partial += ((byte & 0x0f) as f32 - 8.0) * values[index];
                    partial += ((byte >> 4) as f32 - 8.0) * values[index + QK / 2];
                }
                sum += scale * partial;
            }
            Ok(sum)
        }
        _ => {
            let block_elements = kind.block_elements() as usize;
            let blocks = blocks_for(kind, activation.len())?;
            let block_bytes = kind.block_bytes() as usize;
            ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
            let mut buffer = [0.0f32; QK_K];
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let target = &mut buffer[..block_elements];
                dequantize_block(kind, source, target)?;
                sum += super::simd::dot(target, &activation[block * block_elements..(block + 1) * block_elements]);
            }
            Ok(sum)
        }
    }
}

fn blocks_for(kind: GgmlType, elements: usize) -> Result<usize> {
    let block = kind.block_elements() as usize;
    ensure!(
        elements.is_multiple_of(block),
        "activation length {elements} is not a multiple of the {} block size {block}",
        kind.name()
    );
    Ok(elements / block)
}

pub fn quantize_q8_0(values: &[f32], out: &mut Vec<u8>) {
    out.clear();
    for chunk in values.chunks(QK) {
        let maximum = chunk.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let scale = if maximum == 0.0 { 0.0 } else { maximum / 127.0 };
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        out.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        for index in 0..QK {
            let value = chunk.get(index).copied().unwrap_or(0.0);
            out.push(((value * inverse).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
}

pub fn quantize_q4_0(values: &[f32], out: &mut Vec<u8>) {
    out.clear();
    for chunk in values.chunks(QK) {
        let mut extreme = 0.0f32;
        for value in chunk {
            if value.abs() > extreme.abs() {
                extreme = *value;
            }
        }
        let scale = extreme / -8.0;
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        out.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        for index in 0..QK / 2 {
            let low = quantize_nibble(chunk.get(index).copied().unwrap_or(0.0), inverse);
            let high = quantize_nibble(chunk.get(index + QK / 2).copied().unwrap_or(0.0), inverse);
            out.push(low | (high << 4));
        }
    }
}

fn quantize_nibble(value: f32, inverse: f32) -> u8 {
    let scaled = value * inverse + 8.5;
    (scaled as i32).clamp(0, 15) as u8
}

pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let mantissa = (mantissa | 0x0080_0000) >> (1 - exponent);
        return sign | ((mantissa >> 13) as u16);
    }
    let rounded = mantissa + 0x0000_1000;
    if rounded & 0x0080_0000 != 0 {
        exponent += 1;
        if exponent >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((exponent as u16) << 10) | ((rounded >> 13) as u16 & 0x3ff)
}

#[derive(Default)]
pub struct Activation {
    values: Vec<f32>,
    quantized: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<f32>,
    half_sums: Vec<i32>,
    /// The same values quantized with one scale per 256 (llama.cpp's Q8_K), for the K-quant kernels: the integer sums of
    /// a whole block are scaled once instead of once per 32 values. Filled only when the length is a multiple of 256.
    k_values: Vec<i8>,
    k_scales: Vec<f32>,
    k_sums: Vec<i32>,
}

impl Activation {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn fill(&mut self, x: &[f32]) {
        let groups = x.len().div_ceil(QK);
        self.values.clear();
        self.values.extend_from_slice(x);
        self.quantized.clear();
        self.quantized.resize(groups * QK, 0);
        self.scales.clear();
        self.scales.resize(groups, 0.0);
        self.sums.clear();
        self.sums.resize(groups, 0.0);
        self.half_sums.clear();
        self.half_sums.resize(groups * 2, 0);
        #[cfg(target_arch = "x86_64")]
        let vector = avx2_available() && x.len().is_multiple_of(QK);
        #[cfg(target_arch = "aarch64")]
        let vector = x.len().is_multiple_of(QK);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let vector = false;
        #[cfg(target_arch = "x86_64")]
        if vector {
            unsafe { simd::fill_groups(x, &mut self.quantized, &mut self.scales, &mut self.sums, &mut self.half_sums) };
        }
        #[cfg(target_arch = "aarch64")]
        if vector {
            unsafe { neon::fill_groups(x, &mut self.quantized, &mut self.scales, &mut self.sums, &mut self.half_sums) };
        }
        for group in (0..groups).filter(|_| !vector) {
            let start = group * QK;
            let chunk = &x[start..(start + QK).min(x.len())];
            let mut peak = 0.0f32;
            let mut total = 0.0f32;
            for value in chunk {
                peak = peak.max(value.abs());
                total += *value;
            }
            let scale = peak / 127.0;
            let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            self.scales[group] = scale;
            self.sums[group] = total;
            let target = &mut self.quantized[start..start + QK];
            for (slot, value) in target.iter_mut().zip(chunk) {
                *slot = (*value * inverse).round().clamp(-127.0, 127.0) as i8;
            }
            for slot in target[chunk.len()..].iter_mut() {
                *slot = 0;
            }
            let mut low = 0i32;
            let mut high = 0i32;
            for (index, value) in target.iter().enumerate() {
                if index < QK / 2 { low += *value as i32 } else { high += *value as i32 }
            }
            self.half_sums[group * 2] = low;
            self.half_sums[group * 2 + 1] = high;
        }
        self.k_values.clear();
        self.k_scales.clear();
        self.k_sums.clear();
        if vector && x.len().is_multiple_of(QK_K) {
            self.k_values.resize(x.len(), 0);
            #[cfg(target_arch = "x86_64")]
            unsafe {
                simd::fill_k(x, &mut self.k_values, &mut self.k_scales, &mut self.k_sums)
            };
            #[cfg(target_arch = "aarch64")]
            unsafe {
                neon::fill_k(x, &mut self.k_values, &mut self.k_scales, &mut self.k_sums)
            };
            return;
        }
        if x.len().is_multiple_of(QK_K) {
            self.k_values.resize(x.len(), 0);
            for (block, chunk) in x.chunks(QK_K).enumerate() {
                let peak = chunk.iter().fold(0.0f32, |peak, value| peak.max(value.abs()));
                let scale = peak / 127.0;
                let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                self.k_scales.push(scale);
                let target = &mut self.k_values[block * QK_K..(block + 1) * QK_K];
                for (slot, value) in target.iter_mut().zip(chunk) {
                    *slot = (*value * inverse).round().clamp(-127.0, 127.0) as i8;
                }
                for group in target.chunks(QK) {
                    self.k_sums.push(group.iter().map(|value| *value as i32).sum());
                }
            }
        }
    }

    fn group(&self, index: usize) -> (&[i8], f32, f32) {
        let start = index * QK;
        (&self.quantized[start..start + QK], self.scales[index], self.sums[index])
    }

    fn halves(&self, index: usize) -> (i32, i32) {
        (self.half_sums[index * 2], self.half_sums[index * 2 + 1])
    }
}

/// The 4-bit table formats (two codes per byte looked up in a 16-entry table): IQ4_NL, MXFP4 and NVFP4. Their
/// kernels look the codes up with one byte shuffle and multiply them with the 8-bit activations, the way
/// llama.cpp handles IQ4_NL and MXFP4, instead of decoding each block to floats.
fn table4(kind: GgmlType) -> Option<(&'static [i8; 16], usize)> {
    const IQ4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    match kind {
        GgmlType::Iq4Nl => Some((&IQ4, 18)),
        GgmlType::Mxfp4 => Some((&super::lowbit::FP4_VALUES, 17)),
        GgmlType::Nvfp4 => Some((&super::lowbit::FP4_VALUES, 36)),
        _ => None,
    }
}

/// Scales of one 32-value group of a table format: one for both halves, or one per 16 values (NVFP4).
fn table4_scales(kind: GgmlType, weight: &[u8], group: usize) -> (usize, f32, f32) {
    match kind {
        GgmlType::Nvfp4 => {
            let at = (group / 2) * 36;
            let half = group % 2;
            (
                at + 4 + half * 16,
                super::lowbit::ue4m3_half(weight[at + half * 2]),
                super::lowbit::ue4m3_half(weight[at + half * 2 + 1]),
            )
        }
        GgmlType::Mxfp4 => {
            let at = group * 17;
            let d = super::lowbit::e8m0_half(weight[at]);
            (at + 1, d, d)
        }
        _ => {
            let at = group * 18;
            let d = read_f16(weight, at);
            (at + 2, d, d)
        }
    }
}

fn dot_table4(kind: GgmlType, table: &[i8; 16], weight: &[u8], activation: &Activation) -> Result<Option<f32>> {
    let groups = activation.values.len() / QK;
    if groups == 0 || !activation.values.len().is_multiple_of(kind.block_elements() as usize) {
        return Ok(None);
    }
    ensure!(
        weight.len() >= activation.values.len() / kind.block_elements() as usize * kind.block_bytes() as usize,
        "weight row is too small"
    );
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        return Ok(Some(unsafe { simd::table4(kind, table, weight, activation, groups) }));
    }
    #[cfg(target_arch = "aarch64")]
    if dotprod_available() {
        return Ok(Some(unsafe { neon::table4(kind, table, weight, activation, groups) }));
    }
    let _ = table;
    Ok(None)
}

/// The CPU kernels a weight format can take for one activation row. Formats with more than one are timed on this
/// machine the first time they are used and the fastest is kept (what Magnitude does per GPU on download): the
/// table-lookup kernels win on some cores and the decode-once integer kernel on others, and the gap changes with the
/// cache sizes and the SIMD units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kernel {
    /// Shuffle or TBL lookups of 4-bit codes (IQ4_NL, MXFP4, NVFP4).
    Table,
    /// The format's own SIMD kernel (AVX2, AVX-512 VNNI, NEON dot product, WASM SIMD).
    Native,
    /// Blocks decoded once to 8-bit integers, multiplied with Q8_K activations.
    Integer,
    /// Plain Rust, always available.
    Scalar,
}

impl Kernel {
    fn code(self) -> u8 {
        match self {
            Self::Table => 1,
            Self::Native => 2,
            Self::Integer => 3,
            Self::Scalar => 4,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Table,
            2 => Self::Native,
            3 => Self::Integer,
            4 => Self::Scalar,
            _ => return None,
        })
    }

    fn parse(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "table" => Self::Table,
            "native" => Self::Native,
            "integer" => Self::Integer,
            "scalar" => Self::Scalar,
            _ => return None,
        })
    }
}

/// The chosen kernel per GGML type id (0 = not chosen yet).
static CHOSEN: [std::sync::atomic::AtomicU8; 64] = [const { std::sync::atomic::AtomicU8::new(0) }; 64];

fn run_kernel(kernel: Kernel, kind: GgmlType, weight: &[u8], activation: &Activation) -> Result<Option<f32>> {
    match kernel {
        Kernel::Table => match table4(kind) {
            Some((table, _)) => dot_table4(kind, table, weight, activation),
            None => Ok(None),
        },
        Kernel::Native => dot_native(kind, weight, activation),
        Kernel::Integer => {
            if !super::lowbit::integer(kind) || activation.k_values.is_empty() {
                return Ok(None);
            }
            let mut out = [0.0f32];
            dot_integer(kind, weight, std::slice::from_ref(activation), &mut out)?;
            Ok(Some(out[0]))
        }
        Kernel::Scalar => dot_scalar(kind, weight, activation).map(Some),
    }
}

/// The kernel `dot_quantized` uses for this format, timing the candidates on first use. `CASCADE_KERNEL=table`
/// (or native, integer, scalar) forces one where the format has it; `CASCADE_KERNEL_TUNE=off` keeps the fixed order
/// (table, native, integer, scalar).
pub fn kernel_for(kind: GgmlType) -> Kernel {
    let slot = &CHOSEN[(kind.id() as usize) & 63];
    if let Some(kernel) = Kernel::from_code(slot.load(std::sync::atomic::Ordering::Relaxed)) {
        return kernel;
    }
    let kernel = choose(kind);
    slot.store(kernel.code(), std::sync::atomic::Ordering::Relaxed);
    kernel
}

/// Every format the tuner has decided so far, for `cascade engine kernels` and the bench report.
pub fn chosen_kernels() -> Vec<(String, Kernel)> {
    (0..64u32)
        .filter_map(|id| {
            Some((
                GgmlType::from_id(id).ok()?,
                Kernel::from_code(CHOSEN[id as usize].load(std::sync::atomic::Ordering::Relaxed))?,
            ))
        })
        .map(|(kind, kernel)| (kind.name().to_string(), kernel))
        .collect()
}

/// A synthetic row of this format and an activation for it, or None when Cascade cannot write the format.
fn sample(kind: GgmlType, width: usize) -> Option<(Vec<u8>, Activation)> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let values: Vec<f32> = (0..width).map(|_| next()).collect();
    let input: Vec<f32> = (0..width).map(|_| next()).collect();
    if !super::quantize::supports(kind) {
        return None;
    }
    let row = super::quantize::quantize(kind, &values, width, None).ok()?;
    let mut activation = Activation::new();
    activation.fill(&input);
    Some((row, activation))
}

fn choose(kind: GgmlType) -> Kernel {
    let forced = std::env::var("CASCADE_KERNEL").ok().and_then(|v| Kernel::parse(&v));
    let tune = std::env::var("CASCADE_KERNEL_TUNE").map_or(true, |v| v.trim() != "off");
    let order = [Kernel::Table, Kernel::Native, Kernel::Integer, Kernel::Scalar];
    // 4096 values: a typical row, a multiple of every block size, and small enough to stay in L1/L2 while timed.
    let Some((row, activation)) = sample(kind, 4096) else {
        // Without a sample row (formats Cascade only reads), keep the fixed order.
        return order.into_iter().find(|k| *k == Kernel::Scalar || has_kernel(*k, kind)).unwrap_or(Kernel::Scalar);
    };
    let available: Vec<(Kernel, f32)> =
        order.iter().filter_map(|k| run_kernel(*k, kind, &row, &activation).ok().flatten().map(|v| (*k, v))).collect();
    if let Some(kernel) = forced.filter(|f| available.iter().any(|(k, _)| k == f)) {
        return kernel;
    }
    let first = available.first().map_or(Kernel::Scalar, |(k, _)| *k);
    if !tune || available.len() < 2 {
        return first;
    }
    // A candidate that disagrees with the reference beyond rounding is never chosen. Rounding the activation to 8
    // bits moves a dot product by a small share of the sum of its terms' sizes; a broken kernel moves it by far more.
    let reference = available.iter().find(|(k, _)| *k == Kernel::Scalar).map_or(available[0].1, |(_, v)| *v);
    let tolerance = 0.002 * magnitude(kind, &row, &activation).max(1.0);
    let mut best = (first, f64::INFINITY);
    for (kernel, value) in &available {
        if *kernel == Kernel::Scalar || (value - reference).abs() > tolerance {
            continue;
        }
        let mut fastest = f64::INFINITY;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            for _ in 0..64 {
                std::hint::black_box(run_kernel(*kernel, kind, std::hint::black_box(&row), &activation).ok());
            }
            fastest = fastest.min(started.elapsed().as_secs_f64());
        }
        // Ties (within 5%) keep the earlier kernel in the fixed order.
        if fastest < best.1 * 0.95 {
            best = (*kernel, fastest);
        }
    }
    best.0
}

/// The sum of |weight × input| over the row: the scale rounding errors are measured against.
fn magnitude(kind: GgmlType, row: &[u8], activation: &Activation) -> f32 {
    let mut weights = vec![0.0f32; activation.values.len()];
    if dequantize(kind, row, &mut weights).is_err() {
        return 0.0;
    }
    weights.iter().zip(&activation.values).map(|(w, a)| (w * a).abs()).sum()
}

fn has_kernel(kernel: Kernel, kind: GgmlType) -> bool {
    match kernel {
        Kernel::Table => table4(kind).is_some(),
        Kernel::Integer => super::lowbit::integer(kind),
        Kernel::Native | Kernel::Scalar => true,
    }
}

pub fn dot_quantized(kind: GgmlType, weight: &[u8], activation: &Activation) -> Result<f32> {
    // The legacy formats share the batch kernel's arithmetic, so a prompt read in batches (or a verified draft) gives
    // the same numbers as one token at a time, bit for bit.
    if legacy_batch(kind, activation.values.len()) {
        let mut out = [0.0f32];
        legacy_tiles(kind, weight, weight.len(), 0, std::slice::from_ref(activation), &mut out)?;
        return Ok(out[0]);
    }
    let kernel = kernel_for(kind);
    if let Some(sum) = run_kernel(kernel, kind, weight, activation)? {
        return Ok(sum);
    }
    // The chosen kernel cannot take this row (an activation without Q8_K values, an odd length): the fixed order.
    for fallback in [Kernel::Table, Kernel::Native, Kernel::Integer] {
        if fallback != kernel
            && let Some(sum) = run_kernel(fallback, kind, weight, activation)?
        {
            return Ok(sum);
        }
    }
    dot_scalar(kind, weight, activation)
}

/// The format's own SIMD kernel for one activation row, when this CPU and format have one.
fn dot_native(kind: GgmlType, weight: &[u8], activation: &Activation) -> Result<Option<f32>> {
    #[cfg(target_arch = "aarch64")]
    if dotprod_available() {
        let blocks = match kind {
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
                blocks_for(kind, activation.values.len())?
            }
            _ => 0,
        };
        if blocks > 0 {
            ensure!(weight.len() >= blocks * kind.block_bytes() as usize, "weight row is too small");
            return Ok(Some(match kind {
                GgmlType::Q8_0 => unsafe { neon::q8_0(weight, activation, blocks) },
                GgmlType::Q4_0 => unsafe { neon::q4_0(weight, activation, blocks) },
                GgmlType::Q6K => unsafe { neon::q6_k(weight, activation, blocks) },
                _ => unsafe { neon::k_quant(kind == GgmlType::Q5K, weight, activation, blocks) },
            }));
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && vnni512_available() {
        // One path for one token and for batches, so verified drafts match single steps bit for bit.
        let mut out = [0.0f32];
        dot_quantized_many(kind, weight, std::slice::from_ref(activation), &mut out)?;
        return Ok(Some(out[0]));
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        let blocks = match kind {
            GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K => blocks_for(kind, activation.values.len())?,
            _ => 0,
        };
        if blocks > 0 {
            ensure!(weight.len() >= blocks * kind.block_bytes() as usize, "weight row is too small");
            return Ok(Some(match kind {
                GgmlType::Q8_0 => unsafe { simd::q8_0(weight, activation, blocks) },
                GgmlType::Q4_0 => unsafe { simd::q4_0(weight, activation, blocks) },
                GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => unsafe {
                    simd::legacy(kind, weight, activation, blocks)
                },
                GgmlType::Q6K => unsafe { simd::q6_k_fast(weight, activation, blocks) },
                GgmlType::Q2K => unsafe { simd::q2_k(weight, activation, blocks) },
                GgmlType::Q3K => unsafe { simd::q3_k(weight, activation, blocks) },
                _ => unsafe { simd::k_quant_fast(kind == GgmlType::Q5K, weight, activation, blocks) },
            }));
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let blocks = match kind {
            GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
                blocks_for(kind, activation.values.len())?
            }
            _ => 0,
        };
        if blocks > 0 {
            ensure!(weight.len() >= blocks * kind.block_bytes() as usize, "weight row is too small");
            return Ok(Some(match kind {
                GgmlType::Q8_0 => unsafe { wasm::q8_0(weight, activation, blocks) },
                GgmlType::Q6K => unsafe { wasm::q6_k(weight, activation, blocks) },
                _ => unsafe { wasm::k_quant(kind == GgmlType::Q5K, weight, activation, blocks) },
            }));
        }
    }
    let _ = (kind, weight, activation);
    Ok(None)
}

/// Decodes one K-quant block (Q4_K, Q5_K or Q6_K) to signed bytes `q`, one scale per 16 values and one minimum per 32,
/// so value `j` is `scales[j / 16] * q[j] - mins[j / 32]`. Exact: the stored integers fit a byte (0..15, 0..31 or
/// -32..31) and the scales and minimums are the block's own products.
fn decode_k(kind: GgmlType, x: &[u8], q: &mut [i8; 256], scales: &mut [f32; 16], mins: &mut [f32; 8]) {
    match kind {
        GgmlType::Q4K | GgmlType::Q5K => {
            let five = kind == GgmlType::Q5K;
            let (d, dmin) = (read_f16(x, 0), read_f16(x, 2));
            let packed = &x[4..16];
            let (high, nibbles) = if five { (&x[16..48], &x[48..176]) } else { (&x[16..16], &x[16..144]) };
            for pair in 0..4 {
                let (sl, ml) = scale_min_k4(pair * 2, packed);
                let (sh, mh) = scale_min_k4(pair * 2 + 1, packed);
                let chunk = &nibbles[pair * 32..pair * 32 + 32];
                for i in 0..32 {
                    let (mut lo, mut hi) = (chunk[i] & 0x0f, chunk[i] >> 4);
                    if five {
                        lo |= ((high[i] >> (pair * 2)) & 1) << 4;
                        hi |= ((high[i] >> (pair * 2 + 1)) & 1) << 4;
                    }
                    q[pair * 64 + i] = lo as i8;
                    q[pair * 64 + 32 + i] = hi as i8;
                }
                scales[pair * 4] = d * sl as f32;
                scales[pair * 4 + 1] = d * sl as f32;
                scales[pair * 4 + 2] = d * sh as f32;
                scales[pair * 4 + 3] = d * sh as f32;
                mins[pair * 2] = dmin * ml as f32;
                mins[pair * 2 + 1] = dmin * mh as f32;
            }
        }
        _ => {
            // Q6_K: four 2-bit-topped nibbles per position in each half, scales per 16 values in order.
            let (low, high, packed, d) = (&x[0..128], &x[128..192], &x[192..208], read_f16(x, 208));
            for half in 0..2 {
                let (low, high) = (&low[half * 64..half * 64 + 64], &high[half * 32..half * 32 + 32]);
                let base = half * 128;
                for i in 0..32 {
                    q[base + i] = (((low[i] & 0x0f) | ((high[i] & 3) << 4)) as i32 - 32) as i8;
                    q[base + 32 + i] = (((low[i + 32] & 0x0f) | (((high[i] >> 2) & 3) << 4)) as i32 - 32) as i8;
                    q[base + 64 + i] = (((low[i] >> 4) | (((high[i] >> 4) & 3) << 4)) as i32 - 32) as i8;
                    q[base + 96 + i] = (((low[i + 32] >> 4) | (((high[i] >> 6) & 3) << 4)) as i32 - 32) as i8;
                }
            }
            for (slot, byte) in scales.iter_mut().zip(packed) {
                *slot = d * *byte as i8 as f32;
            }
            mins.iter_mut().for_each(|m| *m = 0.0);
        }
    }
}

/// The 16 integer sums of a decoded block's bytes with an activation's 8-bit values, one per 16 values; SDOT on Arm
/// processors that have it (Snapdragon, Exynos, Dimensity, Tensor and Apple chips).
fn group_sums(q: &[i8; 256], a: &[i8]) -> [i32; 16] {
    #[cfg(target_arch = "aarch64")]
    if dotprod_available() {
        return unsafe { neon::group_sums(q, a) };
    }
    let mut sums = [0i32; 16];
    for (group, sum) in sums.iter_mut().enumerate() {
        *sum = q[group * 16..group * 16 + 16]
            .iter()
            .zip(&a[group * 16..group * 16 + 16])
            .map(|(w, x)| *w as i32 * *x as i32)
            .sum();
    }
    sums
}

fn decoded_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(target_arch = "x86_64") || std::env::var("CASCADE_DECODED_BATCH").is_ok_and(|v| v.trim() == "on")
    })
}

/// K-quant rows times a prompt batch: each block is decoded once and multiplied with every token's 8-bit values (one
/// scale per 32, the same quantization the one-token kernels use), so the unpacking those kernels repeat per token is
/// paid once per row and batch. The minimums meet each 32-value group's exact sum. Used where no batch kernel of its
/// own exists for the processor (Arm, and every other non-x86 target).
fn dot_decoded_many(kind: GgmlType, weight: &[u8], activations: &[Activation], out: &mut [f32]) -> Result<()> {
    let block_bytes = kind.block_bytes() as usize;
    let blocks = activations[0].values.len() / QK_K;
    ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
    ensure!(
        activations.iter().all(|a| a.quantized.len() >= blocks * QK_K && a.scales.len() >= blocks * 8),
        "activations differ in length"
    );
    let (mut q, mut scales, mut mins) = ([0i8; 256], [0.0f32; 16], [0.0f32; 8]);
    out.iter_mut().for_each(|slot| *slot = 0.0);
    for block in 0..blocks {
        decode_k(kind, &weight[block * block_bytes..(block + 1) * block_bytes], &mut q, &mut scales, &mut mins);
        for (slot, activation) in out.iter_mut().zip(activations) {
            let sums = group_sums(&q, &activation.quantized[block * QK_K..(block + 1) * QK_K]);
            let mut total = 0.0f32;
            for g in 0..16 {
                total += scales[g] * activation.scales[block * 8 + g / 2] * sums[g] as f32;
            }
            #[allow(clippy::needless_range_loop)]
            for g in 0..8 {
                total -= mins[g] * activation.sums[block * 8 + g];
            }
            *slot += total;
        }
    }
    Ok(())
}

/// Decodes one 32-value block of a legacy format (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0) to signed bytes, returning its scale
/// and offset, so value `j` is `d * q[j] + m`. Exact: the stored integers fit a byte after their fixed offset.
fn decode_legacy(kind: GgmlType, b: &[u8], q: &mut [i8; 32]) -> (f32, f32) {
    let d = read_f16(b, 0);
    match kind {
        GgmlType::Q8_0 => {
            for (slot, byte) in q.iter_mut().zip(&b[2..34]) {
                *slot = *byte as i8;
            }
            (d, 0.0)
        }
        GgmlType::Q4_0 | GgmlType::Q4_1 => {
            let (packed, offset, m) =
                if kind == GgmlType::Q4_0 { (&b[2..18], 8i8, 0.0) } else { (&b[4..20], 0i8, read_f16(b, 2)) };
            for i in 0..16 {
                q[i] = (packed[i] & 0x0f) as i8 - offset;
                q[i + 16] = (packed[i] >> 4) as i8 - offset;
            }
            (d, m)
        }
        _ => {
            let (high, packed, offset, m) = if kind == GgmlType::Q5_0 {
                (u32::from_le_bytes([b[2], b[3], b[4], b[5]]), &b[6..22], 16i8, 0.0)
            } else {
                (u32::from_le_bytes([b[4], b[5], b[6], b[7]]), &b[8..24], 0i8, read_f16(b, 2))
            };
            for i in 0..16 {
                q[i] = ((packed[i] & 0x0f) | (((high >> i) & 1) << 4) as u8) as i8 - offset;
                q[i + 16] = ((packed[i] >> 4) | (((high >> (i + 16)) & 1) << 4) as u8) as i8 - offset;
            }
            (d, m)
        }
    }
}

/// Consecutive rows of one weight (from `first_row`) times one token, into `out`, for the formats with a tiled
/// kernel (the legacy formats). Returns false, touching nothing, for other formats, and the caller goes row by row.
pub fn dot_rows(
    kind: GgmlType,
    bytes: &[u8],
    stride: usize,
    first_row: usize,
    activation: &Activation,
    out: &mut [f32],
) -> Result<bool> {
    if kind == GgmlType::LittleBit {
        super::littlebit::rows(bytes, first_row, &activation.values, out)?;
        return Ok(true);
    }
    if !legacy_batch(kind, activation.values.len()) {
        return Ok(false);
    }
    legacy_tiles(kind, bytes, stride, first_row, std::slice::from_ref(activation), out)?;
    Ok(true)
}

/// Legacy-format rows (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0) times tokens, into `out[row * tokens + token]`: every product
/// of these formats goes through here, one token or a prompt batch, one row or a whole projection.
///
/// It works the way llamafile's tinyBLAS does inside llama.cpp: a tile of rows and tokens (4 by 3 with AVX2, 4 by 4
/// on Arm) keeps one vector accumulator per pair across all blocks, each block adding its integer products times
/// `weight scale x activation scale`, and the vector is summed once at the end. The weight block is decoded once per
/// tile and each activation block loaded once per tile. Because every pair takes the same steps whatever the tile's
/// shape, a prompt read in batches gives the same numbers as one token at a time, bit for bit.
fn legacy_tiles(
    kind: GgmlType,
    bytes: &[u8],
    stride: usize,
    first_row: usize,
    activations: &[Activation],
    out: &mut [f32],
) -> Result<()> {
    let tokens = activations.len();
    if tokens == 0 {
        return Ok(());
    }
    let len = activations[0].values.len();
    let blocks = len / QK;
    let block_bytes = kind.block_bytes() as usize;
    let rows = out.len() / tokens;
    ensure!(stride >= blocks * block_bytes, "weight row is too small");
    ensure!(
        activations
            .iter()
            .all(|a| a.values.len() == len && a.quantized.len() >= blocks * QK && a.scales.len() >= blocks),
        "activations differ in length"
    );
    ensure!(
        rows == 0 || (first_row + rows - 1) * stride + blocks * block_bytes <= bytes.len(),
        "weight rows {}..{} are past the tensor",
        first_row,
        first_row + rows
    );
    let row = |index: usize| &bytes[(first_row + index) * stride..(first_row + index) * stride + blocks * block_bytes];
    #[cfg(target_arch = "x86_64")]
    let (tile_rows, tile_tokens) = if avx2_available() { (4, 3) } else { (1, 1) };
    #[cfg(target_arch = "aarch64")]
    let (tile_rows, tile_tokens) = if dotprod_available() { (4, 4) } else { (1, 1) };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (tile_rows, tile_tokens) = (1, 1);
    // With more tokens than one tile holds, each strip of rows is decoded once and every token group reads it.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if tile_rows > 1 && tokens > tile_tokens {
        legacy_strips(kind, &row, rows, activations, blocks, tile_tokens, out);
        return Ok(());
    }
    let mut tile = [0.0f32; 16];
    for r0 in (0..rows).step_by(tile_rows) {
        let rn = (rows - r0).min(tile_rows);
        let weights: [&[u8]; 4] = std::array::from_fn(|i| row(r0 + i.min(rn - 1)));
        for t0 in (0..tokens).step_by(tile_tokens) {
            let tn = (tokens - t0).min(tile_tokens);
            let group = &activations[t0..t0 + tn];
            #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_mut))]
            let mut done = false;
            #[cfg(target_arch = "x86_64")]
            if tile_rows > 1 {
                unsafe { simd::legacy_tile_any(rn, tn, kind, &weights, group, blocks, &mut tile) };
                done = true;
            }
            #[cfg(target_arch = "aarch64")]
            if tile_rows > 1 {
                unsafe { neon::legacy_tile_any(rn, tn, kind, &weights, group, blocks, &mut tile) };
                done = true;
            }
            if !done {
                tile[0] = legacy_pair_scalar(kind, weights[0], &group[0], blocks);
            }
            for r in 0..rn {
                for t in 0..tn {
                    out[(r0 + r) * tokens + t0 + t] = tile[r * 4 + t];
                }
            }
        }
    }
    Ok(())
}

/// The batch side of `legacy_tiles`: each strip of four rows is decoded to signed bytes once, then every group of
/// tokens sweeps over it (eight at a time with AVX-512 VNNI and activations packed once per call, otherwise one tile
/// at a time). The steps per pair are those of the one-token tiles, so the results are the same.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn legacy_strips<'a>(
    kind: GgmlType,
    row: &dyn Fn(usize) -> &'a [u8],
    rows: usize,
    activations: &[Activation],
    blocks: usize,
    tile_tokens: usize,
    out: &mut [f32],
) {
    let tokens = activations.len();
    let minimum = matches!(kind, GgmlType::Q4_1 | GgmlType::Q5_1);
    let (mut q, mut d, mut m) = (vec![0i8; 4 * blocks * 32], vec![0.0f32; 4 * blocks], vec![0.0f32; 4 * blocks]);
    #[cfg(target_arch = "x86_64")]
    let packed = vnni512_available().then(|| unsafe { simd512::pack(activations, blocks) });
    let mut tile = [0.0f32; 16];
    for r0 in (0..rows).step_by(4) {
        let rn = (rows - r0).min(4);
        let weights: [&[u8]; 4] = std::array::from_fn(|i| row(r0 + i.min(rn - 1)));
        #[cfg(target_arch = "x86_64")]
        unsafe {
            simd::decode_strip(kind, &weights, rn, blocks, &mut q, &mut d, &mut m)
        };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            neon::decode_strip(kind, &weights, rn, blocks, &mut q, &mut d, &mut m)
        };
        #[cfg(target_arch = "x86_64")]
        if let Some(packed) = packed.as_deref() {
            let mut wide = [0.0f32; 32];
            for t0 in (0..tokens).step_by(8) {
                let tn = (tokens - t0).min(8);
                unsafe {
                    simd512::decoded_tile_any(
                        rn,
                        &activations[t0..t0 + tn],
                        t0 / 2,
                        packed,
                        minimum,
                        &q,
                        &d,
                        &m,
                        blocks,
                        &mut wide,
                    )
                };
                for r in 0..rn {
                    for t in 0..tn {
                        out[(r0 + r) * tokens + t0 + t] = wide[r * 8 + t];
                    }
                }
            }
            continue;
        }
        for t0 in (0..tokens).step_by(tile_tokens) {
            let tn = (tokens - t0).min(tile_tokens);
            let group = &activations[t0..t0 + tn];
            #[cfg(target_arch = "x86_64")]
            unsafe {
                simd::decoded_tile_any(rn, tn, minimum, &q, &d, &m, group, blocks, &mut tile)
            };
            #[cfg(target_arch = "aarch64")]
            unsafe {
                neon::decoded_tile_any(rn, tn, minimum, &q, &d, &m, group, blocks, &mut tile)
            };
            for r in 0..rn {
                for t in 0..tn {
                    out[(r0 + r) * tokens + t0 + t] = tile[r * 4 + t];
                }
            }
        }
    }
}

/// The legacy pair product without SIMD (and the reference the tests compare with): eight lanes of four bytes each,
/// as the AVX2 kernel lays them out, each block adding its integer lane sums times both scales.
fn legacy_pair_scalar(kind: GgmlType, weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
    let block_bytes = kind.block_bytes() as usize;
    let minimum = matches!(kind, GgmlType::Q4_1 | GgmlType::Q5_1);
    let mut q = [0i8; 32];
    let mut lanes = [0.0f32; 8];
    let mut correction = 0.0f32;
    for block in 0..blocks {
        let (d, m) = decode_legacy(kind, &weight[block * block_bytes..(block + 1) * block_bytes], &mut q);
        let (values, scale, sum) = activation.group(block);
        let factor = d * scale;
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let p: i32 = (0..4).map(|k| q[lane * 4 + k] as i32 * values[lane * 4 + k] as i32).sum();
            *slot += p as f32 * factor;
        }
        if minimum {
            correction += m * sum;
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7])) + correction
}

/// Whether rows of this format and width take the legacy batch kernel (one token too, so both agree exactly).
/// `CASCADE_LEGACY_BATCH=off` returns to the per-format one-token kernels.
fn legacy_batch(kind: GgmlType, len: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    matches!(kind, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0)
        && len.is_multiple_of(QK)
        && *ON.get_or_init(|| std::env::var("CASCADE_LEGACY_BATCH").map_or(true, |v| v.trim() != "off"))
}

/// The IQ formats in 8-bit integers: each block is decoded once to bytes and per-16 scales, then multiplied with every
/// activation's Q8_K bytes, so a prefill batch pays for the grid lookups once per row instead of once per token.
fn dot_integer(kind: GgmlType, weight: &[u8], activations: &[Activation], out: &mut [f32]) -> Result<()> {
    let block_bytes = super::lowbit::integer_bytes(kind);
    let blocks = activations[0].values.len() / QK_K;
    ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
    ensure!(activations.iter().all(|a| a.k_values.len() == blocks * QK_K), "activations differ in length");
    let mut q = [0i8; 256];
    let mut scales = [0.0f32; 16];
    out.iter_mut().for_each(|slot| *slot = 0.0);
    for block in 0..blocks {
        super::lowbit::decode_i8(kind, &weight[block * block_bytes..(block + 1) * block_bytes], &mut q, &mut scales);
        for (slot, activation) in out.iter_mut().zip(activations) {
            let a = &activation.k_values[block * QK_K..(block + 1) * QK_K];
            *slot += activation.k_scales[block] * super::lowbit::block_dot_i8(&q, &scales, a);
        }
    }
    Ok(())
}

/// Dot products of consecutive weight rows (from `first_row`) with a batch of activations, into `out` laid out row
/// by row (`out[row * tokens + token]`). Rows go in groups of 16 and tokens in groups of 8, so a group's weights stay
/// in the first-level cache while each token group passes over them, instead of every row reading the whole batch.
pub fn dot_tiled(
    kind: GgmlType,
    bytes: &[u8],
    stride: usize,
    first_row: usize,
    activations: &[Activation],
    out: &mut [f32],
) -> Result<()> {
    const ROWS: usize = 16;
    const TOKENS: usize = 8;
    let tokens = activations.len();
    if tokens == 0 {
        return Ok(());
    }
    if kind == GgmlType::LittleBit {
        let rows = out.len() / tokens;
        let mut column = vec![0f32; rows];
        for (token, activation) in activations.iter().enumerate() {
            super::littlebit::rows(bytes, first_row, &activation.values, &mut column)?;
            for (row, value) in column.iter().enumerate() {
                out[row * tokens + token] = *value;
            }
        }
        return Ok(());
    }
    if legacy_batch(kind, activations[0].values.len()) {
        return legacy_tiles(kind, bytes, stride, first_row, activations, out);
    }
    // K-quants whose batch path decodes each block once take the whole batch at once, so a row is decoded once per
    // batch rather than once per group of eight tokens (the decoding, not the products, dominates them).
    let decode_once = tokens > 1
        && matches!(kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
        && activations[0].values.len().is_multiple_of(QK_K)
        && decoded_batch();
    let step = if decode_once { tokens } else { TOKENS };
    let rows = out.len() / tokens;
    for group in (0..rows).step_by(ROWS) {
        let group_end = (group + ROWS).min(rows);
        for t0 in (0..tokens).step_by(step) {
            let t1 = (t0 + step).min(tokens);
            for index in group..group_end {
                let start = (first_row + index) * stride;
                let weight = bytes
                    .get(start..start + stride)
                    .ok_or_else(|| anyhow::anyhow!("weight row {} is past the tensor", first_row + index))?;
                dot_quantized_many(
                    kind,
                    weight,
                    &activations[t0..t1],
                    &mut out[index * tokens + t0..index * tokens + t1],
                )?;
            }
        }
    }
    Ok(())
}

/// Dot products of one weight row with several activations (a prefill batch). Formats with a batched kernel unpack
/// the row once for all of them; the rest call `dot_quantized` per activation.
pub fn dot_quantized_many(kind: GgmlType, weight: &[u8], activations: &[Activation], out: &mut [f32]) -> Result<()> {
    if activations.len() > 1 && legacy_batch(kind, activations[0].values.len()) {
        return legacy_tiles(kind, weight, weight.len(), 0, activations, out);
    }
    // A K-quant batch on Arm and the other processors without a batch kernel of their own: decode each block once.
    // `CASCADE_DECODED_BATCH=on` takes this path on x86 too, so its results can be checked against the x86 kernels.
    if activations.len() > 1
        && matches!(kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
        && activations[0].values.len().is_multiple_of(QK_K)
        && decoded_batch()
    {
        return dot_decoded_many(kind, weight, activations, out);
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && avx2_available() && !activations.is_empty() {
        let blocks = blocks_for(kind, activations[0].values.len())?;
        ensure!(weight.len() >= blocks * kind.block_bytes() as usize, "weight row is too small");
        ensure!(
            activations.iter().all(|a| a.values.len() == activations[0].values.len()),
            "activations differ in length"
        );
        let wide = vnni512_available();
        for (slots, group) in out.chunks_mut(8).zip(activations.chunks(8)) {
            if wide {
                if kind == GgmlType::Q6K {
                    unsafe { simd512::q6_k_many(weight, group, blocks, slots) };
                } else {
                    unsafe { simd512::k_quant_many(kind == GgmlType::Q5K, weight, group, blocks, slots) };
                }
            } else if kind == GgmlType::Q6K {
                unsafe { simd::q6_k_many(weight, group, blocks, slots) };
            } else {
                unsafe { simd::k_quant_many(kind == GgmlType::Q5K, weight, group, blocks, slots) };
            }
        }
        return Ok(());
    }
    // A batch of a table format on AVX2: each group's codes are looked up once and multiplied with up to eight tokens.
    #[cfg(target_arch = "x86_64")]
    if activations.len() > 1
        && avx2_available()
        && std::env::var("CASCADE_TABLE_BATCH").map_or(true, |v| v.trim() != "off")
        && let Some((table, _)) = table4(kind)
    {
        let width = activations[0].values.len();
        let groups = width / QK;
        let block = kind.block_elements() as usize;
        if groups > 0
            && width.is_multiple_of(block)
            && activations.iter().all(|a| a.values.len() == width)
            && weight.len() >= width / block * kind.block_bytes() as usize
        {
            for (slots, chunk) in out.chunks_mut(8).zip(activations.chunks(8)) {
                unsafe { simd::table4_many(kind, table, weight, chunk, groups, slots) };
            }
            return Ok(());
        }
    }
    // One token: the table kernels. A batch: the integer kernel, which decodes each row once for every token. Arm has
    // no batch table kernel, so its batches take the one-token table kernel per token: the integer kernel quantizes
    // activations per 256 instead of per 32, and would give a verified draft different numbers from single steps.
    let has_table = table4(kind).is_some()
        && (activations.len() == 1 && cfg!(target_arch = "x86_64") || cfg!(target_arch = "aarch64"));
    if !has_table && super::lowbit::integer(kind) && !activations.is_empty() && !activations[0].k_values.is_empty() {
        return dot_integer(kind, weight, activations, out);
    }
    for (slot, activation) in out.iter_mut().zip(activations) {
        *slot = dot_quantized(kind, weight, activation)?;
    }
    Ok(())
}

pub fn dot_scalar(kind: GgmlType, weight: &[u8], activation: &Activation) -> Result<f32> {
    match kind {
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => dot(kind, weight, &activation.values),
        GgmlType::Q8_0 => {
            let blocks = blocks_for(kind, activation.values.len())?;
            ensure!(weight.len() >= blocks * 34, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 34..block * 34 + 34];
                let (quantized, scale, _) = activation.group(block);
                let mut accumulator = 0i32;
                for (byte, value) in source[2..34].iter().zip(quantized) {
                    accumulator += *byte as i8 as i32 * *value as i32;
                }
                sum += read_f16(source, 0) * scale * accumulator as f32;
            }
            Ok(sum)
        }
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let block_bytes = kind.block_bytes() as usize;
            let blocks = blocks_for(kind, activation.values.len())?;
            ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let (quantized, scale, total) = activation.group(block);
                let delta = read_f16(source, 0);
                let (offset, packed, high) = match kind {
                    GgmlType::Q4_0 => (-8.0f32, &source[2..18], None),
                    GgmlType::Q4_1 => (0.0f32, &source[4..20], None),
                    GgmlType::Q5_0 => (-16.0f32, &source[6..22], Some(u32::from_le_bytes(source[2..6].try_into()?))),
                    _ => (0.0f32, &source[8..24], Some(u32::from_le_bytes(source[4..8].try_into()?))),
                };
                let mut accumulator = 0i32;
                for index in 0..QK / 2 {
                    let byte = packed[index];
                    let mut low = (byte & 0x0f) as i32;
                    let mut upper = (byte >> 4) as i32;
                    if let Some(bits) = high {
                        low |= (((bits >> index) & 1) << 4) as i32;
                        upper |= (((bits >> (index + 16)) & 1) << 4) as i32;
                    }
                    accumulator += low * quantized[index] as i32 + upper * quantized[index + QK / 2] as i32;
                }
                let (low_sum, high_sum) = activation.halves(block);
                sum += delta * scale * (accumulator as f32 + offset * (low_sum + high_sum) as f32);
                if matches!(kind, GgmlType::Q4_1 | GgmlType::Q5_1) {
                    sum += read_f16(source, 2) * total;
                }
            }
            Ok(sum)
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let block_bytes = kind.block_bytes() as usize;
            let blocks = blocks_for(kind, activation.values.len())?;
            ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let delta = read_f16(source, 0);
                let minimum = read_f16(source, 2);
                let scales = &source[4..16];
                let (high, packed) = match kind {
                    GgmlType::Q4K => (None, &source[16..144]),
                    _ => (Some(&source[16..48]), &source[48..176]),
                };
                for pair in 0..QK_K / 64 {
                    let (scale_low, min_low) = scale_min_k4(pair * 2, scales);
                    let (scale_high, min_high) = scale_min_k4(pair * 2 + 1, scales);
                    let chunk = &packed[pair * 32..pair * 32 + 32];
                    let (low_values, low_scale, low_total) = activation.group(block * 8 + pair * 2);
                    let (high_values, high_scale, high_total) = activation.group(block * 8 + pair * 2 + 1);
                    let mut low_accumulator = 0i32;
                    let mut high_accumulator = 0i32;
                    for index in 0..32 {
                        let byte = chunk[index];
                        let mut low = (byte & 0x0f) as i32;
                        let mut upper = (byte >> 4) as i32;
                        if let Some(bits) = high {
                            if bits[index] & (1 << (pair * 2)) != 0 {
                                low += 16;
                            }
                            if bits[index] & (1 << (pair * 2 + 1)) != 0 {
                                upper += 16;
                            }
                        }
                        low_accumulator += low * low_values[index] as i32;
                        high_accumulator += upper * high_values[index] as i32;
                    }
                    sum += delta * scale_low as f32 * low_scale * low_accumulator as f32
                        - minimum * min_low as f32 * low_total;
                    sum += delta * scale_high as f32 * high_scale * high_accumulator as f32
                        - minimum * min_high as f32 * high_total;
                }
            }
            Ok(sum)
        }
        GgmlType::Q6K => {
            let block_bytes = kind.block_bytes() as usize;
            let blocks = blocks_for(kind, activation.values.len())?;
            ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let delta = read_f16(source, 208);
                for half in 0..2 {
                    let low = &source[half * 64..half * 64 + 64];
                    let high = &source[128 + half * 32..128 + half * 32 + 32];
                    let scales = &source[192 + half * 8..192 + half * 8 + 8];
                    let base = block * 8 + half * 4;
                    let mut accumulator = [[0i32; 2]; 4];
                    for index in 0..32 {
                        let part = index >> 4;
                        let first = low[index];
                        let second = low[index + 32];
                        let bits = high[index];
                        let quantized = [
                            ((first & 0x0f) | ((bits & 3) << 4)) as i32,
                            ((second & 0x0f) | (((bits >> 2) & 3) << 4)) as i32,
                            ((first >> 4) | (((bits >> 4) & 3) << 4)) as i32,
                            ((second >> 4) | (((bits >> 6) & 3) << 4)) as i32,
                        ];
                        for lane in 0..4 {
                            let value = activation.quantized[(base + lane) * QK + index] as i32;
                            accumulator[lane][part] += quantized[lane] * value;
                        }
                    }
                    for lane in 0..4 {
                        let scale = activation.scales[base + lane];
                        let (low_sum, high_sum) = activation.halves(base + lane);
                        let first = scales[lane * 2] as i8 as f32;
                        let second = scales[lane * 2 + 1] as i8 as f32;
                        let combined = first * (accumulator[lane][0] - 32 * low_sum) as f32
                            + second * (accumulator[lane][1] - 32 * high_sum) as f32;
                        sum += delta * scale * combined;
                    }
                }
            }
            Ok(sum)
        }
        GgmlType::Q2K | GgmlType::Q3K => {
            let block_bytes = kind.block_bytes() as usize;
            let blocks = blocks_for(kind, activation.values.len())?;
            ensure!(weight.len() >= blocks * block_bytes, "weight row is too small");
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let three = kind == GgmlType::Q3K;
                let (packed, delta) = if three {
                    (&source[32..96], read_f16(source, 108))
                } else {
                    (&source[16..80], read_f16(source, 80))
                };
                let scales = if three { super::lowbit::q3k_scales(&source[96..108]) } else { [0i8; 16] };
                for half in 0..2 {
                    for shift in 0..4 {
                        let group = block * 8 + half * 4 + shift;
                        let (values, scale, _) = activation.group(group);
                        let (low_sum, high_sum) = activation.halves(group);
                        let mut accumulator = [0i32; 2];
                        for index in 0..32 {
                            let mut quantized = ((packed[half * 32 + index] >> (shift * 2)) & 3) as i32;
                            if three && source[index] & (1 << (half * 4 + shift)) == 0 {
                                quantized -= 4;
                            }
                            accumulator[index / 16] += quantized * values[index] as i32;
                        }
                        let at = half * 8 + shift * 2;
                        if three {
                            sum += delta
                                * scale
                                * ((scales[at] as i32 - 32) * accumulator[0]
                                    + (scales[at + 1] as i32 - 32) * accumulator[1])
                                    as f32;
                        } else {
                            let (first, second) = (source[at], source[at + 1]);
                            sum += scale
                                * (delta
                                    * ((first & 15) as i32 * accumulator[0] + (second & 15) as i32 * accumulator[1])
                                        as f32
                                    - read_f16(source, 82)
                                        * ((first >> 4) as i32 * low_sum + (second >> 4) as i32 * high_sum) as f32);
                        }
                    }
                }
            }
            Ok(sum)
        }
        other if super::lowbit::handles(other) => {
            ensure!(
                weight.len() >= blocks_for(other, activation.values.len())? * other.block_bytes() as usize,
                "weight row is too small"
            );
            Ok(super::lowbit::dot(other, weight, &activation.values))
        }
        other => bail!("quantized dot for {} is not implemented", other.name()),
    }
}

#[cfg(target_arch = "x86_64")]
pub fn avxvnni_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| !super::machdep::generic() && std::arch::is_x86_feature_detected!("avxvnni"))
}

#[cfg(target_arch = "x86_64")]
pub fn avx2_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        !super::machdep::generic()
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{Activation, read_f16};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn pair_products<const VNNI: bool>(magnitude: __m256i, signed: __m256i) -> __m256i {
        unsafe {
            if VNNI {
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitude, signed)
            } else {
                _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, signed), _mm256_set1_epi16(1))
            }
        }
    }

    /// One legacy block (Q4_0, Q4_1, Q5_0, Q5_1) to 32 signed bytes: nibbles split with one mask and shift, the fifth
    /// bits spread with one shuffle, the format's fixed offset subtracted. Same bytes as the scalar decoder.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    fn legacy_bytes(kind: super::GgmlType, b: &[u8]) -> __m256i {
        use super::GgmlType;
        unsafe {
            let (packed_at, high_at, offset) = match kind {
                GgmlType::Q4_0 => (2, None, 8),
                GgmlType::Q4_1 => (4, None, 0),
                GgmlType::Q5_0 => (6, Some(2), 16),
                _ => (8, Some(4), 0),
            };
            let nibble = _mm_set1_epi8(0x0f);
            let packed = _mm_loadu_si128(b[packed_at..packed_at + 16].as_ptr() as *const __m128i);
            let low = _mm_and_si128(packed, nibble);
            let upper = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble);
            let mut bytes = _mm256_set_m128i(upper, low);
            if let Some(at) = high_at {
                bytes = _mm256_or_si256(bytes, high_bits(u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])));
            }
            _mm256_sub_epi8(bytes, _mm256_set1_epi8(offset))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn reduce(value: __m256) -> f32 {
        let folded = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
        let folded = _mm_add_ps(folded, _mm_movehl_ps(folded, folded));
        let folded = _mm_add_ss(folded, _mm_shuffle_ps(folded, folded, 0x55));
        _mm_cvtss_f32(folded)
    }

    /// `f32::round` (half away from zero) on eight lanes: truncate, then step away from zero where the dropped part
    /// is at least one half. Both steps are exact, so the result matches the scalar rounding everywhere.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    fn round_away(v: __m256) -> __m256 {
        let truncated = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), _mm256_sub_ps(v, truncated));
        let step = _mm256_or_ps(_mm256_and_ps(v, _mm256_set1_ps(-0.0)), _mm256_set1_ps(1.0));
        _mm256_add_ps(truncated, _mm256_and_ps(_mm256_cmp_ps(magnitude, _mm256_set1_ps(0.5), _CMP_GE_OQ), step))
    }

    /// Quantizes `n` floats (a multiple of 32) to signed bytes with the given inverse scale, rounding and clamping as
    /// the scalar code does.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn quantize_bytes(x: &[f32], inverse: f32, out: &mut [i8]) {
        unsafe {
            let factor = _mm256_set1_ps(inverse);
            let (low, high) = (_mm256_set1_ps(-127.0), _mm256_set1_ps(127.0));
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for (chunk, target) in x.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
                let q: [__m256i; 4] = std::array::from_fn(|i| {
                    let v = round_away(_mm256_mul_ps(_mm256_loadu_ps(chunk.as_ptr().add(i * 8)), factor));
                    _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(v, low), high))
                });
                let packed = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
                _mm256_storeu_si256(target.as_mut_ptr() as *mut __m256i, _mm256_permutevar8x32_epi32(packed, order));
            }
        }
    }

    /// The largest magnitude of `x`.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn peak(x: &[f32]) -> f32 {
        unsafe {
            let mask = _mm256_set1_ps(-0.0);
            let mut best = _mm256_setzero_ps();
            for chunk in x.as_chunks::<8>().0.iter() {
                // The running peak goes second so a NaN value is skipped, as `f32::max` skips it.
                best = _mm256_max_ps(_mm256_andnot_ps(mask, _mm256_loadu_ps(chunk.as_ptr())), best);
            }
            let folded = _mm_max_ps(_mm256_castps256_ps128(best), _mm256_extractf128_ps(best, 1));
            let folded = _mm_max_ps(folded, _mm_movehl_ps(folded, folded));
            _mm_cvtss_f32(_mm_max_ss(folded, _mm_shuffle_ps(folded, folded, 0x55)))
        }
    }

    /// The per-32 activation quantization of `Activation::fill` (scales, bytes, float sums and half sums) for a
    /// length that 32 divides: the same bytes and scales as the scalar loop; the float sums are added in eight lanes.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn fill_groups(
        x: &[f32],
        quantized: &mut [i8],
        scales: &mut [f32],
        sums: &mut [f32],
        half_sums: &mut [i32],
    ) {
        unsafe {
            for (group, chunk) in x.as_chunks::<32>().0.iter().enumerate() {
                let top = peak(chunk);
                let scale = top / 127.0;
                let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                scales[group] = scale;
                let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(chunk.as_ptr().add(i * 8)));
                sums[group] = reduce(_mm256_add_ps(_mm256_add_ps(v[0], v[1]), _mm256_add_ps(v[2], v[3])));
                let target = &mut quantized[group * 32..group * 32 + 32];
                quantize_bytes(chunk, inverse, target);
                let wide = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(target.as_ptr() as *const __m128i)),
                    _mm256_set1_epi16(1),
                );
                let wide_high = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(target.as_ptr().add(16) as *const __m128i)),
                    _mm256_set1_epi16(1),
                );
                half_sums[group * 2] = integer_sum(wide);
                half_sums[group * 2 + 1] = integer_sum(wide_high);
            }
        }
    }

    /// The Q8_K quantization of `Activation::fill` (one scale per 256, bytes and per-32 integer sums), the same
    /// numbers as the scalar loop.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn fill_k(x: &[f32], values: &mut [i8], scales: &mut Vec<f32>, sums: &mut Vec<i32>) {
        unsafe {
            for (block, chunk) in x.as_chunks::<256>().0.iter().enumerate() {
                let scale = peak(chunk) / 127.0;
                let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                scales.push(scale);
                let target = &mut values[block * 256..(block + 1) * 256];
                quantize_bytes(chunk, inverse, target);
                for group in target.as_chunks::<32>().0.iter() {
                    let low = _mm256_madd_epi16(
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(group.as_ptr() as *const __m128i)),
                        _mm256_set1_epi16(1),
                    );
                    let high = _mm256_madd_epi16(
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(group.as_ptr().add(16) as *const __m128i)),
                        _mm256_set1_epi16(1),
                    );
                    sums.push(integer_sum(_mm256_add_epi32(low, high)));
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    fn integer_sum(v: __m256i) -> i32 {
        let folded = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let folded = _mm_add_epi32(folded, _mm_shuffle_epi32(folded, 0x4e));
        _mm_cvtsi128_si32(_mm_add_epi32(folded, _mm_shuffle_epi32(folded, 0xb1)))
    }

    /// A tile of legacy-format rows times tokens (see `legacy_tiles`): `R` rows by `T` tokens of accumulators, eight
    /// float lanes each. A block's weight bytes are split once per row and its activation bytes loaded once per
    /// token; each pair adds `signed products x (d x scale)` with one fused multiply-add. The results go to
    /// `out[row * 4 + token]`.
    #[inline(always)]
    unsafe fn legacy_tile_body<const R: usize, const T: usize, const VNNI: bool>(
        kind: super::GgmlType,
        rows: &[&[u8]; 4],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        let block_bytes = kind.block_bytes() as usize;
        let minimum = matches!(kind, super::GgmlType::Q4_1 | super::GgmlType::Q5_1);
        let q8 = kind == super::GgmlType::Q8_0;
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); T]; R];
            let mut correction = [[0.0f32; T]; R];
            for block in 0..blocks {
                let mut x = [_mm256_setzero_si256(); T];
                let mut scale = [0.0f32; T];
                let mut sum = [0.0f32; T];
                for t in 0..T {
                    let (values, s, total) = tokens[t].group(block);
                    x[t] = _mm256_loadu_si256(values.as_ptr() as *const __m256i);
                    scale[t] = s;
                    sum[t] = total;
                }
                for r in 0..R {
                    let b = rows[r].get_unchecked(block * block_bytes..(block + 1) * block_bytes);
                    let d = read_f16(b, 0);
                    let w = if q8 {
                        _mm256_loadu_si256(b.as_ptr().add(2) as *const __m256i)
                    } else {
                        legacy_bytes(kind, b)
                    };
                    // The weight's magnitude times the activation carrying the weight's sign, multiplied in pairs
                    // (llama.cpp's mul_sum_i8_pairs): exact, a pair is at most 2 x 128 x 127.
                    let magnitude = _mm256_sign_epi8(w, w);
                    for t in 0..T {
                        let products = pair_products::<VNNI>(magnitude, _mm256_sign_epi8(x[t], w));
                        acc[r][t] =
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), _mm256_set1_ps(d * scale[t]), acc[r][t]);
                    }
                    if minimum {
                        let m = read_f16(b, 2);
                        for t in 0..T {
                            correction[r][t] += m * sum[t];
                        }
                    }
                }
            }
            for r in 0..R {
                for t in 0..T {
                    out[r * 4 + t] = reduce(acc[r][t]) + correction[r][t];
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn legacy_tile<const R: usize, const T: usize>(
        kind: super::GgmlType,
        rows: &[&[u8]; 4],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe { legacy_tile_body::<R, T, false>(kind, rows, tokens, blocks, out) }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
    unsafe fn legacy_tile_vnni<const R: usize, const T: usize>(
        kind: super::GgmlType,
        rows: &[&[u8]; 4],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe { legacy_tile_body::<R, T, true>(kind, rows, tokens, blocks, out) }
    }

    /// `legacy_tile` for a tile of `rows` by `tokens` (at most 4 by 3), picking the instance with those sizes.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn legacy_tile_any(
        rows: usize,
        tokens: usize,
        kind: super::GgmlType,
        weights: &[&[u8]; 4],
        group: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe {
            macro_rules! pick {
                ($tile:ident) => {
                    match (rows, tokens) {
                        (4, 3) => $tile::<4, 3>(kind, weights, group, blocks, out),
                        (4, 2) => $tile::<4, 2>(kind, weights, group, blocks, out),
                        (4, 1) => $tile::<4, 1>(kind, weights, group, blocks, out),
                        (3, 3) => $tile::<3, 3>(kind, weights, group, blocks, out),
                        (3, 2) => $tile::<3, 2>(kind, weights, group, blocks, out),
                        (3, 1) => $tile::<3, 1>(kind, weights, group, blocks, out),
                        (2, 3) => $tile::<2, 3>(kind, weights, group, blocks, out),
                        (2, 2) => $tile::<2, 2>(kind, weights, group, blocks, out),
                        (2, 1) => $tile::<2, 1>(kind, weights, group, blocks, out),
                        (1, 3) => $tile::<1, 3>(kind, weights, group, blocks, out),
                        (1, 2) => $tile::<1, 2>(kind, weights, group, blocks, out),
                        _ => $tile::<1, 1>(kind, weights, group, blocks, out),
                    }
                };
            }
            if super::avxvnni_available() { pick!(legacy_tile_vnni) } else { pick!(legacy_tile) }
        }
    }

    /// Splits a strip of legacy rows into signed bytes once, with their scales and minimums, so a prompt batch
    /// sweeps all its tokens over decoded weights instead of decoding each block again for every group of tokens.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn decode_strip(
        kind: super::GgmlType,
        rows: &[&[u8]; 4],
        count: usize,
        blocks: usize,
        q: &mut [i8],
        d: &mut [f32],
        m: &mut [f32],
    ) {
        let block_bytes = kind.block_bytes() as usize;
        let minimum = matches!(kind, super::GgmlType::Q4_1 | super::GgmlType::Q5_1);
        unsafe {
            for r in 0..count {
                for block in 0..blocks {
                    let b = rows[r].get_unchecked(block * block_bytes..(block + 1) * block_bytes);
                    let at = (r * blocks + block) * 32;
                    let w = if kind == super::GgmlType::Q8_0 {
                        _mm256_loadu_si256(b.as_ptr().add(2) as *const __m256i)
                    } else {
                        legacy_bytes(kind, b)
                    };
                    _mm256_storeu_si256(q.as_mut_ptr().add(at) as *mut __m256i, w);
                    d[r * blocks + block] = read_f16(b, 0);
                    m[r * blocks + block] = if minimum { read_f16(b, 2) } else { 0.0 };
                }
            }
        }
    }

    /// `legacy_tile` over a decoded strip: the same steps for every pair, with the weight bytes loaded instead of
    /// split, so the results are identical.
    #[inline(always)]
    unsafe fn decoded_tile_body<const R: usize, const T: usize, const VNNI: bool>(
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); T]; R];
            let mut correction = [[0.0f32; T]; R];
            for block in 0..blocks {
                let mut x = [_mm256_setzero_si256(); T];
                let mut scale = [0.0f32; T];
                let mut sum = [0.0f32; T];
                for t in 0..T {
                    let (values, s, total) = tokens[t].group(block);
                    x[t] = _mm256_loadu_si256(values.as_ptr() as *const __m256i);
                    scale[t] = s;
                    sum[t] = total;
                }
                for r in 0..R {
                    let w = _mm256_loadu_si256(q.as_ptr().add((r * blocks + block) * 32) as *const __m256i);
                    let dr = *d.get_unchecked(r * blocks + block);
                    let magnitude = _mm256_sign_epi8(w, w);
                    for t in 0..T {
                        let products = pair_products::<VNNI>(magnitude, _mm256_sign_epi8(x[t], w));
                        acc[r][t] =
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), _mm256_set1_ps(dr * scale[t]), acc[r][t]);
                    }
                    if minimum {
                        let mr = *m.get_unchecked(r * blocks + block);
                        for t in 0..T {
                            correction[r][t] += mr * sum[t];
                        }
                    }
                }
            }
            for r in 0..R {
                for t in 0..T {
                    out[r * 4 + t] = reduce(acc[r][t]) + correction[r][t];
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn decoded_tile<const R: usize, const T: usize>(
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe { decoded_tile_body::<R, T, false>(minimum, q, d, m, tokens, blocks, out) }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
    unsafe fn decoded_tile_vnni<const R: usize, const T: usize>(
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe { decoded_tile_body::<R, T, true>(minimum, q, d, m, tokens, blocks, out) }
    }

    #[allow(clippy::too_many_arguments)]
    /// `decoded_tile` for a tile of `rows` by `tokens` (at most 4 by 3).
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn decoded_tile_any(
        rows: usize,
        tokens: usize,
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        group: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        macro_rules! pick {
            ($tile:ident; $($r:literal, $t:literal);*) => {
                match (rows, tokens) {
                    $(($r, $t) => $tile::<$r, $t>(minimum, q, d, m, group, blocks, out),)*
                    _ => $tile::<1, 1>(minimum, q, d, m, group, blocks, out),
                }
            };
        }
        unsafe {
            if super::avxvnni_available() {
                pick!(decoded_tile_vnni; 4, 3; 4, 2; 4, 1; 3, 3; 3, 2; 3, 1; 2, 3; 2, 2; 2, 1; 1, 3; 1, 2)
            } else {
                pick!(decoded_tile; 4, 3; 4, 2; 4, 1; 3, 3; 3, 2; 3, 1; 2, 3; 2, 2; 2, 1; 1, 3; 1, 2)
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    fn pairs(weights: __m256i, activation: __m256i) -> __m256i {
        _mm256_madd_epi16(_mm256_maddubs_epi16(weights, activation), _mm256_set1_epi16(1))
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn load(bytes: &[u8]) -> __m256i {
        unsafe { _mm256_loadu_si256(bytes.as_ptr() as *const __m256i) }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn load_signed(values: &[i8]) -> __m256i {
        unsafe { _mm256_loadu_si256(values.as_ptr() as *const __m256i) }
    }

    /// IQ4_NL, MXFP4 and NVFP4: the 16 bytes of a 32-value group give 32 table entries through two byte
    /// shuffles; signed products go through maddubs with the sign moved onto the activation.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn table4(
        kind: crate::engine::gguf::GgmlType,
        table: &[i8; 16],
        weight: &[u8],
        activation: &Activation,
        groups: usize,
    ) -> f32 {
        unsafe {
            let lut = _mm_loadu_si128(table.as_ptr() as *const __m128i);
            let nibble = _mm_set1_epi8(0x0f);
            let ones = _mm256_set1_epi16(1);
            let split = kind == crate::engine::gguf::GgmlType::Nvfp4;
            let mut accumulator = _mm256_setzero_ps();
            for group in 0..groups {
                let (at, first, second) = super::table4_scales(kind, weight, group);
                let packed = _mm_loadu_si128(weight[at..].as_ptr() as *const __m128i);
                let low = _mm_shuffle_epi8(lut, _mm_and_si128(packed, nibble));
                let high = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(packed, 4), nibble));
                // NVFP4 orders each 16 as eight low nibbles then eight high ones; the others put all low nibbles first.
                let w = if split {
                    _mm256_set_m128i(_mm_unpackhi_epi64(low, high), _mm_unpacklo_epi64(low, high))
                } else {
                    _mm256_set_m128i(high, low)
                };
                let (values, scale, _) = activation.group(group);
                let x = load_signed(values);
                let products =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)), ones);
                let scales = _mm256_set_m128(_mm_set1_ps(second * scale), _mm_set1_ps(first * scale));
                accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), scales, accumulator);
            }
            reduce(accumulator)
        }
    }

    /// `table4` for up to eight tokens: each 32-value group's codes are looked up and their signs taken once, then
    /// multiplied with every token's bytes, so a prefill batch pays for the lookups once per row.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn table4_many(
        kind: crate::engine::gguf::GgmlType,
        table: &[i8; 16],
        weight: &[u8],
        activations: &[Activation],
        groups: usize,
        out: &mut [f32],
    ) {
        unsafe {
            let lut = _mm_loadu_si128(table.as_ptr() as *const __m128i);
            let nibble = _mm_set1_epi8(0x0f);
            let ones = _mm256_set1_epi16(1);
            let split = kind == crate::engine::gguf::GgmlType::Nvfp4;
            let count = activations.len().min(8);
            let mut accumulators = [_mm256_setzero_ps(); 8];
            for group in 0..groups {
                let (at, first, second) = super::table4_scales(kind, weight, group);
                let packed = _mm_loadu_si128(weight[at..].as_ptr() as *const __m128i);
                let low = _mm_shuffle_epi8(lut, _mm_and_si128(packed, nibble));
                let high = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(packed, 4), nibble));
                let w = if split {
                    _mm256_set_m128i(_mm_unpackhi_epi64(low, high), _mm_unpacklo_epi64(low, high))
                } else {
                    _mm256_set_m128i(high, low)
                };
                let magnitude = _mm256_sign_epi8(w, w);
                for (accumulator, activation) in accumulators.iter_mut().zip(&activations[..count]) {
                    let (values, scale, _) = activation.group(group);
                    let x = load_signed(values);
                    let products = _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(x, w)), ones);
                    let scales = _mm256_set_m128(_mm_set1_ps(second * scale), _mm_set1_ps(first * scale));
                    *accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), scales, *accumulator);
                }
            }
            for (slot, accumulator) in out.iter_mut().zip(&accumulators[..count]) {
                *slot = reduce(*accumulator);
            }
        }
    }

    /// The 8 six-bit scales and 8 six-bit minimums of a Q4_K/Q5_K block, unpacked with whole-word masks (the
    /// packing `scale_min_k4` reads one at a time).
    #[inline(always)]
    pub(super) fn unpack_k4(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
        let word =
            |i: usize| u32::from_le_bytes([scales[i * 4], scales[i * 4 + 1], scales[i * 4 + 2], scales[i * 4 + 3]]);
        let (w0, w1, w2) = (word(0), word(1), word(2));
        const LOW6: u32 = 0x3f3f_3f3f;
        const LOW4: u32 = 0x0f0f_0f0f;
        const LOW2: u32 = 0x0303_0303;
        let sc = [w0 & LOW6, (w2 & LOW4) | (((w0 >> 6) & LOW2) << 4)];
        let mn = [w1 & LOW6, ((w2 >> 4) & LOW4) | (((w1 >> 6) & LOW2) << 4)];
        let bytes = |pair: [u32; 2]| {
            let mut out = [0u8; 8];
            out[..4].copy_from_slice(&pair[0].to_le_bytes());
            out[4..].copy_from_slice(&pair[1].to_le_bytes());
            out
        };
        (bytes(sc), bytes(mn))
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn bytes_to_ps(bytes: &[u8; 8]) -> __m256 {
        unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr() as *const __m128i))) }
    }

    /// Q4_K and Q5_K against one activation. Per block the scales are unpacked into vectors, multiplied by the
    /// activation's group scales in one step, and each 32-value group's integer dot is scaled by its lane; the minimum
    /// correction is a vector too, so there is one horizontal sum per row instead of one per block.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn k_quant_fast(five: bool, weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let block_bytes = if five { 176 } else { 144 };
            debug_assert!(weight.len() >= blocks * block_bytes && activation.quantized.len() >= blocks * 256);
            let nibble = _mm256_set1_epi8(0x0f);
            let sixteen = _mm256_set1_epi8(16);
            let ones = _mm256_set1_epi16(1);
            let mut accumulator = _mm256_setzero_ps();
            let mut correction = _mm256_setzero_ps();
            let q = activation.quantized.as_ptr();
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * block_bytes);
                let delta = super::f16_to_f32(u16::from_le_bytes([*source, *source.add(1)]));
                let minimum = super::f16_to_f32(u16::from_le_bytes([*source.add(2), *source.add(3)]));
                let (sc, mn) = unpack_k4(&*(source.add(4) as *const [u8; 12]));
                let group_scales = _mm256_loadu_ps(activation.scales.as_ptr().add(block * 8));
                let group_sums = _mm256_loadu_ps(activation.sums.as_ptr().add(block * 8));
                // Same operation order as `k_quant_many`, so a verified batch matches single steps bit for bit.
                let lanes = _mm256_mul_ps(_mm256_mul_ps(bytes_to_ps(&sc), _mm256_set1_ps(delta)), group_scales);
                correction =
                    _mm256_fmadd_ps(_mm256_mul_ps(bytes_to_ps(&mn), _mm256_set1_ps(minimum)), group_sums, correction);
                let packed = source.add(if five { 48 } else { 16 });
                let flags =
                    if five { _mm256_loadu_si256(source.add(16) as *const __m256i) } else { _mm256_setzero_si256() };
                let values = q.add(block * 256);
                for pair in 0..4 {
                    let chunk = _mm256_loadu_si256(packed.add(pair * 32) as *const __m256i);
                    let mut low = _mm256_and_si256(chunk, nibble);
                    let mut high = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nibble);
                    if five {
                        let low_bit = _mm256_set1_epi8((1u8 << (pair * 2)) as i8);
                        let high_bit = _mm256_set1_epi8((1u8 << (pair * 2 + 1)) as i8);
                        low = _mm256_add_epi8(
                            low,
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(flags, low_bit), low_bit), sixteen),
                        );
                        high = _mm256_add_epi8(
                            high,
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(flags, high_bit), high_bit), sixteen),
                        );
                    }
                    let a_low = _mm256_loadu_si256(values.add(pair * 64) as *const __m256i);
                    let a_high = _mm256_loadu_si256(values.add(pair * 64 + 32) as *const __m256i);
                    let p_low = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(low, a_low), ones));
                    let p_high = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(high, a_high), ones));
                    let s_low = _mm256_permutevar8x32_ps(lanes, _mm256_set1_epi32((pair * 2) as i32));
                    let s_high = _mm256_permutevar8x32_ps(lanes, _mm256_set1_epi32((pair * 2 + 1) as i32));
                    accumulator = _mm256_fmadd_ps(p_low, s_low, accumulator);
                    accumulator = _mm256_fmadd_ps(p_high, s_high, accumulator);
                }
            }
            reduce(accumulator) - reduce(correction)
        }
    }

    /// Q4_K and Q5_K against up to eight activations: each block's nibbles are unpacked once and used for all of
    /// them, which is what makes a prefill batch cheaper per token than decoding.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn k_quant_many(five: bool, weight: &[u8], activations: &[Activation], blocks: usize, out: &mut [f32]) {
        unsafe {
            let count = activations.len().min(8).min(out.len());
            let block_bytes = if five { 176 } else { 144 };
            let nibble = _mm256_set1_epi8(0x0f);
            let sixteen = _mm256_set1_epi8(16);
            let ones = _mm256_set1_epi16(1);
            let mut accumulators = [_mm256_setzero_ps(); 8];
            let mut corrections = [_mm256_setzero_ps(); 8];
            let mut unpacked = [_mm256_setzero_si256(); 8];
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * block_bytes);
                let delta = super::f16_to_f32(u16::from_le_bytes([*source, *source.add(1)]));
                let minimum = super::f16_to_f32(u16::from_le_bytes([*source.add(2), *source.add(3)]));
                let (sc, mn) = unpack_k4(&*(source.add(4) as *const [u8; 12]));
                let scale_lanes = _mm256_mul_ps(bytes_to_ps(&sc), _mm256_set1_ps(delta));
                let min_lanes = _mm256_mul_ps(bytes_to_ps(&mn), _mm256_set1_ps(minimum));
                let packed = source.add(if five { 48 } else { 16 });
                let flags =
                    if five { _mm256_loadu_si256(source.add(16) as *const __m256i) } else { _mm256_setzero_si256() };
                for pair in 0..4 {
                    let chunk = _mm256_loadu_si256(packed.add(pair * 32) as *const __m256i);
                    let mut low = _mm256_and_si256(chunk, nibble);
                    let mut high = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nibble);
                    if five {
                        let low_bit = _mm256_set1_epi8((1u8 << (pair * 2)) as i8);
                        let high_bit = _mm256_set1_epi8((1u8 << (pair * 2 + 1)) as i8);
                        low = _mm256_add_epi8(
                            low,
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(flags, low_bit), low_bit), sixteen),
                        );
                        high = _mm256_add_epi8(
                            high,
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(flags, high_bit), high_bit), sixteen),
                        );
                    }
                    unpacked[pair * 2] = low;
                    unpacked[pair * 2 + 1] = high;
                }
                for k in 0..count {
                    let activation = &activations[k];
                    let lanes = _mm256_mul_ps(scale_lanes, _mm256_loadu_ps(activation.scales.as_ptr().add(block * 8)));
                    corrections[k] = _mm256_fmadd_ps(
                        min_lanes,
                        _mm256_loadu_ps(activation.sums.as_ptr().add(block * 8)),
                        corrections[k],
                    );
                    let values = activation.quantized.as_ptr().add(block * 256);
                    let mut accumulator = accumulators[k];
                    #[allow(clippy::needless_range_loop)]
                    for group in 0..8 {
                        let a = _mm256_loadu_si256(values.add(group * 32) as *const __m256i);
                        let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(unpacked[group], a), ones));
                        accumulator = _mm256_fmadd_ps(
                            p,
                            _mm256_permutevar8x32_ps(lanes, _mm256_set1_epi32(group as i32)),
                            accumulator,
                        );
                    }
                    accumulators[k] = accumulator;
                }
            }
            for k in 0..count {
                out[k] = reduce(accumulators[k]) - reduce(corrections[k]);
            }
        }
    }

    /// The four 32-value lanes of one Q6_K half block as unsigned 6-bit values.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn q6_lanes(source: *const u8, half: usize) -> [__m256i; 4] {
        unsafe {
            let nibble = _mm256_set1_epi8(0x0f);
            let two = _mm256_set1_epi8(0x03);
            let first = _mm256_loadu_si256(source.add(half * 64) as *const __m256i);
            let second = _mm256_loadu_si256(source.add(half * 64 + 32) as *const __m256i);
            let flags = _mm256_loadu_si256(source.add(128 + half * 32) as *const __m256i);
            let top = |shift: i32| match shift {
                0 => _mm256_slli_epi16(_mm256_and_si256(flags, two), 4),
                2 => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(flags, 2), two), 4),
                4 => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(flags, 4), two), 4),
                _ => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(flags, 6), two), 4),
            };
            [
                _mm256_or_si256(_mm256_and_si256(first, nibble), top(0)),
                _mm256_or_si256(_mm256_and_si256(second, nibble), top(2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(first, 4), nibble), top(4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(second, 4), nibble), top(6)),
            ]
        }
    }

    /// One Q6_K lane against 32 activation values: (q - 32) times a, with the lane's two 16-value scales applied in
    /// integers, as eight 32-bit sums.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn q6_lane_dot(q: __m256i, a: __m256i, first: i8, second: i8) -> __m256i {
        let products = _mm256_sub_epi16(_mm256_maddubs_epi16(q, a), _mm256_maddubs_epi16(_mm256_set1_epi8(32), a));
        _mm256_madd_epi16(products, _mm256_set_m128i(_mm_set1_epi16(second as i16), _mm_set1_epi16(first as i16)))
    }

    /// Q6_K against one activation; the offset of 32 and the sub-block scales stay in integers and each block adds
    /// into one vector accumulator.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn q6_k_fast(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            debug_assert!(weight.len() >= blocks * 210 && activation.quantized.len() >= blocks * 256);
            let mut accumulator = _mm256_setzero_ps();
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * 210);
                let delta = super::f16_to_f32(u16::from_le_bytes([*source.add(208), *source.add(209)]));
                let lanes =
                    _mm256_mul_ps(_mm256_loadu_ps(activation.scales.as_ptr().add(block * 8)), _mm256_set1_ps(delta));
                let scales = source.add(192) as *const i8;
                let values = activation.quantized.as_ptr().add(block * 256);
                for half in 0..2 {
                    let q = q6_lanes(source, half);
                    #[allow(clippy::needless_range_loop)]
                    for lane in 0..4 {
                        let group = half * 4 + lane;
                        let a = _mm256_loadu_si256(values.add(group * 32) as *const __m256i);
                        let sums = q6_lane_dot(q[lane], a, *scales.add(group * 2), *scales.add(group * 2 + 1));
                        accumulator = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(sums),
                            _mm256_permutevar8x32_ps(lanes, _mm256_set1_epi32(group as i32)),
                            accumulator,
                        );
                    }
                }
            }
            reduce(accumulator)
        }
    }

    /// Q6_K against up to eight activations, unpacking each half block once.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn q6_k_many(weight: &[u8], activations: &[Activation], blocks: usize, out: &mut [f32]) {
        unsafe {
            let count = activations.len().min(8).min(out.len());
            let mut accumulators = [_mm256_setzero_ps(); 8];
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * 210);
                let delta = super::f16_to_f32(u16::from_le_bytes([*source.add(208), *source.add(209)]));
                let scales = source.add(192) as *const i8;
                let unpacked = [q6_lanes(source, 0), q6_lanes(source, 1)];
                for k in 0..count {
                    let activation = &activations[k];
                    let lanes = _mm256_mul_ps(
                        _mm256_loadu_ps(activation.scales.as_ptr().add(block * 8)),
                        _mm256_set1_ps(delta),
                    );
                    let values = activation.quantized.as_ptr().add(block * 256);
                    let mut accumulator = accumulators[k];
                    for group in 0..8 {
                        let a = _mm256_loadu_si256(values.add(group * 32) as *const __m256i);
                        let sums = q6_lane_dot(
                            unpacked[group / 4][group % 4],
                            a,
                            *scales.add(group * 2),
                            *scales.add(group * 2 + 1),
                        );
                        accumulator = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(sums),
                            _mm256_permutevar8x32_ps(lanes, _mm256_set1_epi32(group as i32)),
                            accumulator,
                        );
                    }
                    accumulators[k] = accumulator;
                }
            }
            for k in 0..count {
                out[k] = reduce(accumulators[k]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    fn split(first: f32, second: f32) -> __m256 {
        _mm256_setr_ps(first, first, first, first, second, second, second, second)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn q2_k(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let pair_mask = _mm256_set1_epi8(0x03);
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 84..(block + 1) * 84];
                let delta = read_f16(source, 80);
                let minimum = read_f16(source, 82);
                let mut accumulator = _mm256_setzero_ps();
                let mut correction = 0.0f32;
                for half in 0..2 {
                    let packed = load(&source[16 + half * 32..]);
                    for shift in 0..4 {
                        let group = block * 8 + half * 4 + shift;
                        let quantized =
                            _mm256_and_si256(_mm256_srl_epi16(packed, _mm_cvtsi32_si128(shift as i32 * 2)), pair_mask);
                        let (values, scale, _) = activation.group(group);
                        let (low_sum, high_sum) = activation.halves(group);
                        let (first, second) = (source[half * 8 + shift * 2], source[half * 8 + shift * 2 + 1]);
                        let products = _mm256_cvtepi32_ps(pairs(quantized, load_signed(values)));
                        accumulator = _mm256_fmadd_ps(
                            products,
                            split(delta * scale * (first & 15) as f32, delta * scale * (second & 15) as f32),
                            accumulator,
                        );
                        correction +=
                            minimum * scale * ((first >> 4) as i32 * low_sum + (second >> 4) as i32 * high_sum) as f32;
                    }
                }
                sum += reduce(accumulator) - correction;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn q3_k(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let pair_mask = _mm256_set1_epi8(0x03);
            let four = _mm256_set1_epi8(4);
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 110..(block + 1) * 110];
                let delta = read_f16(source, 108);
                let scales = super::super::lowbit::q3k_scales(&source[96..108]);
                let flags = load(source);
                let mut accumulator = _mm256_setzero_ps();
                let mut correction = 0.0f32;
                for half in 0..2 {
                    let packed = load(&source[32 + half * 32..]);
                    for shift in 0..4 {
                        let group = block * 8 + half * 4 + shift;
                        let bit = _mm256_set1_epi8((1u8 << (half * 4 + shift)) as i8);
                        let set = _mm256_cmpeq_epi8(_mm256_and_si256(flags, bit), bit);
                        let low =
                            _mm256_and_si256(_mm256_srl_epi16(packed, _mm_cvtsi32_si128(shift as i32 * 2)), pair_mask);
                        let quantized = _mm256_or_si256(low, _mm256_and_si256(set, four));
                        let (values, scale, _) = activation.group(group);
                        let (low_sum, high_sum) = activation.halves(group);
                        let at = half * 8 + shift * 2;
                        let first = (scales[at] as i32 - 32) as f32 * delta * scale;
                        let second = (scales[at + 1] as i32 - 32) as f32 * delta * scale;
                        let products = _mm256_cvtepi32_ps(pairs(quantized, load_signed(values)));
                        accumulator = _mm256_fmadd_ps(products, split(first, second), accumulator);
                        correction += 4.0 * (first * low_sum as f32 + second * high_sum as f32);
                    }
                }
                sum += reduce(accumulator) - correction;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn q8_0(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let mut accumulator = _mm256_setzero_ps();
            for block in 0..blocks {
                let source = &weight[block * 34..block * 34 + 34];
                let quantized = load(&source[2..34]);
                let (values, scale, _) = activation.group(block);
                let vector = load_signed(values);
                let magnitude = _mm256_sign_epi8(quantized, quantized);
                let signed = _mm256_sign_epi8(vector, quantized);
                accumulator = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(pairs(magnitude, signed)),
                    _mm256_set1_ps(read_f16(source, 0) * scale),
                    accumulator,
                );
            }
            reduce(accumulator)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn q4_0(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let nibble = _mm_set1_epi8(0x0f);
            let mut accumulator = _mm256_setzero_ps();
            let mut correction = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 18..block * 18 + 18];
                let packed = _mm_loadu_si128(source[2..].as_ptr() as *const __m128i);
                let low = _mm_and_si128(packed, nibble);
                let upper = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble);
                let quantized = _mm256_set_m128i(upper, low);
                let (values, scale, _) = activation.group(block);
                let (low_sum, high_sum) = activation.halves(block);
                let delta = read_f16(source, 0);
                accumulator = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(pairs(quantized, load_signed(values))),
                    _mm256_set1_ps(delta * scale),
                    accumulator,
                );
                correction += 8.0 * delta * scale * (low_sum + high_sum) as f32;
            }
            reduce(accumulator) - correction
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    fn high_bits(bits: u32) -> __m256i {
        let spread = _mm256_shuffle_epi8(
            _mm256_set1_epi32(bits as i32),
            _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0),
        );
        let marked = _mm256_or_si256(spread, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe_u64 as i64));
        _mm256_and_si256(_mm256_cmpeq_epi8(marked, _mm256_set1_epi64x(-1)), _mm256_set1_epi8(16))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn legacy(kind: super::GgmlType, weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        use super::GgmlType;
        unsafe {
            let nibble = _mm_set1_epi8(0x0f);
            let block_bytes = kind.block_bytes() as usize;
            let (packed_at, high_at, offset) = match kind {
                GgmlType::Q4_1 => (4, None, 0.0f32),
                GgmlType::Q5_0 => (6, Some(2), -16.0f32),
                _ => (8, Some(4), 0.0f32),
            };
            let with_minimum = matches!(kind, GgmlType::Q4_1 | GgmlType::Q5_1);
            let mut accumulator = _mm256_setzero_ps();
            let mut correction = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let packed = _mm_loadu_si128(source[packed_at..].as_ptr() as *const __m128i);
                let low = _mm_and_si128(packed, nibble);
                let upper = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble);
                let mut quantized = _mm256_set_m128i(upper, low);
                if let Some(at) = high_at {
                    let bits = u32::from_le_bytes([source[at], source[at + 1], source[at + 2], source[at + 3]]);
                    quantized = _mm256_or_si256(quantized, high_bits(bits));
                }
                let (values, scale, total) = activation.group(block);
                let delta = read_f16(source, 0);
                accumulator = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(pairs(quantized, load_signed(values))),
                    _mm256_set1_ps(delta * scale),
                    accumulator,
                );
                if offset != 0.0 {
                    let (low_sum, high_sum) = activation.halves(block);
                    correction -= offset * delta * scale * (low_sum + high_sum) as f32;
                }
                if with_minimum {
                    correction -= read_f16(source, 2) * total;
                }
            }
            reduce(accumulator) - correction
        }
    }
}

/// WebAssembly SIMD kernels for the browser build (Chrome, Edge, Firefox, Safari 16.4 and later): bytes are widened
/// to 16 bits and multiplied pairwise into 32-bit sums with `i32x4.dot_i16x8`, sixteen values per step.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::{Activation, read_f16};
    use std::arch::wasm32::*;

    /// The dot product of 16 unsigned weight bytes with 16 signed activation bytes.
    #[inline(always)]
    fn dot16(weights: v128, activation: v128) -> v128 {
        let low = i32x4_dot_i16x8(u16x8_extend_low_u8x16(weights), i16x8_extend_low_i8x16(activation));
        let high = i32x4_dot_i16x8(u16x8_extend_high_u8x16(weights), i16x8_extend_high_i8x16(activation));
        i32x4_add(low, high)
    }

    /// The same with signed weight bytes (Q8_0).
    #[inline(always)]
    fn dot16_signed(weights: v128, activation: v128) -> v128 {
        let low = i32x4_dot_i16x8(i16x8_extend_low_i8x16(weights), i16x8_extend_low_i8x16(activation));
        let high = i32x4_dot_i16x8(i16x8_extend_high_i8x16(weights), i16x8_extend_high_i8x16(activation));
        i32x4_add(low, high)
    }

    #[inline(always)]
    fn total(sums: v128) -> i32 {
        i32x4_extract_lane::<0>(sums)
            + i32x4_extract_lane::<1>(sums)
            + i32x4_extract_lane::<2>(sums)
            + i32x4_extract_lane::<3>(sums)
    }

    #[inline(always)]
    unsafe fn load(pointer: *const u8) -> v128 {
        unsafe { v128_load(pointer as *const v128) }
    }

    pub unsafe fn k_quant(five: bool, weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let block_bytes = if five { 176 } else { 144 };
            let nibble = u8x16_splat(0x0f);
            let sixteen = u8x16_splat(16);
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * block_bytes);
                let delta = read_f16(weight, block * block_bytes);
                let minimum = read_f16(weight, block * block_bytes + 2);
                let (sc, mn) = super::unpack_k4(&*(source.add(4) as *const [u8; 12]));
                let packed = source.add(if five { 48 } else { 16 });
                let flags = [load(source.add(16)), load(source.add(32))];
                for pair in 0..4 {
                    let mut dots = [0i32; 2];
                    for half in 0..2 {
                        let chunk = load(packed.add(pair * 32 + half * 16));
                        let mut w_low = v128_and(chunk, nibble);
                        let mut w_high = u8x16_shr(chunk, 4);
                        if five {
                            let low_bit = u8x16_splat(1 << (pair * 2));
                            let high_bit = u8x16_splat(1 << (pair * 2 + 1));
                            w_low =
                                v128_or(w_low, v128_and(u8x16_eq(v128_and(flags[half], low_bit), low_bit), sixteen));
                            w_high =
                                v128_or(w_high, v128_and(u8x16_eq(v128_and(flags[half], high_bit), high_bit), sixteen));
                        }
                        let values =
                            activation.quantized.as_ptr().add(block * 256 + pair * 64 + half * 16) as *const u8;
                        dots[0] += total(dot16(w_low, load(values)));
                        dots[1] += total(dot16(w_high, load(values.add(32))));
                    }
                    for (side, dot) in dots.iter().enumerate() {
                        let group = block * 8 + pair * 2 + side;
                        sum += delta * sc[pair * 2 + side] as f32 * activation.scales[group] * *dot as f32
                            - minimum * mn[pair * 2 + side] as f32 * activation.sums[group];
                    }
                }
            }
            sum
        }
    }

    pub unsafe fn q6_k(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let nibble = u8x16_splat(0x0f);
            let two = u8x16_splat(0x03);
            let ones = u8x16_splat(1);
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * 210);
                let delta = read_f16(weight, block * 210 + 208);
                let scales = source.add(192) as *const i8;
                for half in 0..2 {
                    for quarter in 0..2 {
                        // Sixteen values of each of the four lanes of this half block.
                        let first = load(source.add(half * 64 + quarter * 16));
                        let second = load(source.add(half * 64 + 32 + quarter * 16));
                        let bits = load(source.add(128 + half * 32 + quarter * 16));
                        let lanes = [
                            v128_or(v128_and(first, nibble), u8x16_shl(v128_and(bits, two), 4)),
                            v128_or(v128_and(second, nibble), u8x16_shl(v128_and(u8x16_shr(bits, 2), two), 4)),
                            v128_or(u8x16_shr(first, 4), u8x16_shl(v128_and(u8x16_shr(bits, 4), two), 4)),
                            v128_or(u8x16_shr(second, 4), u8x16_shl(u8x16_shr(bits, 6), 4)),
                        ];
                        for (lane, q) in lanes.iter().enumerate() {
                            let group = block * 8 + half * 4 + lane;
                            let a = load(activation.quantized.as_ptr().add(group * 32 + quarter * 16) as *const u8);
                            // (q - 32) * a = q * a - 32 * a
                            let dot = total(dot16(*q, a)) - 32 * total(dot16(ones, a));
                            let scale = *scales.add(half * 8 + lane * 2 + quarter) as f32;
                            sum += delta * scale * activation.scales[group] * dot as f32;
                        }
                    }
                }
            }
            sum
        }
    }

    pub unsafe fn q8_0(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * 34);
                let values = activation.quantized.as_ptr().add(block * 32) as *const u8;
                let dot = total(i32x4_add(
                    dot16_signed(load(source.add(2)), load(values)),
                    dot16_signed(load(source.add(18)), load(values.add(16))),
                ));
                sum += read_f16(weight, block * 34) * activation.scales[block] * dot as f32;
            }
            sum
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub fn vnni512_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::env::var_os("CASCADE_NO_AVX512").is_none()
            && !super::machdep::generic()
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    })
}

/// AVX-512 kernels for the K-quants (Intel Ice Lake and later, AMD Zen 4 and later). A 512-bit register holds a whole
/// Q4_K pair (two 32-value groups); products are summed and scaled in integers over the whole block (activations in
/// llama.cpp's Q8_K layout, one scale per 256), so there is one conversion to float per block.
#[cfg(target_arch = "x86_64")]
mod simd512 {
    use super::Activation;
    use std::arch::x86_64::*;

    /// Activations of a prompt batch packed once per projection for `decoded_tile`: for each pair of tokens and each
    /// block, the two tokens' bytes in one 512-bit register, minus 128 times each four-byte group of them (where
    /// `dpbusd` starts), and their scales spread over the two halves. Every strip of rows then only loads them.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn pack(tokens: &[Activation], blocks: usize) -> Vec<__m512i> {
        unsafe {
            let bias = _mm512_set1_epi8(-128);
            let pairs = tokens.len().div_ceil(2);
            let mut packed = Vec::with_capacity(pairs * blocks * 3);
            for p in 0..pairs {
                for block in 0..blocks {
                    let mut halves = [_mm256_setzero_si256(); 2];
                    let mut scales = [0.0f32; 2];
                    for h in 0..2 {
                        if let Some(token) = tokens.get(2 * p + h) {
                            let (values, s, _) = token.group(block);
                            halves[h] = _mm256_loadu_si256(values.as_ptr() as *const __m256i);
                            scales[h] = s;
                        }
                    }
                    let x = _mm512_inserti64x4(_mm512_castsi256_si512(halves[0]), halves[1], 1);
                    packed.push(x);
                    packed.push(_mm512_sub_epi32(
                        _mm512_setzero_si512(),
                        _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, x),
                    ));
                    packed.push(_mm512_castps_si512(_mm512_castpd_ps(_mm512_insertf64x4(
                        _mm512_castpd256_pd512(_mm256_castps_pd(_mm256_set1_ps(scales[0]))),
                        _mm256_castps_pd(_mm256_set1_ps(scales[1])),
                        1,
                    ))));
                }
            }
            packed
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// A tile of decoded legacy rows times up to eight packed tokens with AVX-512 VNNI (Intel since Ice Lake, AMD
    /// since Zen 4). The weight bytes are shifted by 128 to be unsigned and `dpbusd` starts from minus 128 times the
    /// activation groups, so its sums are exactly the signed products the AVX2 kernel forms; every lane then takes the
    /// AVX2 kernel's float steps and each half is summed with its `reduce`. Results equal `simd::decoded_tile` and
    /// `simd::legacy_tile` bit for bit.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn decoded_tile<const R: usize, const P: usize>(
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        packed: &[__m512i],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 32],
    ) {
        unsafe {
            let bias = _mm512_set1_epi8(-128);
            let mut acc = [[_mm512_setzero_ps(); P]; R];
            let mut correction = [[0.0f32; 8]; R];
            let count = tokens.len();
            for block in 0..blocks {
                for r in 0..R {
                    let w = _mm256_loadu_si256(q.as_ptr().add((r * blocks + block) * 32) as *const __m256i);
                    let unsigned = _mm512_xor_si512(_mm512_broadcast_i64x4(w), bias);
                    let dr = _mm512_set1_ps(*d.get_unchecked(r * blocks + block));
                    #[allow(clippy::needless_range_loop)]
                    for p in 0..P {
                        let at = (p * blocks + block) * 3;
                        let products =
                            _mm512_dpbusd_epi32(*packed.get_unchecked(at + 1), unsigned, *packed.get_unchecked(at));
                        let scale = _mm512_mul_ps(dr, _mm512_castsi512_ps(*packed.get_unchecked(at + 2)));
                        acc[r][p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(products), scale, acc[r][p]);
                    }
                    if minimum {
                        let mr = *m.get_unchecked(r * blocks + block);
                        for t in 0..count.min(2 * P) {
                            correction[r][t] += mr * tokens[t].group(block).2;
                        }
                    }
                }
            }
            for r in 0..R {
                for p in 0..P {
                    let low = _mm512_castps512_ps256(acc[r][p]);
                    let high = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc[r][p]), 1));
                    out[r * 8 + 2 * p] = super::simd::reduce(low) + correction[r][2 * p];
                    out[r * 8 + 2 * p + 1] = super::simd::reduce(high) + correction[r][2 * p + 1];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// `decoded_tile` for a tile of `rows` (at most 4) by `tokens` (at most 8, starting at pair `first_pair` of
    /// `packed`), results at `out[row * 8 + token]`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn decoded_tile_any(
        rows: usize,
        tokens: &[Activation],
        first_pair: usize,
        packed: &[__m512i],
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        blocks: usize,
        out: &mut [f32; 32],
    ) {
        let packed = &packed[first_pair * blocks * 3..];
        macro_rules! pick {
            ($($r:literal, $p:literal);*) => {
                match (rows, tokens.len().div_ceil(2)) {
                    $(($r, $p) => decoded_tile::<$r, $p>(minimum, q, d, m, packed, tokens, blocks, out),)*
                    _ => decoded_tile::<1, 1>(minimum, q, d, m, packed, tokens, blocks, out),
                }
            };
        }
        unsafe { pick!(4, 4; 4, 3; 4, 2; 4, 1; 3, 4; 3, 3; 3, 2; 3, 1; 2, 4; 2, 3; 2, 2; 2, 1; 1, 4; 1, 3; 1, 2) }
    }

    /// The 64 four-bit values of one Q4_K pair (low nibbles, then high nibbles), plus Q5_K's fifth bits.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn q4_pair(packed: *const u8, flags: __m256i, pair: usize, five: bool) -> __m512i {
        unsafe {
            let chunk = _mm256_loadu_si256(packed.add(pair * 32) as *const __m256i);
            let nibble = _mm256_set1_epi8(0x0f);
            let mut low = _mm256_and_si256(chunk, nibble);
            let mut high = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nibble);
            if five {
                let sixteen = _mm256_set1_epi8(16);
                let low_bit = _mm256_set1_epi8((1u8 << (pair * 2)) as i8);
                let high_bit = _mm256_set1_epi8((1u8 << (pair * 2 + 1)) as i8);
                low = _mm256_add_epi8(
                    low,
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(flags, low_bit), low_bit), sixteen),
                );
                high = _mm256_add_epi8(
                    high,
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(flags, high_bit), high_bit), sixteen),
                );
            }
            _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn k_quant_many(five: bool, weight: &[u8], activations: &[Activation], blocks: usize, out: &mut [f32]) {
        unsafe {
            let count = activations.len().min(8).min(out.len());
            let block_bytes = if five { 176 } else { 144 };
            let mut accumulators = [_mm512_setzero_ps(); 8];
            let mut corrections = [_mm256_setzero_ps(); 8];
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * block_bytes);
                let delta = super::f16_to_f32(u16::from_le_bytes([*source, *source.add(1)]));
                let minimum = super::f16_to_f32(u16::from_le_bytes([*source.add(2), *source.add(3)]));
                let (sc, mn) = super::simd::unpack_k4(&*(source.add(4) as *const [u8; 12]));
                // 16-bit scales: the low 256 bits of a pair hold group 2j, the high 256 bits group 2j + 1.
                let group_scales: [__m512i; 4] = std::array::from_fn(|pair| {
                    _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_set1_epi16(sc[pair * 2] as i16)),
                        _mm256_set1_epi16(sc[pair * 2 + 1] as i16),
                        1,
                    )
                });
                let mins = _mm256_cvtepu8_epi32(_mm_loadl_epi64(mn.as_ptr() as *const __m128i));
                let packed = source.add(if five { 48 } else { 16 });
                let flags =
                    if five { _mm256_loadu_si256(source.add(16) as *const __m256i) } else { _mm256_setzero_si256() };
                let weights: [__m512i; 4] = std::array::from_fn(|pair| q4_pair(packed, flags, pair, five));
                for k in 0..count {
                    let activation = &activations[k];
                    let scale = *activation.k_scales.get_unchecked(block);
                    let values = activation.k_values.as_ptr().add(block * 256);
                    // Integer sums of every group times its six-bit scale, over the whole block, then one float step.
                    let mut total = _mm512_setzero_si512();
                    for pair in 0..4 {
                        let a = _mm512_loadu_si512(values.add(pair * 64) as *const _);
                        // Pairs of products fit 16 bits (15 * 127 * 2); the scale multiply then sums pairs into 32 bits.
                        let products = _mm512_maddubs_epi16(weights[pair], a);
                        total = _mm512_add_epi32(total, _mm512_madd_epi16(products, group_scales[pair]));
                    }
                    accumulators[k] =
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(delta * scale), accumulators[k]);
                    let group_sums = _mm256_loadu_si256(activation.k_sums.as_ptr().add(block * 8) as *const __m256i);
                    corrections[k] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_mullo_epi32(mins, group_sums)),
                        _mm256_set1_ps(minimum * scale),
                        corrections[k],
                    );
                }
            }
            for k in 0..count {
                out[k] = _mm512_reduce_add_ps(accumulators[k]) - super::simd::reduce(corrections[k]);
            }
        }
    }

    /// The four 32-value lanes of a Q6_K half block, joined in twos (groups 0+1 and 2+3) for 512-bit registers.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn q6_pairs(source: *const u8, half: usize) -> [__m512i; 2] {
        unsafe {
            let q = super::simd::q6_lanes(source, half);
            [
                _mm512_inserti64x4(_mm512_castsi256_si512(q[0]), q[1], 1),
                _mm512_inserti64x4(_mm512_castsi256_si512(q[2]), q[3], 1),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn q6_k_many(weight: &[u8], activations: &[Activation], blocks: usize, out: &mut [f32]) {
        unsafe {
            let count = activations.len().min(8).min(out.len());
            let mut accumulators = [_mm512_setzero_ps(); 8];
            let thirty_two = _mm512_set1_epi8(32);
            for block in 0..blocks {
                let source = weight.as_ptr().add(block * 210);
                let delta = super::f16_to_f32(u16::from_le_bytes([*source.add(208), *source.add(209)]));
                let scales = source.add(192) as *const i8;
                // Each 16-value sub-block's scale, repeated over its four 32-bit lanes.
                let sub: [__m512i; 4] = std::array::from_fn(|pair| {
                    let s = |i: usize| _mm_set1_epi16(*scales.add(pair * 4 + i) as i16);
                    let low = _mm256_inserti128_si256(_mm256_castsi128_si256(s(0)), s(1), 1);
                    let high = _mm256_inserti128_si256(_mm256_castsi128_si256(s(2)), s(3), 1);
                    _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1)
                });
                let halves = [q6_pairs(source, 0), q6_pairs(source, 1)];
                for k in 0..count {
                    let activation = &activations[k];
                    let scale = *activation.k_scales.get_unchecked(block);
                    let values = activation.k_values.as_ptr().add(block * 256);
                    let mut total = _mm512_setzero_si512();
                    for pair in 0..4 {
                        let a = _mm512_loadu_si512(values.add(pair * 64) as *const _);
                        // (q - 32) * a, as q * a minus 32 * a, then each sub-block's integer scale.
                        let raw = _mm512_sub_epi16(
                            _mm512_maddubs_epi16(halves[pair / 2][pair % 2], a),
                            _mm512_maddubs_epi16(thirty_two, a),
                        );
                        total = _mm512_add_epi32(total, _mm512_madd_epi16(raw, sub[pair]));
                    }
                    accumulators[k] =
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(delta * scale), accumulators[k]);
                }
            }
            for k in 0..count {
                out[k] = _mm512_reduce_add_ps(accumulators[k]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub fn dotprod_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| !super::machdep::generic() && std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Activation, read_f16, scale_min_k4};
    use std::arch::aarch64::*;

    /// The SDOT instruction through stable inline assembly; the `vdotq_s32` intrinsic is still unstable.
    #[inline]
    #[target_feature(enable = "neon", enable = "dotprod")]
    fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        unsafe {
            std::arch::asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack))
        };
        acc
    }

    /// Quantizes floats (a multiple of 32) to signed bytes: clamp, then `vcvtaq`, which rounds half away from zero
    /// as `f32::round` does, so the bytes match the scalar code.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn quantize_bytes(x: &[f32], inverse: f32, out: &mut [i8]) {
        unsafe {
            let (low, high) = (vdupq_n_f32(-127.0), vdupq_n_f32(127.0));
            for (chunk, target) in x.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
                let q: [int32x4_t; 4] = std::array::from_fn(|i| {
                    vcvtaq_s32_f32(vminq_f32(
                        vmaxq_f32(vmulq_n_f32(vld1q_f32(chunk.as_ptr().add(i * 4)), inverse), low),
                        high,
                    ))
                });
                let half_low = vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]));
                let half_high = vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3]));
                vst1q_s8(target.as_mut_ptr(), vcombine_s8(vqmovn_s16(half_low), vqmovn_s16(half_high)));
            }
        }
    }

    /// The largest magnitude of `x`, skipping NaN as `f32::max` does.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn peak(x: &[f32]) -> f32 {
        unsafe {
            let mut best = vdupq_n_f32(0.0);
            for chunk in x.chunks_exact(4) {
                best = vmaxnmq_f32(best, vabsq_f32(vld1q_f32(chunk.as_ptr())));
            }
            vmaxnmvq_f32(best)
        }
    }

    /// The per-32 activation quantization of `Activation::fill` on Arm (see the x86 `fill_groups`).
    #[target_feature(enable = "neon")]
    pub unsafe fn fill_groups(
        x: &[f32],
        quantized: &mut [i8],
        scales: &mut [f32],
        sums: &mut [f32],
        half_sums: &mut [i32],
    ) {
        unsafe {
            for (group, chunk) in x.chunks_exact(32).enumerate() {
                let scale = peak(chunk) / 127.0;
                let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                scales[group] = scale;
                let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(chunk.as_ptr().add(i * 4)));
                let total = vaddq_f32(
                    vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3])),
                    vaddq_f32(vaddq_f32(v[4], v[5]), vaddq_f32(v[6], v[7])),
                );
                sums[group] = vaddvq_f32(total);
                let target = &mut quantized[group * 32..group * 32 + 32];
                quantize_bytes(chunk, inverse, target);
                half_sums[group * 2] = vaddlvq_s8(vld1q_s8(target.as_ptr())) as i32;
                half_sums[group * 2 + 1] = vaddlvq_s8(vld1q_s8(target.as_ptr().add(16))) as i32;
            }
        }
    }

    /// The Q8_K quantization of `Activation::fill` on Arm, the same numbers as the scalar loop.
    #[target_feature(enable = "neon")]
    pub unsafe fn fill_k(x: &[f32], values: &mut [i8], scales: &mut Vec<f32>, sums: &mut Vec<i32>) {
        unsafe {
            for (block, chunk) in x.chunks_exact(256).enumerate() {
                let scale = peak(chunk) / 127.0;
                let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                scales.push(scale);
                let target = &mut values[block * 256..(block + 1) * 256];
                quantize_bytes(chunk, inverse, target);
                for group in target.chunks_exact(32) {
                    sums.push(
                        vaddlvq_s8(vld1q_s8(group.as_ptr())) as i32
                            + vaddlvq_s8(vld1q_s8(group.as_ptr().add(16))) as i32,
                    );
                }
            }
        }
    }

    /// A tile of legacy-format rows times tokens on Arm (see `legacy_tiles` and the x86 `legacy_tile`): four float
    /// lanes per pair, two SDOTs per block and pair, one fused multiply-add, one across-lane sum at the end.
    #[target_feature(enable = "neon", enable = "dotprod")]
    unsafe fn legacy_tile<const R: usize, const T: usize>(
        kind: super::GgmlType,
        rows: &[&[u8]; 4],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        let block_bytes = kind.block_bytes() as usize;
        let minimum = matches!(kind, super::GgmlType::Q4_1 | super::GgmlType::Q5_1);
        let q8 = kind == super::GgmlType::Q8_0;
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); T]; R];
            let mut correction = [[0.0f32; T]; R];
            for block in 0..blocks {
                let mut x = [(vdupq_n_s8(0), vdupq_n_s8(0)); T];
                let mut scale = [0.0f32; T];
                let mut sum = [0.0f32; T];
                for t in 0..T {
                    let (values, s, total) = tokens[t].group(block);
                    x[t] = (vld1q_s8(values.as_ptr()), vld1q_s8(values.as_ptr().add(16)));
                    scale[t] = s;
                    sum[t] = total;
                }
                for r in 0..R {
                    let b = rows[r].get_unchecked(block * block_bytes..(block + 1) * block_bytes);
                    let d = read_f16(b, 0);
                    let (low, upper) = if q8 {
                        (vld1q_s8(b.as_ptr().add(2) as *const i8), vld1q_s8(b.as_ptr().add(18) as *const i8))
                    } else {
                        legacy_bytes(kind, b)
                    };
                    for t in 0..T {
                        let products = sdot(sdot(vdupq_n_s32(0), low, x[t].0), upper, x[t].1);
                        acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(products), vdupq_n_f32(d * scale[t]));
                    }
                    if minimum {
                        let m = read_f16(b, 2);
                        for t in 0..T {
                            correction[r][t] += m * sum[t];
                        }
                    }
                }
            }
            for r in 0..R {
                for t in 0..T {
                    out[r * 4 + t] = vaddvq_f32(acc[r][t]) + correction[r][t];
                }
            }
        }
    }

    /// `legacy_tile` for a tile of `rows` by `tokens` (at most 4 by 4).
    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn legacy_tile_any(
        rows: usize,
        tokens: usize,
        kind: super::GgmlType,
        weights: &[&[u8]; 4],
        group: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        macro_rules! pick {
            ($($r:literal, $t:literal);*) => {
                match (rows, tokens) {
                    $(($r, $t) => legacy_tile::<$r, $t>(kind, weights, group, blocks, out),)*
                    _ => legacy_tile::<1, 1>(kind, weights, group, blocks, out),
                }
            };
        }
        unsafe { pick!(4, 4; 4, 3; 4, 2; 4, 1; 3, 4; 3, 3; 3, 2; 3, 1; 2, 4; 2, 3; 2, 2; 2, 1; 1, 4; 1, 3; 1, 2) }
    }

    /// Splits a strip of legacy rows into signed bytes once (see the x86 `decode_strip`).
    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn decode_strip(
        kind: super::GgmlType,
        rows: &[&[u8]; 4],
        count: usize,
        blocks: usize,
        q: &mut [i8],
        d: &mut [f32],
        m: &mut [f32],
    ) {
        let block_bytes = kind.block_bytes() as usize;
        let minimum = matches!(kind, super::GgmlType::Q4_1 | super::GgmlType::Q5_1);
        unsafe {
            for r in 0..count {
                for block in 0..blocks {
                    let b = rows[r].get_unchecked(block * block_bytes..(block + 1) * block_bytes);
                    let at = (r * blocks + block) * 32;
                    let (low, upper) = if kind == super::GgmlType::Q8_0 {
                        (vld1q_s8(b.as_ptr().add(2) as *const i8), vld1q_s8(b.as_ptr().add(18) as *const i8))
                    } else {
                        legacy_bytes(kind, b)
                    };
                    vst1q_s8(q.as_mut_ptr().add(at), low);
                    vst1q_s8(q.as_mut_ptr().add(at + 16), upper);
                    d[r * blocks + block] = read_f16(b, 0);
                    m[r * blocks + block] = if minimum { read_f16(b, 2) } else { 0.0 };
                }
            }
        }
    }

    /// `legacy_tile` over a decoded strip, with identical steps per pair.
    #[target_feature(enable = "neon", enable = "dotprod")]
    unsafe fn decoded_tile<const R: usize, const T: usize>(
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        tokens: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); T]; R];
            let mut correction = [[0.0f32; T]; R];
            for block in 0..blocks {
                let mut x = [(vdupq_n_s8(0), vdupq_n_s8(0)); T];
                let mut scale = [0.0f32; T];
                let mut sum = [0.0f32; T];
                for t in 0..T {
                    let (values, s, total) = tokens[t].group(block);
                    x[t] = (vld1q_s8(values.as_ptr()), vld1q_s8(values.as_ptr().add(16)));
                    scale[t] = s;
                    sum[t] = total;
                }
                for r in 0..R {
                    let at = (r * blocks + block) * 32;
                    let (low, upper) = (vld1q_s8(q.as_ptr().add(at)), vld1q_s8(q.as_ptr().add(at + 16)));
                    let dr = *d.get_unchecked(r * blocks + block);
                    for t in 0..T {
                        let products = sdot(sdot(vdupq_n_s32(0), low, x[t].0), upper, x[t].1);
                        acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(products), vdupq_n_f32(dr * scale[t]));
                    }
                    if minimum {
                        let mr = *m.get_unchecked(r * blocks + block);
                        for t in 0..T {
                            correction[r][t] += mr * sum[t];
                        }
                    }
                }
            }
            for r in 0..R {
                for t in 0..T {
                    out[r * 4 + t] = vaddvq_f32(acc[r][t]) + correction[r][t];
                }
            }
        }
    }

    /// `decoded_tile` for a tile of `rows` by `tokens` (at most 4 by 4).
    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn decoded_tile_any(
        rows: usize,
        tokens: usize,
        minimum: bool,
        q: &[i8],
        d: &[f32],
        m: &[f32],
        group: &[Activation],
        blocks: usize,
        out: &mut [f32; 16],
    ) {
        macro_rules! pick {
            ($($r:literal, $t:literal);*) => {
                match (rows, tokens) {
                    $(($r, $t) => decoded_tile::<$r, $t>(minimum, q, d, m, group, blocks, out),)*
                    _ => decoded_tile::<1, 1>(minimum, q, d, m, group, blocks, out),
                }
            };
        }
        unsafe { pick!(4, 4; 4, 3; 4, 2; 4, 1; 3, 4; 3, 3; 3, 2; 3, 1; 2, 4; 2, 3; 2, 2; 2, 1; 1, 4; 1, 3; 1, 2) }
    }

    #[inline]
    #[target_feature(enable = "neon", enable = "dotprod")]
    unsafe fn dot16(weights: uint8x16_t, bias: i8, activation: *const i8) -> i32 {
        unsafe {
            let signed = vsubq_s8(vreinterpretq_s8_u8(weights), vdupq_n_s8(bias));
            vaddvq_s32(sdot(vdupq_n_s32(0), signed, vld1q_s8(activation)))
        }
    }

    /// IQ4_NL, MXFP4 and NVFP4 through a table lookup (TBL) and SDOT, 16 values per instruction.
    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn table4(
        kind: crate::engine::gguf::GgmlType,
        table: &[i8; 16],
        weight: &[u8],
        activation: &Activation,
        groups: usize,
    ) -> f32 {
        unsafe {
            let lut = vld1q_s8(table.as_ptr());
            let split = kind == crate::engine::gguf::GgmlType::Nvfp4;
            let mut sum = 0.0f32;
            for group in 0..groups {
                let (at, first, second) = super::table4_scales(kind, weight, group);
                let packed = vld1q_u8(weight[at..].as_ptr());
                let low = vqtbl1q_s8(lut, vandq_u8(packed, vdupq_n_u8(0x0f)));
                let high = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                let (a, b) = if split {
                    (
                        vcombine_s8(vget_low_s8(low), vget_low_s8(high)),
                        vcombine_s8(vget_high_s8(low), vget_high_s8(high)),
                    )
                } else {
                    (low, high)
                };
                let (values, scale, _) = activation.group(group);
                let lower = vaddvq_s32(sdot(vdupq_n_s32(0), a, vld1q_s8(values.as_ptr())));
                let upper = vaddvq_s32(sdot(vdupq_n_s32(0), b, vld1q_s8(values[16..].as_ptr())));
                sum += scale * (first * lower as f32 + second * upper as f32);
            }
            sum
        }
    }

    /// One legacy block (Q4_0, Q4_1, Q5_0, Q5_1) to 32 signed bytes: nibbles split with a mask and a shift, the fifth
    /// bits tested against a bit mask, the format's fixed offset subtracted. Same bytes as the scalar decoder.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn legacy_bytes(kind: super::GgmlType, b: &[u8]) -> (int8x16_t, int8x16_t) {
        use super::GgmlType;
        unsafe {
            let (packed_at, high_at, offset) = match kind {
                GgmlType::Q4_0 => (2, None, 8u8),
                GgmlType::Q4_1 => (4, None, 0u8),
                GgmlType::Q5_0 => (6, Some(2), 16u8),
                _ => (8, Some(4), 0u8),
            };
            let packed = vld1q_u8(b[packed_at..packed_at + 16].as_ptr());
            let mut low = vandq_u8(packed, vdupq_n_u8(0x0f));
            let mut upper = vshrq_n_u8(packed, 4);
            if let Some(at) = high_at {
                const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
                let mask = vld1q_u8(BITS.as_ptr());
                let sixteen = vdupq_n_u8(16);
                let spread = |first: u8, second: u8| {
                    vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(first), vdup_n_u8(second)), mask), sixteen)
                };
                low = vorrq_u8(low, spread(b[at], b[at + 1]));
                upper = vorrq_u8(upper, spread(b[at + 2], b[at + 3]));
            }
            let shift = vdupq_n_u8(offset);
            (vreinterpretq_s8_u8(vsubq_u8(low, shift)), vreinterpretq_s8_u8(vsubq_u8(upper, shift)))
        }
    }

    /// The 16 per-16-value integer sums of a decoded block with Q8_K activation bytes, one SDOT and one across-lane
    /// add per group.
    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn group_sums(q: &[i8; 256], a: &[i8]) -> [i32; 16] {
        unsafe {
            let mut sums = [0i32; 16];
            for (group, sum) in sums.iter_mut().enumerate() {
                let w = vld1q_s8(q.as_ptr().add(group * 16));
                let x = vld1q_s8(a.as_ptr().add(group * 16));
                *sum = vaddvq_s32(sdot(vdupq_n_s32(0), w, x));
            }
            sums
        }
    }

    #[inline]
    #[target_feature(enable = "neon", enable = "dotprod")]
    fn nibbles(packed: uint8x16_t, high: bool) -> uint8x16_t {
        if high { vshrq_n_u8(packed, 4) } else { vandq_u8(packed, vdupq_n_u8(0x0f)) }
    }

    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn k_quant(five: bool, weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let block_bytes = if five { 176 } else { 144 };
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * block_bytes..(block + 1) * block_bytes];
                let delta = read_f16(source, 0);
                let minimum = read_f16(source, 2);
                let scales = &source[4..16];
                let packed = if five { &source[48..176] } else { &source[16..144] };
                let flags = if five { Some(&source[16..48]) } else { None };
                for pair in 0..4 {
                    let (scale_low, min_low) = scale_min_k4(pair * 2, scales);
                    let (scale_high, min_high) = scale_min_k4(pair * 2 + 1, scales);
                    let (low_values, low_scale, low_total) = activation.group(block * 8 + pair * 2);
                    let (high_values, high_scale, high_total) = activation.group(block * 8 + pair * 2 + 1);
                    let mut low_accumulator = 0i32;
                    let mut high_accumulator = 0i32;
                    for part in 0..2 {
                        let chunk = vld1q_u8(packed[pair * 32 + part * 16..].as_ptr());
                        let mut low = nibbles(chunk, false);
                        let mut upper = nibbles(chunk, true);
                        if let Some(bits) = flags {
                            let mask = vld1q_u8(bits[part * 16..].as_ptr());
                            let low_bit = vdupq_n_u8(1u8 << (pair * 2));
                            let high_bit = vdupq_n_u8(1u8 << (pair * 2 + 1));
                            let sixteen = vdupq_n_u8(16);
                            let low_set = vceqq_u8(vandq_u8(mask, low_bit), low_bit);
                            let high_set = vceqq_u8(vandq_u8(mask, high_bit), high_bit);
                            low = vaddq_u8(low, vandq_u8(low_set, sixteen));
                            upper = vaddq_u8(upper, vandq_u8(high_set, sixteen));
                        }
                        low_accumulator += dot16(low, 0, low_values[part * 16..].as_ptr());
                        high_accumulator += dot16(upper, 0, high_values[part * 16..].as_ptr());
                    }
                    sum += delta * scale_low as f32 * low_scale * low_accumulator as f32
                        - minimum * min_low as f32 * low_total;
                    sum += delta * scale_high as f32 * high_scale * high_accumulator as f32
                        - minimum * min_high as f32 * high_total;
                }
            }
            sum
        }
    }

    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn q6_k(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let pair_mask = vdupq_n_u8(0x03);
            let nibble = vdupq_n_u8(0x0f);
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 210..(block + 1) * 210];
                let delta = read_f16(source, 208);
                for half in 0..2 {
                    let low = &source[half * 64..half * 64 + 64];
                    let high = &source[128 + half * 32..128 + half * 32 + 32];
                    let scales = &source[192 + half * 8..192 + half * 8 + 8];
                    let base = block * 8 + half * 4;
                    for part in 0..2 {
                        let first = vld1q_u8(low[part * 16..].as_ptr());
                        let second = vld1q_u8(low[32 + part * 16..].as_ptr());
                        let bits = vld1q_u8(high[part * 16..].as_ptr());
                        let lanes = [
                            vorrq_u8(vandq_u8(first, nibble), vshlq_n_u8(vandq_u8(bits, pair_mask), 4)),
                            vorrq_u8(vandq_u8(second, nibble), vshlq_n_u8(vandq_u8(vshrq_n_u8(bits, 2), pair_mask), 4)),
                            vorrq_u8(vshrq_n_u8(first, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(bits, 4), pair_mask), 4)),
                            vorrq_u8(vshrq_n_u8(second, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(bits, 6), pair_mask), 4)),
                        ];
                        for (lane, quantized) in lanes.iter().enumerate() {
                            let (values, scale, _) = activation.group(base + lane);
                            let accumulator = dot16(*quantized, 32, values[part * 16..].as_ptr());
                            sum += delta * scales[lane * 2 + part] as i8 as f32 * scale * accumulator as f32;
                        }
                    }
                }
            }
            sum
        }
    }

    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn q8_0(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 34..block * 34 + 34];
                let (values, scale, _) = activation.group(block);
                let mut accumulator = 0i32;
                for part in 0..2 {
                    let quantized = vld1q_s8(source[2 + part * 16..].as_ptr() as *const i8);
                    accumulator += vaddvq_s32(sdot(vdupq_n_s32(0), quantized, vld1q_s8(values[part * 16..].as_ptr())));
                }
                sum += read_f16(source, 0) * scale * accumulator as f32;
            }
            sum
        }
    }

    #[target_feature(enable = "neon", enable = "dotprod")]
    pub unsafe fn q4_0(weight: &[u8], activation: &Activation, blocks: usize) -> f32 {
        unsafe {
            let nibble = vdupq_n_u8(0x0f);
            let mut sum = 0.0f32;
            for block in 0..blocks {
                let source = &weight[block * 18..block * 18 + 18];
                let (values, scale, _) = activation.group(block);
                let packed = vld1q_u8(source[2..].as_ptr());
                let low = vandq_u8(packed, nibble);
                let upper = vshrq_n_u8(packed, 4);
                let mut accumulator = dot16(low, 8, values.as_ptr());
                accumulator += dot16(upper, 8, values[16..].as_ptr());
                sum += read_f16(source, 0) * scale * accumulator as f32;
            }
            sum
        }
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    #[test]
    fn activation_bytes_and_scales_match_the_scalar_rules() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32 * 6.0 - 3.0
        };
        for width in [32usize, 256, 576, 1536] {
            let mut x: Vec<f32> = (0..width).map(|_| next()).collect();
            // Values that land exactly on a half after scaling, where rounding rules differ.
            x[1] = 0.0;
            x[2] = -x[0] * 0.5;
            let mut activation = Activation::new();
            activation.fill(&x);
            for (group, chunk) in x.chunks(QK).enumerate() {
                let scale = chunk.iter().fold(0.0f32, |p, v| p.max(v.abs())) / 127.0;
                let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                assert_eq!(activation.scales[group], scale);
                for (index, value) in chunk.iter().enumerate() {
                    assert_eq!(
                        activation.quantized[group * QK + index],
                        (*value * inverse).round().clamp(-127.0, 127.0) as i8,
                        "width {width} group {group} index {index}"
                    );
                }
                let q = &activation.quantized[group * QK..(group + 1) * QK];
                assert_eq!(activation.half_sums[group * 2], q[..16].iter().map(|v| *v as i32).sum::<i32>());
                assert_eq!(activation.half_sums[group * 2 + 1], q[16..].iter().map(|v| *v as i32).sum::<i32>());
                assert!((activation.sums[group] - chunk.iter().sum::<f32>()).abs() <= 1e-4);
            }
            if width % QK_K == 0 {
                for (block, chunk) in x.chunks(QK_K).enumerate() {
                    let scale = chunk.iter().fold(0.0f32, |p, v| p.max(v.abs())) / 127.0;
                    assert_eq!(activation.k_scales[block], scale);
                    let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for (index, value) in chunk.iter().enumerate() {
                        assert_eq!(
                            activation.k_values[block * QK_K + index],
                            (*value * inverse).round().clamp(-127.0, 127.0) as i8
                        );
                    }
                    for group in 0..8 {
                        let q = &activation.k_values[block * QK_K + group * QK..block * QK_K + (group + 1) * QK];
                        assert_eq!(activation.k_sums[block * 8 + group], q.iter().map(|v| *v as i32).sum::<i32>());
                    }
                }
            }
        }
    }

    /// The tuner picks a kernel the format has, and that kernel agrees with the plain one.
    #[test]
    fn the_tuned_kernel_matches_the_scalar_one() {
        for kind in [
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q6K,
            GgmlType::Iq4Nl,
            GgmlType::Mxfp4,
            GgmlType::Nvfp4,
            GgmlType::Tq2_0,
            GgmlType::Q2_0,
        ] {
            let Some((row, activation)) = sample(kind, 4096) else { continue };
            let kernel = kernel_for(kind);
            let tuned = dot_quantized(kind, &row, &activation).unwrap();
            let plain = dot_scalar(kind, &row, &activation).unwrap();
            eprintln!("{}: {kernel:?}", kind.name());
            let bound = 0.002 * magnitude(kind, &row, &activation).max(1.0);
            assert!((tuned - plain).abs() <= bound, "{}: {tuned} against {plain} (bound {bound})", kind.name());
        }
        assert!(!chosen_kernels().is_empty());
    }

    /// The batched table kernel gives every token what the one-token kernel gives it.
    #[test]
    fn batched_table_kernel_matches_one_token_at_a_time() {
        for kind in [GgmlType::Iq4Nl, GgmlType::Mxfp4, GgmlType::Nvfp4] {
            let Some((row, _)) = sample(kind, 4096) else { continue };
            let activations: Vec<Activation> = (0..11)
                .map(|t| {
                    let mut a = Activation::new();
                    a.fill(&(0..4096).map(|i| ((i * 7 + t * 13) % 97) as f32 / 97.0 - 0.5).collect::<Vec<f32>>());
                    a
                })
                .collect();
            let mut batched = vec![0.0f32; activations.len()];
            dot_quantized_many(kind, &row, &activations, &mut batched).unwrap();
            for (activation, value) in activations.iter().zip(&batched) {
                let single = run_kernel(Kernel::Table, kind, &row, activation)
                    .unwrap()
                    .unwrap_or_else(|| dot_scalar(kind, &row, activation).unwrap());
                assert!(
                    (single - value).abs() <= 1e-3 * single.abs().max(1.0),
                    "{}: {value} against {single}",
                    kind.name()
                );
            }
        }
    }
}
