//! Tests of quantization formats: bit patterns, dequantization, dot products against the reference, round trips and
//! malformed input.

use inference_engine::engine::gguf::GgmlType;
use inference_engine::engine::quant::{
    Activation, QK, QK_K, bf16_to_f32, dequantize, dot, dot_quantized, dot_scalar, f16_to_f32, f32_to_f16_bits,
    quantize_q4_0, quantize_q8_0,
};

fn f16(value: f32) -> [u8; 2] {
    f32_to_f16_bits(value).to_le_bytes()
}

fn dequantized(kind: GgmlType, bytes: &[u8], elements: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; elements];
    dequantize(kind, bytes, &mut out).unwrap();
    out
}

#[test]
fn half_precision_conversions_match_known_bit_patterns() {
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x8000), -0.0);
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert!((f16_to_f32(0x3555) - 0.333_251).abs() < 1e-5);
    assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    assert!((f16_to_f32(0x03ff) - 6.097_555e-5).abs() < 1e-9);
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_to_f32(0xc000), -2.0);
    for value in [0.0f32, 1.0, -2.5, 0.333, 65504.0, -1e-4] {
        let round_trip = f16_to_f32(f32_to_f16_bits(value));
        assert!((round_trip - value).abs() <= value.abs() * 1e-3 + 1e-7, "{value} became {round_trip}");
    }
}

#[test]
fn q8_0_and_q4_0_layouts_dequantize_to_expected_values() {
    let mut q8 = f16(0.5).to_vec();
    for index in 0..QK {
        q8.push((index as i8 - 16) as u8);
    }
    let values = dequantized(GgmlType::Q8_0, &q8, QK);
    assert_eq!(values[0], -8.0);
    assert_eq!(values[16], 0.0);
    assert_eq!(values[31], 7.5);

    let mut q4 = f16(1.0).to_vec();
    for index in 0..QK / 2 {
        q4.push((index as u8) | (((15 - index) as u8) << 4));
    }
    let values = dequantized(GgmlType::Q4_0, &q4, QK);
    assert_eq!(values[0], -8.0);
    assert_eq!(values[15], 7.0);
    assert_eq!(values[16], 7.0);
    assert_eq!(values[31], -8.0);
}

#[test]
fn q4_1_q5_0_and_q5_1_layouts_dequantize_to_expected_values() {
    let mut q4_1 = f16(2.0).to_vec();
    q4_1.extend_from_slice(&f16(-1.0));
    q4_1.extend(std::iter::repeat_n(0x31, QK / 2));
    let values = dequantized(GgmlType::Q4_1, &q4_1, QK);
    assert_eq!(values[0], 2.0 * 1.0 - 1.0);
    assert_eq!(values[16], 2.0 * 3.0 - 1.0);

    let mut q5_0 = f16(1.0).to_vec();
    q5_0.extend_from_slice(&1u32.to_le_bytes());
    q5_0.extend(std::iter::repeat_n(0x00, QK / 2));
    let values = dequantized(GgmlType::Q5_0, &q5_0, QK);
    assert_eq!(values[0], 0.0);
    assert_eq!(values[1], -16.0);

    let mut q5_1 = f16(1.0).to_vec();
    q5_1.extend_from_slice(&f16(0.0));
    q5_1.extend_from_slice(&(1u32 << 16).to_le_bytes());
    q5_1.extend(std::iter::repeat_n(0x00, QK / 2));
    let values = dequantized(GgmlType::Q5_1, &q5_1, QK);
    assert_eq!(values[16], 16.0);
    assert_eq!(values[17], 0.0);
}

fn q4_k_block() -> Vec<u8> {
    let mut block = f16(2.0).to_vec();
    block.extend_from_slice(&f16(1.0));
    let mut scales = [0u8; 12];
    scales[0] = 3;
    scales[4] = 5;
    scales[1] = 1;
    scales[5] = 2;
    scales[8] = 0x21;
    block.extend_from_slice(&scales);
    let mut quantized = vec![0u8; 128];
    quantized[0] = 0x21;
    quantized[64] = 0x10;
    block.extend_from_slice(&quantized);
    block
}

#[test]
fn q4_k_super_block_uses_packed_six_bit_scales() {
    let values = dequantized(GgmlType::Q4K, &q4_k_block(), QK_K);
    assert_eq!(values[0], 6.0 * 1.0 - 5.0);
    assert_eq!(values[32], 2.0 * 2.0 - 2.0);
    assert_eq!(values[128], 2.0 * 0.0 - 2.0);
    assert_eq!(values[129], -2.0);
}

#[test]
fn q5_k_super_block_adds_the_fifth_bit() {
    let mut block = f16(2.0).to_vec();
    block.extend_from_slice(&f16(1.0));
    let mut scales = [0u8; 12];
    scales[0] = 3;
    scales[4] = 5;
    block.extend_from_slice(&scales);
    let mut high = vec![0u8; 32];
    high[0] = 0b0000_0001;
    block.extend_from_slice(&high);
    let mut quantized = vec![0u8; 128];
    quantized[0] = 0x01;
    block.extend_from_slice(&quantized);
    let values = dequantized(GgmlType::Q5K, &block, QK_K);
    assert_eq!(values[0], 6.0 * 17.0 - 5.0);
    assert_eq!(values[1], 6.0 * 0.0 - 5.0);
}

#[test]
fn q6_k_super_block_combines_low_and_high_bits() {
    let mut block = vec![0u8; 128];
    block[0] = 0x0f;
    let mut high = vec![0u8; 64];
    high[0] = 0x03;
    block.extend_from_slice(&high);
    let mut scales = [0i8; 16];
    scales[0] = 2;
    scales[4] = 1;
    block.extend_from_slice(&scales.iter().map(|x| *x as u8).collect::<Vec<_>>());
    block.extend_from_slice(&f16(0.5));
    assert_eq!(block.len(), GgmlType::Q6K.block_bytes() as usize);
    let values = dequantized(GgmlType::Q6K, &block, QK_K);
    assert_eq!(values[0], 0.5 * 2.0 * 31.0);
    assert_eq!(values[64], 0.5 * 1.0 * -32.0);
}

#[test]
fn dot_agrees_with_dequantize_then_multiply() {
    let activation: Vec<f32> = (0..QK_K).map(|index| ((index % 17) as f32 - 8.0) * 0.25).collect();
    let weights: Vec<f32> = (0..QK_K).map(|index| ((index % 11) as f32 - 5.0) * 0.5).collect();

    let mut q8 = Vec::new();
    quantize_q8_0(&weights, &mut q8);
    let mut q4 = Vec::new();
    quantize_q4_0(&weights, &mut q4);

    let cases: Vec<(GgmlType, Vec<u8>)> = vec![
        (GgmlType::F32, weights.iter().flat_map(|x| x.to_le_bytes()).collect()),
        (GgmlType::F16, weights.iter().flat_map(|x| f16(*x)).collect()),
        (GgmlType::Bf16, weights.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()),
        (GgmlType::Q8_0, q8),
        (GgmlType::Q4_0, q4),
        (GgmlType::Q4K, q4_k_block()),
    ];

    for (kind, bytes) in cases {
        let reference: f32 = dequantized(kind, &bytes, QK_K).iter().zip(&activation).map(|(w, a)| w * a).sum();
        let measured = dot(kind, &bytes, &activation).unwrap();
        let tolerance = reference.abs() * 1e-4 + 1e-3;
        assert!((measured - reference).abs() <= tolerance, "{} dot {measured} vs {reference}", kind.name());
    }
}

#[test]
fn quantization_round_trips_within_the_format_error_bound() {
    let values: Vec<f32> = (0..QK * 4).map(|index| (index as f32 * 0.37).sin() * 3.0).collect();

    let mut q8 = Vec::new();
    quantize_q8_0(&values, &mut q8);
    let restored = dequantized(GgmlType::Q8_0, &q8, values.len());
    let peak = values.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
    for (original, restored) in values.iter().zip(&restored) {
        assert!((original - restored).abs() <= peak / 127.0 + 1e-3, "{original} vs {restored}");
    }

    let mut q4 = Vec::new();
    quantize_q4_0(&values, &mut q4);
    let restored = dequantized(GgmlType::Q4_0, &q4, values.len());
    for (original, restored) in values.iter().zip(&restored) {
        assert!((original - restored).abs() <= peak / 7.0 + 1e-2, "{original} vs {restored}");
    }
}

#[test]
fn malformed_and_unsupported_inputs_return_errors() {
    let mut out = vec![0.0f32; QK];
    assert!(dequantize(GgmlType::Q4_0, &[0u8; 4], &mut out).is_err());
    let mut short = vec![0.0f32; QK - 1];
    assert!(dequantize(GgmlType::Q4_0, &[0u8; 18], &mut short).is_err());
    let mut q2 = vec![0.0f32; QK_K];
    // Q2_K is supported now; a block one byte short is still refused.
    assert!(dequantize(GgmlType::Q2K, &[0u8; 83], &mut q2).is_err());
    assert!(dot(GgmlType::Q4_0, &[0u8; 18], &[0.0f32; QK - 1]).is_err());
    assert!(dot(GgmlType::Q8_0, &[0u8; 10], &[0.0f32; QK]).is_err());
}

fn noise(seed: &mut u32) -> u8 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 24) as u8
}

fn random_row(kind: GgmlType, blocks: usize, seed: &mut u32) -> Vec<u8> {
    let mut row = Vec::new();
    for _ in 0..blocks {
        match kind {
            GgmlType::Q8_0 => {
                row.extend_from_slice(&f16(0.03));
                row.extend((0..32).map(|_| noise(seed)));
            }
            GgmlType::Q4_0 => {
                row.extend_from_slice(&f16(0.05));
                row.extend((0..16).map(|_| noise(seed)));
            }
            GgmlType::Q4_1 => {
                row.extend_from_slice(&f16(0.05));
                row.extend_from_slice(&f16(-0.1));
                row.extend((0..16).map(|_| noise(seed)));
            }
            GgmlType::Q5_0 => {
                row.extend_from_slice(&f16(0.05));
                row.extend((0..4).map(|_| noise(seed)));
                row.extend((0..16).map(|_| noise(seed)));
            }
            GgmlType::Q5_1 => {
                row.extend_from_slice(&f16(0.05));
                row.extend_from_slice(&f16(-0.1));
                row.extend((0..4).map(|_| noise(seed)));
                row.extend((0..16).map(|_| noise(seed)));
            }
            GgmlType::Q4K => {
                row.extend_from_slice(&f16(0.05));
                row.extend_from_slice(&f16(0.02));
                row.extend((0..12).map(|_| noise(seed)));
                row.extend((0..128).map(|_| noise(seed)));
            }
            GgmlType::Q5K => {
                row.extend_from_slice(&f16(0.05));
                row.extend_from_slice(&f16(0.02));
                row.extend((0..12).map(|_| noise(seed)));
                row.extend((0..32).map(|_| noise(seed)));
                row.extend((0..128).map(|_| noise(seed)));
            }
            GgmlType::Q6K => {
                row.extend((0..128).map(|_| noise(seed)));
                row.extend((0..64).map(|_| noise(seed)));
                row.extend((0..16).map(|_| noise(seed)));
                row.extend_from_slice(&f16(0.01));
            }
            GgmlType::Q2K => {
                row.extend((0..16).map(|_| noise(seed)));
                row.extend((0..64).map(|_| noise(seed)));
                row.extend_from_slice(&f16(0.04));
                row.extend_from_slice(&f16(0.01));
            }
            GgmlType::Q3K => {
                row.extend((0..32).map(|_| noise(seed)));
                row.extend((0..64).map(|_| noise(seed)));
                row.extend((0..12).map(|_| noise(seed)));
                row.extend_from_slice(&f16(0.02));
            }
            other => panic!("unsupported fixture type {}", other.name()),
        }
    }
    assert_eq!(row.len(), blocks * kind.block_bytes() as usize);
    row
}

#[test]
fn quantized_dot_paths_agree_with_the_dequantized_reference() {
    let elements = 512;
    let values: Vec<f32> =
        (0..elements).map(|index| ((index as f32 * 0.11).sin() + (index as f32 * 0.031).cos()) * 1.5).collect();
    let mut activation = Activation::new();
    activation.fill(&values);
    let mut seed = 0x5eed_1234u32;

    for kind in [
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ] {
        let blocks = elements / kind.block_elements() as usize;
        let row = random_row(kind, blocks, &mut seed);
        let weights = dequantized(kind, &row, elements);
        let reference: f32 = weights.iter().zip(&values).map(|(w, a)| w * a).sum();
        let magnitude: f32 = weights.iter().zip(&values).map(|(w, a)| (w * a).abs()).sum();

        let scalar = dot_scalar(kind, &row, &activation).unwrap();
        let dispatched = dot_quantized(kind, &row, &activation).unwrap();

        // With AVX-512 VNNI the K-quant kernels read activations quantized with one scale per 256 values (as
        // llama.cpp does) instead of one per 32, so they agree with the scalar path to activation rounding only.
        let coarse = matches!(kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K);
        let agreement = if coarse { magnitude * 1e-2 } else { magnitude * 1e-5 } + 1e-4;
        assert!(
            (scalar - dispatched).abs() <= agreement,
            "{} scalar {scalar} disagrees with the dispatched path {dispatched}",
            kind.name()
        );
        let bound = magnitude * 0.02 + 1e-3;
        assert!((scalar - reference).abs() <= bound, "{} scalar {scalar} vs reference {reference}", kind.name());
        assert!(
            (dispatched - reference).abs() <= bound,
            "{} dispatched {dispatched} vs reference {reference}",
            kind.name()
        );
    }
}

#[test]
fn quantized_dot_rejects_short_rows_and_misaligned_activations() {
    let mut activation = Activation::new();
    activation.fill(&vec![0.5f32; QK_K]);
    assert!(dot_quantized(GgmlType::Q4K, &[0u8; 100], &activation).is_err());
    assert!(dot_scalar(GgmlType::Q4K, &[0u8; 100], &activation).is_err());
    assert!(dot_quantized(GgmlType::Q2K, &[0u8; 83], &activation).is_err());
    let mut short = Activation::new();
    short.fill(&vec![0.5f32; QK_K - 32]);
    assert!(dot_quantized(GgmlType::Q4K, &[0u8; 144], &short).is_err());
}

#[test]
fn float_weight_dots_match_the_elementwise_sum_across_chunk_boundaries() {
    for elements in [7usize, 512, 1000, 1537] {
        let values: Vec<f32> = (0..elements).map(|i| ((i as f32) * 0.07).sin()).collect();
        let weights: Vec<f32> = (0..elements).map(|i| ((i as f32) * 0.013).cos() * 0.5).collect();
        let f32_row: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
        let f16_row: Vec<u8> = weights.iter().flat_map(|w| f32_to_f16_bits(*w).to_le_bytes()).collect();
        let bf16_row: Vec<u8> = weights.iter().flat_map(|w| ((w.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let cases = [
            (GgmlType::F32, f32_row, weights.clone()),
            (GgmlType::F16, f16_row, weights.iter().map(|w| f16_to_f32(f32_to_f16_bits(*w))).collect()),
            (GgmlType::Bf16, bf16_row, weights.iter().map(|w| bf16_to_f32((w.to_bits() >> 16) as u16)).collect()),
        ];
        for (kind, row, rounded) in cases {
            let reference: f32 = rounded.iter().zip(&values).map(|(w, a)| w * a).sum();
            let magnitude: f32 = rounded.iter().zip(&values).map(|(w, a)| (w * a).abs()).sum();
            let got = dot(kind, &row, &values).unwrap();
            assert!(
                (got - reference).abs() <= magnitude * 1e-5 + 1e-5,
                "{} with {elements} elements: {got} vs {reference}",
                kind.name()
            );
        }
    }
}
