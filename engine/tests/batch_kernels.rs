//! GPU kernel tests (CUDA): batched projections, norm, rotary, cache append and attention match one token at a time,
//! and the compressed cache stays close to half precision.

#![cfg(any(feature = "cuda", feature = "rocm"))]

use inference_engine::kernels::cuda::{Buffer, Context};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn float(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }

    fn floats(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.float()).collect()
    }
}

fn half(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = ((bits >> 13) & 0x3ff) as u16;
    if value == 0.0 {
        return [0, 0];
    }
    (sign | ((exponent.clamp(1, 30) as u16) << 10) | mantissa).to_le_bytes()
}

fn quantized_rows(random: &mut Random, kind: u32, rows: usize, blocks: usize) -> (Vec<u8>, usize) {
    let block_bytes = if kind == 12 { 144 } else { 210 };
    let mut bytes = vec![0u8; rows * blocks * block_bytes];
    for block in bytes.chunks_mut(block_bytes) {
        for byte in block.iter_mut() {
            *byte = random.next() as u8;
        }
        if kind == 12 {
            block[0..2].copy_from_slice(&half(0.01 + random.float().abs() * 0.02));
            block[2..4].copy_from_slice(&half(0.01 + random.float().abs() * 0.02));
        } else {
            block[208..210].copy_from_slice(&half(0.001 + random.float().abs() * 0.002));
        }
    }
    (bytes, blocks * block_bytes)
}

fn upload(context: &Context, values: &[f32]) -> Buffer {
    let buffer = context.alloc(std::mem::size_of_val(values).max(4096)).unwrap();
    context.upload_f32(&buffer, values).unwrap();
    buffer
}

fn download(context: &Context, buffer: &Buffer, count: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; count];
    context.sync().unwrap();
    context.download_f32(buffer, &mut out).unwrap();
    context.sync().unwrap();
    out
}

fn assert_close(label: &str, left: &[f32], right: &[f32], tolerance: f32) {
    assert_eq!(left.len(), right.len());
    let worst = left.iter().zip(right).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
    assert!(worst <= tolerance, "{label}: worst relative difference {worst}");
}

#[test]
fn batched_quantized_projections_match_one_token_at_a_time() {
    let Ok(context) = Context::new() else { return };
    let mut random = Random(0x1234_5678_9abc_def1);
    for (kind, tokens, in_dim, rows) in [
        (12u32, 5usize, 512usize, 300usize),
        (14, 5, 512, 300),
        (12, 2, 2048, 2048),
        (14, 2, 2048, 512),
        (14, 32, 8192, 2048),
        (12, 32, 2048, 8192),
        (12, 2, 2048, 1611),
        (14, 2, 2048, 402),
        (14, 2, 8192, 6445),
        (12, 3, 2048, 1609),
    ] {
        let (weights, stride) = quantized_rows(&mut random, kind, rows, in_dim / 256);
        let weight_buffer = context.alloc(weights.len()).unwrap();
        context.upload(&weight_buffer, &weights).unwrap();
        let inputs = random.floats(tokens * in_dim);
        let batched_x = upload(&context, &inputs);
        let batched_y = context.alloc(tokens * rows * 4).unwrap();
        context.gemm(kind, &weight_buffer, stride, &batched_x, &batched_y, rows, in_dim, tokens).unwrap();
        let batched = download(&context, &batched_y, tokens * rows);
        let mut reference = Vec::with_capacity(tokens * rows);
        for token in 0..tokens {
            let x = upload(&context, &inputs[token * in_dim..(token + 1) * in_dim]);
            let y = context.alloc(rows * 4).unwrap();
            context.gemv(kind, &weight_buffer, stride, &x, &y, rows, in_dim, 0).unwrap();
            reference.extend(download(&context, &y, rows));
        }
        // Long batches run on the tensor cores with fp16 activations, so the error is measured against the size of
        // the outputs, not of each one.
        let size = (reference.iter().map(|v| v * v).sum::<f32>() / reference.len() as f32).sqrt().max(1.0);
        let off = batched.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / size;
        let tolerance = if tokens < 16 { 1e-4 } else { 0.05 };
        assert!(off <= tolerance, "gemm kind {kind} {tokens} {in_dim} {rows}: {off}");
    }
}

#[test]
fn batched_norm_rope_append_and_attention_match_one_token_at_a_time() {
    let Ok(context) = Context::new() else { return };
    let mut random = Random(0x0fed_cba9_8765_4321);
    for (tokens, heads, heads_kv, head_dim, capacity, start, embedding) in [
        (4usize, 4usize, 2usize, 8usize, 32usize, 3usize, 64usize),
        (2, 32, 8, 64, 64, 0, 2048),
        (32, 32, 8, 64, 300, 140, 2048),
    ] {
        let (half_dim, kv_dim, width) = (head_dim / 2, heads_kv * head_dim, heads * head_dim);

        let inputs = random.floats(tokens * embedding);
        let weight = upload(&context, &random.floats(embedding));
        let batched_in = upload(&context, &inputs);
        let batched_out = context.alloc(tokens * embedding * 4).unwrap();
        context.rms_norm_rows(&batched_in, &weight, &batched_out, embedding, tokens, 1e-5).unwrap();
        let batched = download(&context, &batched_out, tokens * embedding);
        let mut reference = Vec::new();
        for token in 0..tokens {
            let x = upload(&context, &inputs[token * embedding..(token + 1) * embedding]);
            let out = context.alloc(embedding * 4).unwrap();
            context.rms_norm(&x, &weight, &out, embedding, 1e-5).unwrap();
            reference.extend(download(&context, &out, embedding));
        }
        assert_close("rms norm rows", &batched, &reference, 1e-5);

        let queries = random.floats(tokens * width);
        let keys = random.floats(tokens * kv_dim);
        let values = random.floats(tokens * kv_dim);
        let sine = random.floats(tokens * half_dim);
        let cosine = random.floats(tokens * half_dim);
        let prefix_keys = random.floats(start * kv_dim);
        let prefix_values = random.floats(start * kv_dim);
        let fill = |cache_keys: &Buffer, cache_values: &Buffer| {
            for position in 0..start {
                let k = upload(&context, &prefix_keys[position * kv_dim..(position + 1) * kv_dim]);
                let v = upload(&context, &prefix_values[position * kv_dim..(position + 1) * kv_dim]);
                context.kv_append(cache_keys, cache_values, &k, &v, position, kv_dim).unwrap();
                context.sync().unwrap();
            }
        };

        for interleaved in [true, false] {
            let batch_keys = context.alloc(capacity * kv_dim * 2).unwrap();
            let batch_values = context.alloc(capacity * kv_dim * 2).unwrap();
            fill(&batch_keys, &batch_values);
            let q = upload(&context, &queries);
            let k = upload(&context, &keys);
            let v = upload(&context, &values);
            let s = upload(&context, &sine);
            let c = upload(&context, &cosine);
            context.rope_rows(&q, tokens, heads, head_dim, &s, &c, interleaved).unwrap();
            context.rope_rows(&k, tokens, heads_kv, head_dim, &s, &c, interleaved).unwrap();
            context.kv_append_rows(&batch_keys, &batch_values, &k, &v, start, kv_dim, tokens).unwrap();
            let out = context.alloc(tokens * width * 4).unwrap();
            let scores = context.alloc(tokens * heads * capacity * 4).unwrap();
            context
                .attention_rows(
                    &q,
                    &batch_keys,
                    &batch_values,
                    &out,
                    &scores,
                    heads,
                    heads_kv,
                    head_dim,
                    0,
                    1,
                    start,
                    capacity,
                )
                .unwrap();
            context
                .attention_rows(
                    &q,
                    &batch_keys,
                    &batch_values,
                    &out,
                    &scores,
                    heads,
                    heads_kv,
                    head_dim,
                    1,
                    tokens - 1,
                    start,
                    capacity,
                )
                .unwrap();
            let batched_attention = download(&context, &out, tokens * width);
            let batched_query = download(&context, &q, tokens * width);

            let token_keys = context.alloc(capacity * kv_dim * 2).unwrap();
            let token_values = context.alloc(capacity * kv_dim * 2).unwrap();
            fill(&token_keys, &token_values);
            let mut reference_attention = Vec::new();
            let mut reference_query = Vec::new();
            for token in 0..tokens {
                let q = upload(&context, &queries[token * width..(token + 1) * width]);
                let k = upload(&context, &keys[token * kv_dim..(token + 1) * kv_dim]);
                let v = upload(&context, &values[token * kv_dim..(token + 1) * kv_dim]);
                let s = upload(&context, &sine[token * half_dim..(token + 1) * half_dim]);
                let c = upload(&context, &cosine[token * half_dim..(token + 1) * half_dim]);
                context.rope(&q, heads, head_dim, &s, &c, interleaved).unwrap();
                context.rope(&k, heads_kv, head_dim, &s, &c, interleaved).unwrap();
                context.kv_append(&token_keys, &token_values, &k, &v, start + token, kv_dim).unwrap();
                let out = context.alloc(width * 4).unwrap();
                let scores = context.alloc(heads * capacity * 4).unwrap();
                context
                    .attention(
                        &q,
                        &token_keys,
                        &token_values,
                        &out,
                        &scores,
                        heads,
                        heads_kv,
                        head_dim,
                        start + token + 1,
                        capacity,
                    )
                    .unwrap();
                reference_attention.extend(download(&context, &out, width));
                reference_query.extend(download(&context, &q, width));
            }
            assert_close(&format!("rope rows interleaved={interleaved}"), &batched_query, &reference_query, 1e-5);
            assert_close(
                &format!("attention rows interleaved={interleaved}"),
                &batched_attention,
                &reference_attention,
                1e-4,
            );
        }
    }
}

/// The compressed cache against the half-precision one on the same keys, values and queries: 300 positions push most
/// rows out of the half-precision window, one batch is appended and attended at once, and a cache cut back past rows
/// the window had reused must still read the right rows.
#[test]
fn compressed_cache_attention_stays_close_to_half_precision() {
    let Ok(context) = Context::new() else { return };
    let mut random = Random(0x0bad_cafe_1234_5678);
    let (heads, heads_kv, head_dim, capacity, start, tokens) = (8usize, 2usize, 64usize, 512usize, 300usize, 6usize);
    let (width, kv_dim) = (heads * head_dim, heads_kv * head_dim);
    let prefix_keys = random.floats(start * kv_dim);
    let prefix_values = random.floats(start * kv_dim);
    let batch_keys = random.floats(tokens * kv_dim);
    let batch_values = random.floats(tokens * kv_dim);
    let queries = random.floats(tokens * width);

    let run = |bits: usize, cut: Option<usize>| -> Vec<f32> {
        let (first_bytes, second_bytes) = if bits == 16 {
            (capacity * kv_dim * 2, capacity * kv_dim * 2)
        } else {
            Context::packed_kv_bytes(capacity, kv_dim, bits)
        };
        let first = context.alloc(first_bytes).unwrap();
        let second = context.alloc(second_bytes).unwrap();
        context.zero(&second).unwrap();
        let append = |keys: &[f32], values: &[f32], position: usize, count: usize| {
            let k = upload(&context, keys);
            let v = upload(&context, values);
            if bits == 16 {
                context.kv_append_rows(&first, &second, &k, &v, position, kv_dim, count).unwrap();
            } else {
                context.kv_append_packed(&first, &second, &k, &v, position, kv_dim, count, capacity, bits).unwrap();
            }
            context.sync().unwrap();
        };
        append(&prefix_keys, &prefix_values, 0, start);
        let at = match cut {
            /// Write rows that reuse window slots, then cut back to before them, as a rewound chat does.
            Some(back) => {
                append(&random_rows(kv_dim, back), &random_rows(kv_dim, back), start, back);
                start
            }
            None => start,
        };
        append(&batch_keys, &batch_values, at, tokens);
        let q = upload(&context, &queries);
        let out = context.alloc(tokens * width * 4).unwrap();
        let scores = context.alloc(tokens * heads * capacity * 4).unwrap();
        if bits == 16 {
            context
                .attention_rows(&q, &first, &second, &out, &scores, heads, heads_kv, head_dim, 0, tokens, at, capacity)
                .unwrap();
        } else {
            context
                .attention_packed(
                    &q, &first, &second, &out, &scores, heads, heads_kv, head_dim, 0, tokens, at, capacity, capacity,
                    bits,
                )
                .unwrap();
        }
        download(&context, &out, tokens * width)
    };
    let reference = run(16, None);
    let cosine = |a: &[f32], b: &[f32]| {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
        let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
        dot / (norm(a) * norm(b))
    };
    for (bits, floor) in [(8usize, 0.9999), (4, 0.995)] {
        let similarity = cosine(&run(bits, None), &reference);
        eprintln!("{bits}-bit cache: cosine {similarity:.6}");
        assert!(similarity > floor, "{bits}-bit attention drifts from half precision: {similarity}");
        let rewound = cosine(&run(bits, Some(40)), &reference);
        eprintln!("{bits}-bit cache after a cut: cosine {rewound:.6}");
        assert!(rewound > floor, "{bits}-bit attention after a cut reads stale rows: {rewound}");
    }
}

fn random_rows(kv_dim: usize, rows: usize) -> Vec<f32> {
    /// Large values, so a stale row read after a cut would move the result far from the reference.
    Random(0x5eed + rows as u64).floats(rows * kv_dim).into_iter().map(|x| x * 50.0).collect()
}
