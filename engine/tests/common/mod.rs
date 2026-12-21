//! A tiny two-block Llama-style model written with Cascade's own GGUF writer, for tests that need a real model file.

#![allow(dead_code)]
use inference_engine::engine::gguf::Value;
use inference_engine::engine::writer::Writer;

pub const WIDTH: u64 = 16;
pub const FFN: u64 = 32;
pub const VOCAB: u64 = 48;

struct Noise(u64);

impl Noise {
    fn values(&mut self, count: u64, scale: f32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }
}

fn block(writer: &mut Writer<'_>, noise: &mut Noise, at: u64) {
    let p = format!("blk.{at}");
    writer.add_f32(&format!("{p}.attn_norm.weight"), &[WIDTH], &vec![1.0; WIDTH as usize]).unwrap();
    for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
        writer.add_f32(&format!("{p}.{name}.weight"), &[WIDTH, WIDTH], &noise.values(WIDTH * WIDTH, 0.4)).unwrap();
    }
    writer.add_f32(&format!("{p}.ffn_norm.weight"), &[WIDTH], &vec![1.0; WIDTH as usize]).unwrap();
    writer.add_f32(&format!("{p}.ffn_gate.weight"), &[WIDTH, FFN], &noise.values(WIDTH * FFN, 0.4)).unwrap();
    writer.add_f32(&format!("{p}.ffn_up.weight"), &[WIDTH, FFN], &noise.values(WIDTH * FFN, 0.4)).unwrap();
    writer.add_f32(&format!("{p}.ffn_down.weight"), &[FFN, WIDTH], &noise.values(WIDTH * FFN, 0.4)).unwrap();
}

/// A two-block Llama-style model whose second block is a DeepSeek/GLM-style multi-token prediction head.
pub fn tiny_mtp_model(path: &std::path::Path) {
    let mut noise = Noise(7);
    let mut writer = Writer::default();
    let a = "mistral3";
    writer.set("general.architecture", Value::String(a.into()));
    writer.set(&format!("{a}.block_count"), Value::U32(2));
    writer.set(&format!("{a}.nextn_predict_layers"), Value::U32(1));
    writer.set(&format!("{a}.embedding_length"), Value::U32(WIDTH as u32));
    writer.set(&format!("{a}.feed_forward_length"), Value::U32(FFN as u32));
    writer.set(&format!("{a}.attention.head_count"), Value::U32(2));
    writer.set(&format!("{a}.attention.head_count_kv"), Value::U32(2));
    writer.set(&format!("{a}.context_length"), Value::U32(256));
    writer.set(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-5));
    writer.set(&format!("{a}.rope.freq_base"), Value::F32(10000.0));
    writer.set("tokenizer.ggml.model", Value::String("llama".into()));
    writer.set(
        "tokenizer.chat_template",
        Value::String(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}".into(),
        ),
    );
    let mut tokens: Vec<Value> =
        vec![Value::String("<unk>".into()), Value::String("<s>".into()), Value::String("</s>".into())];
    tokens.extend((3..VOCAB).map(|i| Value::String(format!("\u{2581}w{i}"))));
    writer.set("tokenizer.ggml.tokens", Value::Array(tokens));
    writer.set("tokenizer.ggml.bos_token_id", Value::U32(1));
    writer.set("tokenizer.ggml.eos_token_id", Value::U32(2));
    writer.add_f32("token_embd.weight", &[WIDTH, VOCAB], &noise.values(WIDTH * VOCAB, 1.0)).unwrap();
    writer.add_f32("output_norm.weight", &[WIDTH], &vec![1.0; WIDTH as usize]).unwrap();
    writer.add_f32("output.weight", &[WIDTH, VOCAB], &noise.values(WIDTH * VOCAB, 1.0)).unwrap();
    block(&mut writer, &mut noise, 0);
    block(&mut writer, &mut noise, 1);
    writer.add_f32("blk.1.nextn.eh_proj.weight", &[2 * WIDTH, WIDTH], &noise.values(2 * WIDTH * WIDTH, 0.3)).unwrap();
    for name in ["enorm", "hnorm", "shared_head_norm"] {
        writer.add_f32(&format!("blk.1.nextn.{name}.weight"), &[WIDTH], &vec![1.0; WIDTH as usize]).unwrap();
    }
    writer.save(path).unwrap();
}
