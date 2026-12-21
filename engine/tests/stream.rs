//! Tests of safetensors folders and weight streaming: a folder runs like its GGUF conversion, and streaming never
//! changes the answer.

use inference_engine::engine::forward::Runtime;
use inference_engine::engine::gguf::GgmlType;
use inference_engine::engine::model::LoadedModel;
use inference_engine::engine::writer::{Pending, Source, Writer};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
    }

    fn values(&mut self, n: usize, around: f32) -> Vec<f32> {
        (0..n).map(|_| around + self.next()).collect()
    }
}

fn byte_chars() -> Vec<char> {
    let mut out = vec!['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    out
}

fn write_tokenizer(dir: &Path) {
    let vocab: serde_json::Map<String, serde_json::Value> =
        byte_chars().into_iter().enumerate().map(|(i, c)| (c.to_string(), serde_json::json!(i))).collect();
    let tokenizer = serde_json::json!({
        "added_tokens": [{"id": 256, "content": "<|endoftext|>", "special": true}],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []}
    });
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "<|endoftext|>"}"#).unwrap();
}

fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (shape, values)) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    // An odd header length leaves the tensor data unaligned, which the engine must handle.
    let mut text = serde_json::to_vec(&header).unwrap();
    if text.len().is_multiple_of(2) {
        text.push(b' ');
    }
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend(text);
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

const VOCAB: usize = 257;
const WIDTH: usize = 32;
const HEADS: usize = 4;
const KV: usize = 2;
const HEAD: usize = 8;

fn llama_tensors(rng: &mut Rng, layers: usize, ff: usize) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let mut t = BTreeMap::new();
    let mut put = |name: String, shape: Vec<usize>, around: f32, rng: &mut Rng| {
        let n = shape.iter().product();
        t.insert(name, (shape, rng.values(n, around)));
    };
    put("model.embed_tokens.weight".into(), vec![VOCAB, WIDTH], 0.0, rng);
    put("model.norm.weight".into(), vec![WIDTH], 1.0, rng);
    put("lm_head.weight".into(), vec![VOCAB, WIDTH], 0.0, rng);
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        put(format!("{p}.input_layernorm.weight"), vec![WIDTH], 1.0, rng);
        put(format!("{p}.post_attention_layernorm.weight"), vec![WIDTH], 1.0, rng);
        put(format!("{p}.self_attn.q_proj.weight"), vec![HEADS * HEAD, WIDTH], 0.0, rng);
        put(format!("{p}.self_attn.k_proj.weight"), vec![KV * HEAD, WIDTH], 0.0, rng);
        put(format!("{p}.self_attn.v_proj.weight"), vec![KV * HEAD, WIDTH], 0.0, rng);
        put(format!("{p}.self_attn.o_proj.weight"), vec![WIDTH, HEADS * HEAD], 0.0, rng);
        put(format!("{p}.mlp.gate_proj.weight"), vec![ff, WIDTH], 0.0, rng);
        put(format!("{p}.mlp.up_proj.weight"), vec![ff, WIDTH], 0.0, rng);
        put(format!("{p}.mlp.down_proj.weight"), vec![WIDTH, ff], 0.0, rng);
    }
    t
}

fn moe_tensors(rng: &mut Rng, layers: usize, experts: usize, ff: usize) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let mut t = llama_tensors(rng, layers, ff);
    t.retain(|name, _| !name.contains(".mlp."));
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        for (name, shape, around) in [
            ("self_attn.q_norm.weight", vec![HEAD], 1.0),
            ("self_attn.k_norm.weight", vec![HEAD], 1.0),
            ("mlp.gate.weight", vec![experts, WIDTH], 0.0),
        ] {
            let n = shape.iter().product();
            t.insert(format!("{p}.{name}"), (shape, rng.values(n, around)));
        }
        for e in 0..experts {
            for (part, shape) in
                [("gate_proj", vec![ff, WIDTH]), ("up_proj", vec![ff, WIDTH]), ("down_proj", vec![WIDTH, ff])]
            {
                let n = shape.iter().product();
                t.insert(format!("{p}.mlp.experts.{e}.{part}.weight"), (shape, rng.values(n, 0.0)));
            }
        }
    }
    t
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cascade-stream-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn logits(model: &LoadedModel, ids: &[u32]) -> Vec<Vec<f32>> {
    let mut runtime = Runtime::new(model, 64).unwrap();
    ids.iter().map(|id| runtime.forward(*id).unwrap().to_vec()).collect()
}

fn permute(values: &[f32], rows: usize, heads: usize) -> Vec<f32> {
    let cols = values.len() / rows;
    let per = rows / heads;
    let mut out = vec![0.0; values.len()];
    for h in 0..heads {
        for j in 0..2 {
            for i in 0..per / 2 {
                let from = h * per + j * (per / 2) + i;
                let to = h * per + 2 * i + j;
                out[to * cols..(to + 1) * cols].copy_from_slice(&values[from * cols..(from + 1) * cols]);
            }
        }
    }
    out
}

#[test]
fn a_llama_safetensors_folder_runs_like_the_gguf_converted_by_the_reference_rules() {
    unsafe {
        std::env::set_var(
            "CASCADE_CONVERTED_DIR",
            std::env::temp_dir().join(format!("cascade-converted-{}", std::process::id())),
        )
    };
    let dir = folder("llama");
    let mut rng = Rng(7);
    let tensors = llama_tensors(&mut rng, 2, 48);
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    write_tokenizer(&dir);
    let config = serde_json::json!({"model_type": "llama", "hidden_size": WIDTH, "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": HEADS, "num_key_value_heads": KV, "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "vocab_size": VOCAB});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    // The same weights written as a llama.cpp-style GGUF by hand: renamed, query and key rows permuted.
    let mut writer = Writer::default();
    let shape = inference_engine::engine::hf::shape_of(&config).unwrap();
    let keys = inference_engine::engine::hf::tokenizer_keys(&dir, VOCAB, "llama").unwrap();
    for (k, v) in inference_engine::engine::hf::metadata(&shape, keys) {
        writer.set(&k, v);
    }
    let rename = |hf: &str| -> String {
        let hf = hf.replace("model.layers.", "blk.");
        [
            ("model.embed_tokens", "token_embd"),
            ("model.norm", "output_norm"),
            ("lm_head", "output"),
            (".input_layernorm", ".attn_norm"),
            (".post_attention_layernorm", ".ffn_norm"),
            (".self_attn.q_proj", ".attn_q"),
            (".self_attn.k_proj", ".attn_k"),
            (".self_attn.v_proj", ".attn_v"),
            (".self_attn.o_proj", ".attn_output"),
            (".mlp.gate_proj", ".ffn_gate"),
            (".mlp.up_proj", ".ffn_up"),
            (".mlp.down_proj", ".ffn_down"),
        ]
        .iter()
        .fold(hf, |name, (from, to)| name.replace(from, to))
    };
    for (name, (shape, values)) in &tensors {
        let values = if name.contains("q_proj") {
            permute(values, shape[0], HEADS)
        } else if name.contains("k_proj") {
            permute(values, shape[0], KV)
        } else {
            values.clone()
        };
        let dims: Vec<u64> = shape.iter().rev().map(|d| *d as u64).collect();
        writer.add(Pending {
            name: rename(name),
            dimensions: dims,
            kind: GgmlType::F32,
            source: Source::Owned(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
        });
    }
    let gguf = dir.join("reference.gguf");
    writer.save(&gguf).unwrap();

    let ids = [72u32, 101, 108, 108, 111, 32, 119, 33];
    let from_folder = logits(&LoadedModel::open(&dir).unwrap(), &ids);
    let from_gguf = logits(&LoadedModel::open(&gguf).unwrap(), &ids);
    assert_eq!(from_folder, from_gguf);

    let model = LoadedModel::open(&dir.join("model.safetensors")).unwrap();
    assert_eq!(model.tokenizer.encode("hi!", false), vec![104, 105, 33]);
    assert_eq!(model.config.vocab, VOCAB);

    let small = dir.join("small.gguf");
    inference_engine::engine::hf::convert(&dir, &small, inference_engine::engine::hf::Store::Q8_0).unwrap();
    let quantized = logits(&LoadedModel::open(&small).unwrap(), &ids);
    let worst =
        quantized.iter().flatten().zip(from_folder.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 0.05, "the q8_0 conversion moved logits by {worst}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn streaming_changes_where_weights_live_but_never_the_answer() {
    let usage = std::env::temp_dir().join(format!("cascade-usage-{}", std::process::id()));
    unsafe {
        std::env::set_var("CASCADE_USAGE_DIR", &usage);
        std::env::set_var(
            "CASCADE_CONVERTED_DIR",
            std::env::temp_dir().join(format!("cascade-converted-{}", std::process::id())),
        );
    }
    let ids = [72u32, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 33];
    let mut settings = inference_engine::engine::resources::Resources::default();
    // Only the processor path streams: a GPU holds these tiny models whole.
    settings.gpu = false;

    let dir = folder("moe");
    let mut rng = Rng(11);
    write_safetensors(&dir.join("model.safetensors"), &moe_tensors(&mut rng, 3, 8, 16));
    write_tokenizer(&dir);
    let config = serde_json::json!({"model_type": "qwen3_moe", "hidden_size": WIDTH, "intermediate_size": 64, "moe_intermediate_size": 16, "num_experts": 8, "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HEAD, "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "vocab_size": VOCAB, "tie_word_embeddings": false});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let dense = folder("dense");
    write_safetensors(&dense.join("model.safetensors"), &llama_tensors(&mut rng, 4, 48));
    write_tokenizer(&dense);
    let dense_config = serde_json::json!({"model_type": "qwen2", "hidden_size": WIDTH, "intermediate_size": 48, "num_hidden_layers": 4, "num_attention_heads": HEADS, "num_key_value_heads": KV, "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "vocab_size": VOCAB});
    std::fs::write(dense.join("config.json"), dense_config.to_string()).unwrap();

    for path in [&dir, &dense] {
        let model = LoadedModel::open(path).unwrap();
        settings.stream = Some(false);
        inference_engine::engine::resources::apply(settings);
        let resident = logits(&model, &ids);
        settings.stream = Some(true);
        inference_engine::engine::resources::apply(settings);
        let mut runtime = Runtime::new(&model, 64).unwrap();
        let streamed: Vec<Vec<f32>> = ids.iter().map(|id| runtime.forward(*id).unwrap().to_vec()).collect();
        assert_eq!(resident, streamed, "{} gives a different answer while streaming", path.display());
        let report = runtime.stream_report().unwrap();
        assert!(report.active);
        if path == &dir {
            assert_eq!(report.expert_hits + report.expert_misses, (ids.len() * 3 * 2) as u64, "{report:?}");
            assert!(report.lookahead_prefetches > 0, "{report:?}");
        }
        drop(runtime);
    }
    // The experts this run chose were learned and saved for the next run to pin.
    assert!(std::fs::read_dir(&usage).unwrap().count() >= 1);
    settings.stream = None;
    inference_engine::engine::resources::apply(settings);
    let model = LoadedModel::open(&dir).unwrap();
    let runtime = Runtime::new(&model, 64).unwrap();
    assert!(!runtime.stream_report().unwrap().active, "a model this small fits and must not stream");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dense);
    let _ = std::fs::remove_dir_all(&usage);
}
