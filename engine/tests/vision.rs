//! Tests of vision encoders against a plain reference, projector checks, bounded media decoding and embedding prefill
//! on a real model.

use image::codecs::gif::GifEncoder;
use image::{Delay, Frame, ImageFormat, Rgba, RgbaImage};
use inference_engine::vision::encoder::{self, Activation};
use inference_engine::vision::{Projector, VisionModel, media};
use std::io::Cursor;
use std::path::Path;

struct Writer {
    metadata: Vec<u8>,
    metadata_count: u64,
    infos: Vec<u8>,
    data: Vec<u8>,
    tensor_count: u64,
}

fn text(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

impl Writer {
    fn new() -> Self {
        Self { metadata: Vec::new(), metadata_count: 0, infos: Vec::new(), data: Vec::new(), tensor_count: 0 }
    }

    fn kv(&mut self, key: &str, kind: u32, payload: &[u8]) {
        self.metadata.extend_from_slice(&text(key));
        self.metadata.extend_from_slice(&kind.to_le_bytes());
        self.metadata.extend_from_slice(payload);
        self.metadata_count += 1;
    }

    fn string(&mut self, key: &str, value: &str) {
        self.kv(key, 8, &text(value));
    }

    fn number(&mut self, key: &str, value: u32) {
        self.kv(key, 4, &value.to_le_bytes());
    }

    fn float(&mut self, key: &str, value: f32) {
        self.kv(key, 6, &value.to_le_bytes());
    }

    fn flag(&mut self, key: &str, value: bool) {
        self.kv(key, 7, &[value as u8]);
    }

    fn floats(&mut self, key: &str, values: &[f32]) {
        let mut payload = 6u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        self.kv(key, 9, &payload);
    }

    fn tensor(&mut self, name: &str, dimensions: &[u64], values: &[f32]) {
        assert_eq!(dimensions.iter().product::<u64>() as usize, values.len(), "{name}");
        self.infos.extend_from_slice(&text(name));
        self.infos.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for dimension in dimensions {
            self.infos.extend_from_slice(&dimension.to_le_bytes());
        }
        self.infos.extend_from_slice(&0u32.to_le_bytes());
        self.infos.extend_from_slice(&(self.data.len() as u64).to_le_bytes());
        for value in values {
            self.data.extend_from_slice(&value.to_le_bytes());
        }
        while !self.data.len().is_multiple_of(32) {
            self.data.push(0);
        }
        self.tensor_count += 1;
    }

    fn write(&self, path: &Path) {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&self.tensor_count.to_le_bytes());
        out.extend_from_slice(&self.metadata_count.to_le_bytes());
        out.extend_from_slice(&self.metadata);
        out.extend_from_slice(&self.infos);
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(&self.data);
        std::fs::write(path, out).unwrap();
    }
}

struct Random(u64);

impl Random {
    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((self.0 >> 33) as f64 / (1u64 << 31) as f64) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Shape {
    projector: Projector,
    hidden: usize,
    heads: usize,
    blocks: usize,
    feed_forward: usize,
    image: usize,
    patch: usize,
    merge: usize,
    output: usize,
    class: bool,
    swapped_ffn: bool,
}

struct Reference {
    tensors: std::collections::HashMap<String, Vec<f32>>,
}

impl Reference {
    fn get(&self, name: &str) -> &[f32] {
        &self.tensors[name]
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

fn build(path: &Path, shape: Shape, seed: u64) -> Reference {
    let mut random = Random(seed);
    let mut writer = Writer::new();
    let mut tensors = std::collections::HashMap::new();
    let (h, ff) = (shape.hidden, shape.feed_forward);
    writer.string("general.architecture", "clip");
    writer.string(
        "clip.projector_type",
        match shape.projector {
            Projector::Mlp => "mlp",
            Projector::Idefics3 => "idefics3",
            Projector::InternVl => "internvl",
        },
    );
    writer.flag("clip.has_vision_encoder", true);
    writer.number("clip.vision.embedding_length", h as u32);
    writer.number("clip.vision.feed_forward_length", ff as u32);
    writer.number("clip.vision.block_count", shape.blocks as u32);
    writer.number("clip.vision.attention.head_count", shape.heads as u32);
    writer.float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    writer.number("clip.vision.image_size", shape.image as u32);
    writer.number("clip.vision.patch_size", shape.patch as u32);
    writer.floats("clip.vision.image_mean", &[0.48, 0.45, 0.40]);
    writer.floats("clip.vision.image_std", &[0.27, 0.26, 0.28]);
    if shape.projector != Projector::Mlp {
        writer.number("clip.vision.projector.scale_factor", shape.merge as u32);
        writer.flag("clip.use_gelu", true);
    }
    let mut add = |writer: &mut Writer, name: &str, dimensions: &[u64], scale: f32, values: Option<Vec<f32>>| {
        let values = values.unwrap_or_else(|| random.values(dimensions.iter().product::<u64>() as usize, scale));
        writer.tensor(name, dimensions, &values);
        tensors.insert(name.to_string(), values);
    };
    let grid = shape.image / shape.patch;
    let positions = grid * grid + usize::from(shape.class);
    add(&mut writer, "v.patch_embd.weight", &[shape.patch as u64, shape.patch as u64, 3, h as u64], 0.3, None);
    add(&mut writer, "v.patch_embd.bias", &[h as u64], 0.1, None);
    add(&mut writer, "v.position_embd.weight", &[h as u64, positions as u64], 0.2, None);
    if shape.class {
        add(&mut writer, "v.class_embd", &[h as u64], 0.2, None);
    }
    add(&mut writer, "v.pre_ln.weight", &[h as u64], 0.0, Some(vec![1.1; h]));
    add(&mut writer, "v.pre_ln.bias", &[h as u64], 0.05, None);
    for layer in 0..shape.blocks {
        for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            add(&mut writer, &format!("v.blk.{layer}.{name}.weight"), &[h as u64, h as u64], 0.4, None);
            add(&mut writer, &format!("v.blk.{layer}.{name}.bias"), &[h as u64], 0.05, None);
        }
        for name in ["ln1", "ln2"] {
            let weight = Random(seed + layer as u64 * 7 + name.len() as u64)
                .values(h, 0.2)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            add(&mut writer, &format!("v.blk.{layer}.{name}.weight"), &[h as u64], 0.0, Some(weight));
            add(&mut writer, &format!("v.blk.{layer}.{name}.bias"), &[h as u64], 0.05, None);
        }
        let (first, second) = if shape.swapped_ffn { ("ffn_down", "ffn_up") } else { ("ffn_up", "ffn_down") };
        add(&mut writer, &format!("v.blk.{layer}.{first}.weight"), &[h as u64, ff as u64], 0.3, None);
        add(&mut writer, &format!("v.blk.{layer}.{first}.bias"), &[ff as u64], 0.05, None);
        add(&mut writer, &format!("v.blk.{layer}.{second}.weight"), &[ff as u64, h as u64], 0.3, None);
        add(&mut writer, &format!("v.blk.{layer}.{second}.bias"), &[h as u64], 0.05, None);
    }
    let merged = h * shape.merge * shape.merge;
    match shape.projector {
        Projector::Mlp => {
            add(&mut writer, "mm.0.weight", &[h as u64, 12], 0.3, None);
            add(&mut writer, "mm.0.bias", &[12], 0.05, None);
            add(&mut writer, "mm.2.weight", &[12, shape.output as u64], 0.3, None);
            add(&mut writer, "mm.2.bias", &[shape.output as u64], 0.05, None);
        }
        Projector::Idefics3 => add(&mut writer, "mm.model.fc.weight", &[merged as u64, shape.output as u64], 0.3, None),
        Projector::InternVl => {
            add(&mut writer, "mm.model.mlp.0.weight", &[merged as u64], 0.0, Some(vec![0.9; merged]));
            add(&mut writer, "mm.model.mlp.0.bias", &[merged as u64], 0.05, None);
            add(&mut writer, "mm.model.mlp.1.weight", &[merged as u64, 10], 0.3, None);
            add(&mut writer, "mm.model.mlp.1.bias", &[10], 0.05, None);
            add(&mut writer, "mm.model.mlp.3.weight", &[10, shape.output as u64], 0.3, None);
            add(&mut writer, "mm.model.mlp.3.bias", &[shape.output as u64], 0.05, None);
        }
    }
    writer.write(path);
    Reference { tensors }
}

fn linear(weight: &[f32], bias: Option<&[f32]>, x: &[f64], rows: usize) -> Vec<f64> {
    let columns = x.len();
    (0..rows)
        .map(|r| {
            (0..columns).map(|k| weight[r * columns + k] as f64 * x[k]).sum::<f64>() + bias.map_or(0.0, |b| b[r] as f64)
        })
        .collect()
}

fn norm(x: &[f64], weight: &[f32], bias: &[f32], epsilon: f64) -> Vec<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / (variance + epsilon).sqrt() * weight[i] as f64 + bias[i] as f64)
        .collect()
}

fn act(x: f64, kind: Activation) -> f64 {
    match kind {
        Activation::Gelu => 0.5 * x * (1.0 + encoder::erf(x / std::f64::consts::SQRT_2)),
        Activation::QuickGelu => x / (1.0 + (-1.702 * x).exp()),
        Activation::Silu => x / (1.0 + (-x).exp()),
    }
}

fn reference_encode(model: &Reference, shape: Shape, pixels: &[f32], activation: Activation) -> Vec<f64> {
    let (h, s, p) = (shape.hidden, shape.image, shape.patch);
    let grid = s / p;
    let mut tokens: Vec<Vec<f64>> = Vec::new();
    if shape.class {
        tokens.push(model.get("v.class_embd").iter().map(|v| *v as f64).collect());
    }
    for y in 0..grid {
        for x in 0..grid {
            let mut vector = Vec::new();
            for c in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        vector.push(pixels[c * s * s + (y * p + ky) * s + x * p + kx] as f64);
                    }
                }
            }
            tokens.push(linear(model.get("v.patch_embd.weight"), Some(model.get("v.patch_embd.bias")), &vector, h));
        }
    }
    let position = model.get("v.position_embd.weight");
    for (t, token) in tokens.iter_mut().enumerate() {
        for k in 0..h {
            token[k] += position[t * h + k] as f64;
        }
        *token = norm(token, model.get("v.pre_ln.weight"), model.get("v.pre_ln.bias"), 1e-6);
    }
    let used = if shape.projector == Projector::Mlp { shape.blocks - 1 } else { shape.blocks };
    let head_dim = h / shape.heads;
    for layer in 0..used {
        let w = |name: &str| model.get(&format!("v.blk.{layer}.{name}"));
        let normed: Vec<Vec<f64>> = tokens.iter().map(|t| norm(t, w("ln1.weight"), w("ln1.bias"), 1e-6)).collect();
        let q: Vec<Vec<f64>> =
            normed.iter().map(|t| linear(w("attn_q.weight"), Some(w("attn_q.bias")), t, h)).collect();
        let k: Vec<Vec<f64>> =
            normed.iter().map(|t| linear(w("attn_k.weight"), Some(w("attn_k.bias")), t, h)).collect();
        let v: Vec<Vec<f64>> =
            normed.iter().map(|t| linear(w("attn_v.weight"), Some(w("attn_v.bias")), t, h)).collect();
        for i in 0..tokens.len() {
            let mut attended = vec![0.0; h];
            for head in 0..shape.heads {
                let o = head * head_dim;
                let scores: Vec<f64> = (0..tokens.len())
                    .map(|j| (0..head_dim).map(|d| q[i][o + d] * k[j][o + d]).sum::<f64>() / (head_dim as f64).sqrt())
                    .collect();
                let peak = scores.iter().cloned().fold(f64::MIN, f64::max);
                let total: f64 = scores.iter().map(|s| (s - peak).exp()).sum();
                for (j, score) in scores.iter().enumerate() {
                    for d in 0..head_dim {
                        attended[o + d] += (score - peak).exp() / total * v[j][o + d];
                    }
                }
            }
            let out = linear(w("attn_out.weight"), Some(w("attn_out.bias")), &attended, h);
            for d in 0..h {
                tokens[i][d] += out[d];
            }
        }
        let (first, second) = if shape.swapped_ffn { ("ffn_down", "ffn_up") } else { ("ffn_up", "ffn_down") };
        for token in tokens.iter_mut() {
            let normed = norm(token, w("ln2.weight"), w("ln2.bias"), 1e-6);
            let hidden: Vec<f64> =
                linear(w(&format!("{first}.weight")), Some(w(&format!("{first}.bias"))), &normed, shape.feed_forward)
                    .into_iter()
                    .map(|x| act(x, activation))
                    .collect();
            let out = linear(w(&format!("{second}.weight")), Some(w(&format!("{second}.bias"))), &hidden, h);
            for d in 0..h {
                token[d] += out[d];
            }
        }
    }
    if shape.class {
        tokens.remove(0);
    }
    let shuffled = |tokens: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let m = shape.merge;
        let side = grid / m;
        let mut out = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let mut vector = Vec::new();
                for i in 0..m {
                    for j in 0..m {
                        vector.extend_from_slice(&tokens[(y * m + i) * grid + x * m + j]);
                    }
                }
                out.push(vector);
            }
        }
        out
    };
    let projected: Vec<Vec<f64>> = match shape.projector {
        Projector::Mlp => tokens
            .iter()
            .map(|t| {
                linear(
                    model.get("mm.2.weight"),
                    Some(model.get("mm.2.bias")),
                    &linear(model.get("mm.0.weight"), Some(model.get("mm.0.bias")), t, 12)
                        .into_iter()
                        .map(|x| act(x, Activation::Gelu))
                        .collect::<Vec<_>>(),
                    shape.output,
                )
            })
            .collect(),
        Projector::Idefics3 => {
            shuffled(&tokens).iter().map(|t| linear(model.get("mm.model.fc.weight"), None, t, shape.output)).collect()
        }
        Projector::InternVl => shuffled(&tokens)
            .iter()
            .map(|t| {
                let normed = norm(t, model.get("mm.model.mlp.0.weight"), model.get("mm.model.mlp.0.bias"), 1e-5);
                let hidden: Vec<f64> =
                    linear(model.get("mm.model.mlp.1.weight"), Some(model.get("mm.model.mlp.1.bias")), &normed, 10)
                        .into_iter()
                        .map(|x| act(x, Activation::Gelu))
                        .collect();
                linear(
                    model.get("mm.model.mlp.3.weight"),
                    Some(model.get("mm.model.mlp.3.bias")),
                    &hidden,
                    shape.output,
                )
            })
            .collect(),
    };
    assert!(!model.has("mm.3.weight"));
    projected.into_iter().flatten().collect()
}

fn check(shape: Shape, activation: Activation, seed: u64) {
    let directory = extras::tmp::tempdir().unwrap();
    let path = directory.path().join("mmproj.gguf");
    let reference = build(&path, shape, seed);
    let model = VisionModel::open(&path).unwrap();
    let config = &model.config;
    assert_eq!(config.projector, shape.projector);
    assert_eq!(config.output_dim, shape.output);
    assert_eq!(config.activation, activation);
    let grid = shape.image / shape.patch;
    assert_eq!(config.tokens_per_image, (grid / shape.merge).pow(2));
    let images: Vec<Vec<f32>> =
        (0..3).map(|i| Random(seed * 31 + i).values(3 * shape.image * shape.image, 1.5)).collect();
    let per_image = config.tokens_per_image * config.output_dim;
    for (label, encoded) in
        [("default", model.encode(&images).unwrap()), ("host", model.encode_on_host(&images).unwrap())]
    {
        assert_eq!(encoded.len(), 3 * per_image);
        for (index, image) in images.iter().enumerate() {
            let expected = reference_encode(&reference, shape, image, activation);
            let actual = &encoded[index * per_image..(index + 1) * per_image];
            let worst = expected.iter().zip(actual).map(|(e, a)| (e - *a as f64).abs()).fold(0.0, f64::max);
            let scale = expected.iter().map(|e| e.abs()).fold(0.0, f64::max);
            assert!(
                worst <= 1e-4 * scale.max(1.0),
                "{label} image {index}: worst difference {worst} at output scale {scale}"
            );
        }
    }
}

#[test]
fn idefics3_encoder_matches_a_plain_reference() {
    check(
        Shape {
            projector: Projector::Idefics3,
            hidden: 8,
            heads: 2,
            blocks: 2,
            feed_forward: 20,
            image: 8,
            patch: 2,
            merge: 2,
            output: 6,
            class: false,
            swapped_ffn: true,
        },
        Activation::Gelu,
        3,
    );
}

#[test]
fn llava_mlp_encoder_skips_the_last_block_and_the_class_token() {
    check(
        Shape {
            projector: Projector::Mlp,
            hidden: 12,
            heads: 3,
            blocks: 3,
            feed_forward: 16,
            image: 12,
            patch: 3,
            merge: 1,
            output: 7,
            class: true,
            swapped_ffn: false,
        },
        Activation::QuickGelu,
        5,
    );
}

#[test]
fn internvl_encoder_merges_patches_and_normalizes_the_projection() {
    check(
        Shape {
            projector: Projector::InternVl,
            hidden: 8,
            heads: 4,
            blocks: 1,
            feed_forward: 24,
            image: 16,
            patch: 4,
            merge: 2,
            output: 5,
            class: true,
            swapped_ffn: false,
        },
        Activation::Gelu,
        9,
    );
}

#[test]
fn pixel_shuffle_keeps_row_major_blocks() {
    let states: Vec<f32> = (0..16).map(|x| x as f32).collect();
    let merged = encoder::pixel_shuffle(&states, 1, 4, 1, 2).unwrap();
    assert_eq!(merged, vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0, 12.0, 13.0, 10.0, 11.0, 14.0, 15.0]);
    assert!(encoder::pixel_shuffle(&states, 1, 4, 1, 3).is_err());
}

#[test]
fn gelu_matches_the_error_function_definition() {
    for (x, expected) in [(0.0f32, 0.0f32), (1.0, 0.841_344_7), (-1.0, -0.158_655_25), (2.5, 2.484_470_9)] {
        assert!((encoder::gelu(x) - expected).abs() < 1e-5, "gelu({x})");
    }
}

#[test]
fn malformed_projectors_are_rejected() {
    let directory = extras::tmp::tempdir().unwrap();
    let path = directory.path().join("bad.gguf");
    let shape = Shape {
        projector: Projector::Idefics3,
        hidden: 8,
        heads: 3,
        blocks: 1,
        feed_forward: 8,
        image: 8,
        patch: 2,
        merge: 2,
        output: 4,
        class: false,
        swapped_ffn: false,
    };
    build(&path, shape, 1);
    assert!(VisionModel::open(&path).err().expect("rejected").to_string().contains("not divisible"));
    let shape = Shape { heads: 2, merge: 3, ..shape };
    build(&path, shape, 1);
    assert!(VisionModel::open(&path).is_err());
    std::fs::write(&path, b"GGUF garbage").unwrap();
    assert!(VisionModel::open(&path).is_err());
}

fn png(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::new();
    RgbaImage::from_pixel(width, height, Rgba(color)).write_to(&mut Cursor::new(&mut out), ImageFormat::Png).unwrap();
    out
}

fn crc(bytes: &[u8]) -> u32 {
    let mut value = 0xffff_ffffu32;
    for byte in bytes {
        value ^= *byte as u32;
        for _ in 0..8 {
            value = if value & 1 == 1 { (value >> 1) ^ 0xedb8_8320 } else { value >> 1 };
        }
    }
    !value
}

#[test]
fn decompression_bombs_and_foreign_formats_are_refused_before_allocation() {
    let mut bomb = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = b"IHDR".to_vec();
    header.extend_from_slice(&60_000u32.to_be_bytes());
    header.extend_from_slice(&60_000u32.to_be_bytes());
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    bomb.extend_from_slice(&13u32.to_be_bytes());
    bomb.extend_from_slice(&header);
    bomb.extend_from_slice(&crc(&header).to_be_bytes());
    assert!(media::decode_image(&bomb).is_err());
    assert!(media::decode_image(b"BM\x00\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00").is_err());
    assert!(media::decode_image(b"not an image at all").is_err());
    let image = media::decode_image(&png(5, 3, [10, 20, 30, 255])).unwrap();
    assert_eq!((image.width(), image.height(), image.get_pixel(0, 0).0), (5, 3, [10, 20, 30]));
    let mut truncated = png(64, 64, [1, 2, 3, 255]);
    truncated.truncate(truncated.len() / 2);
    assert!(media::decode_image(&truncated).is_err());
}

fn gif(path: &Path, colors: &[[u8; 4]]) {
    let mut bytes = Vec::new();
    {
        let mut encoder = GifEncoder::new(&mut bytes);
        let frames = colors.iter().map(|color| {
            Frame::from_parts(RgbaImage::from_pixel(32, 24, Rgba(*color)), 0, 0, Delay::from_numer_denom_ms(100, 1))
        });
        encoder.encode_frames(frames).unwrap();
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn animations_are_sampled_evenly_and_still_frames_are_dropped() {
    let directory = extras::tmp::tempdir().unwrap();
    let moving = directory.path().join("moving.gif");
    let colors: Vec<[u8; 4]> =
        (0..20u8).map(|i| [i * 12, 255 - i * 12, ((u16::from(i) * 37) % 255) as u8, 255]).collect();
    gif(&moving, &colors);
    let loaded = media::load(&moving, 4).unwrap();
    assert!(loaded.video);
    assert_eq!(loaded.source_frames, 20);
    assert_eq!(loaded.frames.len(), 4);
    let stamps: Vec<u64> = loaded.frames.iter().map(|f| f.timestamp_ms).collect();
    assert_eq!(stamps, vec![200, 700, 1200, 1700]);
    assert!((loaded.frames[0].image.get_pixel(0, 0).0[0] as i32 - colors[2][0] as i32).abs() <= 6);
    let still = directory.path().join("still.gif");
    gif(&still, &[[40, 80, 120, 255]; 10]);
    let loaded = media::load(&still, 8).unwrap();
    assert_eq!((loaded.frames.len(), loaded.skipped_duplicates), (1, 7));
    assert_eq!(media::pick(100, 4), vec![12, 37, 62, 87]);
    assert_eq!(media::pick(3, 8), vec![0, 1, 2]);
}

#[test]
fn frame_folders_and_png_streams_are_bounded() {
    let directory = extras::tmp::tempdir().unwrap();
    for index in 0..6u8 {
        std::fs::write(directory.path().join(format!("{index:03}.png")), png(8, 8, [index * 40, 0, 0, 255])).unwrap();
    }
    std::fs::write(directory.path().join("notes.txt"), "ignored").unwrap();
    let loaded = media::load(directory.path(), 3).unwrap();
    assert_eq!((loaded.source_frames, loaded.frames.len()), (6, 3));
    let mut stream = png(4, 4, [1, 1, 1, 255]);
    stream.extend(png(4, 4, [2, 2, 2, 255]));
    assert_eq!(media::split_png_stream(&stream).unwrap().len(), 2);
    stream.truncate(stream.len() - 5);
    assert!(media::split_png_stream(&stream).is_err());
    assert!(media::split_png_stream(b"garbage").is_err());
}

#[test]
fn embedding_prefill_reproduces_token_prefill_on_a_real_model() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!("skipped: {} is not present", path.display());
        return;
    }
    let model = inference_engine::engine::model::LoadedModel::open(&path).unwrap();
    let tokens = model.tokenizer.encode("The quick brown fox jumps over the lazy dog because", true);
    let (head, last) = tokens.split_at(tokens.len() - 1);
    let mut by_token = inference_engine::engine::forward::Runtime::new(&model, 128).unwrap();
    by_token.prefill(head).unwrap();
    let expected = by_token.forward(last[0]).unwrap().to_vec();
    let table = model.weights.get("token_embd.weight").unwrap();
    let width = model.config.embedding;
    let mut rows = vec![0.0f32; head.len() * width];
    for (index, token) in head.iter().enumerate() {
        inference_engine::engine::quant::dequantize(
            table.kind,
            table.row(*token as usize).unwrap(),
            &mut rows[index * width..(index + 1) * width],
        )
        .unwrap();
    }
    let mut by_embedding = inference_engine::engine::forward::Runtime::new(&model, 128).unwrap();
    by_embedding.prefill_embeddings(&rows[..3 * width]).unwrap();
    by_embedding.prefill(&head[3..5]).unwrap();
    by_embedding.prefill_embeddings(&rows[5 * width..]).unwrap();
    let actual = by_embedding.forward(last[0]).unwrap().to_vec();
    assert_eq!(expected, actual);
    assert!(by_embedding.prefill_embeddings(&rows[..width - 1]).is_err());
    let mut poisoned = rows[..width].to_vec();
    poisoned[7] = f32::NAN;
    assert!(by_embedding.prefill_embeddings(&poisoned).is_err());
}
