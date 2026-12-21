//! WGSL compute shaders for the portable GPU backend. Weights stay in their GGUF block layout and are decoded in the
//! shader, so uploading a model is a copy and every quantized format keeps its size in VRAM.

use super::gguf::GgmlType;

pub const COMMON: &str = r#"
struct Params {
    a: u32, b: u32, c: u32, d: u32,
    e: u32, f: u32, g: u32, h: u32,
    x: f32, y: f32, z: f32, w: f32,
};
/// Window slots beyond the window itself, one prompt run's worth (PROMPT_ROWS in gpu_program.rs).
const RING_SLACK: u32 = 64u;
struct Token {
    position: u32, length: u32, pad0: u32, pad1: u32,
};
"#;

/// Byte, half and float readers over a weight buffer of 32-bit words, with the row's start in bytes.
const READERS: &str = r#"
fn x4(i: u32) -> vec4<f32> { return vec4<f32>(xs[i], xs[i + 1u], xs[i + 2u], xs[i + 3u]); }
fn byte_at(o: u32) -> u32 { return (wt[o >> 2u] >> ((o & 3u) * 8u)) & 0xffu; }
fn half_at(o: u32) -> f32 { return unpack2x16float(byte_at(o) | (byte_at(o + 1u) << 8u)).x; }
// Four bytes from any byte offset (Q6_K blocks are 210 bytes, so they are not always word aligned).
fn word_at(o: u32) -> u32 {
    let shift = (o & 3u) * 8u;
    let low = wt[o >> 2u];
    if (shift == 0u) { return low; }
    return (low >> shift) | (wt[(o >> 2u) + 1u] << (32u - shift));
}
fn sbyte_at(o: u32) -> f32 { let v = byte_at(o); return f32(select(i32(v), i32(v) - 256, v > 127u)); }
fn scale_min(j: u32, s: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(byte_at(s + j) & 63u), f32(byte_at(s + j + 4u) & 63u));
    }
    let lo = (byte_at(s + j + 4u) & 0x0fu) | ((byte_at(s + j - 4u) >> 6u) << 4u);
    let hi = (byte_at(s + j + 4u) >> 4u) | ((byte_at(s + j) >> 6u) << 4u);
    return vec2<f32>(f32(lo), f32(hi));
}
"#;

/// The dot product of one group of 32 weights (group `g` of the row starting at byte `row`) with `xs[xo..xo+32]`.
fn group_dot(kind: GgmlType) -> Option<&'static str> {
    Some(match kind {
        GgmlType::F32 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    var s = 0.0;
    let base = (row >> 2u) + g * 32u;
    for (var i = 0u; i < 32u; i++) { s += bitcast<f32>(wt[base + i]) * xs[xo + i]; }
    return s;
}"#
        }
        GgmlType::F16 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    var s = 0.0;
    let base = row + g * 64u;
    for (var w = 0u; w < 16u; w++) {
        let h = unpack2x16float(word_at(base + w * 4u));
        s += h.x * xs[xo + w * 2u] + h.y * xs[xo + w * 2u + 1u];
    }
    return s;
}"#
        }
        GgmlType::Bf16 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    var s = 0.0;
    let base = row + g * 64u;
    for (var i = 0u; i < 32u; i++) {
        let bits = byte_at(base + i * 2u) | (byte_at(base + i * 2u + 1u) << 8u);
        s += bitcast<f32>(bits << 16u) * xs[xo + i];
    }
    return s;
}"#
        }
        GgmlType::Q8_0 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 34u;
    var s = 0.0;
    for (var w = 0u; w < 8u; w++) {
        let word = vec4<u32>(word_at(b + 2u + w * 4u)) << vec4<u32>(24u, 16u, 8u, 0u);
        let v = bitcast<vec4<i32>>(word) >> vec4<u32>(24u);
        s += dot(vec4<f32>(v), x4(xo + w * 4u));
    }
    return half_at(b) * s;
}"#
        }
        GgmlType::Q4_0 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 18u;
    var s = 0.0;
    for (var w = 0u; w < 4u; w++) {
        let v = vec4<u32>(word_at(b + 2u + w * 4u)) >> vec4<u32>(0u, 8u, 16u, 24u);
        let lo = vec4<f32>(v & vec4<u32>(15u)) - 8.0;
        let hi = vec4<f32>((v >> vec4<u32>(4u)) & vec4<u32>(15u)) - 8.0;
        s += dot(lo, x4(xo + w * 4u)) + dot(hi, x4(xo + 16u + w * 4u));
    }
    return half_at(b) * s;
}"#
        }
        GgmlType::Q4K => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 144u;
    let j = g % 8u;
    let sm = scale_min(j, b + 4u);
    let d = half_at(b) * sm.x;
    let m = half_at(b + 2u) * sm.y;
    let q = b + 16u + (j / 2u) * 32u;
    let shift = (j % 2u) * 4u;
    var s = 0.0;
    var t = 0.0;
    // Four packed bytes per load instead of one load per byte.
    for (var w = 0u; w < 8u; w++) {
        let word = word_at(q + w * 4u);
        let x = x4(xo + w * 4u);
        let n = (vec4<u32>(word) >> (vec4<u32>(shift) + vec4<u32>(0u, 8u, 16u, 24u))) & vec4<u32>(15u);
        s += dot(vec4<f32>(n), x);
        t += dot(x, vec4<f32>(1.0));
    }
    return d * s - m * t;
}"#
        }
        GgmlType::Q5K => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 176u;
    let j = g % 8u;
    let sm = scale_min(j, b + 4u);
    let d = half_at(b) * sm.x;
    let m = half_at(b + 2u) * sm.y;
    let q = b + 48u + (j / 2u) * 32u;
    let shift = (j % 2u) * 4u;
    var s = 0.0;
    var t = 0.0;
    for (var w = 0u; w < 8u; w++) {
        let word = word_at(q + w * 4u);
        let bits = word_at(b + 16u + w * 4u);
        for (var k = 0u; k < 4u; k++) {
            let x = xs[xo + w * 4u + k];
            let hb = (bits >> (k * 8u + j)) & 1u;
            s += f32(((word >> (shift + k * 8u)) & 0x0fu) | (hb << 4u)) * x;
            t += x;
        }
    }
    return d * s - m * t;
}"#
        }
        GgmlType::Q6K => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 210u;
    let j = g % 8u;
    let half = j / 4u;
    let lane = j % 4u;
    let ql = b + half * 64u + (lane % 2u) * 32u;
    let qh = b + 128u + half * 32u;
    let shift = (lane / 2u) * 4u;
    let d = half_at(b + 208u);
    let s0 = d * sbyte_at(b + 192u + half * 8u + lane * 2u);
    let s1 = d * sbyte_at(b + 192u + half * 8u + lane * 2u + 1u);
    var lo = 0.0;
    var hi = 0.0;
    for (var w = 0u; w < 8u; w++) {
        let low = word_at(ql + w * 4u);
        let high = word_at(qh + w * 4u);
        let bytes = vec4<u32>(0u, 8u, 16u, 24u);
        let four = (vec4<u32>(low) >> (vec4<u32>(shift) + bytes)) & vec4<u32>(15u);
        let two = (vec4<u32>(high) >> (vec4<u32>(lane * 2u) + bytes)) & vec4<u32>(3u);
        let product = dot(vec4<f32>(four | (two << vec4<u32>(4u))) - 32.0, x4(xo + w * 4u));
        if (w < 4u) { lo += product; } else { hi += product; }
    }
    return s0 * lo + s1 * hi;
}"#
        }
        GgmlType::Q4_1 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 20u;
    var s = 0.0;
    var t = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = byte_at(b + 4u + i);
        let x0 = xs[xo + i];
        let x1 = xs[xo + 16u + i];
        s += f32(v & 0x0fu) * x0 + f32(v >> 4u) * x1;
        t += x0 + x1;
    }
    return half_at(b) * s + half_at(b + 2u) * t;
}"#
        }
        GgmlType::Q5_0 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 22u;
    let qh = word_at(b + 2u);
    var s = 0.0;
    for (var w = 0u; w < 4u; w++) {
        let v = vec4<u32>(word_at(b + 6u + w * 4u)) >> vec4<u32>(0u, 8u, 16u, 24u);
        let low_bit = (vec4<u32>(qh >> (w * 4u)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
        let high_bit = (vec4<u32>(qh >> (w * 4u + 16u)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
        let lo = (v & vec4<u32>(15u)) | (low_bit << vec4<u32>(4u));
        let hi = ((v >> vec4<u32>(4u)) & vec4<u32>(15u)) | (high_bit << vec4<u32>(4u));
        s += dot(vec4<f32>(lo) - 16.0, x4(xo + w * 4u)) + dot(vec4<f32>(hi) - 16.0, x4(xo + 16u + w * 4u));
    }
    return half_at(b) * s;
}"#
        }
        GgmlType::Q5_1 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 24u;
    let qh = word_at(b + 4u);
    var s = 0.0;
    var t = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = byte_at(b + 8u + i);
        let lo = (v & 0x0fu) | (((qh >> i) & 1u) << 4u);
        let hi = (v >> 4u) | (((qh >> (i + 16u)) & 1u) << 4u);
        let x0 = xs[xo + i];
        let x1 = xs[xo + 16u + i];
        s += f32(lo) * x0 + f32(hi) * x1;
        t += x0 + x1;
    }
    return half_at(b) * s + half_at(b + 2u) * t;
}"#
        }
        GgmlType::Q2K => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 84u;
    let j = g % 8u;
    let part = j / 4u;
    let shift = (j % 4u) * 2u;
    let d = half_at(b + 80u);
    let dmin = half_at(b + 82u);
    var s = 0.0;
    for (var h = 0u; h < 2u; h++) {
        let sc = byte_at(b + part * 8u + (j % 4u) * 2u + h);
        var q = 0.0;
        var t = 0.0;
        for (var i = 0u; i < 16u; i++) {
            let x = xs[xo + h * 16u + i];
            q += f32((byte_at(b + 16u + part * 32u + h * 16u + i) >> shift) & 3u) * x;
            t += x;
        }
        s += d * f32(sc & 0x0fu) * q - dmin * f32(sc >> 4u) * t;
    }
    return s;
}"#
        }
        GgmlType::Q3K => {
            r#"
fn q3_scale(o: u32, k: u32) -> f32 {
    let a0 = word_at(o);
    let a1 = word_at(o + 4u);
    let tmp = word_at(o + 8u);
    var w = 0u;
    switch (k / 4u) {
        case 0u: { w = (a0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u); }
        case 1u: { w = (a1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u); }
        case 2u: { w = ((a0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u); }
        default: { w = ((a1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u); }
    }
    return f32((w >> ((k % 4u) * 8u)) & 0xffu) - 32.0;
}
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 110u;
    let j = g % 8u;
    let part = j / 4u;
    let shift = (j % 4u) * 2u;
    let mask = 1u << (part * 4u + j % 4u);
    let d = half_at(b + 108u);
    var s = 0.0;
    for (var h = 0u; h < 2u; h++) {
        var q = 0.0;
        for (var i = 0u; i < 16u; i++) {
            let at = h * 16u + i;
            var v = i32((byte_at(b + 32u + part * 32u + at) >> shift) & 3u);
            if ((byte_at(b + at) & mask) == 0u) { v -= 4; }
            q += f32(v) * xs[xo + at];
        }
        s += d * q3_scale(b + 96u, part * 8u + (j % 4u) * 2u + h) * q;
    }
    return s;
}"#
        }
        GgmlType::Iq4Nl => {
            r#"
const IQ4: array<f32, 16> = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 18u;
    var s = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = byte_at(b + 2u + i);
        s += IQ4[v & 0x0fu] * xs[xo + i] + IQ4[v >> 4u] * xs[xo + 16u + i];
    }
    return half_at(b) * s;
}"#
        }
        GgmlType::Iq4Xs => {
            r#"
const IQ4: array<f32, 16> = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 136u;
    let ib = g % 8u;
    let high = byte_at(b + 2u) | (byte_at(b + 3u) << 8u);
    let ls = ((byte_at(b + 4u + ib / 2u) >> (4u * (ib % 2u))) & 0x0fu) | (((high >> (2u * ib)) & 3u) << 4u);
    let q = b + 8u + 16u * ib;
    var s = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = byte_at(q + i);
        s += IQ4[v & 0x0fu] * xs[xo + i] + IQ4[v >> 4u] * xs[xo + 16u + i];
    }
    return half_at(b) * (f32(ls) - 32.0) * s;
}"#
        }
        GgmlType::Mxfp4 => {
            r#"
const FP4: array<f32, 16> = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 17u;
    let e = byte_at(b);
    var d = bitcast<f32>((e - 1u) << 23u);
    if (e < 2u) { d = bitcast<f32>(0x00200000u << e); }
    var s = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = byte_at(b + 1u + i);
        s += FP4[v & 0x0fu] * xs[xo + i] + FP4[v >> 4u] * xs[xo + 16u + i];
    }
    return d * s;
}"#
        }
        GgmlType::Nvfp4 => {
            r#"
const FP4: array<f32, 16> = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
fn ue4m3_half(x: u32) -> f32 {
    if (x == 0u || x == 0x7fu) { return 0.0; }
    let e = (x >> 3u) & 15u;
    let m = f32(x & 7u);
    if (e == 0u) { return m * exp2(-10.0); }
    return (1.0 + m / 8.0) * exp2(f32(e) - 8.0);
}
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 2u) * 36u;
    var s = 0.0;
    for (var k = 0u; k < 2u; k++) {
        let sub = (g % 2u) * 2u + k;
        let d = ue4m3_half(byte_at(b + sub));
        var t = 0.0;
        for (var j = 0u; j < 8u; j++) {
            let v = byte_at(b + 4u + sub * 8u + j);
            t += FP4[v & 0x0fu] * xs[xo + k * 16u + j] + FP4[v >> 4u] * xs[xo + k * 16u + 8u + j];
        }
        s += d * t;
    }
    return s;
}"#
        }
        GgmlType::Tq2_0 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 66u;
    let j = g % 8u;
    let base = b + (j / 4u) * 32u;
    let shift = (j % 4u) * 2u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) { s += (f32((byte_at(base + i) >> shift) & 3u) - 1.0) * xs[xo + i]; }
    return half_at(b + 64u) * s;
}"#
        }
        GgmlType::Tq1_0 => {
            r#"
const POW3: array<u32, 6> = array<u32, 6>(1u, 3u, 9u, 27u, 81u, 243u);
fn trit(v: u32, n: u32) -> f32 { let q = (v * POW3[n]) & 0xffu; return f32((q * 3u) >> 8u) - 1.0; }
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 8u) * 54u;
    let j = g % 8u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) {
        var t = 0.0;
        if (j < 5u) {
            t = trit(byte_at(b + i), j);
        } else {
            let v = 160u + (j - 5u) * 32u + i;
            if (v < 240u) { t = trit(byte_at(b + 32u + (v - 160u) % 16u), (v - 160u) / 16u); } else { t = trit(byte_at(b + 48u + (v - 240u) % 4u), (v - 240u) / 4u); }
        }
        s += t * xs[xo + i];
    }
    return half_at(b + 52u) * s;
}"#
        }
        GgmlType::Q1_0 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 4u) * 18u;
    let base = (g % 4u) * 32u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let k = base + i;
        let bit = (byte_at(b + 2u + k / 8u) >> (k % 8u)) & 1u;
        s += select(-xs[xo + i], xs[xo + i], bit == 1u);
    }
    return half_at(b) * s;
}"#
        }
        GgmlType::Q2_0 => {
            r#"
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + (g / 2u) * 18u;
    let base = (g % 2u) * 32u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let k = base + i;
        s += (f32((byte_at(b + 2u + k / 4u) >> ((k % 4u) * 2u)) & 3u) - 1.0) * xs[xo + i];
    }
    return half_at(b) * s;
}"#
        }
        GgmlType::F8E4m3 => {
            r#"
fn e4m3(x: u32) -> f32 {
    let e = (x >> 3u) & 15u;
    let m = f32(x & 7u);
    var v = (1.0 + m / 8.0) * exp2(f32(e) - 7.0);
    if (e == 0u) { v = m * exp2(-9.0); }
    return select(v, -v, (x & 0x80u) != 0u);
}
fn group_dot(row: u32, g: u32, xo: u32) -> f32 {
    let b = row + g * 32u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) { s += e4m3(byte_at(b + i)) * xs[xo + i]; }
    return s;
}"#
        }
        _ => return None,
    })
}

pub fn supported(kind: GgmlType) -> bool {
    group_dot(kind).is_some()
}

/// Matrix-vector product: one workgroup per output row, 64 threads over the row's groups of 32, a shared-memory sum.
/// `a` rows, `b` columns, `c` row bytes, `d` accumulate into the output, `e` output offset, `f` rows per dispatch row.
pub fn gemv(kind: GgmlType) -> Option<String> {
    let dot = group_dot(kind)?;
    Some(format!(
        r#"
@group(0) @binding(0) var<storage, read> wt: array<u32>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read_write> ys: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> partial: array<f32, 64>;
{READERS}
{dot}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let r = wg.x + wg.y * p.f;
    if (r >= p.a) {{ return; }}
    let groups = p.b / 32u;
    let row = r * p.c;
    var s = 0.0;
    for (var g = lid.x; g < groups; g += 64u) {{ s += group_dot(row, g, g * 32u); }}
    partial[lid.x] = s;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (lid.x < stride) {{ partial[lid.x] += partial[lid.x + stride]; }}
        workgroupBarrier();
    }}
    if (lid.x == 0u) {{
        let o = p.e + r;
        if (p.d == 1u) {{ ys[o] = ys[o] + partial[0]; }} else {{ ys[o] = partial[0]; }}
    }}
}}
"#
    ))
}

/// The same product for a batch of inputs: the workgroup's `z` picks the token, whose input starts at `z * b` and
/// whose output row starts at `z * g` (`g` the rows of the whole request, `e` this buffer's first row in it). The
/// generic path uses it for prompts, where one weight read serves every token of the batch from the GPU's cache.
pub fn gemv_rows(kind: GgmlType) -> Option<String> {
    let dot = group_dot(kind)?;
    Some(format!(
        r#"
@group(0) @binding(0) var<storage, read> wt: array<u32>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read_write> ys: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
{READERS}
{dot}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let r = id.x;
    if (r >= p.a) {{ return; }}
    let groups = p.b / 32u;
    let row = r * p.c;
    var s = 0.0;
    for (var g = 0u; g < groups; g++) {{ s += group_dot(row, g, g * 32u); }}
    let o = p.e + r;
    if (p.d == 1u) {{ ys[o] = ys[o] + s; }} else {{ ys[o] = s; }}
}}
"#
    ))
}

pub fn gemm(kind: GgmlType) -> Option<String> {
    let dot = group_dot(kind)?;
    Some(format!(
        r#"
@group(0) @binding(0) var<storage, read> wt: array<u32>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read_write> ys: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> partial: array<f32, 64>;
{READERS}
{dot}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let r = wg.x + wg.y * p.f;
    if (r >= p.a) {{ return; }}
    let groups = p.b / 32u;
    let row = r * p.c;
    let xo = wg.z * p.b;
    var s = 0.0;
    for (var g = lid.x; g < groups; g += 64u) {{ s += group_dot(row, g, xo + g * 32u); }}
    partial[lid.x] = s;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (lid.x < stride) {{ partial[lid.x] += partial[lid.x + stride]; }}
        workgroupBarrier();
    }}
    if (lid.x == 0u) {{
        ys[wg.z * p.g + p.e + r] = partial[0];
    }}
}}
"#
    ))
}

/// RMS norm of `a` values over `b` heads (`a` per head; one head for a whole vector), weight per position in a head.
pub const RMS_NORM: &str = r#"
@group(0) @binding(0) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> ys: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> partial: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = p.a;
    let base = wg.x * n;
    var s = 0.0;
    for (var i = lid.x; i < n; i += 256u) { let v = xs[base + i]; s += v * v; }
    partial[lid.x] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] += partial[lid.x + stride]; }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(partial[0] / f32(n) + p.x);
    for (var i = lid.x; i < n; i += 256u) { ys[base + i] = xs[base + i] * scale * weight[i]; }
}
"#;

/// Adds a bias vector of `a` values.
pub const ADD: &str = r#"
@group(0) @binding(0) var<storage, read_write> ys: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.a) { ys[id.x] = ys[id.x] + bias[id.x]; }
}
"#;

/// Rotary position embedding over `a` heads of `b` dimensions; `c` is 1 for interleaved pairs, 0 for split halves.
/// The sines start at `d` and the cosines at `e` in the angles buffer (Gemma 3 keeps a second table for its
/// sliding-window layers there).
pub const ROPE: &str = r#"
@group(0) @binding(0) var<storage, read_write> ys: array<f32>;
@group(0) @binding(1) var<storage, read> angles: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let half = p.b / 2u;
    if (id.x >= p.a * half) { return; }
    let head = id.x / half;
    let i = id.x % half;
    let s = angles[p.d + i];
    let c = angles[p.e + i];
    var l = head * p.b + i;
    var r = l + half;
    if (p.c == 1u) { l = head * p.b + i * 2u; r = l + 1u; }
    let left = ys[l];
    let right = ys[r];
    ys[l] = left * c - right * s;
    ys[r] = left * s + right * c;
}
"#;

/// Stores this position's key and value (`a` values each) in the layer's half-precision cache.
pub const KV_STORE: &str = r#"
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;
@group(0) @binding(5) var<uniform> t: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pairs = p.a / 2u;
    if (id.x >= pairs) { return; }
    let at = t.position * pairs + id.x;
    kc[at] = pack2x16float(vec2<f32>(k[id.x * 2u], k[id.x * 2u + 1u]));
    vc[at] = pack2x16float(vec2<f32>(v[id.x * 2u], v[id.x * 2u + 1u]));
}
"#;

/// Attention for one head per workgroup: `a` heads, `b` head size, `c` heads per key head, `d` key width, `e` scores
/// stride; scores go through a scratch row so any context length fits. `x` is the query scale (0 for one over the
/// root of the head size), `y` a softcap on the scores (0 for none), `z` the sliding window (0 for all positions) and
/// `w` 1 for layers Reach's query sharpening skips.
pub const ATTENTION: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<u32>;
@group(0) @binding(2) var<storage, read> vc: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> t: Token;
var<workgroup> partial: array<f32, 64>;
fn kv(buf: u32, index: u32) -> f32 {
    var word = 0u;
    if (buf == 0u) { word = kc[index >> 1u]; } else { word = vc[index >> 1u]; }
    let both = unpack2x16float(word);
    return select(both.x, both.y, (index & 1u) == 1u);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let head = wg.x;
    let hd = p.b;
    let kvh = head / p.c;
    let len = t.length;
    let sbase = head * p.e;
    // Reach sharpens queries past the trained length (the token's third word); local-table layers (w = 1) do not.
    let sharpen = select(1.0, bitcast<f32>(t.pad0), t.pad0 != 0u && p.w == 0.0);
    let scale = select(1.0 / sqrt(f32(hd)), p.x, p.x > 0.0) * sharpen;
    let span = u32(p.z);
    let lo = select(0u, len - span, span > 0u && len > span);
    var peak = -3.4e38;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        var s = 0.0;
        let kb = pos * p.d + kvh * hd;
        for (var i = 0u; i < hd; i++) { s += q[head * hd + i] * kv(0u, kb + i); }
        s = s * scale;
        if (p.y > 0.0) { s = tanh(s / p.y) * p.y; }
        scores[sbase + pos] = s;
        peak = max(peak, s);
    }
    partial[lid.x] = peak;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] = max(partial[lid.x], partial[lid.x + stride]); }
        workgroupBarrier();
    }
    let top = partial[0];
    workgroupBarrier();
    var total = 0.0;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        let e = exp(scores[sbase + pos] - top);
        scores[sbase + pos] = e;
        total += e;
    }
    partial[lid.x] = total;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] += partial[lid.x + stride]; }
        workgroupBarrier();
    }
    let inverse = select(0.0, 1.0 / partial[0], partial[0] > 0.0);
    storageBarrier();
    for (var i = lid.x; i < hd; i += 64u) {
        var acc = 0.0;
        for (var pos = lo; pos < len; pos++) { acc += scores[sbase + pos] * inverse * kv(1u, pos * p.d + kvh * hd + i); }
        out[head * hd + i] = acc;
    }
}
"#;

/// Packs this position's key and value into the compressed cache, one invocation per group of 32 values: the group
/// is turned by a Walsh-Hadamard transform and stored as 4- or 8-bit steps above a minimum (`b` bits). The values
/// also go to a half-precision window holding the first `e` positions and the newest `c`, whose slots carry the
/// position that wrote them, so a cache cut back to an earlier length never reads a stale row.
/// `a` key width, `d` capacity.
pub const KV_STORE_PACKED: &str = r#"
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> kvq: array<u32>;
@group(0) @binding(3) var<storage, read_write> kvs: array<u32>;
@group(0) @binding(4) var<storage, read_write> kvf: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> t: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let groups = p.a / 32u;
    if (id.x >= groups * 2u) { return; }
    let which = id.x / groups;
    let g = id.x % groups;
    let pos = t.position;
    var vals: array<f32, 32>;
    for (var i = 0u; i < 32u; i++) {
        if (which == 0u) { vals[i] = k[g * 32u + i]; } else { vals[i] = v[g * 32u + i]; }
    }
    var slot = pos;
    if (pos >= p.e) { slot = p.e + pos % p.c; }
    let fbase = ((which * (p.e + p.c) + slot) * p.a + g * 32u) / 2u;
    for (var j = 0u; j < 16u; j++) { kvf[fbase + j] = pack2x16float(vec2<f32>(vals[j * 2u], vals[j * 2u + 1u])); }
    if (pos >= p.e && id.x == 0u) { kvs[2u * p.d * groups + pos % p.c] = pos + 1u; }
    var span = 1u;
    while (span < 32u) {
        for (var start = 0u; start < 32u; start += span * 2u) {
            for (var i = start; i < start + span; i++) {
                let a = vals[i];
                let b = vals[i + span];
                vals[i] = a + b;
                vals[i + span] = a - b;
            }
        }
        span *= 2u;
    }
    var low = 3.4e38;
    var high = -3.4e38;
    for (var i = 0u; i < 32u; i++) {
        vals[i] = vals[i] * 0.17677669529663687;
        low = min(low, vals[i]);
        high = max(high, vals[i]);
    }
    var levels = 15.0;
    if (p.b == 8u) { levels = 255.0; }
    low = unpack2x16float(pack2x16float(vec2<f32>(low, 0.0))).x;
    let scale = unpack2x16float(pack2x16float(vec2<f32>((high - low) / levels, 0.0))).x;
    let inverse = select(0.0, 1.0 / scale, scale > 0.0);
    let index = (which * p.d + pos) * groups + g;
    kvs[index] = pack2x16float(vec2<f32>(scale, low));
    let per = 32u / p.b;
    for (var w = 0u; w < p.b; w++) {
        var word = 0u;
        for (var n = 0u; n < per; n++) {
            let q = u32(clamp(round((vals[w * per + n] - low) * inverse), 0.0, levels));
            word = word | (q << (n * p.b));
        }
        kvq[index * p.b + w] = word;
    }
}
"#;

/// Attention over the compressed cache, one head per workgroup. A packed key group is turned, so its dot product
/// with the query equals the turned query's with the stored steps; the packed values are summed turned and turned
/// back once at the end. Rows in the half-precision window are read as they are. `a` heads, `b` head size (a
/// multiple of 32, at most 256), `c` heads per key head, `d` key width, `e` capacity, `f` bits, `g` window, `h` first
/// rows kept.
pub const ATTENTION_PACKED: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kvq: array<u32>;
@group(0) @binding(2) var<storage, read> kvs: array<u32>;
@group(0) @binding(3) var<storage, read> kvf: array<u32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;
@group(0) @binding(7) var<uniform> t: Token;
var<workgroup> partial: array<f32, 64>;
var<workgroup> turned: array<f32, 256>;
var<workgroup> summed: array<f32, 256>;
fn hadamard(i: u32, j: u32) -> f32 { return 0.17677669529663687 - 0.35355339059327373 * f32(countOneBits(i & j) & 1u); }
/// The half-precision window slot of `pos`, or a value past it when the row must come from the packed store.
fn window(pos: u32, len: u32) -> u32 {
    if (pos < p.h) { return pos; }
    let slot = pos % p.g;
    if (pos + p.g - RING_SLACK >= len && kvs[2u * p.e * (p.d / 32u) + slot] == pos + 1u) { return p.h + slot; }
    return 0xffffffffu;
}
fn half(which: u32, slot: u32, at: u32) -> f32 {
    let index = (which * (p.h + p.g) + slot) * p.d + at;
    let both = unpack2x16float(kvf[index >> 1u]);
    return select(both.x, both.y, (index & 1u) == 1u);
}
fn step(index: u32, j: u32) -> f32 {
    let per = 32u / p.f;
    let word = kvq[index * p.f + j / per];
    return f32((word >> ((j % per) * p.f)) & ((1u << p.f) - 1u));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let head = wg.x;
    let hd = p.b;
    let kvh = head / p.c;
    let len = t.length;
    let groups = p.d / 32u;
    let first = kvh * hd / 32u;
    let sbase = head * p.e;
    // Reach sharpens queries past the trained length (the token's third word); local-table layers (w = 1) do not.
    let sharpen = select(1.0, bitcast<f32>(t.pad0), t.pad0 != 0u && p.w == 0.0);
    let scale = select(1.0 / sqrt(f32(hd)), p.x, p.x > 0.0) * sharpen;
    let span = u32(p.z);
    let lo = select(0u, len - span, span > 0u && len > span);
    for (var i = lid.x; i < hd; i += 64u) {
        let base = head * hd + i - i % 32u;
        var s = 0.0;
        for (var j = 0u; j < 32u; j++) { s += hadamard(i % 32u, j) * q[base + j]; }
        turned[i] = s;
    }
    workgroupBarrier();
    var peak = -3.4e38;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        var s = 0.0;
        let slot = window(pos, len);
        if (slot != 0xffffffffu) {
            for (var i = 0u; i < hd; i++) { s += q[head * hd + i] * half(0u, slot, kvh * hd + i); }
        } else {
            for (var gg = 0u; gg < hd / 32u; gg++) {
                let index = pos * groups + first + gg;
                let sm = unpack2x16float(kvs[index]);
                var dot = 0.0;
                var total = 0.0;
                for (var j = 0u; j < 32u; j++) {
                    let tq = turned[gg * 32u + j];
                    dot += tq * step(index, j);
                    total += tq;
                }
                s += dot * sm.x + total * sm.y;
            }
        }
        s = s * scale;
        if (p.y > 0.0) { s = tanh(s / p.y) * p.y; }
        scores[sbase + pos] = s;
        peak = max(peak, s);
    }
    partial[lid.x] = peak;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] = max(partial[lid.x], partial[lid.x + stride]); }
        workgroupBarrier();
    }
    let top = partial[0];
    workgroupBarrier();
    var total = 0.0;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        let e = exp(scores[sbase + pos] - top);
        scores[sbase + pos] = e;
        total += e;
    }
    partial[lid.x] = total;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] += partial[lid.x + stride]; }
        workgroupBarrier();
    }
    let inverse = select(0.0, 1.0 / partial[0], partial[0] > 0.0);
    storageBarrier();
    for (var i = lid.x; i < hd; i += 64u) {
        var plain = 0.0;
        var packed = 0.0;
        let gg = i / 32u;
        for (var pos = lo; pos < len; pos++) {
            let weight = scores[sbase + pos] * inverse;
            let slot = window(pos, len);
            if (slot != 0xffffffffu) {
                plain += weight * half(1u, slot, kvh * hd + i);
            } else {
                let index = (p.e + pos) * groups + first + gg;
                let sm = unpack2x16float(kvs[index]);
                packed += weight * (sm.y + step(index, i % 32u) * sm.x);
            }
        }
        out[head * hd + i] = plain;
        summed[i] = packed;
    }
    workgroupBarrier();
    for (var i = lid.x; i < hd; i += 64u) {
        let base = i - i % 32u;
        var s = 0.0;
        for (var j = 0u; j < 32u; j++) { s += hadamard(i % 32u, j) * summed[base + j]; }
        out[head * hd + i] += s;
    }
}
"#;

/// SiLU of the gate times the up projection, `a` values.
pub const SILU_MUL: &str = r#"
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.a) { let g = gate[id.x]; gate[id.x] = g / (1.0 + exp(-g)) * up[id.x]; }
}
"#;

/// GELU (tanh approximation, as ggml) of the gate times the up projection, `a` values: Gemma's feed-forward.
pub const GELU_MUL: &str = r#"
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.a) {
        let g = gate[id.x];
        let inner = clamp(0.7978846 * (g + 0.044715 * g * g * g), -15.0, 15.0);
        gate[id.x] = 0.5 * g * (1.0 + tanh(inner)) * up[id.x];
    }
}
"#;

/// RMS norm in place over `b` heads of `a` values (Qwen3's per-head query and key norms).
pub const HEAD_NORM: &str = r#"
@group(0) @binding(0) var<storage, read_write> ys: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
var<workgroup> partial: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = p.a;
    let base = wg.x * n;
    var s = 0.0;
    for (var i = lid.x; i < n; i += 64u) { let v = ys[base + i]; s += v * v; }
    partial[lid.x] = s;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] += partial[lid.x + stride]; }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(partial[0] / f32(n) + p.x);
    for (var i = lid.x; i < n; i += 64u) { ys[base + i] = ys[base + i] * scale * weight[i]; }
}
"#;

/// ---------------------------------------------------------------------------------------------------------------
/// The prompt program: the same layer as the token program for a batch of rows at once. Every shader below reads the
/// batch uniform `bt` (position of the first row, number of rows) so one recorded program serves every batch size up
/// to the one it was recorded for; rows past `bt.length` are skipped where they would write shared state.
/// Batched matrix product for prompts: one workgroup per weight row and per tile of 16 tokens, so a row's weights
/// are read once for 16 tokens instead of once per token (the token program's gemv reads them for every token).
/// `a` rows in this buffer, `b` columns, `c` row bytes, `d` accumulate, `e` first output row, `f` rows per dispatch
/// row, `g` output row stride (rows of the whole weight), `h` the batch the program was recorded for, `x` token tiles.
pub fn gemm_batch(kind: GgmlType) -> Option<String> {
    let dot = group_dot(kind)?;
    Some(format!(
        r#"
@group(0) @binding(0) var<storage, read> wt: array<u32>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read_write> ys: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<uniform> bt: Token;
{READERS}
{dot}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let r = id.x;
    let t = id.y;
    if (r >= p.a || t >= min(bt.length, p.h)) {{ return; }}
    let groups = p.b / 32u;
    let row = r * p.c;
    var s = 0.0;
    for (var g = 0u; g < groups; g++) {{ s += group_dot(row, g, t * p.b + g * 32u); }}
    let o = t * p.g + p.e + r;
    if (p.d == 1u) {{ ys[o] = ys[o] + s; }} else {{ ys[o] = s; }}
}}
"#
    ))
}

/// Adds a bias of `b` values to each of the rows in the first `a` values.
pub const ADD_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read_write> ys: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.a) { ys[id.x] = ys[id.x] + bias[id.x % p.b]; }
}
"#;

/// Rotary positions for each row: `a` heads of `b` values per row, `c` interleaved pairs, `g` floats per row of the
/// angle buffer (sines then cosines), `h` rows recorded for.
pub const ROPE_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read_write> ys: array<f32>;
@group(0) @binding(1) var<storage, read> angles: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> bt: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let half = p.b / 2u;
    let per = p.a * half;
    let row = id.x / per;
    if (row >= bt.length || row >= p.h) { return; }
    let rem = id.x % per;
    let head = rem / half;
    let i = rem % half;
    let s = angles[row * p.g + i];
    let c = angles[row * p.g + half + i];
    let base = row * p.a * p.b + head * p.b;
    var l = base + i;
    var r = l + half;
    if (p.c == 1u) { l = base + i * 2u; r = l + 1u; }
    let left = ys[l];
    let right = ys[r];
    ys[l] = left * c - right * s;
    ys[r] = left * s + right * c;
}
"#;

/// Writes each row's key and value (`a` values) into the half-precision cache at the batch's positions.
pub const KV_STORE_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;
@group(0) @binding(5) var<uniform> bt: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pairs = p.a / 2u;
    let row = id.x / pairs;
    if (row >= bt.length) { return; }
    let j = id.x % pairs;
    let at = (bt.position + row) * pairs + j;
    let src = row * p.a + j * 2u;
    kc[at] = pack2x16float(vec2<f32>(k[src], k[src + 1u]));
    vc[at] = pack2x16float(vec2<f32>(v[src], v[src + 1u]));
}
"#;

/// Causal attention for the rows `rb.a + wg.y` of the batch: each row sees the cache up to and including its own
/// position. Parameters as in ATTENTION (queries arrive already sharpened, see SHARPEN_ROWS); the scores scratch holds
/// one sub-batch of rows.
pub const ATTENTION_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<u32>;
@group(0) @binding(2) var<storage, read> vc: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> bt: Token;
@group(0) @binding(7) var<uniform> rb: Params;
var<workgroup> partial: array<f32, 64>;
fn kv(buf: u32, index: u32) -> f32 {
    var word = 0u;
    if (buf == 0u) { word = kc[index >> 1u]; } else { word = vc[index >> 1u]; }
    let both = unpack2x16float(word);
    return select(both.x, both.y, (index & 1u) == 1u);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let head = wg.x;
    let row = rb.a + wg.y;
    if (row >= bt.length) { return; }
    let hd = p.b;
    let kvh = head / p.c;
    let len = bt.position + row + 1u;
    let sbase = (wg.y * p.a + head) * p.e;
    let qbase = (row * p.a + head) * hd;
    let scale = select(1.0 / sqrt(f32(hd)), p.x, p.x > 0.0);
    let span = u32(p.z);
    let lo = select(0u, len - span, span > 0u && len > span);
    var peak = -3.4e38;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        var s = 0.0;
        let kb = pos * p.d + kvh * hd;
        for (var i = 0u; i < hd; i++) { s += q[qbase + i] * kv(0u, kb + i); }
        s = s * scale;
        if (p.y > 0.0) { s = tanh(s / p.y) * p.y; }
        scores[sbase + pos] = s;
        peak = max(peak, s);
    }
    partial[lid.x] = peak;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] = max(partial[lid.x], partial[lid.x + stride]); }
        workgroupBarrier();
    }
    let top = partial[0];
    workgroupBarrier();
    var total = 0.0;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        let e = exp(scores[sbase + pos] - top);
        scores[sbase + pos] = e;
        total += e;
    }
    partial[lid.x] = total;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] += partial[lid.x + stride]; }
        workgroupBarrier();
    }
    let inverse = select(0.0, 1.0 / partial[0], partial[0] > 0.0);
    storageBarrier();
    for (var i = lid.x; i < hd; i += 64u) {
        var acc = 0.0;
        for (var pos = lo; pos < len; pos++) { acc += scores[sbase + pos] * inverse * kv(1u, pos * p.d + kvh * hd + i); }
        out[qbase + i] = acc;
    }
}
"#;

/// Copies the batch's last row (`a` values per row) out, for the output layer.
pub const COPY_LAST: &str = r#"
@group(0) @binding(0) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read_write> ys: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> bt: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < p.a && bt.length > 0u) { ys[id.x] = xs[(bt.length - 1u) * p.a + id.x]; }
}
"#;

/// Reach's query sharpening for each row (the float after its sines and cosines): `a` query values per row, `b`
/// floats per angle row, `c` the sharpening's place in a row. Past the trained length the factor exceeds 1.
pub const SHARPEN_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read> angles: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> bt: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x / p.a;
    if (row >= bt.length) { return; }
    q[id.x] = q[id.x] * angles[row * p.b + p.c];
}
"#;

/// KV_STORE_PACKED for every row of the batch: row `r` is stored at position `bt.position + r`.
pub const KV_STORE_PACKED_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> kvq: array<u32>;
@group(0) @binding(3) var<storage, read_write> kvs: array<u32>;
@group(0) @binding(4) var<storage, read_write> kvf: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> bt: Token;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let groups = p.a / 32u;
    let row = id.x / (groups * 2u);
    if (row >= bt.length) { return; }
    let within = id.x % (groups * 2u);
    let which = within / groups;
    let g = within % groups;
    let pos = bt.position + row;
    let src = row * p.a + g * 32u;
    var vals: array<f32, 32>;
    for (var i = 0u; i < 32u; i++) {
        if (which == 0u) { vals[i] = k[src + i]; } else { vals[i] = v[src + i]; }
    }
    var slot = pos;
    if (pos >= p.e) { slot = p.e + pos % p.c; }
    let fbase = ((which * (p.e + p.c) + slot) * p.a + g * 32u) / 2u;
    for (var j = 0u; j < 16u; j++) { kvf[fbase + j] = pack2x16float(vec2<f32>(vals[j * 2u], vals[j * 2u + 1u])); }
    if (pos >= p.e && within == 0u) { kvs[2u * p.d * groups + pos % p.c] = pos + 1u; }
    var span = 1u;
    while (span < 32u) {
        for (var start = 0u; start < 32u; start += span * 2u) {
            for (var i = start; i < start + span; i++) {
                let a = vals[i];
                let b = vals[i + span];
                vals[i] = a + b;
                vals[i + span] = a - b;
            }
        }
        span *= 2u;
    }
    var low = 3.4e38;
    var high = -3.4e38;
    for (var i = 0u; i < 32u; i++) {
        vals[i] = vals[i] * 0.17677669529663687;
        low = min(low, vals[i]);
        high = max(high, vals[i]);
    }
    var levels = 15.0;
    if (p.b == 8u) { levels = 255.0; }
    low = unpack2x16float(pack2x16float(vec2<f32>(low, 0.0))).x;
    let scale = unpack2x16float(pack2x16float(vec2<f32>((high - low) / levels, 0.0))).x;
    let inverse = select(0.0, 1.0 / scale, scale > 0.0);
    let index = (which * p.d + pos) * groups + g;
    kvs[index] = pack2x16float(vec2<f32>(scale, low));
    let per = 32u / p.b;
    for (var w = 0u; w < p.b; w++) {
        var word = 0u;
        for (var n = 0u; n < per; n++) {
            let q = u32(clamp(round((vals[w * per + n] - low) * inverse), 0.0, levels));
            word = word | (q << (n * p.b));
        }
        kvq[index * p.b + w] = word;
    }
}
"#;

/// ATTENTION_PACKED for the rows `rb.a + wg.y` of the batch, each seeing the cache up to its own position (queries
/// arrive already sharpened, see SHARPEN_ROWS); the scores scratch holds one sub-batch of rows.
pub const ATTENTION_PACKED_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kvq: array<u32>;
@group(0) @binding(2) var<storage, read> kvs: array<u32>;
@group(0) @binding(3) var<storage, read> kvf: array<u32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;
@group(0) @binding(7) var<uniform> t: Token;
@group(0) @binding(8) var<uniform> rb: Params;
var<workgroup> partial: array<f32, 64>;
var<workgroup> turned: array<f32, 256>;
var<workgroup> summed: array<f32, 256>;
fn hadamard(i: u32, j: u32) -> f32 { return 0.17677669529663687 - 0.35355339059327373 * f32(countOneBits(i & j) & 1u); }
/// The half-precision window slot of `pos`, or a value past it when the row must come from the packed store.
fn window(pos: u32, len: u32) -> u32 {
    if (pos < p.h) { return pos; }
    let slot = pos % p.g;
    if (pos + p.g - RING_SLACK >= len && kvs[2u * p.e * (p.d / 32u) + slot] == pos + 1u) { return p.h + slot; }
    return 0xffffffffu;
}
fn half(which: u32, slot: u32, at: u32) -> f32 {
    let index = (which * (p.h + p.g) + slot) * p.d + at;
    let both = unpack2x16float(kvf[index >> 1u]);
    return select(both.x, both.y, (index & 1u) == 1u);
}
fn step(index: u32, j: u32) -> f32 {
    let per = 32u / p.f;
    let word = kvq[index * p.f + j / per];
    return f32((word >> ((j % per) * p.f)) & ((1u << p.f) - 1u));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let head = wg.x;
    let row = rb.a + wg.y;
    if (row >= t.length) { return; }
    let hd = p.b;
    let kvh = head / p.c;
    let len = t.position + row + 1u;
    let qbase = (row * p.a + head) * hd;
    let groups = p.d / 32u;
    let first = kvh * hd / 32u;
    let sbase = (wg.y * p.a + head) * p.e;
    let scale = select(1.0 / sqrt(f32(hd)), p.x, p.x > 0.0);
    let span = u32(p.z);
    let lo = select(0u, len - span, span > 0u && len > span);
    for (var i = lid.x; i < hd; i += 64u) {
        let base = qbase + i - i % 32u;
        var s = 0.0;
        for (var j = 0u; j < 32u; j++) { s += hadamard(i % 32u, j) * q[base + j]; }
        turned[i] = s;
    }
    workgroupBarrier();
    var peak = -3.4e38;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        var s = 0.0;
        let slot = window(pos, len);
        if (slot != 0xffffffffu) {
            for (var i = 0u; i < hd; i++) { s += q[qbase + i] * half(0u, slot, kvh * hd + i); }
        } else {
            for (var gg = 0u; gg < hd / 32u; gg++) {
                let index = pos * groups + first + gg;
                let sm = unpack2x16float(kvs[index]);
                var dot = 0.0;
                var total = 0.0;
                for (var j = 0u; j < 32u; j++) {
                    let tq = turned[gg * 32u + j];
                    dot += tq * step(index, j);
                    total += tq;
                }
                s += dot * sm.x + total * sm.y;
            }
        }
        s = s * scale;
        if (p.y > 0.0) { s = tanh(s / p.y) * p.y; }
        scores[sbase + pos] = s;
        peak = max(peak, s);
    }
    partial[lid.x] = peak;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] = max(partial[lid.x], partial[lid.x + stride]); }
        workgroupBarrier();
    }
    let top = partial[0];
    workgroupBarrier();
    var total = 0.0;
    for (var pos = lo + lid.x; pos < len; pos += 64u) {
        let e = exp(scores[sbase + pos] - top);
        scores[sbase + pos] = e;
        total += e;
    }
    partial[lid.x] = total;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) { partial[lid.x] += partial[lid.x + stride]; }
        workgroupBarrier();
    }
    let inverse = select(0.0, 1.0 / partial[0], partial[0] > 0.0);
    storageBarrier();
    for (var i = lid.x; i < hd; i += 64u) {
        var plain = 0.0;
        var packed = 0.0;
        let gg = i / 32u;
        for (var pos = lo; pos < len; pos++) {
            let weight = scores[sbase + pos] * inverse;
            let slot = window(pos, len);
            if (slot != 0xffffffffu) {
                plain += weight * half(1u, slot, kvh * hd + i);
            } else {
                let index = (p.e + pos) * groups + first + gg;
                let sm = unpack2x16float(kvs[index]);
                packed += weight * (sm.y + step(index, i % 32u) * sm.x);
            }
        }
        out[qbase + i] = plain;
        summed[i] = packed;
    }
    workgroupBarrier();
    for (var i = lid.x; i < hd; i += 64u) {
        let base = i - i % 32u;
        var s = 0.0;
        for (var j = 0u; j < 32u; j++) { s += hadamard(i % 32u, j) * summed[base + j]; }
        out[qbase + i] += s;
    }
}
"#;
