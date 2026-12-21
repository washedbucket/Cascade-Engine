//! RWKV 6 and 7 (and their Qwen-hybrid conversions RWKV6-Qwen2 and ARWKV7) for the generic path, as llama.cpp
//! runs them: per layer a time-mix (token shift, data-dependent lerps, the WKV recurrence over one state matrix per
//! head, group norm, gate) and a channel-mix or SwiGLU feed-forward. The recurrences follow ggml's reference loops.

use super::{NormWeights, apply, apply_range, full_rows, normed_rows, quantize};
use crate::engine::model::{Tensor, Weights};
use crate::engine::recipe::{Norm, RwkvSpec};
use anyhow::{Context, Result};

pub(super) struct TimeMix<'a> {
    /// RWKV 6
    lerp_x: Option<Vec<f32>>,
    w1: Option<Tensor<'a>>,
    w2: Option<Tensor<'a>>,
    /// Five (RWKV 6: w k v r g) or six (RWKV 7: r w k v a g) mixing vectors.
    lerps: Vec<Vec<f32>>,
    first: Option<Vec<f32>>,
    decay: Option<Vec<f32>>,
    decay_w1: Option<Tensor<'a>>,
    decay_w2: Option<Tensor<'a>>,
    gate: Option<Tensor<'a>>,
    /// RWKV 7
    w0: Option<Vec<f32>>,
    a0: Option<Vec<f32>>,
    a1: Option<Tensor<'a>>,
    a2: Option<Tensor<'a>>,
    v0: Option<Vec<f32>>,
    v1: Option<Tensor<'a>>,
    v2: Option<Tensor<'a>>,
    g1: Option<Tensor<'a>>,
    g2: Option<Tensor<'a>>,
    k_k: Option<Vec<f32>>,
    k_a: Option<Vec<f32>>,
    r_k: Option<Vec<f32>>,
    /// both
    receptance: Tensor<'a>,
    key: Tensor<'a>,
    value: Tensor<'a>,
    receptance_b: Option<Vec<f32>>,
    key_b: Option<Vec<f32>>,
    value_b: Option<Vec<f32>>,
    ln: Option<NormWeights>,
    output: Tensor<'a>,
}

pub(super) enum Feed<'a> {
    /// RWKV's channel mix (RWKV 6 has the receptance gate, RWKV 7 does not).
    Channel {
        lerp_k: Vec<f32>,
        lerp_r: Option<Vec<f32>>,
        key: Tensor<'a>,
        value: Tensor<'a>,
        receptance: Option<Tensor<'a>>,
    },
    /// The Qwen hybrids' SwiGLU.
    Swiglu { gate: Tensor<'a>, up: Tensor<'a>, down: Tensor<'a> },
}

pub(super) struct Layer<'a> {
    att_norm: NormWeights,
    ffn_norm: NormWeights,
    mix: TimeMix<'a>,
    feed: Feed<'a>,
}

#[derive(Default, Clone)]
pub(super) struct State {
    att_shift: Vec<f32>,
    ffn_shift: Vec<f32>,
    wkv: Vec<f32>,
}

fn vector(weights: &Weights, name: &str) -> Result<Option<Vec<f32>>> {
    super::vector(weights, name)
}

fn norm(weights: &Weights, base: &str) -> Result<NormWeights> {
    super::norm_weights(weights, base)?.with_context(|| format!("RWKV layer has no {base}"))
}

pub(super) fn load<'a>(weights: &'a Weights, spec: &RwkvSpec, count: usize, width: usize) -> Result<Vec<Layer<'a>>> {
    let mut layers = Vec::with_capacity(count);
    for il in 0..count {
        let p = format!("blk.{il}");
        let get = |n: &str| super::tensor(weights, &format!("{p}.{n}.weight"));
        let need = |n: &str| get(n).with_context(|| format!("RWKV layer {il} has no {n}"));
        let vec_of = |n: &str| vector(weights, &format!("{p}.{n}.weight"));
        let lerps = match vec_of("time_mix_lerp_fused")? {
            Some(fused) => fused.chunks(width).map(<[f32]>::to_vec).collect(),
            None => ["w", "k", "v", "r", "g"]
                .iter()
                .map(|n| vec_of(&format!("time_mix_lerp_{n}")))
                .collect::<Result<Option<Vec<_>>>>()?
                .unwrap_or_default(),
        };
        let mix = TimeMix {
            lerp_x: vec_of("time_mix_lerp_x")?,
            w1: get("time_mix_w1"),
            w2: get("time_mix_w2"),
            lerps,
            first: vec_of("time_mix_first")?,
            decay: vec_of("time_mix_decay")?,
            decay_w1: get("time_mix_decay_w1"),
            decay_w2: get("time_mix_decay_w2"),
            gate: get("time_mix_gate"),
            w0: vec_of("time_mix_w0")?,
            a0: vec_of("time_mix_a0")?,
            a1: get("time_mix_a1"),
            a2: get("time_mix_a2"),
            v0: vec_of("time_mix_v0")?,
            v1: get("time_mix_v1"),
            v2: get("time_mix_v2"),
            g1: get("time_mix_g1"),
            g2: get("time_mix_g2"),
            k_k: vec_of("time_mix_k_k")?,
            k_a: vec_of("time_mix_k_a")?,
            r_k: vec_of("time_mix_r_k")?,
            receptance: need("time_mix_receptance")?,
            key: need("time_mix_key")?,
            value: need("time_mix_value")?,
            receptance_b: vector(weights, &format!("{p}.time_mix_receptance.bias"))?,
            key_b: vector(weights, &format!("{p}.time_mix_key.bias"))?,
            value_b: vector(weights, &format!("{p}.time_mix_value.bias"))?,
            ln: super::norm_weights(weights, &format!("{p}.time_mix_ln"))?,
            output: need("time_mix_output")?,
        };
        let feed = if spec.hybrid {
            Feed::Swiglu { gate: need("ffn_gate")?, up: need("ffn_up")?, down: need("ffn_down")? }
        } else {
            Feed::Channel {
                lerp_k: vec_of("channel_mix_lerp_k")?.context("RWKV layer has no channel_mix_lerp_k")?,
                lerp_r: vec_of("channel_mix_lerp_r")?,
                key: need("channel_mix_key")?,
                value: need("channel_mix_value")?,
                receptance: get("channel_mix_receptance"),
            }
        };
        layers.push(Layer {
            att_norm: norm(weights, &format!("{p}.attn_norm"))?,
            ffn_norm: if spec.hybrid {
                norm(weights, &format!("{p}.ffn_norm"))?
            } else {
                norm(weights, &format!("{p}.attn_norm_2"))?
            },
            mix,
            feed,
        });
    }
    Ok(layers)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn add_bias(rows: &mut [Vec<f32>], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        rows.iter_mut().for_each(|r| r.iter_mut().zip(b).for_each(|(v, b)| *v += b));
    }
}

/// `prev` shifted in front of `rows`: each row's predecessor, the first one from the stored shift.
fn shifted(rows: &[Vec<f32>], first: &[f32]) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(rows.len());
    out.push(if first.is_empty() { vec![0.0; rows[0].len()] } else { first.to_vec() });
    out.extend(rows[..rows.len() - 1].iter().cloned());
    out
}

/// LayerNorm over each head (llama.cpp's group norm with eps 64e-5), then the weight and bias.
fn group_norm(row: &mut [f32], head: usize, ln: &NormWeights) {
    for chunk in row.chunks_mut(head) {
        let n = chunk.len() as f32;
        let mean = chunk.iter().sum::<f32>() / n;
        let var = chunk.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 64e-5).sqrt();
        chunk.iter_mut().for_each(|v| *v = (*v - mean) * inv);
    }
    for (i, v) in row.iter_mut().enumerate() {
        *v = *v * ln.weight[i] + ln.bias.as_ref().map_or(0.0, |b| b[i]);
    }
}

fn mul_lora(
    first: &Tensor<'_>,
    second: &Tensor<'_>,
    rows: &[Vec<f32>],
    inner: fn(f32) -> f32,
) -> Result<Vec<Vec<f32>>> {
    let mut mid = full_rows(first, rows)?;
    mid.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v = inner(*v)));
    full_rows(second, &mid)
}

pub(super) fn forward(
    layers: &[Layer<'_>],
    states: &mut Vec<State>,
    spec: &RwkvSpec,
    mut xs: Vec<Vec<f32>>,
    eps: f32,
) -> Result<Vec<Vec<f32>>> {
    let norm_kind = if spec.hybrid { Norm::Rms } else { Norm::Layer };
    let width = xs[0].len();
    let hs = spec.head_size;
    let heads = width / hs;
    states.resize(layers.len(), State::default());
    let mut v_first: Option<Vec<Vec<f32>>> = None;
    for (il, layer) in layers.iter().enumerate() {
        let state = &mut states[il];
        if state.wkv.is_empty() {
            state.wkv = vec![0.0; heads * hs * hs];
        }
        let att = normed_rows(&xs, Some(&layer.att_norm), norm_kind, eps);
        let prev = shifted(&att, &state.att_shift);
        state.att_shift = att.last().cloned().unwrap_or_default();
        let mixed = if spec.version == 7 {
            time_mix7(&layer.mix, &att, &prev, &mut v_first, &mut state.wkv, hs)?
        } else {
            time_mix6(&layer.mix, &att, &prev, &mut state.wkv, hs, spec.heads_kv)?
        };
        for (x, m) in xs.iter_mut().zip(&mixed) {
            x.iter_mut().zip(m).for_each(|(a, b)| *a += b);
        }
        let ffn = normed_rows(&xs, Some(&layer.ffn_norm), norm_kind, eps);
        let out = match &layer.feed {
            Feed::Swiglu { gate, up, down } => {
                let acts = quantize(&ffn);
                let mut g = apply(gate, &acts)?;
                let u = apply(up, &acts)?;
                g.iter_mut()
                    .zip(&u)
                    .for_each(|(g, u)| g.iter_mut().zip(u).for_each(|(a, b)| *a = *a * sigmoid(*a) * b));
                full_rows(down, &g)?
            }
            Feed::Channel { lerp_k, lerp_r, key, value, receptance } => {
                let prev = shifted(&ffn, &state.ffn_shift);
                state.ffn_shift = ffn.last().cloned().unwrap_or_default();
                let lerp = |lerp: &[f32]| -> Vec<Vec<f32>> {
                    ffn.iter()
                        .zip(&prev)
                        .map(|(c, p)| c.iter().zip(p).zip(lerp).map(|((c, p), l)| (p - c) * l + c).collect())
                        .collect()
                };
                let mut k = full_rows(key, &lerp(lerp_k))?;
                k.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v = v.max(0.0) * v.max(0.0)));
                let mut out = full_rows(value, &k)?;
                if let (Some(rw), Some(lr)) = (receptance, lerp_r) {
                    let r = full_rows(rw, &lerp(lr))?;
                    out.iter_mut().zip(&r).for_each(|(o, r)| o.iter_mut().zip(r).for_each(|(o, r)| *o *= sigmoid(*r)));
                }
                out
            }
        };
        for (x, o) in xs.iter_mut().zip(&out) {
            x.iter_mut().zip(o).for_each(|(a, b)| *a += b);
        }
        if spec.rescale_every > 0 && (il + 1) % spec.rescale_every == 0 {
            xs.iter_mut().for_each(|x| x.iter_mut().for_each(|v| *v *= 0.5));
        }
    }
    Ok(xs)
}

/// RWKV 6's time mix (and RWKV6-Qwen2's, whose missing `time_mix_first` selects gated linear attention).
fn time_mix6(
    m: &TimeMix<'_>,
    cur: &[Vec<f32>],
    prev: &[Vec<f32>],
    wkv: &mut [f32],
    hs: usize,
    heads_kv: usize,
) -> Result<Vec<Vec<f32>>> {
    let width = cur[0].len();
    let heads = width / hs;
    let qrwkv = m.first.is_none();
    let sx: Vec<Vec<f32>> = cur.iter().zip(prev).map(|(c, p)| p.iter().zip(c).map(|(p, c)| p - c).collect()).collect();
    let lerp_x = m.lerp_x.as_ref().context("RWKV 6 layer has no time_mix_lerp_x")?;
    let xxx: Vec<Vec<f32>> =
        cur.iter().zip(&sx).map(|(c, s)| c.iter().zip(s).zip(lerp_x).map(|((c, s), l)| s * l + c).collect()).collect();
    let w1 = m.w1.as_ref().context("RWKV 6 layer has no time_mix_w1")?;
    let w2 = m.w2.as_ref().context("RWKV 6 layer has no time_mix_w2")?;
    let mut lora = full_rows(w1, &xxx)?;
    lora.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v = v.tanh()));
    let extra = lora[0].len() / 5;
    // Five data-dependent mixes: w2's c-th slice applied to the c-th chunk of the tanh'd projection.
    let mut mixes: Vec<Vec<Vec<f32>>> = Vec::with_capacity(5);
    for c in 0..5 {
        let chunk: Vec<Vec<f32>> = lora.iter().map(|r| r[c * extra..(c + 1) * extra].to_vec()).collect();
        let d = apply_range(w2, c * width, width, &quantize(&chunk))?;
        let lerp = &m.lerps[c];
        mixes.push(
            d.iter()
                .zip(cur)
                .zip(&sx)
                .map(|((d, c), s)| (0..width).map(|i| (d[i] + lerp[i]) * s[i] + c[i]).collect())
                .collect(),
        );
    }
    let (xw, xk, xv, xr, xg) = (&mixes[0], &mixes[1], &mixes[2], &mixes[3], &mixes[4]);
    let mut r = full_rows(&m.receptance, xr)?;
    let mut k = full_rows(&m.key, xk)?;
    let mut v = full_rows(&m.value, xv)?;
    add_bias(&mut r, m.receptance_b.as_deref());
    add_bias(&mut k, m.key_b.as_deref());
    add_bias(&mut v, m.value_b.as_deref());
    let mut g = full_rows(m.gate.as_ref().context("RWKV 6 layer has no time_mix_gate")?, xg)?;
    g.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v = if qrwkv { sigmoid(*v) } else { *v * sigmoid(*v) }));
    // Grouped keys and values (RWKV6-Qwen2) repeat over the heads that share them.
    if heads_kv != 0 && heads_kv != heads {
        let group = heads / heads_kv;
        let widen = |rows: &mut Vec<Vec<f32>>| {
            for row in rows.iter_mut() {
                *row = (0..heads).flat_map(|h| row[(h / group) * hs..(h / group + 1) * hs].to_vec()).collect();
            }
        };
        widen(&mut k);
        widen(&mut v);
    }
    let mut w = mul_lora(
        m.decay_w1.as_ref().context("no decay_w1")?,
        m.decay_w2.as_ref().context("no decay_w2")?,
        xw,
        f32::tanh,
    )?;
    let decay = m.decay.as_ref().context("RWKV 6 layer has no time_mix_decay")?;
    w.iter_mut().for_each(|r| r.iter_mut().zip(decay).for_each(|(v, d)| *v = (-(*v + d).exp()).exp()));
    if qrwkv {
        k.iter_mut().zip(&w).for_each(|(k, w)| k.iter_mut().zip(w).for_each(|(k, w)| *k -= *k * w));
    }
    let scale = (hs as f32).powf(-0.5);
    let mut out = vec![vec![0.0f32; width]; cur.len()];
    for t in 0..cur.len() {
        for h in 0..heads {
            let s = &mut wkv[h * hs * hs..(h + 1) * hs * hs];
            let o = &mut out[t][h * hs..(h + 1) * hs];
            for i in 0..hs {
                let (kv_k, rv, wv) = (k[t][h * hs + i], r[t][h * hs + i], w[t][h * hs + i]);
                let row = &mut s[i * hs..(i + 1) * hs];
                if qrwkv {
                    // Gated linear attention: the state decays then takes k v, and the output reads it after.
                    let q = rv * scale;
                    for j in 0..hs {
                        row[j] = row[j] * wv + kv_k * v[t][h * hs + j];
                        o[j] += row[j] * q;
                    }
                } else {
                    let u = m.first.as_ref().map_or(0.0, |f| f[h * hs + i]);
                    for j in 0..hs {
                        let kv = v[t][h * hs + j] * kv_k;
                        o[j] += (kv * u + row[j]) * rv;
                        row[j] = row[j] * wv + kv;
                    }
                }
            }
        }
        if !qrwkv && let Some(ln) = &m.ln {
            group_norm(&mut out[t], hs, ln);
        }
        out[t].iter_mut().zip(&g[t]).for_each(|(o, g)| *o *= g);
    }
    full_rows(&m.output, &out)
}

/// RWKV 7's time mix: the WKV7 recurrence with an in-context learning rate, value residuals from the first layer.
fn time_mix7(
    m: &TimeMix<'_>,
    cur: &[Vec<f32>],
    prev: &[Vec<f32>],
    v_first: &mut Option<Vec<Vec<f32>>>,
    wkv: &mut [f32],
    hs: usize,
) -> Result<Vec<Vec<f32>>> {
    let width = cur[0].len();
    let heads = width / hs;
    let rows = cur.len();
    let gating = m.g1.is_some() && m.g2.is_some();
    let mix = |c: usize| -> Vec<Vec<f32>> {
        cur.iter()
            .zip(prev)
            .map(|(cr, p)| (0..width).map(|i| (p[i] - cr[i]) * m.lerps[c][i] + cr[i]).collect())
            .collect()
    };
    let (xr, xw, xk, xv, xa) = (mix(0), mix(1), mix(2), mix(3), mix(4));
    let r = full_rows(&m.receptance, &xr)?;
    let mut w = mul_lora(
        m.w1.as_ref().context("RWKV 7 has no w1")?,
        m.w2.as_ref().context("RWKV 7 has no w2")?,
        &xw,
        f32::tanh,
    )?;
    let w0 = m.w0.as_ref().context("RWKV 7 has no w0")?;
    w.iter_mut().for_each(|r| r.iter_mut().zip(w0).for_each(|(v, b)| *v = (sigmoid(*v + b) * -0.606_531).exp()));
    let mut k = full_rows(&m.key, &xk)?;
    let mut v = full_rows(&m.value, &xv)?;
    match v_first {
        None => *v_first = Some(v.clone()),
        Some(first) => {
            let mut mix_v = mul_lora(
                m.v1.as_ref().context("RWKV 7 has no v1")?,
                m.v2.as_ref().context("RWKV 7 has no v2")?,
                &xv,
                |x| x,
            )?;
            let v0 = m.v0.as_ref().context("RWKV 7 has no v0")?;
            for t in 0..rows {
                for i in 0..width {
                    let gate = sigmoid(mix_v[t][i] + v0[i]);
                    v[t][i] += (first[t][i] - v[t][i]) * gate;
                }
            }
            mix_v.clear();
        }
    }
    let g = if gating {
        Some(mul_lora(m.g1.as_ref().context("no g1")?, m.g2.as_ref().context("no g2")?, &mix(5), sigmoid)?)
    } else {
        None
    };
    let mut a =
        mul_lora(m.a1.as_ref().context("RWKV 7 has no a1")?, m.a2.as_ref().context("RWKV 7 has no a2")?, &xa, |x| x)?;
    let a0 = m.a0.as_ref().context("RWKV 7 has no a0")?;
    a.iter_mut().for_each(|r| r.iter_mut().zip(a0).for_each(|(v, b)| *v = sigmoid(*v + b)));
    let (k_k, k_a, r_k) =
        (m.k_k.as_ref().context("no k_k")?, m.k_a.as_ref().context("no k_a")?, m.r_k.as_ref().context("no r_k")?);
    let mut out = vec![vec![0.0f32; width]; rows];
    for t in 0..rows {
        // kk: the key scaled by k_k and L2-normalized per head; the key itself is pulled toward k·a.
        let mut kk: Vec<f32> = (0..width).map(|i| k[t][i] * k_k[i]).collect();
        for chunk in kk.chunks_mut(hs) {
            let n = chunk.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            chunk.iter_mut().for_each(|v| *v /= n);
        }
        for i in 0..width {
            let ka = k[t][i] * k_a[i];
            k[t][i] += a[t][i] * ka - ka;
        }
        for h in 0..heads {
            let base = h * hs;
            let s = &mut wkv[h * hs * hs..(h + 1) * hs * hs];
            for i in 0..hs {
                let row = &mut s[i * hs..(i + 1) * hs];
                // a = -kk, b = kk * a (ggml's argument order).
                let sa: f32 = (0..hs).map(|j| -kk[base + j] * row[j]).sum();
                let vi = v[t][base + i];
                let mut result = 0.0;
                for j in 0..hs {
                    let b = kk[base + j] * a[t][base + j];
                    row[j] = row[j] * w[t][base + j] + vi * k[t][base + j] + sa * b;
                    result += row[j] * r[t][base + j];
                }
                out[t][base + i] = result;
            }
        }
        if let Some(ln) = &m.ln {
            group_norm(&mut out[t], hs, ln);
        }
        for h in 0..heads {
            let base = h * hs;
            let rk: f32 = (0..hs).map(|j| k[t][base + j] * r[t][base + j] * r_k[base + j]).sum();
            for j in 0..hs {
                out[t][base + j] += v[t][base + j] * rk;
            }
        }
        if let Some(g) = &g {
            out[t].iter_mut().zip(&g[t]).for_each(|(o, g)| *o *= g);
        }
    }
    full_rows(&m.output, &out)
}
