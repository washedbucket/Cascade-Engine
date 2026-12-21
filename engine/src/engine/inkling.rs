//! Inkling 2 and its looped variant for the generic path, as llama.cpp's inkling2 and inkling2_loop graphs run
//! them: attention residuals over blocks of layers, no RoPE but a learned relative-position bias, query/key clips,
//! a per-query attention sink, causal short convolutions on K, V and both block outputs, sigmoid-routed SiTU
//! experts, and a core of layers run several times whose later passes read messages from the pass before through
//! low-rank controllers. Every pass of a looped layer keeps its own KV cache and convolution state.

use super::{Generic, NormWeights, ROLLBACK, full_rows, normed, normed_rows, sigmoid};
use crate::engine::kvstore::{Precision, Store};
use crate::engine::model::{Tensor, Weights};
use crate::engine::recipe::{InklingSpec, Norm};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

pub(super) struct Layer<'a> {
    swa: bool,
    heads: usize,
    heads_kv: usize,
    head: usize,
    q: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    o: Tensor<'a>,
    gate: Tensor<'a>,
    rel: Tensor<'a>,
    sink: Tensor<'a>,
    k_dyn: Option<Tensor<'a>>,
    v_dyn: Option<Tensor<'a>>,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    rel_bias: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    /// SWA layers: the shared attention norm; full-attention layers: the Q, K and V input norms.
    norms: Vec<NormWeights>,
    /// The attention input's depth queries (1 column for SWA layers, 3 for full-attention ones); none on layer 0.
    attn_query: Option<Vec<f32>>,
    ffn_query: Vec<f32>,
    ffn_norm: NormWeights,
}

/// A looped core layer's cross-pass controllers: the message queries and, for Q, K, V and the feed-forward,
/// the low-rank gate (down) and its gain and forget projections.
pub(super) struct Loop<'a> {
    query: Vec<f32>,
    down: Vec<Tensor<'a>>,
    gain: Vec<Tensor<'a>>,
    forget: Vec<Tensor<'a>>,
}

pub(super) struct Model<'a> {
    spec: InklingSpec,
    layers: Vec<Layer<'a>>,
    loops: Vec<Loop<'a>>,
    out_query: Vec<f32>,
    /// Convolution channels per slot: K, V, the attention output and the feed-forward output.
    channels: usize,
}

/// One cache slot's keys and values; SWA slots drop rows past the window.
pub(super) struct Kv {
    keys: Store,
    values: Store,
    base: usize,
    width: usize,
    keep: Option<usize>,
}

impl Kv {
    fn trim(&mut self, length: usize) {
        let Some(keep) = self.keep else { return };
        let target = length.saturating_sub(keep);
        if target < self.base + keep / 2 + ROLLBACK {
            return;
        }
        let drop = target - self.base;
        self.keys.drain_front(drop * self.width);
        self.values.drain_front(drop * self.width);
        self.base = target;
    }
}

impl<'a> Model<'a> {
    pub(super) fn slots(&self) -> usize {
        self.spec.phys + (self.spec.passes - 1) * (self.spec.end - self.spec.start)
    }

    fn phys(&self, slot: usize) -> usize {
        let s = &self.spec;
        if slot < s.phys { slot } else { s.start + (slot - s.phys) % (s.end - s.start) }
    }

    pub(super) fn caches(&self) -> Vec<Kv> {
        let precision = Precision::from_bits(super::super::resources::kv_bits());
        (0..self.slots())
            .map(|slot| {
                let l = &self.layers[self.phys(slot)];
                Kv {
                    keys: Store::new(precision),
                    values: Store::new(precision),
                    base: 0,
                    width: l.heads_kv * l.head,
                    keep: l.swa.then(|| self.spec.window + ROLLBACK),
                }
            })
            .collect()
    }

    pub(super) fn conv_states(&self) -> Vec<Vec<f32>> {
        vec![vec![0.0; self.channels * (self.spec.conv - 1)]; self.slots()]
    }
}

pub(super) fn load<'a>(
    weights: &'a Weights,
    spec: &InklingSpec,
    plans: &[crate::engine::recipe::LayerPlan],
    width: usize,
) -> Result<Model<'a>> {
    let vec_of = |name: &str| super::vector(weights, name)?.with_context(|| format!("inkling2: no {name}"));
    let mut layers = Vec::with_capacity(spec.phys);
    let mut channels = 0;
    for (il, plan) in plans.iter().enumerate().take(spec.phys) {
        let p = format!("blk.{il}");
        let need = |n: &str| {
            weights.get(&format!("{p}.{n}.weight")).with_context(|| format!("inkling2 layer {il} has no {n}"))
        };
        let norm = |n: &str| -> Result<NormWeights> {
            super::norm_weights(weights, &format!("{p}.{n}"))?
                .with_context(|| format!("inkling2 layer {il} has no {n}"))
        };
        let swa = plan.swa;
        let norms = if swa {
            vec![norm("attn_norm")?]
        } else {
            vec![norm("attn_q_inp_norm")?, norm("attn_k_inp_norm")?, norm("attn_v_inp_norm")?]
        };
        let attn_query = if il > 0 { Some(vec_of(&format!("{p}.attn_res_query.weight"))?) } else { None };
        if let Some(q) = &attn_query {
            ensure!(
                q.len() == width * if swa { 1 } else { 3 },
                "inkling2 layer {il}: attention query has {} values",
                q.len()
            );
        }
        channels = channels.max(2 * plan.heads_kv * plan.head_k + 2 * width);
        layers.push(Layer {
            swa,
            heads: plan.heads,
            heads_kv: plan.heads_kv,
            head: plan.head_k,
            q: need("attn_q")?,
            k: need("attn_k")?,
            v: need("attn_v")?,
            o: need("attn_output")?,
            gate: need("attn_gate")?,
            rel: need("attn_rel")?,
            sink: need("attn_sink_proj")?,
            k_dyn: if swa { None } else { Some(need("attn_k_conv_proj")?) },
            v_dyn: if swa { None } else { Some(need("attn_v_conv_proj")?) },
            q_clip: vec_of(&format!("{p}.attn_q_clip.weight"))?,
            rel_clip: vec_of(&format!("{p}.attn_rel_clip.weight"))?,
            rel_bias: vec_of(&format!("{p}.attn_rel_bias.weight"))?,
            k_conv: vec_of(&format!("{p}.attn_k_conv.weight"))?,
            v_conv: vec_of(&format!("{p}.attn_v_conv.weight"))?,
            attn_conv: vec_of(&format!("{p}.attn_post_conv.weight"))?,
            ffn_conv: vec_of(&format!("{p}.ffn_post_conv.weight"))?,
            norms,
            attn_query,
            ffn_query: vec_of(&format!("{p}.ffn_res_query.weight"))?,
            ffn_norm: norm("ffn_norm")?,
        });
    }
    let mut loops = Vec::new();
    if spec.passes > 1 {
        // Older files keep the message queries in two global tables (two rows per core layer each).
        let tables = match (
            super::vector(weights, "loop_res_query.weight")?,
            super::vector(weights, "loop_kv_res_query.weight")?,
        ) {
            (Some(q), Some(kv)) => Some((q, kv)),
            _ => None,
        };
        for ip in spec.start..spec.end {
            let p = format!("blk.{ip}");
            let i = ip - spec.start;
            let query = match &tables {
                Some((q, kv)) => {
                    let row = |t: &[f32], r: usize| -> Result<Vec<f32>> {
                        t.get(r * width..(r + 1) * width)
                            .map(<[f32]>::to_vec)
                            .context("inkling2: loop query table is too short")
                    };
                    [row(q, 2 * i)?, row(kv, 2 * i)?, row(kv, 2 * i + 1)?, row(q, 2 * i + 1)?].concat()
                }
                None => vec_of(&format!("{p}.loop_msg_query.weight"))?,
            };
            ensure!(query.len() == 4 * width, "inkling2 layer {ip}: loop query has {} values", query.len());
            let ctrl = |new: &str, old: &str, part: &str| -> Result<Tensor<'a>> {
                let a = format!("{p}.loop_{new}_ctrl_{part}.weight");
                let b = format!("{p}.loop_{old}_{part}.weight");
                if weights.contains(&a) {
                    weights.get(&a)
                } else {
                    weights.get(&b).with_context(|| format!("inkling2 layer {ip} has no loop {new} {part}"))
                }
            };
            let names = [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")];
            loops.push(Loop {
                query,
                down: names.iter().map(|(n, o)| ctrl(n, o, "down")).collect::<Result<_>>()?,
                gain: names.iter().map(|(n, o)| ctrl(n, o, "gain")).collect::<Result<_>>()?,
                forget: names.iter().map(|(n, o)| ctrl(n, o, "forget")).collect::<Result<_>>()?,
            });
        }
    }
    Ok(Model { spec: spec.clone(), layers, loops, out_query: vec_of("output_res_query.weight")?, channels })
}

fn rms(x: &[f32]) -> Vec<f32> {
    normed(x, None, Norm::Rms, 1e-6)
}

/// Attention over depth: per token, the RMS-normed earlier blocks and `cur` mixed by a softmax of their
/// scaled dot products with each query column. Returns `[column][token]`.
fn mix(blocks: &[Vec<Vec<f32>>], cur: &[Vec<f32>], query: &[f32], cols: usize) -> Vec<Vec<Vec<f32>>> {
    let width = cur[0].len();
    let scale = 1.0 / (width as f32).sqrt();
    let mut out = vec![Vec::with_capacity(cur.len()); cols];
    for t in 0..cur.len() {
        let states: Vec<Vec<f32>> = blocks.iter().map(|b| rms(&b[t])).chain(std::iter::once(rms(&cur[t]))).collect();
        for (c, column) in out.iter_mut().enumerate() {
            let q = &query[c * width..(c + 1) * width];
            let scores: Vec<f32> = states.iter().map(|s| super::simd::dot(s, q) * scale).collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
            let total: f32 = exps.iter().sum();
            let mut row = vec![0.0f32; width];
            for (s, e) in states.iter().zip(&exps) {
                super::simd::axpy(&mut row, e / total, s);
            }
            column.push(row);
        }
    }
    out
}

/// Causal short convolution with a residual. `history` holds each channel's last `k - 1` inputs, oldest first;
/// `dynamic` adds per-head, per-token taps (`tap[lag + k * head]`).
fn convolve(
    rows: &[Vec<f32>],
    weight: &[f32],
    dynamic: Option<&[Vec<f32>]>,
    history: &mut [f32],
    k: usize,
) -> Vec<Vec<f32>> {
    let ch = rows[0].len();
    let km = k - 1;
    let x = |t: usize, lag: usize, c: usize| -> f32 {
        if lag <= t { rows[t - lag][c] } else { history[c * km + km - (lag - t)] }
    };
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * k + 1) as f32).sqrt();
    let out: Vec<Vec<f32>> = (0..rows.len())
        .map(|t| {
            let heads = dynamic.map_or(1, |d| d[t].len() / k).max(1);
            let per = ch / heads;
            (0..ch)
                .map(|c| {
                    let mut acc = 0.0f32;
                    for j in 0..k {
                        acc += x(t, km - j, c) * weight[c * k + j];
                    }
                    if let Some(d) = dynamic {
                        let h = c / per;
                        for lag in 0..k {
                            acc += x(t, lag, c) * d[t][lag + k * h];
                        }
                    }
                    (rows[t][c] + acc) * scale
                })
                .collect()
        })
        .collect();
    // Keep the last k - 1 inputs.
    let n = rows.len();
    let next: Vec<f32> =
        (0..ch).flat_map(|c| (0..km).map(move |i| (c, i))).map(|(c, i)| x(n - 1, km - 1 - i, c)).collect();
    history.copy_from_slice(&next);
    out
}

/// Scales `v` down to an L2 norm of at most `threshold`.
fn clip(v: &mut [f32], threshold: f32) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-6;
    let factor = (threshold / norm).clamp(0.0, 1.0);
    v.iter_mut().for_each(|x| *x *= factor);
}

impl<'a> Generic<'a> {
    /// cur - forget * cur + gain * message, both gated on the normed cur and message.
    fn inkling_control(lp: &Loop<'_>, ctrl: usize, cur: &[Vec<f32>], msg: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let joined: Vec<Vec<f32>> = cur.iter().zip(msg).map(|(c, m)| [rms(c), rms(m)].concat()).collect();
        let gate = full_rows(&lp.down[ctrl], &joined)?;
        let gain = full_rows(&lp.gain[ctrl], &gate)?;
        let forget = full_rows(&lp.forget[ctrl], &gate)?;
        Ok((0..cur.len())
            .map(|t| {
                (0..cur[t].len())
                    .map(|i| cur[t][i] - forget[t][i].tanh() * cur[t][i] + gain[t][i].tanh() * msg[t][i])
                    .collect()
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_layer(
        &mut self,
        m: &Model<'_>,
        slot: usize,
        ip: usize,
        cur: Vec<Vec<f32>>,
        blocks: &mut Vec<Vec<Vec<f32>>>,
        msgs: Option<(&[Vec<Vec<f32>>], &Loop<'_>)>,
        position: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let l = &m.layers[ip];
        let s = &m.spec;
        let eps = self.recipe.eps;
        let n = cur.len();
        let kvw = l.heads_kv * l.head;
        let mut inputs: Vec<Vec<Vec<f32>>> = match &l.attn_query {
            Some(q) => {
                let mixed = mix(blocks, &cur, q, if l.swa { 1 } else { 3 });
                (0..3).map(|j| mixed[if l.swa { 0 } else { j }].clone()).collect()
            }
            None => vec![cur.clone(), cur.clone(), cur.clone()],
        };
        if let Some((msg, lp)) = msgs {
            for (j, input) in inputs.iter_mut().enumerate() {
                *input = Self::inkling_control(lp, j, input, &msg[j])?;
            }
        }
        if l.swa && msgs.is_some() {
            inputs.iter_mut().for_each(|x| *x = normed_rows(x, Some(&l.norms[0]), Norm::Rms, eps));
        } else if l.swa {
            let x = normed_rows(&inputs[0], Some(&l.norms[0]), Norm::Rms, eps);
            inputs = vec![x.clone(), x.clone(), x];
        } else {
            for (x, norm) in inputs.iter_mut().zip(&l.norms) {
                *x = normed_rows(x, Some(norm), Norm::Rms, eps);
            }
        }
        let mut q = full_rows(&l.q, &inputs[0])?;
        let mut r = full_rows(&l.rel, &inputs[0])?;
        let sinks = full_rows(&l.sink, &inputs[0])?;
        let gates = full_rows(&l.gate, &inputs[0])?;
        let conv = &mut self.inkling_conv[slot];
        let km = s.conv - 1;
        let (k_part, rest) = conv.split_at_mut(kvw * km);
        let (v_part, rest) = rest.split_at_mut(kvw * km);
        let (a_part, _) = rest.split_at_mut(self.width * km);
        let k_dyn = l.k_dyn.as_ref().map(|t| full_rows(t, &inputs[1])).transpose()?;
        let v_dyn = l.v_dyn.as_ref().map(|t| full_rows(t, &inputs[2])).transpose()?;
        let mut k = convolve(&full_rows(&l.k, &inputs[1])?, &l.k_conv, k_dyn.as_deref(), k_part, s.conv);
        let mut v = convolve(&full_rows(&l.v, &inputs[2])?, &l.v_conv, v_dyn.as_deref(), v_part, s.conv);
        for t in 0..n {
            let tau = if l.swa { 1.0 } else { 1.0 + s.alpha * (((position + t + 1) as f32) / s.floor).max(1.0).ln() };
            for h in 0..l.heads {
                let qh = &mut q[t][h * l.head..(h + 1) * l.head];
                qh.iter_mut().zip(&l.q_clip[h * l.head..(h + 1) * l.head]).for_each(|(x, c)| *x *= c);
                clip(qh, s.qk_clip);
                qh.iter_mut().for_each(|x| *x *= tau);
                let rh = &mut r[t][h * s.rel..(h + 1) * s.rel];
                rh.iter_mut().zip(&l.rel_clip[h * s.rel..(h + 1) * s.rel]).for_each(|(x, c)| *x *= c);
                clip(rh, s.rel_clip);
                rh.iter_mut().for_each(|x| *x *= tau);
            }
            for h in 0..l.heads_kv {
                clip(&mut k[t][h * l.head..(h + 1) * l.head], s.qk_clip);
                let vh = &mut v[t][h * l.head..(h + 1) * l.head];
                let nv = normed(vh, None, Norm::Rms, eps);
                vh.copy_from_slice(&nv);
            }
        }
        let extent = if l.swa { s.window } else { s.extent };
        let scale = 1.0 / (l.head as f32).sqrt();
        let group = l.heads / l.heads_kv;
        let mut att = vec![vec![0.0f32; l.heads * l.head]; n];
        for t in 0..n {
            let pos = position + t;
            let kv = &mut self.inkling_kv[slot];
            kv.keys.push(&k[t]);
            kv.values.push(&v[t]);
            let lo = if l.swa { (pos + 1).saturating_sub(s.window) } else { 0 }.max(kv.base);
            let count = pos + 1 - lo;
            let mut keys = vec![0.0f32; count * kvw];
            let mut values = vec![0.0f32; count * kvw];
            kv.keys.widen((lo - kv.base) * kvw, &mut keys);
            kv.values.widen((lo - kv.base) * kvw, &mut values);
            let (qt, rt, st) = (&q[t], &r[t], &sinks[t]);
            let heads: Vec<Vec<f32>> = (0..l.heads)
                .into_par_iter()
                .map(|h| {
                    let g = h / group;
                    let qh = &qt[h * l.head..(h + 1) * l.head];
                    let rh = &rt[h * s.rel..(h + 1) * s.rel];
                    let mut logits: Vec<f32> = (0..count)
                        .map(|j| {
                            let d = pos - (lo + j);
                            let bias = if d < extent {
                                super::simd::dot(&l.rel_bias[d * s.rel..(d + 1) * s.rel], rh)
                            } else {
                                0.0
                            };
                            super::simd::dot(qh, &keys[j * kvw + g * l.head..j * kvw + (g + 1) * l.head]) * scale + bias
                        })
                        .collect();
                    let sink = st[h];
                    let peak = logits.iter().copied().fold(sink, f32::max);
                    let mut total = (sink - peak).exp();
                    for x in logits.iter_mut() {
                        *x = (*x - peak).exp();
                        total += *x;
                    }
                    let mut out = vec![0.0f32; l.head];
                    for (j, w) in logits.iter().enumerate() {
                        super::simd::axpy(
                            &mut out,
                            w / total,
                            &values[j * kvw + g * l.head..j * kvw + (g + 1) * l.head],
                        );
                    }
                    out
                })
                .collect();
            for (h, out) in heads.into_iter().enumerate() {
                att[t][h * l.head..(h + 1) * l.head].copy_from_slice(&out);
            }
            for (a, g) in att[t].iter_mut().zip(&gates[t]) {
                *a *= sigmoid(*g);
            }
        }
        let attn_out = convolve(&full_rows(&l.o, &att)?, &l.attn_conv, None, a_part, s.conv);
        let mut cur_out = attn_out;
        if ip.is_multiple_of(s.block) {
            blocks.push(cur);
        } else {
            for (o, x) in cur_out.iter_mut().zip(&cur) {
                o.iter_mut().zip(x).for_each(|(a, b)| *a += b);
            }
        }
        let ffn_inp = cur_out;
        let mut h = mix(blocks, &ffn_inp, &l.ffn_query, 1).swap_remove(0);
        if let Some((msg, lp)) = msgs {
            h = Self::inkling_control(lp, 3, &h, &msg[3])?;
        }
        let h = normed_rows(&h, Some(&l.ffn_norm), Norm::Rms, eps);
        let f = self.feed_forward(ip, &h, &h)?;
        let f = convolve(&f, &l.ffn_conv, None, &mut self.inkling_conv[slot][2 * kvw * km + self.width * km..], s.conv);
        Ok(ffn_inp.iter().zip(&f).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect()).collect())
    }

    /// Runs Inkling's layers (prelude, looped core, coda) and returns the depth-mixed output for the output norm.
    pub(super) fn inkling_forward(&mut self, xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let m = self.inkling.take().context("inkling2 model is not loaded")?;
        let result = self.inkling_run(&m, xs, position);
        self.inkling = Some(m);
        result
    }

    fn inkling_run(&mut self, m: &Model<'_>, xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let s = m.spec.clone();
        let mut blocks: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut cur = xs;
        for il in 0..s.start {
            cur = self.inkling_layer(m, il, il, cur, &mut blocks, None, position)?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..s.passes.max(1) {
            let mut bank = Vec::new();
            let mut bank_out = Vec::new();
            if pass > 0 {
                bank = blocks[(prelude_blocks.len() + 1).min(blocks.len())..].to_vec();
                bank_out = std::mem::replace(&mut cur, prelude.clone());
                blocks = prelude_blocks.clone();
            }
            for ip in s.start..s.end {
                if pass == 0 {
                    cur = self.inkling_layer(m, ip, ip, cur, &mut blocks, None, position)?;
                    continue;
                }
                let slot = s.phys + (pass - 1) * (s.end - s.start) + (ip - s.start);
                let lp = &m.loops[ip - s.start];
                let msgs = mix(&bank, &bank_out, &lp.query, 4);
                cur = self.inkling_layer(m, slot, ip, cur, &mut blocks, Some((&msgs, lp)), position)?;
            }
        }
        for il in s.end..s.phys {
            cur = self.inkling_layer(m, il, il, cur, &mut blocks, None, position)?;
        }
        Ok(mix(&blocks, &cur, &m.out_query, 1).swap_remove(0))
    }

    pub(super) fn inkling_trim(&mut self, length: usize) {
        self.inkling_kv.iter_mut().for_each(|kv| kv.trim(length));
    }

    /// Whether cutting back to `length` needs SWA rows already dropped.
    pub(super) fn inkling_lost(&self, length: usize) -> bool {
        self.inkling_kv.iter().any(|c| c.keep.is_some_and(|k| c.base > (length + 1).saturating_sub(k - ROLLBACK)))
    }

    pub(super) fn inkling_truncate(&mut self, length: usize) {
        for kv in &mut self.inkling_kv {
            let rows = length.saturating_sub(kv.base);
            kv.keys.truncate(rows * kv.width);
            kv.values.truncate(rows * kv.width);
        }
    }

    pub(super) fn inkling_reset(&mut self) {
        for kv in &mut self.inkling_kv {
            kv.keys.clear();
            kv.values.clear();
            kv.base = 0;
        }
        self.inkling_conv.iter_mut().for_each(|c| c.iter_mut().for_each(|v| *v = 0.0));
    }

    pub(super) fn inkling_bytes(&self) -> usize {
        self.inkling_kv.iter().map(|c| c.keys.bytes() + c.values.bytes()).sum()
    }
}
