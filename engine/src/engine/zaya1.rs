//! ZAYA1: compressed convolutional attention (CCA) and an EDA router with a skip choice.
//!
//! CCA mixes queries and keys through a two-tap depthwise conv over the token axis, then a grouped two-tap conv per
//! head (both carry the previous raw rows as recurrent state), adds back a residual of the raw projections, L2-norms
//! the heads and scales the keys by a learned temperature. Half of every value comes from the previous token. The
//! router runs a small MLP whose input carries the previous layer's router state; one expert per token, or none when
//! the extra "skip" score beats the best expert.

use super::*;

pub(super) struct Layer<'a> {
    /// Depthwise conv over the raw query/key rows: two taps per channel (`[tap + 2 * channel]`) and a bias.
    conv: Vec<f32>,
    conv_bias: Vec<f32>,
    /// Grouped conv per head: `[k + head * (i + head * (group + groups * tap))]`, and a bias per channel.
    group: Vec<f32>,
    group_bias: Vec<f32>,
    temp: Vec<f32>,
    /// Residual scales: block output, residual and bias, around attention and around the experts.
    attn_scale: [Vec<f32>; 3],
    ffn_scale: [Vec<f32>; 3],
    router: Tensor<'a>,
    router_bias: Vec<f32>,
    eda: Option<Vec<f32>>,
    router_norm: NormWeights,
    fc1: Tensor<'a>,
    fc1_bias: Vec<f32>,
    fc2: Tensor<'a>,
    fc2_bias: Vec<f32>,
    out: Tensor<'a>,
    probs_bias: Vec<f32>,
}

pub(super) struct Model<'a> {
    input_scale: Vec<f32>,
    input_bias: Vec<f32>,
    layers: Vec<Layer<'a>>,
}

pub(super) fn load<'a>(weights: &'a Weights, count: usize) -> Result<Model<'a>> {
    let need = |name: &str| -> Result<Vec<f32>> {
        vector(weights, name)?.with_context(|| format!("ZAYA1 model is missing {name}"))
    };
    let layers = (0..count)
        .map(|il| {
            let p = format!("blk.{il}");
            Ok(Layer {
                conv: need(&format!("{p}.ssm_conv1d.weight"))?,
                conv_bias: need(&format!("{p}.ssm_conv1d.bias"))?,
                group: need(&format!("{p}.cca_conv_grp.weight"))?,
                group_bias: need(&format!("{p}.cca_conv_grp.bias"))?,
                temp: need(&format!("{p}.cca_temp.weight"))?,
                attn_scale: [
                    need(&format!("{p}.attn_res_scale_hs.weight"))?,
                    need(&format!("{p}.attn_resid_scale.weight"))?,
                    need(&format!("{p}.attn_resid_scale.bias"))?,
                ],
                ffn_scale: [
                    need(&format!("{p}.ffn_res_scale_hs.weight"))?,
                    need(&format!("{p}.ffn_resid_scale.weight"))?,
                    need(&format!("{p}.ffn_resid_scale.bias"))?,
                ],
                router: weights.get(&format!("{p}.ffn_gate_inp.weight"))?,
                router_bias: need(&format!("{p}.ffn_gate_inp.bias"))?,
                eda: vector(weights, &format!("{p}.ffn_router_eda.weight"))?,
                router_norm: NormWeights { weight: need(&format!("{p}.ffn_router_norm.weight"))?, bias: None },
                fc1: weights.get(&format!("{p}.ffn_router_fc1.weight"))?,
                fc1_bias: need(&format!("{p}.ffn_router_fc1.bias"))?,
                fc2: weights.get(&format!("{p}.ffn_router_fc2.weight"))?,
                fc2_bias: need(&format!("{p}.ffn_router_fc2.bias"))?,
                out: weights.get(&format!("{p}.ffn_router_out.weight"))?,
                probs_bias: need(&format!("{p}.exp_probs_b.bias"))?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Model { input_scale: need("res_scale_in.weight")?, input_bias: need("res_scale_in.bias")?, layers })
}

fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + crate::vision::encoder::erf(x as f64 / std::f64::consts::SQRT_2) as f32)
}

/// `hs * s_hs + res * s_res + b`, per channel.
fn rescale(hs: &[Vec<f32>], res: &[Vec<f32>], s: &[Vec<f32>; 3]) -> Vec<Vec<f32>> {
    hs.iter().zip(res).map(|(h, r)| (0..h.len()).map(|i| h[i] * s[0][i] + r[i] * s[1][i] + s[2][i]).collect()).collect()
}

fn l2_scaled(v: &mut [f32], scale: f32) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.iter_mut().for_each(|x| *x = *x / norm * scale);
}

impl Generic<'_> {
    pub(super) fn zaya1_forward(&mut self, xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let model = self.zaya1.take().context("ZAYA1 weights are not loaded")?;
        let result = self.zaya1_run(&model, xs, position);
        self.zaya1 = Some(model);
        result
    }

    fn zaya1_run(&mut self, m: &Model<'_>, xs: Vec<Vec<f32>>, position: usize) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        let mut xs: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| x.iter().zip(&m.input_bias).zip(&m.input_scale).map(|((x, b), s)| (x + b) * s).collect())
            .collect();
        let mut router_state: Option<Vec<Vec<f32>>> = None;
        for il in 0..self.layers.len() {
            let lz = &m.layers[il];
            let h = normed_rows(&xs, self.layers[il].attn_norm.as_ref(), Norm::Rms, eps);
            let a = self.zaya1_attention(il, lz, &h, position)?;
            let residual = rescale(&a, &xs, &lz.attn_scale);
            let h = normed_rows(&residual, self.layers[il].ffn_norm.as_ref(), Norm::Rms, eps);
            let f = self.zaya1_experts(il, lz, &h, &mut router_state)?;
            xs = rescale(&f, &residual, &lz.ffn_scale);
        }
        Ok(xs)
    }

    fn zaya1_attention(&mut self, il: usize, lz: &Layer<'_>, h: &[Vec<f32>], position: usize) -> Result<Vec<Vec<f32>>> {
        let Self { recipe, layers, caches, states, .. } = self;
        let recipe = &*recipe;
        let layer = &layers[il];
        let plan = &layer.plan;
        let attn = layer.attention.as_ref().context("missing attention weights")?;
        let (hd, heads, heads_kv) = (plan.head_k, plan.heads, plan.heads_kv);
        let (nq, groups) = (heads * hd, heads + heads_kv);
        let nqk = groups * hd;
        let rep = heads / heads_kv.max(1);
        let acts = quantize(h);
        let project = |t: &Option<Tensor<'_>>, bias: &Option<Vec<f32>>, what: &str| -> Result<Vec<Vec<f32>>> {
            let mut rows = apply(t.as_ref().with_context(|| format!("missing {what} projection"))?, &acts)?;
            add_rows(&mut rows, bias.as_deref());
            Ok(rows)
        };
        let q = project(&attn.q, &attn.q_bias, "query")?;
        let k = project(&attn.k, &attn.k_bias, "key")?;
        let v = project(&attn.v, &attn.v_bias, "value")?;
        let half = v.first().map_or(0, Vec::len) / 2;
        let state = &mut states[il];
        // Raw query/key rows with the two previous ones in front (zeros at the start).
        let mut raw: Vec<Vec<f32>> = if state.conv.len() == 2 { state.conv.clone() } else { vec![vec![0.0; nqk]; 2] };
        raw.extend(q.iter().zip(&k).map(|(q, k)| [q.as_slice(), k.as_slice()].concat()));
        let n = h.len();
        // Depthwise two-tap conv: row j reads raw rows j and j + 1, for j in 0..=n.
        let conv: Vec<Vec<f32>> = (0..=n)
            .map(|j| {
                (0..nqk)
                    .map(|c| lz.conv[2 * c] * raw[j][c] + lz.conv[2 * c + 1] * raw[j + 1][c] + lz.conv_bias[c])
                    .collect()
            })
            .collect();
        state.conv = raw[n..].to_vec();
        let mut previous = if state.state.len() == half { state.state.clone() } else { vec![0.0; half] };
        let mut qs = Vec::with_capacity(n);
        let mut ks = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let scale = (hd as f32).sqrt();
        for t in 0..n {
            // Grouped two-tap conv per head over conv rows t and t + 1.
            let mut y = vec![0.0f32; nqk];
            for g in 0..groups {
                for i in 0..hd {
                    let mut sum = lz.group_bias[g * hd + i];
                    for (tap, row) in [&conv[t], &conv[t + 1]].into_iter().enumerate() {
                        let w = &lz.group[hd * (i + hd * (g + groups * tap))..][..hd];
                        sum += w.iter().zip(&row[g * hd..(g + 1) * hd]).map(|(a, b)| a * b).sum::<f32>();
                    }
                    y[g * hd + i] = sum;
                }
            }
            let (qy, ky) = y.split_at_mut(nq);
            // Residual of the raw projections: each query head averaged with its key head, each key head the mean
            // of those averages.
            for g in 0..heads_kv {
                let kraw = &k[t][g * hd..(g + 1) * hd];
                let mut kres = vec![0.0f32; hd];
                for r in 0..rep {
                    let head = g * rep + r;
                    let qraw = &q[t][head * hd..(head + 1) * hd];
                    for i in 0..hd {
                        let res = 0.5 * (qraw[i] + kraw[i]);
                        qy[head * hd + i] += res;
                        kres[i] += res / rep as f32;
                    }
                }
                ky[g * hd..(g + 1) * hd].iter_mut().zip(&kres).for_each(|(a, b)| *a += b);
            }
            let pos = position + t;
            for head in qy.chunks_mut(hd) {
                l2_scaled(head, scale);
            }
            for (g, head) in ky.chunks_mut(hd).enumerate() {
                l2_scaled(head, scale);
                head.iter_mut().for_each(|x| *x *= lz.temp[g]);
            }
            let mut qrow = qy.to_vec();
            let mut krow = ky.to_vec();
            rope(&mut qrow, hd, plan.rope_dims, recipe.rope_kind, &layer.frequencies, pos, plan, recipe);
            rope(&mut krow, hd, plan.rope_dims, recipe.rope_kind, &layer.frequencies, pos, plan, recipe);
            qs.push(qrow);
            ks.push(krow);
            // The value's first half is this token's, the second half the previous token's second half.
            let mut value = v[t][..half].to_vec();
            value.extend_from_slice(&previous);
            previous = v[t][half..].to_vec();
            vs.push(value);
        }
        state.state = previous;
        let cache = &mut caches[il];
        cache.key_width = heads_kv * hd;
        cache.value_width = heads_kv * hd;
        for (k, v) in ks.iter().zip(&vs) {
            cache.keys.push(k);
            cache.values.push(v);
        }
        let cache = &caches[il];
        let mixed: Vec<Vec<f32>> = qs
            .par_iter()
            .enumerate()
            .map(|(t, q)| {
                attend(
                    q,
                    &Heads {
                        heads,
                        heads_kv,
                        key_dim: hd,
                        value_dim: hd,
                        keys: &cache.keys,
                        key_width: cache.key_width,
                        values: &cache.values,
                        value_width: cache.value_width,
                        start: 0,
                        end: position + t + 1 - cache.base,
                        scale: plan.scale,
                        softcap: 0.0,
                        sinks: None,
                        alibi: None,
                        keep: None,
                    },
                )
            })
            .collect();
        full_rows(&attn.output, &mixed)
    }

    fn zaya1_experts(
        &self,
        il: usize,
        lz: &Layer<'_>,
        h: &[Vec<f32>],
        router_state: &mut Option<Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        let eps = self.recipe.eps;
        let experts = self.layers[il].experts.as_ref().with_context(|| format!("layer {il} has no experts"))?;
        let count = self.recipe.experts.max(1);
        let mut r = full_rows(&lz.router, h)?;
        add_rows(&mut r, Some(&lz.router_bias));
        if let (Some(prev), Some(eda)) = (router_state.as_ref(), &lz.eda) {
            for (row, p) in r.iter_mut().zip(prev) {
                row.iter_mut().zip(p).zip(eda).for_each(|((v, p), e)| *v += p * e);
            }
        }
        *router_state = Some(r.clone());
        let mut r = normed_rows(&r, Some(&lz.router_norm), Norm::Rms, eps);
        for (tensor, bias) in [(&lz.fc1, &lz.fc1_bias), (&lz.fc2, &lz.fc2_bias)] {
            r = full_rows(tensor, &r)?;
            add_rows(&mut r, Some(bias));
            r.iter_mut().for_each(|row| row.iter_mut().for_each(|v| *v = gelu_erf(*v)));
        }
        let logits = full_rows(&lz.out, &r)?;
        let ff = experts.width;
        let width = experts.down.rows() / count;
        let mut out = vec![vec![0.0f32; width]; h.len()];
        for (t, l) in logits.iter().enumerate() {
            let peak = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = l.iter().map(|v| (v - peak).exp()).collect();
            let total: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|e| e / total).collect();
            let scores: Vec<f32> = probs.iter().zip(&lz.probs_bias).map(|(p, b)| p + b).collect();
            let (best, best_score) = scores[..count]
                .iter()
                .copied()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |acc, (e, s)| if s > acc.1 { (e, s) } else { acc });
            if scores[count] > best_score {
                continue;
            }
            let acts = quantize(std::slice::from_ref(&h[t]));
            let gu = experts.gate_up.as_ref().context("ZAYA1 experts have no fused gate/up projection")?;
            let both = apply_range(gu, best * 2 * ff, 2 * ff, &acts)?.remove(0);
            let hidden: Vec<f32> = (0..ff).map(|i| silu(both[i]) * both[ff + i]).collect();
            let down = apply_range(&experts.down, best * width, width, &quantize(&[hidden]))?.remove(0);
            out[t] = down.iter().map(|v| v * probs[best]).collect();
        }
        Ok(out)
    }
}
