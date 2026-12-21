//! Expert pruning for any mixture-of-experts model, after Strata's Coder variant (half of the experts removed, most of
//! the coding score kept): the experts a workload never picks are dropped from every layer and the model is written
//! again with the same architecture and fewer experts. Which experts matter comes from the usage the weight streamer
//! learns while the model answers, or from a calibration text run through it first, so a model pruned on code keeps
//! the experts code uses. It works on every MoE architecture the engine reads, because it only cuts tensors along
//! their expert dimension: routers, router biases and scales, expert weights, their biases and scales.

use super::gguf::Value;
use super::model::LoadedModel;
use super::writer::{Pending, Source, Writer};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct PruneReport {
    pub output: PathBuf,
    pub experts_before: usize,
    pub experts_after: usize,
    pub layers: usize,
    pub tensors_cut: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
    /// Share of the learned expert choices the kept experts covered.
    pub coverage: f64,
}

/// Whether a tensor of a mixture layer is laid out along the expert dimension (its last one).
fn per_expert(name: &str) -> bool {
    !name.contains("shexp")
        && (name.contains("_exps.") || name.contains(".ffn_gate_inp.") || name.contains(".exp_probs_b."))
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// The experts to keep in one layer: the `keep` most chosen, in their original order so routing stays consistent.
pub fn choose(heat: &[u32], keep: usize) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..heat.len()).collect();
    ranked.sort_by(|a, b| heat[*b].cmp(&heat[*a]).then(a.cmp(b)));
    ranked.truncate(keep);
    ranked.sort_unstable();
    ranked
}

/// Cuts `bytes`, laid out as `count` equal blocks along the last dimension, down to the `kept` blocks.
pub fn cut(bytes: &[u8], count: usize, kept: &[usize]) -> Option<Vec<u8>> {
    if count == 0 || !bytes.len().is_multiple_of(count) {
        return None;
    }
    let block = bytes.len() / count;
    let mut out = Vec::with_capacity(block * kept.len());
    for e in kept {
        out.extend_from_slice(bytes.get(e * block..(e + 1) * block)?);
    }
    Some(out)
}

/// Writes `output` with `share` (0..1) of the experts of `input`. With `calibration`, that text is run through the
/// model first so the usage reflects it; otherwise the usage learned from earlier answers is used.
pub fn prune(
    input: &Path,
    output: &Path,
    share: f64,
    calibration: Option<&Path>,
    context: usize,
) -> Result<PruneReport> {
    ensure!(share > 0.0 && share < 1.0, "keep a share between 0 and 1 of the experts, such as 0.5");
    ensure!(input != output, "write the pruned model to a new file");
    let model = LoadedModel::open(input)?;
    let count = model.config.experts;
    ensure!(count > 1, "{} has no mixture-of-experts layers to prune", input.display());
    if let Some(file) = calibration {
        let text = std::fs::read_to_string(file).with_context(|| format!("could not read {}", file.display()))?;
        ensure!(
            std::env::var("CASCADE_STREAM").map(|v| v != "off").unwrap_or(true),
            "calibration needs the weight streamer, which CASCADE_STREAM=off switches off"
        );
        // The streamer counts every routing decision and saves the counts when the run ends.
        super::local::perplexity(&model, &text, context)?;
    }
    let heat = super::stream::learned_heat(&model).context("no expert usage is known for this model yet; pass --calibrate <text file> with text like the work it will do, or use it for a while first")?;
    let keep = ((count as f64 * share).round() as usize).clamp(model.config.experts_used.max(1), count);
    ensure!(keep < count, "keeping {keep} of {count} experts removes nothing");
    let (source, weights) = super::model::open_source(input)?;
    ensure!(
        !weights.names().any(|n| n.contains("tid2eid")),
        "this model routes some layers by token id to fixed experts, which cannot be pruned"
    );
    let mut chosen: Vec<Option<Vec<usize>>> = vec![None; heat.len()];
    let (mut covered, mut total) = (0u64, 0u64);
    for (il, layer) in heat.iter().enumerate() {
        if layer.len() == count && layer.iter().any(|h| *h > 0) {
            let kept = choose(layer, keep);
            covered += kept.iter().map(|e| layer[*e] as u64).sum::<u64>();
            total += layer.iter().map(|h| *h as u64).sum::<u64>();
            chosen[il] = Some(kept);
        }
    }
    let mut writer = Writer::default();
    for (k, v) in &source.metadata {
        writer.set(k, v.clone());
    }
    let count_key = source
        .metadata
        .keys()
        .find(|k| k.ends_with(".expert_count"))
        .cloned()
        .context("the model has no expert_count")?;
    writer.set(
        &count_key,
        match source.metadata.get(&count_key) {
            Some(Value::U64(_)) => Value::U64(keep as u64),
            Some(Value::I32(_)) => Value::I32(keep as i32),
            _ => Value::U32(keep as u32),
        },
    );
    let name = output.file_stem().and_then(|s| s.to_str()).unwrap_or("pruned").to_string();
    writer.set("general.name", Value::String(name));
    let mut names: Vec<&str> = weights.names().collect();
    names.sort();
    let (mut cut_tensors, mut before, mut after) = (0usize, 0u64, 0u64);
    let mut layers = 0usize;
    let mut seen = std::collections::BTreeSet::new();
    for name in names {
        let tensor = weights.get(name)?;
        before += tensor.bytes.len() as u64;
        let expert_layer =
            layer_of(name).filter(|_| per_expert(name) && tensor.dimensions.last() == Some(&(count as u64)));
        match expert_layer {
            Some(il) => {
                let kept = match chosen.get(il).and_then(Option::as_ref) {
                    Some(kept) => kept,
                    None => bail!("layer {il} has experts but no learned usage; calibrate with a longer text"),
                };
                let bytes = cut(tensor.bytes, count, kept)
                    .with_context(|| format!("{name} does not split into {count} experts"))?;
                let mut dimensions = tensor.dimensions.clone();
                *dimensions.last_mut().expect("the tensor has dimensions") = keep as u64;
                after += bytes.len() as u64;
                cut_tensors += 1;
                if seen.insert(il) {
                    layers += 1;
                }
                writer.add(Pending {
                    name: name.to_string(),
                    dimensions,
                    kind: tensor.kind,
                    source: Source::Owned(bytes),
                });
            }
            None => {
                after += tensor.bytes.len() as u64;
                writer.add(Pending {
                    name: name.to_string(),
                    dimensions: tensor.dimensions.clone(),
                    kind: tensor.kind,
                    source: Source::Borrowed(tensor.bytes),
                });
            }
        }
    }
    ensure!(cut_tensors > 0, "no expert tensors were found to prune");
    writer.save(output)?;
    Ok(PruneReport {
        output: output.to_path_buf(),
        experts_before: count,
        experts_after: keep,
        layers,
        tensors_cut: cut_tensors,
        bytes_before: before,
        bytes_after: after,
        coverage: if total > 0 { covered as f64 / total as f64 } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_most_chosen_experts_in_order() {
        assert_eq!(choose(&[5, 0, 9, 1, 9, 2], 3), vec![0, 2, 4]);
        let bytes: Vec<u8> = (0..12).collect();
        assert_eq!(cut(&bytes, 4, &[1, 3]).unwrap(), vec![3, 4, 5, 9, 10, 11]);
        assert!(cut(&bytes, 5, &[0]).is_none());
        assert!(
            per_expert("blk.3.ffn_down_exps.weight")
                && per_expert("blk.3.ffn_gate_inp.weight")
                && per_expert("blk.0.exp_probs_b.bias")
        );
        assert!(
            !per_expert("blk.3.ffn_gate_inp_shexp.weight")
                && !per_expert("blk.3.ffn_down_shexp.weight")
                && !per_expert("blk.3.attn_q.weight")
        );
        assert_eq!(layer_of("blk.12.ffn_up_exps.weight"), Some(12));
    }
}
