//! Running Llama and Qwen layouts on NVIDIA and AMD GPUs: weights placed in VRAM (or split with the processor), the
//! attention cache in half precision or compressed, and single-token and batched steps.

use super::model::Tensor;
use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct DeviceStats {
    pub name: String,
    pub resident_tensors: usize,
    pub resident_bytes: u64,
    pub resident_fraction: f32,
    pub kv_cache_bytes: u64,
    pub budget_bytes: u64,
    pub offloaded_rows: u64,
    pub host_rows: u64,
    pub uploads: u64,
    pub upload_bytes: u64,
    pub downloads: u64,
    pub download_bytes: u64,
    pub launches: u64,
    pub synchronizations: u64,
    pub upload_seconds: f64,
    pub download_seconds: f64,
    pub launch_seconds: f64,
    pub synchronize_seconds: f64,
    pub rejected: Vec<String>,
    pub traced_operations: std::collections::BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct BlockShape {
    pub layer: usize,
    pub position: usize,
    pub embedding: usize,
    pub hidden: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head_dim: usize,
    pub capacity: usize,
    pub epsilon: f32,
    pub interleaved_rope: bool,
}

pub struct BlockWeights<'a, 'm> {
    pub attn_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub query: &'a Tensor<'m>,
    pub key: &'a Tensor<'m>,
    pub value: &'a Tensor<'m>,
    pub output: &'a Tensor<'m>,
    pub gate: &'a Tensor<'m>,
    pub up: &'a Tensor<'m>,
    pub down: &'a Tensor<'m>,
    pub query_bias: Option<&'a [f32]>,
    pub key_bias: Option<&'a [f32]>,
    pub value_bias: Option<&'a [f32]>,
}

pub const BATCH_TOKENS: usize = 64;

/// Whether the device can run this tensor: a supported format and no per-tensor output scale, which the kernels do
/// not apply (FP8 and NVFP4 conversions may carry one; those tensors stay on the processor).
pub fn usable(tensor: &super::model::Tensor<'_>) -> bool {
    supported(tensor.kind) && tensor.scale == 1.0
}

pub fn supported(kind: super::gguf::GgmlType) -> bool {
    use super::gguf::GgmlType;
    // The last group runs the per-group kernels (cascade_group_gemv), the same as the WGSL ones that are checked
    // against the CPU; the first seven have hand-tuned kernels.
    matches!(
        kind,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Q4_0
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
            | GgmlType::Bf16
            | GgmlType::Tq1_0
            | GgmlType::Tq2_0
            | GgmlType::Mxfp4
            | GgmlType::Nvfp4
            | GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::F8E4m3
    )
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod backend {
    use super::{BlockShape, BlockWeights, DeviceStats, usable};
    use crate::engine::model::Tensor;
    use crate::kernels::cuda::{Buffer, Context, HostBuffer};
    use anyhow::Result;
    use std::collections::HashMap;
    use std::time::Instant;

    const MINIMUM_RESERVE: u64 = 256 * 1024 * 1024;
    const MAXIMUM_RESERVE: u64 = 2 * 1024 * 1024 * 1024;

    fn reserve_for(total: u64, integrated: bool) -> u64 {
        if integrated {
            return (total / 4).clamp(MINIMUM_RESERVE, 8 * 1024 * 1024 * 1024);
        }
        (total / 16).clamp(MINIMUM_RESERVE, MAXIMUM_RESERVE)
    }

    struct StreamState {
        residual: Buffer,
        normed: Buffer,
        query: Buffer,
        key: Buffer,
        value: Buffer,
        attention: Buffer,
        projected: Buffer,
        gate: Buffer,
        up: Buffer,
        scores: Buffer,
        sine: Buffer,
        cosine: Buffer,
        embedding: usize,
        hidden: usize,
        heads: usize,
        head_dim: usize,
        capacity: usize,
    }

    struct BatchState {
        tokens: usize,
        attention_tokens: usize,
        residual: Buffer,
        normed: Buffer,
        query: Buffer,
        key: Buffer,
        value: Buffer,
        attention: Buffer,
        projected: Buffer,
        gate: Buffer,
        up: Buffer,
        scores: Buffer,
        sine: Buffer,
        cosine: Buffer,
        pinned_x: HostBuffer,
        pinned_sine: HostBuffer,
        pinned_cosine: HostBuffer,
        reserved: u64,
    }

    struct Resident {
        buffer: Buffer,
        row_stride: usize,
        rows: usize,
        /// The tensor row held first: 0 on the main device, where a peer's share starts on a peer.
        first: usize,
    }
    /// Another GPU holding the rows of each tensor that come after the main device's share (tensor parallelism by
    /// rows): projections run on every device at once and the host joins the parts.
    struct Peer {
        context: Context,
        resident: HashMap<usize, Resident>,
        activation: Option<Buffer>,
        staging_in: Option<HostBuffer>,
        outputs: Vec<Buffer>,
        staging_out: Vec<HostBuffer>,
        budget: u64,
        used: u64,
    }
    impl Peer {
        fn open(index: usize) -> Option<Self> {
            let context = Context::on(index).ok()?;
            let device = context.device();
            let budget = match super::budget_override() {
                Some(limit) => limit.min(device.free_bytes),
                None => device.free_bytes.saturating_sub(reserve_for(device.total_bytes, device.integrated)),
            };
            (budget > 0).then(|| Self {
                context,
                resident: HashMap::new(),
                activation: None,
                staging_in: None,
                outputs: Vec::new(),
                staging_out: Vec::new(),
                budget,
                used: 0,
            })
        }
        /// Uploads rows `first..first + rows` of `tensor`; false when it has a share already or no room.
        fn upload(&mut self, tensor: &Tensor<'_>, first: usize, rows: usize, stats: &mut DeviceStats) -> Result<bool> {
            let key = tensor.bytes.as_ptr() as usize;
            if rows == 0 || self.resident.contains_key(&key) {
                return Ok(false);
            }
            let row_stride = tensor.row_bytes()?;
            let bytes = rows * row_stride;
            if self.used + bytes as u64 > self.budget {
                return Ok(false);
            }
            let Ok(buffer) = self.context.alloc(bytes) else { return Ok(false) };
            let started = Instant::now();
            self.context.upload(&buffer, &tensor.bytes[first * row_stride..first * row_stride + bytes])?;
            self.context.sync()?;
            stats.upload_seconds += started.elapsed().as_secs_f64();
            stats.uploads += 1;
            stats.upload_bytes += bytes as u64;
            self.used += bytes as u64;
            self.resident.insert(key, Resident { buffer, row_stride, rows, first });
            Ok(true)
        }
        /// Queues `x` and, per part (slot, rows, tensor), this device's leading `rows` of its share of the tensor.
        fn launch(&mut self, parts: &[(usize, usize, &Tensor<'_>)], x: &[f32], tokens: usize) -> Result<()> {
            self.context.bind()?;
            let bytes = std::mem::size_of_val(x).max(4096);
            if self.activation.as_ref().is_none_or(|buffer| buffer.bytes() < bytes) {
                self.activation = Some(self.context.alloc(bytes)?);
            }
            if self.staging_in.as_ref().is_none_or(|buffer| buffer.bytes() < bytes) {
                self.staging_in = Some(self.context.alloc_host(bytes)?);
            }
            for &(slot, rows, _) in parts {
                let wanted = (rows * tokens * std::mem::size_of::<f32>()).max(4096);
                while self.outputs.len() <= slot {
                    self.outputs.push(self.context.alloc(wanted)?);
                    self.staging_out.push(self.context.alloc_host(wanted)?);
                }
                if self.outputs[slot].bytes() < wanted {
                    self.outputs[slot] = self.context.alloc(wanted)?;
                    self.staging_out[slot] = self.context.alloc_host(wanted)?;
                }
            }
            let staging = self.staging_in.as_mut().expect("allocated above");
            let sent = staging.write(x)?;
            let activation = self.activation.as_ref().expect("allocated above");
            self.context.upload_pinned(activation, staging, sent)?;
            let in_dim = x.len() / tokens;
            for &(slot, rows, tensor) in parts {
                let resident = &self.resident[&(tensor.bytes.as_ptr() as usize)];
                if tokens == 1 {
                    self.context.gemv(
                        tensor.kind.id(),
                        &resident.buffer,
                        resident.row_stride,
                        activation,
                        &self.outputs[slot],
                        rows,
                        in_dim,
                        0,
                    )?;
                } else {
                    self.context.gemm(
                        tensor.kind.id(),
                        &resident.buffer,
                        resident.row_stride,
                        activation,
                        &self.outputs[slot],
                        rows,
                        in_dim,
                        tokens,
                    )?;
                }
            }
            Ok(())
        }
    }

    pub struct DeviceModel {
        context: Context,
        resident: HashMap<usize, Resident>,
        activation: Option<Buffer>,
        outputs: Vec<Buffer>,
        staging_in: Option<HostBuffer>,
        staging_out: Vec<HostBuffer>,
        stream_state: Option<StreamState>,
        batch_state: Option<BatchState>,
        staged_uploads: bool,
        trace: bool,
        staging_rope: Vec<HostBuffer>,
        norms: HashMap<usize, Buffer>,
        /// Per layer: the half-precision keys and values, or with `kv_bits` 4 or 8 the packed steps and the scales,
        /// tags and window of the compressed cache.
        cache: Vec<(Buffer, Buffer)>,
        kv_bits: usize,
        /// The capacity the compressed cache was laid out for, which can exceed a later batch's capacity.
        kv_capacity: usize,
        budget: u64,
        used: u64,
        stats: DeviceStats,
        peers: Vec<Peer>,
        /// Per slot of the last split launch: (device, first row, rows), device 0 the main one and `k` peer `k - 1`.
        segments: Vec<Vec<(usize, usize, usize)>>,
        split_tokens: usize,
        gather: Vec<f32>,
    }

    /// The GPUs to use, in order: `CASCADE_DEVICES` as a comma list of indices (`0,1`), or every device.
    fn device_list() -> Vec<usize> {
        match std::env::var("CASCADE_DEVICES") {
            Ok(list) => list.split(',').filter_map(|part| part.trim().parse().ok()).collect(),
            Err(_) => (0..crate::kernels::cuda::device_count()).collect(),
        }
    }

    impl DeviceModel {
        pub fn open() -> Option<Self> {
            let list = device_list();
            let first = *list.first()?;
            let peers: Vec<Peer> = list[1..].iter().filter_map(|&index| Peer::open(index)).collect();
            let context = Context::on(first).ok()?;
            let device = context.device();
            let free = device.free_bytes;
            let budget = match super::budget_override() {
                Some(limit) => limit.min(free),
                None => free.saturating_sub(reserve_for(device.total_bytes, device.integrated)),
            };
            if budget == 0 {
                return None;
            }
            let mut name = format!(
                "{} (sm_{}{}, {} multiprocessors{})",
                device.name,
                device.major,
                device.minor,
                device.sm_count,
                if device.integrated { ", integrated memory" } else { "" }
            );
            for peer in &peers {
                name.push_str(&format!(" + {}", peer.context.device().name));
            }
            Some(Self {
                context,
                resident: HashMap::new(),
                activation: None,
                outputs: Vec::new(),
                staging_in: None,
                staging_out: Vec::new(),
                stream_state: None,
                batch_state: None,
                staged_uploads: false,
                trace: false,
                staging_rope: Vec::new(),
                norms: HashMap::new(),
                cache: Vec::new(),
                kv_bits: 16,
                kv_capacity: 0,
                budget,
                used: 0,
                stats: DeviceStats {
                    name,
                    budget_bytes: budget + peers.iter().map(|peer| peer.budget).sum::<u64>(),
                    ..DeviceStats::default()
                },
                peers,
                segments: Vec::new(),
                split_tokens: 0,
                gather: Vec::new(),
            })
        }

        pub fn stats(&self) -> &DeviceStats {
            &self.stats
        }

        pub fn set_trace(&mut self, enabled: bool) {
            self.trace = enabled;
        }

        pub fn reset_stats(&mut self) {
            let name = self.stats.name.clone();
            let resident_tensors = self.resident.len();
            let resident_bytes = self.used;
            let budget_bytes = self.budget;
            let kv_cache_bytes = self.stats.kv_cache_bytes;
            let resident_fraction = self.stats.resident_fraction;
            self.stats = DeviceStats {
                name,
                resident_tensors,
                resident_bytes,
                resident_fraction,
                kv_cache_bytes,
                budget_bytes,
                ..DeviceStats::default()
            };
        }

        fn ensure_activation(&mut self, in_dim: usize) -> Result<()> {
            let wanted = in_dim * std::mem::size_of::<f32>();
            if self.activation.as_ref().map(|buffer| buffer.bytes() < wanted).unwrap_or(true) {
                self.activation = Some(self.context.alloc(wanted.max(4096))?);
            }
            if self.staging_in.as_ref().map(|buffer| buffer.bytes() < wanted).unwrap_or(true) {
                self.staging_in = Some(self.context.alloc_host(wanted.max(4096))?);
            }
            Ok(())
        }

        fn ensure_staging_out(&mut self, slot: usize, rows: usize) -> Result<()> {
            let wanted = (rows * std::mem::size_of::<f32>()).max(4096);
            while self.staging_out.len() <= slot {
                self.staging_out.push(self.context.alloc_host(wanted)?);
            }
            if self.staging_out[slot].bytes() < wanted {
                self.staging_out[slot] = self.context.alloc_host(wanted)?;
            }
            Ok(())
        }

        fn send(&mut self, x: &[f32]) -> Result<()> {
            let staging = self.staging_in.as_mut().expect("pinned input buffer exists");
            let bytes = staging.write(x)?;
            let activation = self.activation.as_ref().expect("activation buffer exists");
            self.context.upload_pinned(activation, staging, bytes)
        }

        fn queue_receive(&mut self, slot: usize, bytes: usize) -> Result<()> {
            let staging = &mut self.staging_out[slot];
            self.context.download_pinned(staging, &self.outputs[slot], bytes)
        }

        fn ensure_output(&mut self, slot: usize, rows: usize) -> Result<()> {
            let wanted = (rows * std::mem::size_of::<f32>()).max(4096);
            while self.outputs.len() <= slot {
                self.outputs.push(self.context.alloc(wanted)?);
            }
            if self.outputs[slot].bytes() < wanted {
                self.outputs[slot] = self.context.alloc(wanted)?;
            }
            Ok(())
        }

        fn upload_rows(&mut self, tensor: &Tensor<'_>, rows: usize) -> Result<Option<usize>> {
            let key = tensor.bytes.as_ptr() as usize;
            if let Some(existing) = self.resident.get(&key) {
                return Ok(if existing.rows >= rows { Some(key) } else { None });
            }
            let row_stride = tensor.row_bytes()?;
            let rows = rows.min(tensor.rows());
            if rows == 0 {
                return Ok(None);
            }
            let bytes = rows * row_stride;
            if self.used + bytes as u64 > self.budget {
                return Ok(None);
            }
            let buffer = match self.context.alloc(bytes) {
                Ok(buffer) => buffer,
                Err(_) => return Ok(None),
            };
            let started = Instant::now();
            self.context.upload(&buffer, &tensor.bytes[..bytes])?;
            self.context.sync()?;
            self.stats.upload_seconds += started.elapsed().as_secs_f64();
            self.stats.uploads += 1;
            self.stats.upload_bytes += bytes as u64;
            self.used += bytes as u64;
            self.stats.resident_bytes = self.used;
            self.resident.insert(key, Resident { buffer, row_stride, rows, first: 0 });
            self.stats.resident_tensors = self.resident.len();
            Ok(Some(key))
        }

        fn resident_for(&mut self, tensor: &Tensor<'_>) -> Result<Option<usize>> {
            self.upload_rows(tensor, tensor.rows())
        }

        fn main_rows(&self, tensor: &Tensor<'_>) -> usize {
            self.resident.get(&(tensor.bytes.as_ptr() as usize)).map(|entry| entry.rows).unwrap_or(0)
        }

        /// The leading rows of `tensor` held on the GPUs: the main device's share and the peers' shares after it.
        pub fn resident_rows(&self, tensor: &Tensor<'_>) -> usize {
            let key = tensor.bytes.as_ptr() as usize;
            let mut covered = self.main_rows(tensor);
            for peer in &self.peers {
                match peer.resident.get(&key) {
                    Some(entry) if entry.first == covered => covered += entry.rows,
                    _ => break,
                }
            }
            covered
        }

        /// Gives the peers the rows the main device had no room for, each up to its own budget.
        fn spread(&mut self, tensors: &[&Tensor<'_>]) -> Result<()> {
            for index in 0..self.peers.len() {
                let mut remaining = 0u64;
                for tensor in tensors.iter().filter(|tensor| usable(tensor)) {
                    remaining += ((tensor.rows() - self.resident_rows(tensor)) * tensor.row_bytes()?) as u64;
                }
                if remaining == 0 {
                    break;
                }
                let fraction =
                    self.peers[index].budget.saturating_sub(self.peers[index].used) as f64 / remaining as f64;
                self.peers[index].context.bind()?;
                for tensor in tensors.iter().filter(|tensor| usable(tensor)) {
                    let covered = self.resident_rows(tensor);
                    let left = tensor.rows() - covered;
                    let rows = if fraction >= 1.0 { left } else { (left as f64 * fraction).floor() as usize };
                    self.peers[index].upload(tensor, covered, rows, &mut self.stats)?;
                }
            }
            self.context.bind()?;
            self.stats.resident_bytes = self.used + self.peers.iter().map(|peer| peer.used).sum::<u64>();
            Ok(())
        }

        /// What the main device may still take.
        pub fn free_budget(&self) -> u64 {
            self.budget.saturating_sub(self.used)
        }

        /// How many leading layers fit whole on the device, each with its `cache` bytes of keys and values. 0 when
        /// there are several GPUs (their rows are spread instead) or not even one layer fits.
        pub fn fit_layers(&self, layers: &[Vec<&Tensor<'_>>], cache: u64) -> usize {
            // The activations and attention scores of a small prompt pass need room too.
            const WORKING: u64 = 32 << 20;
            if !self.peers.is_empty() {
                return 0;
            }
            let mut left = self.budget.saturating_sub(self.used + WORKING);
            let mut count = 0;
            for layer in layers {
                if !layer.iter().all(|tensor| usable(tensor)) {
                    break;
                }
                let bytes = cache + layer.iter().map(|tensor| tensor.bytes.len() as u64).sum::<u64>();
                if bytes > left {
                    break;
                }
                left -= bytes;
                count += 1;
            }
            count
        }

        /// Copies the hidden state after the last layer run here: one row of a token, or every row of a batch.
        pub fn read_hidden(&mut self, out: &mut [f32], batch: bool) -> Result<()> {
            let residual = if batch {
                &self.batch_state.as_ref().expect("batch state exists").residual
            } else {
                &self.stream_state.as_ref().expect("stream state exists").residual
            };
            let started = Instant::now();
            self.context.download_f32(residual, out)?;
            self.context.sync()?;
            self.staged_uploads = false;
            self.stats.download_seconds += started.elapsed().as_secs_f64();
            self.stats.downloads += 1;
            self.stats.download_bytes += std::mem::size_of_val(out) as u64;
            self.stats.synchronizations += 1;
            Ok(())
        }

        pub fn plan(&mut self, tensors: &[&Tensor<'_>]) -> Result<f32> {
            self.context.bind()?;
            let total: u64 =
                tensors.iter().filter(|tensor| usable(tensor)).map(|tensor| tensor.bytes.len() as u64).sum();
            if total == 0 {
                return Ok(0.0);
            }
            let headroom = self.budget.saturating_sub(self.used);
            if headroom >= total {
                for tensor in tensors {
                    if usable(tensor) {
                        self.resident_for(tensor)?;
                    }
                }
                self.stats.resident_fraction = 1.0;
                return Ok(1.0);
            }
            let fraction = (headroom as f64 / total as f64) as f32;
            for tensor in tensors {
                if !usable(tensor) {
                    continue;
                }
                let rows = (tensor.rows() as f32 * fraction).floor() as usize;
                self.upload_rows(tensor, rows)?;
            }
            self.spread(tensors)?;
            let mut resident = 0u64;
            for tensor in tensors.iter().filter(|tensor| usable(tensor)) {
                resident += (self.resident_rows(tensor) * tensor.row_bytes()?) as u64;
            }
            self.stats.resident_fraction = (resident as f64 / total as f64) as f32;
            Ok(self.stats.resident_fraction)
        }

        pub fn launch_split(&mut self, plan: &[(usize, &Tensor<'_>)], x: &[f32]) -> Result<bool> {
            self.launch_split_batch(plan, x, 1)
        }

        pub fn launch_split_batch(&mut self, plan: &[(usize, &Tensor<'_>)], x: &[f32], tokens: usize) -> Result<bool> {
            if plan.is_empty() || tokens == 0 || tokens > Context::MAX_BATCH || !x.len().is_multiple_of(tokens) {
                return Ok(false);
            }
            let in_dim = x.len() / tokens;
            for (rows, tensor) in plan {
                if *rows == 0 || !usable(tensor) || tensor.row_length() != in_dim || self.resident_rows(tensor) < *rows
                {
                    return Ok(false);
                }
            }
            self.context.bind()?;
            // Each slot's rows: the main device's first, then each peer's share that falls inside them.
            self.segments.resize_with(plan.len().max(self.segments.len()), Vec::new);
            let mut peer_parts: Vec<Vec<(usize, usize, &Tensor<'_>)>> =
                (0..self.peers.len()).map(|_| Vec::new()).collect();
            for (slot, (rows, tensor)) in plan.iter().enumerate() {
                let main = self.main_rows(tensor).min(*rows);
                let key = tensor.bytes.as_ptr() as usize;
                let segments = &mut self.segments[slot];
                segments.clear();
                if main > 0 {
                    segments.push((0, 0, main));
                }
                for (index, peer) in self.peers.iter().enumerate() {
                    if let Some(entry) = peer.resident.get(&key).filter(|entry| entry.first < *rows) {
                        let count = entry.rows.min(*rows - entry.first);
                        segments.push((index + 1, entry.first, count));
                        peer_parts[index].push((slot, count, *tensor));
                    }
                }
            }
            self.split_tokens = tokens;
            self.ensure_activation(x.len())?;
            for (slot, (rows, tensor)) in plan.iter().enumerate() {
                let main = self.main_rows(tensor).min(*rows);
                self.ensure_output(slot, main * tokens)?;
                self.ensure_staging_out(slot, main * tokens)?;
            }

            let started = Instant::now();
            self.send(x)?;
            self.stats.upload_seconds += started.elapsed().as_secs_f64();
            self.stats.uploads += 1;
            self.stats.upload_bytes += std::mem::size_of_val(x) as u64;

            let started = Instant::now();
            {
                let activation = self.activation.as_ref().expect("activation buffer exists");
                for (slot, (rows, tensor)) in plan.iter().enumerate() {
                    let rows = self.main_rows(tensor).min(*rows);
                    if rows == 0 {
                        continue;
                    }
                    let resident = &self.resident[&(tensor.bytes.as_ptr() as usize)];
                    if tokens == 1 {
                        self.context.gemv(
                            tensor.kind.id(),
                            &resident.buffer,
                            resident.row_stride,
                            activation,
                            &self.outputs[slot],
                            rows,
                            in_dim,
                            0,
                        )?;
                    } else {
                        self.context.gemm(
                            tensor.kind.id(),
                            &resident.buffer,
                            resident.row_stride,
                            activation,
                            &self.outputs[slot],
                            rows,
                            in_dim,
                            tokens,
                        )?;
                    }
                    self.stats.launches += 1;
                }
            }
            for (peer, parts) in self.peers.iter_mut().zip(&peer_parts) {
                if !parts.is_empty() {
                    peer.launch(parts, x, tokens)?;
                    self.stats.launches += parts.len() as u64;
                    self.stats.uploads += 1;
                }
            }
            self.context.bind()?;
            self.stats.launch_seconds += started.elapsed().as_secs_f64();
            Ok(true)
        }

        pub fn collect_split(&mut self, outs: &mut [&mut [f32]]) -> Result<()> {
            let started = Instant::now();
            let mut bytes = 0u64;
            let single = (0..outs.len())
                .all(|slot| self.segments.get(slot).is_none_or(|segments| segments.iter().all(|part| part.0 == 0)));
            if single {
                for (slot, out) in outs.iter().enumerate() {
                    let size = std::mem::size_of_val(&out[..]);
                    self.queue_receive(slot, size)?;
                    bytes += size as u64;
                }
                self.context.sync()?;
                for (slot, out) in outs.iter_mut().enumerate() {
                    self.staging_out[slot].read(out)?;
                }
            } else {
                bytes = self.gather_split(outs)?;
            }
            self.stats.download_seconds += started.elapsed().as_secs_f64();
            self.stats.downloads += outs.len() as u64;
            self.stats.download_bytes += bytes;
            self.stats.synchronizations += 1;
            self.stats.offloaded_rows += outs.iter().map(|out| out.len() as u64).sum::<u64>();
            Ok(())
        }

        /// Downloads every device's part of the last split launch and puts the rows in order, token by token.
        fn gather_split(&mut self, outs: &mut [&mut [f32]]) -> Result<u64> {
            let tokens = self.split_tokens.max(1);
            let float = std::mem::size_of::<f32>();
            let mut bytes = 0u64;
            for slot in 0..outs.len() {
                for part in 0..self.segments[slot].len() {
                    let (device, _, rows) = self.segments[slot][part];
                    let size = rows * tokens * float;
                    bytes += size as u64;
                    if device == 0 {
                        self.queue_receive(slot, size)?;
                    } else {
                        let peer = &mut self.peers[device - 1];
                        peer.context.bind()?;
                        peer.context.download_pinned(&mut peer.staging_out[slot], &peer.outputs[slot], size)?;
                    }
                }
            }
            for peer in &self.peers {
                peer.context.bind()?;
                peer.context.sync()?;
            }
            self.context.bind()?;
            self.context.sync()?;
            for (slot, out) in outs.iter_mut().enumerate() {
                let total = out.len() / tokens;
                for &(device, first, rows) in &self.segments[slot] {
                    self.gather.resize(rows * tokens, 0.0);
                    let staging =
                        if device == 0 { &self.staging_out[slot] } else { &self.peers[device - 1].staging_out[slot] };
                    staging.read(&mut self.gather)?;
                    for token in 0..tokens {
                        out[token * total + first..token * total + first + rows]
                            .copy_from_slice(&self.gather[token * rows..(token + 1) * rows]);
                    }
                }
            }
            Ok(bytes)
        }

        pub fn launch_rows(&mut self, rows: usize, tensor: &Tensor<'_>, x: &[f32]) -> Result<bool> {
            self.launch_split(&[(rows, tensor)], x)
        }

        pub fn collect_rows(&mut self, out: &mut [f32]) -> Result<()> {
            self.collect_split(&mut [out])
        }

        fn eligible(&mut self, tensor: &Tensor<'_>, x: &[f32]) -> Result<Option<usize>> {
            if !usable(tensor) {
                let label = tensor.kind.name().to_string();
                if !self.stats.rejected.contains(&label) {
                    self.stats.rejected.push(label);
                }
                return Ok(None);
            }
            if tensor.row_length() != x.len() {
                return Ok(None);
            }
            self.resident_for(tensor)
        }

        fn floats(&self, count: usize) -> Result<Buffer> {
            self.context.alloc((count * std::mem::size_of::<f32>()).max(4096))
        }

        fn norm_buffer(&mut self, weight: &[f32]) -> Result<usize> {
            let key = weight.as_ptr() as usize;
            if !self.norms.contains_key(&key) {
                let buffer = self.floats(weight.len())?;
                let mut staging = self.context.alloc_host(std::mem::size_of_val(weight))?;
                let bytes = staging.write(weight)?;
                self.context.upload_pinned(&buffer, &staging, bytes)?;
                self.context.sync()?;
                self.used += bytes as u64;
                self.norms.insert(key, buffer);
            }
            Ok(key)
        }

        fn bias_buffers(&mut self, weights: &BlockWeights<'_, '_>) -> Result<[Option<usize>; 3]> {
            let mut keys = [None; 3];
            for (slot, bias) in [weights.query_bias, weights.key_bias, weights.value_bias].into_iter().enumerate() {
                let Some(bias) = bias else { continue };
                let key = bias.as_ptr() as usize;
                if !self.norms.contains_key(&key) {
                    let tiled = bias.repeat(super::BATCH_TOKENS);
                    let buffer = self.floats(tiled.len())?;
                    let mut staging = self.context.alloc_host(std::mem::size_of_val(tiled.as_slice()))?;
                    let bytes = staging.write(&tiled)?;
                    self.context.upload_pinned(&buffer, &staging, bytes)?;
                    self.context.sync()?;
                    self.used += bytes as u64;
                    self.norms.insert(key, buffer);
                }
                keys[slot] = Some(key);
            }
            Ok(keys)
        }

        fn ensure_stream(&mut self, shape: &BlockShape, blocks: usize) -> Result<bool> {
            let matches = self
                .stream_state
                .as_ref()
                .map(|state| {
                    state.embedding == shape.embedding
                        && state.hidden == shape.hidden
                        && state.heads == shape.heads
                        && state.head_dim == shape.head_dim
                        && state.capacity >= shape.capacity
                })
                .unwrap_or(false);
            if matches && self.cache.len() >= blocks {
                return Ok(true);
            }
            let kv_dim = shape.heads_kv * shape.head_dim;
            // The compressed cache needs groups of 32 inside each head and fits heads of up to 256 in shared memory.
            let kv_bits = match crate::engine::resources::kv_bits() {
                bits @ (4 | 8) if shape.head_dim.is_multiple_of(32) && shape.head_dim <= 256 => usize::from(bits),
                _ => 16,
            };
            let (first_bytes, second_bytes) = if kv_bits == 16 {
                let half = shape.capacity * kv_dim * std::mem::size_of::<u16>();
                (half, half)
            } else {
                Context::packed_kv_bytes(shape.capacity, kv_dim, kv_bits)
            };
            let kv_bytes = (first_bytes + second_bytes) / 2;
            let stream_bytes = (shape.embedding * 4
                + shape.hidden * 2
                + shape.heads * shape.head_dim * 2
                + kv_dim * 2
                + shape.heads * shape.capacity
                + shape.head_dim)
                * std::mem::size_of::<f32>();
            let wanted = (kv_bytes * 2 * blocks + stream_bytes) as u64;
            if self.used + wanted > self.budget {
                return Ok(false);
            }
            self.stream_state = Some(StreamState {
                residual: self.floats(shape.embedding)?,
                normed: self.floats(shape.embedding)?,
                query: self.floats(shape.heads * shape.head_dim)?,
                key: self.floats(kv_dim)?,
                value: self.floats(kv_dim)?,
                attention: self.floats(shape.heads * shape.head_dim)?,
                projected: self.floats(shape.embedding)?,
                gate: self.floats(shape.hidden)?,
                up: self.floats(shape.hidden)?,
                scores: self.floats(shape.heads * shape.capacity)?,
                sine: self.floats(shape.head_dim)?,
                cosine: self.floats(shape.head_dim)?,
                embedding: shape.embedding,
                hidden: shape.hidden,
                heads: shape.heads,
                head_dim: shape.head_dim,
                capacity: shape.capacity,
            });
            self.cache.clear();
            for _ in 0..blocks {
                let pair = (self.context.alloc(first_bytes)?, self.context.alloc(second_bytes)?);
                if kv_bits != 16 {
                    self.context.zero(&pair.1)?;
                }
                self.cache.push(pair);
            }
            self.kv_bits = kv_bits;
            self.kv_capacity = shape.capacity;
            self.used += wanted;
            self.stats.resident_bytes = self.used;
            self.stats.kv_cache_bytes = (kv_bytes * 2 * blocks) as u64;
            Ok(true)
        }

        pub fn begin_token(
            &mut self,
            x: &[f32],
            sine: &[f32],
            cosine: &[f32],
            shape: &BlockShape,
            blocks: usize,
        ) -> Result<bool> {
            self.context.bind()?;
            if !self.ensure_stream(shape, blocks)? {
                return Ok(false);
            }
            self.ensure_activation(x.len().max(shape.hidden))?;
            let rope_bytes = std::mem::size_of_val(sine).max(std::mem::size_of_val(cosine)).max(4096);
            while self.staging_rope.len() < 2 {
                self.staging_rope.push(self.context.alloc_host(rope_bytes)?);
            }
            if self.staged_uploads {
                let started = Instant::now();
                self.context.sync()?;
                self.stats.synchronize_seconds += started.elapsed().as_secs_f64();
                self.stats.synchronizations += 1;
            }
            self.staged_uploads = true;
            let started = Instant::now();
            {
                let staging = self.staging_in.as_mut().expect("pinned input buffer exists");
                let state = self.stream_state.as_ref().expect("stream state exists");
                let bytes = staging.write(x)?;
                self.context.upload_pinned(&state.residual, staging, bytes)?;
            }
            {
                let state = self.stream_state.as_ref().expect("stream state exists");
                let bytes = self.staging_rope[0].write(sine)?;
                self.context.upload_pinned(&state.sine, &self.staging_rope[0], bytes)?;
                let bytes = self.staging_rope[1].write(cosine)?;
                self.context.upload_pinned(&state.cosine, &self.staging_rope[1], bytes)?;
            }
            self.stats.upload_seconds += started.elapsed().as_secs_f64();
            self.stats.uploads += 3;
            self.stats.upload_bytes +=
                (std::mem::size_of_val(x) + std::mem::size_of_val(sine) + std::mem::size_of_val(cosine)) as u64;
            Ok(true)
        }

        pub fn run_block(&mut self, weights: &BlockWeights<'_, '_>, shape: &BlockShape) -> Result<bool> {
            let tensors =
                [weights.query, weights.key, weights.value, weights.output, weights.gate, weights.up, weights.down];
            let mut keys = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                if !usable(tensor) {
                    let label = tensor.kind.name().to_string();
                    if !self.stats.rejected.contains(&label) {
                        self.stats.rejected.push(label);
                    }
                    return Ok(false);
                }
                match self.resident_for(tensor)? {
                    Some(key) => keys.push(key),
                    None => return Ok(false),
                }
            }
            let attn_norm = self.norm_buffer(weights.attn_norm)?;
            let ffn_norm = self.norm_buffer(weights.ffn_norm)?;
            let [query_bias, key_bias, value_bias] = self.bias_buffers(weights)?;
            let kv_dim = shape.heads_kv * shape.head_dim;
            let started = Instant::now();
            {
                let state = self.stream_state.as_ref().expect("stream state exists");
                let (cache_keys, cache_values) = &self.cache[shape.layer];
                let gemv = |slot: usize,
                            tensor: &Tensor<'_>,
                            x: &Buffer,
                            y: &Buffer,
                            rows: usize,
                            in_dim: usize|
                 -> Result<()> {
                    let resident = &self.resident[&keys[slot]];
                    self.context.gemv(tensor.kind.id(), &resident.buffer, resident.row_stride, x, y, rows, in_dim, 0)
                };

                self.context.rms_norm(
                    &state.residual,
                    &self.norms[&attn_norm],
                    &state.normed,
                    shape.embedding,
                    shape.epsilon,
                )?;
                gemv(0, weights.query, &state.normed, &state.query, shape.heads * shape.head_dim, shape.embedding)?;
                self.context.reuse_activations(true);
                gemv(1, weights.key, &state.normed, &state.key, kv_dim, shape.embedding)?;
                gemv(2, weights.value, &state.normed, &state.value, kv_dim, shape.embedding)?;
                self.context.reuse_activations(false);
                for (bias, values, rows) in [
                    (query_bias, &state.query, shape.heads * shape.head_dim),
                    (key_bias, &state.key, kv_dim),
                    (value_bias, &state.value, kv_dim),
                ] {
                    if let Some(bias) = bias {
                        self.context.add_into(values, &self.norms[&bias], rows)?;
                    }
                }
                self.context.rope(
                    &state.query,
                    shape.heads,
                    shape.head_dim,
                    &state.sine,
                    &state.cosine,
                    shape.interleaved_rope,
                )?;
                self.context.rope(
                    &state.key,
                    shape.heads_kv,
                    shape.head_dim,
                    &state.sine,
                    &state.cosine,
                    shape.interleaved_rope,
                )?;
                if self.kv_bits == 16 {
                    self.context.kv_append(
                        cache_keys,
                        cache_values,
                        &state.key,
                        &state.value,
                        shape.position,
                        kv_dim,
                    )?;
                    self.context.attention(
                        &state.query,
                        cache_keys,
                        cache_values,
                        &state.attention,
                        &state.scores,
                        shape.heads,
                        shape.heads_kv,
                        shape.head_dim,
                        shape.position + 1,
                        state.capacity,
                    )?;
                } else {
                    self.context.kv_append_packed(
                        cache_keys,
                        cache_values,
                        &state.key,
                        &state.value,
                        shape.position,
                        kv_dim,
                        1,
                        self.kv_capacity,
                        self.kv_bits,
                    )?;
                    self.context.attention_packed(
                        &state.query,
                        cache_keys,
                        cache_values,
                        &state.attention,
                        &state.scores,
                        shape.heads,
                        shape.heads_kv,
                        shape.head_dim,
                        0,
                        1,
                        shape.position,
                        state.capacity,
                        self.kv_capacity,
                        self.kv_bits,
                    )?;
                }
                gemv(
                    3,
                    weights.output,
                    &state.attention,
                    &state.projected,
                    shape.embedding,
                    shape.heads * shape.head_dim,
                )?;
                self.context.add_into(&state.residual, &state.projected, shape.embedding)?;

                self.context.rms_norm(
                    &state.residual,
                    &self.norms[&ffn_norm],
                    &state.normed,
                    shape.embedding,
                    shape.epsilon,
                )?;
                gemv(4, weights.gate, &state.normed, &state.gate, shape.hidden, shape.embedding)?;
                self.context.reuse_activations(true);
                gemv(5, weights.up, &state.normed, &state.up, shape.hidden, shape.embedding)?;
                self.context.reuse_activations(false);
                self.context.silu_mul(&state.gate, &state.up, shape.hidden)?;
                gemv(6, weights.down, &state.gate, &state.projected, shape.embedding, shape.hidden)?;
                self.context.add_into(&state.residual, &state.projected, shape.embedding)?;
                self.stats.launches += 14;
            }
            self.stats.launch_seconds += started.elapsed().as_secs_f64();
            self.stats.offloaded_rows +=
                (shape.heads * shape.head_dim + kv_dim * 2 + shape.embedding * 2 + shape.hidden * 2) as u64;
            Ok(true)
        }

        pub fn finish_token(
            &mut self,
            norm: &[f32],
            output: &Tensor<'_>,
            logits: &mut [f32],
            epsilon: f32,
        ) -> Result<bool> {
            if !usable(output) {
                return Ok(false);
            }
            let Some(key) = self.resident_for(output)? else { return Ok(false) };
            let norm_key = self.norm_buffer(norm)?;
            self.ensure_output(0, logits.len())?;
            self.ensure_staging_out(0, logits.len())?;
            let started = Instant::now();
            {
                let state = self.stream_state.as_ref().expect("stream state exists");
                let embedding = state.embedding;
                self.context.rms_norm(&state.residual, &self.norms[&norm_key], &state.normed, embedding, epsilon)?;
                let resident = &self.resident[&key];
                self.context.gemv(
                    output.kind.id(),
                    &resident.buffer,
                    resident.row_stride,
                    &state.normed,
                    &self.outputs[0],
                    logits.len(),
                    embedding,
                    0,
                )?;
                self.stats.launches += 2;
            }
            self.stats.launch_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            self.queue_receive(0, std::mem::size_of_val(logits))?;
            self.context.sync()?;
            self.staged_uploads = false;
            self.staging_out[0].read(logits)?;
            self.stats.download_seconds += started.elapsed().as_secs_f64();
            self.stats.downloads += 1;
            self.stats.download_bytes += std::mem::size_of_val(logits) as u64;
            self.stats.synchronizations += 1;
            self.stats.offloaded_rows += logits.len() as u64;
            Ok(true)
        }

        pub fn clear_cache(&mut self) {
            self.release_batch();
            self.stream_state = None;
        }

        fn release_batch(&mut self) {
            if let Some(batch) = self.batch_state.take() {
                self.used = self.used.saturating_sub(batch.reserved);
                self.stats.resident_bytes = self.used;
            }
        }

        fn ensure_batch(&mut self, shape: &BlockShape, tokens: usize) -> Result<bool> {
            if self.batch_state.as_ref().is_some_and(|batch| batch.tokens >= tokens) {
                return Ok(true);
            }
            self.release_batch();
            let float = std::mem::size_of::<f32>() as u64;
            let kv_dim = shape.heads_kv * shape.head_dim;
            let width = shape.heads * shape.head_dim;
            let attention_limit = (64u64 << 20) / (shape.heads as u64 * shape.capacity as u64 * float).max(1);
            let attention_tokens = (attention_limit as usize).clamp(1, tokens);
            let per_token =
                (shape.embedding * 3 + width * 2 + kv_dim * 2 + shape.hidden * 2 + shape.head_dim) as u64 * float;
            let scores = (attention_tokens * shape.heads * shape.capacity) as u64 * float;
            let reserved = per_token * tokens as u64 + scores;
            if self.used + reserved > self.budget {
                return Ok(false);
            }
            let rows = |count: usize| self.context.alloc((count * tokens * std::mem::size_of::<f32>()).max(4096));
            let half = shape.head_dim / 2;
            let batch = BatchState {
                tokens,
                attention_tokens,
                residual: rows(shape.embedding)?,
                normed: rows(shape.embedding)?,
                query: rows(width)?,
                key: rows(kv_dim)?,
                value: rows(kv_dim)?,
                attention: rows(width)?,
                projected: rows(shape.embedding)?,
                gate: rows(shape.hidden)?,
                up: rows(shape.hidden)?,
                scores: self.context.alloc((scores as usize).max(4096))?,
                sine: rows(half.max(1))?,
                cosine: rows(half.max(1))?,
                pinned_x: self.context.alloc_host((shape.embedding * tokens * std::mem::size_of::<f32>()).max(4096))?,
                pinned_sine: self.context.alloc_host((half.max(1) * tokens * std::mem::size_of::<f32>()).max(4096))?,
                pinned_cosine: self
                    .context
                    .alloc_host((half.max(1) * tokens * std::mem::size_of::<f32>()).max(4096))?,
                reserved,
            };
            self.batch_state = Some(batch);
            self.used += reserved;
            self.stats.resident_bytes = self.used;
            Ok(true)
        }

        pub fn begin_batch(
            &mut self,
            x: &[f32],
            sine: &[f32],
            cosine: &[f32],
            tokens: usize,
            shape: &BlockShape,
            blocks: usize,
        ) -> Result<bool> {
            self.context.bind()?;
            if tokens == 0
                || tokens > Context::MAX_BATCH
                || x.len() != tokens * shape.embedding
                || sine.len() != cosine.len()
            {
                return Ok(false);
            }
            if shape.position + tokens > shape.capacity
                || !self.ensure_stream(shape, blocks)?
                || !self.ensure_batch(shape, tokens)?
            {
                return Ok(false);
            }
            let started = Instant::now();
            {
                let batch = self.batch_state.as_mut().expect("batch state exists");
                let bytes = batch.pinned_x.write(x)?;
                self.context.upload_pinned(&batch.residual, &batch.pinned_x, bytes)?;
                let bytes = batch.pinned_sine.write(sine)?;
                self.context.upload_pinned(&batch.sine, &batch.pinned_sine, bytes)?;
                let bytes = batch.pinned_cosine.write(cosine)?;
                self.context.upload_pinned(&batch.cosine, &batch.pinned_cosine, bytes)?;
            }
            self.stats.upload_seconds += started.elapsed().as_secs_f64();
            self.stats.uploads += 3;
            self.stats.upload_bytes +=
                (std::mem::size_of_val(x) + std::mem::size_of_val(sine) + std::mem::size_of_val(cosine)) as u64;
            Ok(true)
        }

        pub fn run_block_batch(
            &mut self,
            weights: &BlockWeights<'_, '_>,
            shape: &BlockShape,
            tokens: usize,
        ) -> Result<bool> {
            let tensors =
                [weights.query, weights.key, weights.value, weights.output, weights.gate, weights.up, weights.down];
            let mut keys = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                if !usable(tensor) {
                    return Ok(false);
                }
                match self.resident_for(tensor)? {
                    Some(key) => keys.push(key),
                    None => return Ok(false),
                }
            }
            if self.batch_state.as_ref().is_none_or(|batch| batch.tokens < tokens) {
                return Ok(false);
            }
            let attn_norm = self.norm_buffer(weights.attn_norm)?;
            let ffn_norm = self.norm_buffer(weights.ffn_norm)?;
            let [query_bias, key_bias, value_bias] = self.bias_buffers(weights)?;
            let kv_dim = shape.heads_kv * shape.head_dim;
            let width = shape.heads * shape.head_dim;
            let started = Instant::now();
            let mut launches = 0u64;
            let mut laps: Vec<(String, f64)> = Vec::new();
            {
                let batch = self.batch_state.as_ref().expect("batch state exists");
                let (cache_keys, cache_values) = &self.cache[shape.layer];
                let trace = self.trace;
                let context = &self.context;
                let gemm = |slot: usize,
                            tensor: &Tensor<'_>,
                            x: &Buffer,
                            y: &Buffer,
                            rows: usize,
                            in_dim: usize|
                 -> Result<()> {
                    let resident = &self.resident[&keys[slot]];
                    context.gemm(tensor.kind.id(), &resident.buffer, resident.row_stride, x, y, rows, in_dim, tokens)
                };
                let mut clock = Instant::now();
                let mut lap = |label: &str, tensor: Option<&Tensor<'_>>| -> Result<()> {
                    if trace {
                        context.sync()?;
                        let name = match tensor {
                            Some(tensor) => format!("{label} {}", tensor.kind.name()),
                            None => label.to_string(),
                        };
                        laps.push((name, clock.elapsed().as_secs_f64()));
                        clock = Instant::now();
                    }
                    Ok(())
                };

                context.rms_norm_rows(
                    &batch.residual,
                    &self.norms[&attn_norm],
                    &batch.normed,
                    shape.embedding,
                    tokens,
                    shape.epsilon,
                )?;
                lap("rms norm", None)?;
                gemm(0, weights.query, &batch.normed, &batch.query, width, shape.embedding)?;
                lap("query", Some(weights.query))?;
                gemm(1, weights.key, &batch.normed, &batch.key, kv_dim, shape.embedding)?;
                lap("key", Some(weights.key))?;
                gemm(2, weights.value, &batch.normed, &batch.value, kv_dim, shape.embedding)?;
                lap("value", Some(weights.value))?;
                for (bias, values, rows) in [
                    (query_bias, &batch.query, width),
                    (key_bias, &batch.key, kv_dim),
                    (value_bias, &batch.value, kv_dim),
                ] {
                    if let Some(bias) = bias {
                        context.add_into(values, &self.norms[&bias], rows * tokens)?;
                    }
                }
                context.rope_rows(
                    &batch.query,
                    tokens,
                    shape.heads,
                    shape.head_dim,
                    &batch.sine,
                    &batch.cosine,
                    shape.interleaved_rope,
                )?;
                context.rope_rows(
                    &batch.key,
                    tokens,
                    shape.heads_kv,
                    shape.head_dim,
                    &batch.sine,
                    &batch.cosine,
                    shape.interleaved_rope,
                )?;
                lap("rope", None)?;
                let (kv_bits, kv_capacity) = (self.kv_bits, self.kv_capacity);
                if kv_bits == 16 {
                    context.kv_append_rows(
                        cache_keys,
                        cache_values,
                        &batch.key,
                        &batch.value,
                        shape.position,
                        kv_dim,
                        tokens,
                    )?;
                } else {
                    context.kv_append_packed(
                        cache_keys,
                        cache_values,
                        &batch.key,
                        &batch.value,
                        shape.position,
                        kv_dim,
                        tokens,
                        kv_capacity,
                        kv_bits,
                    )?;
                }
                lap("kv append", None)?;
                launches += 7;
                let mut first = 0usize;
                while first < tokens {
                    let count = batch.attention_tokens.min(tokens - first);
                    if kv_bits == 16 {
                        context.attention_rows(
                            &batch.query,
                            cache_keys,
                            cache_values,
                            &batch.attention,
                            &batch.scores,
                            shape.heads,
                            shape.heads_kv,
                            shape.head_dim,
                            first,
                            count,
                            shape.position,
                            shape.capacity,
                        )?;
                    } else {
                        context.attention_packed(
                            &batch.query,
                            cache_keys,
                            cache_values,
                            &batch.attention,
                            &batch.scores,
                            shape.heads,
                            shape.heads_kv,
                            shape.head_dim,
                            first,
                            count,
                            shape.position,
                            shape.capacity,
                            kv_capacity,
                            kv_bits,
                        )?;
                    }
                    launches += 1;
                    first += count;
                }
                lap("attention", None)?;
                gemm(3, weights.output, &batch.attention, &batch.projected, shape.embedding, width)?;
                lap("attention output", Some(weights.output))?;
                context.add_into(&batch.residual, &batch.projected, shape.embedding * tokens)?;
                lap("residual add", None)?;

                context.rms_norm_rows(
                    &batch.residual,
                    &self.norms[&ffn_norm],
                    &batch.normed,
                    shape.embedding,
                    tokens,
                    shape.epsilon,
                )?;
                lap("rms norm", None)?;
                gemm(4, weights.gate, &batch.normed, &batch.gate, shape.hidden, shape.embedding)?;
                lap("gate", Some(weights.gate))?;
                gemm(5, weights.up, &batch.normed, &batch.up, shape.hidden, shape.embedding)?;
                lap("up", Some(weights.up))?;
                context.silu_mul(&batch.gate, &batch.up, shape.hidden * tokens)?;
                lap("silu multiply", None)?;
                gemm(6, weights.down, &batch.gate, &batch.projected, shape.embedding, shape.hidden)?;
                lap("down", Some(weights.down))?;
                context.add_into(&batch.residual, &batch.projected, shape.embedding * tokens)?;
                lap("residual add", None)?;
                launches += 8;
            }
            for (label, seconds) in laps {
                *self.stats.traced_operations.entry(label).or_default() += seconds;
            }
            self.stats.launches += launches;
            self.stats.launch_seconds += started.elapsed().as_secs_f64();
            self.stats.offloaded_rows +=
                ((width + kv_dim * 2 + shape.embedding * 2 + shape.hidden * 2) * tokens) as u64;
            Ok(true)
        }

        pub fn finish_batch_logits(
            &mut self,
            norm: &[f32],
            output: &Tensor<'_>,
            logits: &mut [f32],
            tokens: usize,
            epsilon: f32,
        ) -> Result<bool> {
            if tokens == 0 || !logits.len().is_multiple_of(tokens) || !usable(output) {
                return Ok(false);
            }
            if self.batch_state.as_ref().is_none_or(|batch| batch.tokens < tokens) {
                return Ok(false);
            }
            let Some(key) = self.resident_for(output)? else { return Ok(false) };
            let vocab = logits.len() / tokens;
            let norm_key = self.norm_buffer(norm)?;
            self.ensure_output(0, logits.len())?;
            self.ensure_staging_out(0, logits.len())?;
            let started = Instant::now();
            {
                let batch = self.batch_state.as_ref().expect("batch state exists");
                let embedding = self.stream_state.as_ref().expect("stream state exists").embedding;
                self.context.rms_norm_rows(
                    &batch.residual,
                    &self.norms[&norm_key],
                    &batch.normed,
                    embedding,
                    tokens,
                    epsilon,
                )?;
                let resident = &self.resident[&key];
                self.context.gemm(
                    output.kind.id(),
                    &resident.buffer,
                    resident.row_stride,
                    &batch.normed,
                    &self.outputs[0],
                    vocab,
                    embedding,
                    tokens,
                )?;
                self.stats.launches += 2;
            }
            self.stats.launch_seconds += started.elapsed().as_secs_f64();
            let started = Instant::now();
            self.queue_receive(0, std::mem::size_of_val(logits))?;
            self.context.sync()?;
            self.staged_uploads = false;
            self.staging_out[0].read(logits)?;
            self.stats.download_seconds += started.elapsed().as_secs_f64();
            self.stats.downloads += 1;
            self.stats.download_bytes += std::mem::size_of_val(logits) as u64;
            self.stats.synchronizations += 1;
            self.stats.offloaded_rows += logits.len() as u64;
            Ok(true)
        }

        pub fn finish_batch(&mut self) -> Result<()> {
            let started = Instant::now();
            self.context.sync()?;
            self.staged_uploads = false;
            self.stats.synchronize_seconds += started.elapsed().as_secs_f64();
            self.stats.synchronizations += 1;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn feed_forward(
            &mut self,
            out: &mut [f32],
            x: &[f32],
            gate: &Tensor<'_>,
            up: &Tensor<'_>,
            down: &Tensor<'_>,
            hidden: usize,
            gate_row: usize,
            down_row: usize,
        ) -> Result<bool> {
            let full =
                self.main_rows(gate) >= hidden && self.main_rows(up) >= hidden && self.main_rows(down) >= out.len();
            let (Some(gate_key), Some(up_key), Some(down_key)) = (
                if full { self.eligible(gate, x)? } else { None },
                if full { self.eligible(up, x)? } else { None },
                if full { self.resident_for(down)? } else { None },
            ) else {
                self.stats.host_rows += out.len() as u64;
                return Ok(false);
            };
            if !usable(down) || down.row_length() != hidden {
                self.stats.host_rows += out.len() as u64;
                return Ok(false);
            }
            self.ensure_activation(x.len())?;
            self.ensure_output(0, hidden)?;
            self.ensure_output(1, hidden)?;
            self.ensure_output(2, out.len())?;

            self.ensure_staging_out(2, out.len())?;
            let started = Instant::now();
            self.send(x)?;
            self.stats.upload_seconds += started.elapsed().as_secs_f64();
            self.stats.uploads += 1;
            self.stats.upload_bytes += std::mem::size_of_val(x) as u64;

            let started = Instant::now();
            {
                let activation = self.activation.as_ref().expect("activation buffer exists");
                let gate_resident = &self.resident[&gate_key];
                self.context.gemv(
                    gate.kind.id(),
                    &gate_resident.buffer,
                    gate_resident.row_stride,
                    activation,
                    &self.outputs[0],
                    hidden,
                    x.len(),
                    gate_row,
                )?;
                let up_resident = &self.resident[&up_key];
                self.context.gemv(
                    up.kind.id(),
                    &up_resident.buffer,
                    up_resident.row_stride,
                    activation,
                    &self.outputs[1],
                    hidden,
                    x.len(),
                    gate_row,
                )?;
                self.context.silu_mul(&self.outputs[0], &self.outputs[1], hidden)?;
                let down_resident = &self.resident[&down_key];
                self.context.gemv(
                    down.kind.id(),
                    &down_resident.buffer,
                    down_resident.row_stride,
                    &self.outputs[0],
                    &self.outputs[2],
                    out.len(),
                    hidden,
                    down_row,
                )?;
                self.stats.launches += 4;
            }
            self.stats.launch_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            self.queue_receive(2, std::mem::size_of_val(out))?;
            self.context.sync()?;
            self.staging_out[2].read(out)?;
            self.stats.download_seconds += started.elapsed().as_secs_f64();
            self.stats.downloads += 1;
            self.stats.download_bytes += std::mem::size_of_val(out) as u64;
            self.stats.synchronizations += 1;
            self.stats.offloaded_rows += (hidden * 2 + out.len()) as u64;
            Ok(true)
        }

        pub fn project(&mut self, out: &mut [f32], tensor: &Tensor<'_>, x: &[f32], first_row: usize) -> Result<bool> {
            let mut targets = [(out, tensor, first_row)];
            self.project_group(&mut targets, x)
        }

        pub fn project_group(&mut self, targets: &mut [(&mut [f32], &Tensor<'_>, usize)], x: &[f32]) -> Result<bool> {
            if targets.is_empty() {
                return Ok(true);
            }
            self.context.bind()?;
            // Rows shared with peers run as a split across the devices.
            //
            // Attention bias on the CUDA stream path:
            //
            // Models with query, key and value bias (Qwen2 is one) stay on the stream path. Each bias vector is uploaded once, repeated `BATCH_TOKENS` times, so the same buffer serves one token and a prefill batch. It is added to the projection output before RoPE.
            let shared = !self.peers.is_empty()
                && targets.iter().all(|(out, tensor, first)| *first == 0 && self.resident_rows(tensor) >= out.len())
                && targets.iter().any(|(out, tensor, _)| self.main_rows(tensor) < out.len());
            if shared {
                let plan: Vec<(usize, &Tensor<'_>)> =
                    targets.iter().map(|(out, tensor, _)| (out.len(), *tensor)).collect();
                if self.launch_split(&plan, x)? {
                    let mut outs: Vec<&mut [f32]> = targets.iter_mut().map(|(out, _, _)| &mut out[..]).collect();
                    self.collect_split(&mut outs)?;
                    return Ok(true);
                }
            }
            let mut keys = Vec::with_capacity(targets.len());
            for (_, tensor, _) in targets.iter() {
                match self.eligible(tensor, x)? {
                    Some(key) => keys.push(key),
                    None => {
                        self.stats.host_rows += targets.iter().map(|(out, _, _)| out.len() as u64).sum::<u64>();
                        return Ok(false);
                    }
                }
            }
            self.ensure_activation(x.len())?;
            for (slot, (out, _, _)) in targets.iter().enumerate() {
                self.ensure_output(slot, out.len())?;
                self.ensure_staging_out(slot, out.len())?;
            }

            let started = Instant::now();
            self.send(x)?;
            self.stats.upload_seconds += started.elapsed().as_secs_f64();
            self.stats.uploads += 1;
            self.stats.upload_bytes += std::mem::size_of_val(x) as u64;

            let started = Instant::now();
            {
                let activation = self.activation.as_ref().expect("activation buffer exists");
                for (slot, ((out, tensor, first_row), key)) in targets.iter().zip(&keys).enumerate() {
                    let resident = &self.resident[key];
                    self.context.gemv(
                        tensor.kind.id(),
                        &resident.buffer,
                        resident.row_stride,
                        activation,
                        &self.outputs[slot],
                        out.len(),
                        x.len(),
                        *first_row,
                    )?;
                    self.stats.launches += 1;
                }
            }
            self.stats.launch_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            let mut downloaded = 0u64;
            for (slot, (out, _, _)) in targets.iter().enumerate() {
                let bytes = std::mem::size_of_val(&out[..]);
                self.queue_receive(slot, bytes)?;
                downloaded += bytes as u64;
                self.stats.downloads += 1;
            }
            self.context.sync()?;
            for (slot, (out, _, _)) in targets.iter_mut().enumerate() {
                self.staging_out[slot].read(out)?;
            }
            self.stats.download_bytes += downloaded;
            self.stats.download_seconds += started.elapsed().as_secs_f64();
            self.stats.synchronizations += 1;
            self.stats.offloaded_rows += targets.iter().map(|(out, _, _)| out.len() as u64).sum::<u64>();
            Ok(true)
        }
    }
}

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
mod backend {
    use super::{BlockShape, BlockWeights, DeviceStats};
    use crate::engine::model::Tensor;
    use anyhow::Result;

    pub struct DeviceModel {
        stats: DeviceStats,
    }

    impl DeviceModel {
        pub fn open() -> Option<Self> {
            None
        }

        pub fn stats(&self) -> &DeviceStats {
            &self.stats
        }

        pub fn reset_stats(&mut self) {}

        pub fn project(
            &mut self,
            _out: &mut [f32],
            _tensor: &Tensor<'_>,
            _x: &[f32],
            _first_row: usize,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn project_group(&mut self, _targets: &mut [(&mut [f32], &Tensor<'_>, usize)], _x: &[f32]) -> Result<bool> {
            Ok(false)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn feed_forward(
            &mut self,
            _out: &mut [f32],
            _x: &[f32],
            _gate: &Tensor<'_>,
            _up: &Tensor<'_>,
            _down: &Tensor<'_>,
            _hidden: usize,
            _gate_row: usize,
            _down_row: usize,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn begin_token(
            &mut self,
            _x: &[f32],
            _sine: &[f32],
            _cosine: &[f32],
            _shape: &BlockShape,
            _blocks: usize,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn run_block(&mut self, _weights: &BlockWeights<'_, '_>, _shape: &BlockShape) -> Result<bool> {
            Ok(false)
        }

        pub fn finish_token(
            &mut self,
            _norm: &[f32],
            _output: &Tensor<'_>,
            _logits: &mut [f32],
            _epsilon: f32,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn resident_rows(&self, _tensor: &Tensor<'_>) -> usize {
            0
        }

        pub fn free_budget(&self) -> u64 {
            0
        }

        pub fn fit_layers(&self, _layers: &[Vec<&Tensor<'_>>], _cache: u64) -> usize {
            0
        }

        pub fn read_hidden(&mut self, _out: &mut [f32], _batch: bool) -> Result<()> {
            Ok(())
        }

        pub fn plan(&mut self, _tensors: &[&Tensor<'_>]) -> Result<f32> {
            Ok(0.0)
        }

        pub fn launch_rows(&mut self, _rows: usize, _tensor: &Tensor<'_>, _x: &[f32]) -> Result<bool> {
            Ok(false)
        }

        pub fn launch_split(&mut self, _plan: &[(usize, &Tensor<'_>)], _x: &[f32]) -> Result<bool> {
            Ok(false)
        }

        pub fn launch_split_batch(
            &mut self,
            _plan: &[(usize, &Tensor<'_>)],
            _x: &[f32],
            _tokens: usize,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn collect_split(&mut self, _outs: &mut [&mut [f32]]) -> Result<()> {
            Ok(())
        }

        pub fn collect_rows(&mut self, _out: &mut [f32]) -> Result<()> {
            Ok(())
        }

        pub fn clear_cache(&mut self) {}

        pub fn begin_batch(
            &mut self,
            _x: &[f32],
            _sine: &[f32],
            _cosine: &[f32],
            _tokens: usize,
            _shape: &BlockShape,
            _blocks: usize,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn run_block_batch(
            &mut self,
            _weights: &BlockWeights<'_, '_>,
            _shape: &BlockShape,
            _tokens: usize,
        ) -> Result<bool> {
            Ok(false)
        }

        pub fn set_trace(&mut self, _enabled: bool) {}

        pub fn finish_batch(&mut self) -> Result<()> {
            Ok(())
        }

        pub fn finish_batch_logits(
            &mut self,
            _norm: &[f32],
            _output: &Tensor<'_>,
            _logits: &mut [f32],
            _tokens: usize,
            _epsilon: f32,
        ) -> Result<bool> {
            Ok(false)
        }
    }
}

pub use backend::DeviceModel;

pub fn open() -> Option<DeviceModel> {
    if std::env::var_os("CASCADE_DISABLE_GPU").is_some() || super::resources::gpu_disabled() {
        return None;
    }
    DeviceModel::open()
}

pub fn budget_override() -> Option<u64> {
    if let Some(bytes) = super::resources::vram_bytes() {
        return Some(bytes);
    }
    std::env::var("CASCADE_VRAM_BUDGET_MB").ok()?.parse::<u64>().ok().map(|megabytes| megabytes * 1024 * 1024)
}

pub fn describe(tensor: &Tensor<'_>) -> String {
    format!("{} rows of {} in {}", tensor.rows(), tensor.row_length(), tensor.kind.name())
}
