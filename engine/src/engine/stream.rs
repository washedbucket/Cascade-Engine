//! Tiered weight streaming for models larger than the memory they get, after the ideas Colibri uses for huge
//! mixture-of-experts models on small machines: RAM and disk act as one hierarchy, the parts every token needs stay
//! resident, experts live on disk and come in on demand, the next layer's experts are guessed from its router one layer
//! ahead and read early, the experts a workload keeps choosing are learned and pinned, and cold ones are let go.
//!
//! It only switches on while the weights do not fit. When they fit, every call returns after one relaxed atomic load,
//! so the regular resident path keeps its speed. The decision is re-checked about once a second, so another program
//! taking memory turns streaming on and giving it back turns streaming off again.

use super::model::{LoadedModel, Tensor, Weights};
use super::quant;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const RECHECK: Duration = Duration::from_secs(1);
const AHEAD: usize = 2;
const ON_ABOVE: f64 = 1.0;
const OFF_BELOW: f64 = 0.85;
const PINNED_SHARE: f64 = 0.5;
const USAGE_VERSION: u32 = 1;

/// Weights the GPU holds are the top tier: their host pages are let go and they no longer count against RAM.
pub struct LayerParts<'a> {
    pub dense: Vec<&'a [u8]>,
    pub router: Option<Tensor<'a>>,
    pub experts: Vec<Vec<&'a [u8]>>,
    pub used: usize,
}

impl LayerParts<'_> {
    fn dense_bytes(&self) -> u64 {
        self.dense.iter().map(|b| b.len() as u64).sum()
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct StreamReport {
    pub active: bool,
    pub weight_bytes: u64,
    pub budget_bytes: u64,
    pub pinned_layers: usize,
    pub pinned_experts: usize,
    pub resident_experts: usize,
    pub device_layers: usize,
    pub device_bytes: u64,
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub lookahead_prefetches: u64,
    pub lookahead_hits: u64,
    pub evictions: u64,
    pub switches: u64,
}

#[derive(Default)]
struct State {
    checked: Option<Instant>,
    budget: u64,
    pinned_layers: usize,
    pinned: HashSet<(usize, usize)>,
    resident: HashMap<(usize, usize), u64>,
    resident_bytes: u64,
    expert_budget: u64,
    guessed: HashSet<(usize, usize)>,
    clock: u64,
    report: StreamReport,
}

#[derive(Serialize, Deserialize)]
struct Usage {
    version: u32,
    heat: Vec<Vec<u32>>,
}

pub struct Streamer<'a> {
    weights: &'a Weights,
    layers: Vec<LayerParts<'a>>,
    globals: Vec<&'a [u8]>,
    total: u64,
    dense_total: u64,
    expert_bytes: Vec<u64>,
    forced: Option<bool>,
    active: AtomicBool,
    heat: Vec<Vec<AtomicU32>>,
    learned: AtomicU64,
    usage: Option<PathBuf>,
    state: Mutex<State>,
    /// Leading bytes of a tensor (keyed by its start) that live on the GPU.
    offloaded: HashMap<usize, usize>,
    device_layers: usize,
    device_bytes: u64,
    #[cfg(not(unix))]
    toucher: Option<toucher::Toucher>,
}

fn forced() -> Option<bool> {
    let env = std::env::var("CASCADE_STREAM").ok().and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
        "on" | "1" | "always" => Some(true),
        "off" | "0" | "never" => Some(false),
        _ => None,
    });
    env.or_else(super::resources::stream)
}

fn budget() -> u64 {
    let available = crate::hardware::detect().ram_available_bytes;
    let fraction = if super::resources::current().is_some() { super::resources::memory_fraction() } else { 0.85 };
    (available as f64 * fraction) as u64
}

fn split_experts<'a>(tensor: &Tensor<'a>, count: usize) -> Option<Vec<&'a [u8]>> {
    let bytes = tensor.bytes;
    (count > 0 && bytes.len().is_multiple_of(count)).then(|| bytes.chunks(bytes.len() / count).collect())
}

/// Every tensor of the model sorted into the layer it belongs to, with experts cut into their own byte ranges.
pub fn parts_of(model: &LoadedModel) -> (Vec<LayerParts<'_>>, Vec<&[u8]>) {
    let weights = &model.weights;
    let blocks = model.recipe.as_ref().map_or(model.config.blocks, |r| r.layers.len());
    let count = model.config.experts;
    let mut layers: Vec<LayerParts<'_>> = (0..blocks)
        .map(|_| LayerParts {
            dense: Vec::new(),
            router: None,
            experts: Vec::new(),
            used: model.config.experts_used.max(1),
        })
        .collect();
    let mut globals = Vec::new();
    let mut names: Vec<&str> = weights.names().collect();
    names.sort_unstable();
    for name in names {
        let Ok(tensor) = weights.get(name) else { continue };
        let layer = name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(i, _)| i.parse::<usize>().ok())
            .filter(|i| *i < blocks);
        let Some(il) = layer else {
            if name != "token_embd.weight" {
                globals.push(tensor.bytes);
            }
            continue;
        };
        let slot = &mut layers[il];
        if name.ends_with("_exps.weight")
            && count > 0
            && let Some(split) = split_experts(&tensor, count)
        {
            if slot.experts.is_empty() {
                slot.experts = vec![Vec::new(); count];
            }
            for (e, bytes) in split.into_iter().enumerate() {
                slot.experts[e].push(bytes);
            }
            continue;
        }
        if name.ends_with("ffn_gate_inp.weight") {
            slot.router = Some(tensor.clone());
        }
        slot.dense.push(tensor.bytes);
    }
    (layers, globals)
}

fn usage_path(model: &LoadedModel) -> Option<PathBuf> {
    use extras::sha2::{Digest, Sha256};
    if model.config.experts == 0 {
        return None;
    }
    let mut hash = Sha256::new();
    hash.update(model.architecture_name.as_bytes());
    hash.update(model.metadata_name.as_deref().unwrap_or_default().as_bytes());
    hash.update(model.weights.total_bytes().to_le_bytes());
    hash.update((model.config.blocks as u64).to_le_bytes());
    hash.update((model.config.experts as u64).to_le_bytes());
    let digest: String = hash.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect();
    let root =
        std::env::var_os("CASCADE_USAGE_DIR").map(PathBuf::from).unwrap_or_else(|| extras::fs::root().join("usage"));
    Some(root.join(format!("{digest}.json")))
}

/// How often each layer's experts were chosen on this computer, as the streamer learned it; nothing before any use.
pub fn learned_heat(model: &LoadedModel) -> Option<Vec<Vec<u32>>> {
    let path = usage_path(model)?;
    let usage: Usage = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    (usage.version == USAGE_VERSION && usage.heat.iter().any(|l| l.iter().any(|h| *h > 0))).then_some(usage.heat)
}

impl<'a> Streamer<'a> {
    /// Builds the streamer for a model, or nothing when streaming is switched off (`CASCADE_STREAM=off` or the resource setting).
    pub fn for_model(model: &'a LoadedModel) -> Option<Self> {
        let forced = forced();
        if forced == Some(false) {
            return None;
        }
        let (layers, globals) = parts_of(model);
        Some(Self::new(&model.weights, layers, globals, forced, usage_path(model)))
    }

    pub fn new(
        weights: &'a Weights,
        layers: Vec<LayerParts<'a>>,
        globals: Vec<&'a [u8]>,
        forced: Option<bool>,
        usage: Option<PathBuf>,
    ) -> Self {
        let dense_total = layers.iter().map(LayerParts::dense_bytes).sum::<u64>()
            + globals.iter().map(|g| g.len() as u64).sum::<u64>();
        let expert_bytes: Vec<u64> =
            layers.iter().map(|l| l.experts.first().map_or(0, |e| e.iter().map(|b| b.len() as u64).sum())).collect();
        let total =
            dense_total + layers.iter().zip(&expert_bytes).map(|(l, b)| l.experts.len() as u64 * b).sum::<u64>();
        let saved: Option<Usage> = usage
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .filter(|u: &Usage| u.version == USAGE_VERSION);
        let heat = layers
            .iter()
            .enumerate()
            .map(|(il, l)| {
                (0..l.experts.len())
                    .map(|e| {
                        AtomicU32::new(
                            saved.as_ref().and_then(|u| u.heat.get(il)).and_then(|h| h.get(e)).copied().unwrap_or(0),
                        )
                    })
                    .collect()
            })
            .collect();
        Self {
            weights,
            layers,
            globals,
            total,
            dense_total,
            expert_bytes,
            forced,
            active: AtomicBool::new(false),
            heat,
            learned: AtomicU64::new(0),
            usage,
            state: Mutex::new(State::default()),
            offloaded: HashMap::new(),
            device_layers: 0,
            device_bytes: 0,
            #[cfg(not(unix))]
            toucher: toucher::Toucher::start(),
        }
    }

    /// The first `count` layers run on the GPU: their host copies are released and only the rest is planned in RAM.
    pub fn offload_layers(&mut self, count: usize) {
        let count = count.min(self.layers.len());
        let ranges: Vec<&'a [u8]> = self.layers[..count]
            .iter()
            .flat_map(|l| l.dense.iter().copied().chain(l.experts.iter().flatten().copied()))
            .collect();
        for bytes in ranges {
            self.offload_prefix(bytes, bytes.len());
        }
        self.device_layers = count;
    }

    /// The first `prefix` bytes of a tensor are resident on the GPU (a row split): the CPU only reads the rest.
    pub fn offload_prefix(&mut self, tensor: &[u8], prefix: usize) {
        let prefix = prefix.min(tensor.len());
        if prefix == 0 {
            return;
        }
        let key = tensor.as_ptr() as usize;
        let before = self.offloaded.insert(key, prefix).unwrap_or(0);
        let delta = prefix.saturating_sub(before) as u64;
        self.device_bytes += delta;
        self.total = self.total.saturating_sub(delta);
        if self.layers.iter().any(|l| l.dense.iter().any(|b| b.as_ptr() as usize == key))
            || self.globals.iter().any(|b| b.as_ptr() as usize == key)
        {
            self.dense_total = self.dense_total.saturating_sub(delta);
        }
        self.drop_pages(&tensor[..prefix]);
    }

    /// The part of a tensor the CPU reads (everything after its GPU-resident prefix).
    fn host_part<'b>(&self, bytes: &'b [u8]) -> &'b [u8] {
        match self.offloaded.get(&(bytes.as_ptr() as usize)) {
            Some(&prefix) => &bytes[prefix.min(bytes.len())..],
            None => bytes,
        }
    }

    fn host_layer_bytes(&self, layer: &LayerParts<'_>) -> u64 {
        layer.dense.iter().map(|b| self.host_part(b).len() as u64).sum()
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn report(&self) -> StreamReport {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut report = state.report;
        report.active = self.is_active();
        report.weight_bytes = self.total;
        report.budget_bytes = state.budget;
        report.pinned_layers = state.pinned_layers;
        report.pinned_experts = state.pinned.len();
        report.resident_experts = state.resident.len();
        report.device_layers = self.device_layers;
        report.device_bytes = self.device_bytes;
        report
    }

    fn need(&self, bytes: &[u8]) {
        let bytes = self.host_part(bytes);
        if bytes.is_empty() {
            return;
        }
        #[cfg(unix)]
        self.weights.prefetch(bytes);
        #[cfg(not(unix))]
        if let Some(t) = &self.toucher {
            t.touch(bytes);
        }
    }

    fn drop_pages(&self, bytes: &[u8]) {
        self.weights.release(bytes);
    }

    fn expert_slices(&self, layer: usize, expert: usize) -> &[&'a [u8]] {
        self.layers.get(layer).and_then(|l| l.experts.get(expert)).map_or(&[], Vec::as_slice)
    }

    /// Called once per token (or prefill batch); re-decides whether streaming is needed at most once a second.
    pub fn begin_token(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.checked.is_some_and(|t| t.elapsed() < RECHECK) {
            return;
        }
        state.checked = Some(Instant::now());
        let budget = budget().max(1);
        state.budget = budget;
        let was = self.is_active();
        let now = match self.forced {
            Some(on) => on,
            None if was => (self.total as f64) > budget as f64 * OFF_BELOW,
            None => (self.total as f64) > budget as f64 * ON_ABOVE,
        };
        if now != was {
            state.report.switches += 1;
            self.active.store(now, Ordering::Relaxed);
        }
        if now {
            self.plan(&mut state, budget, !was);
        }
    }

    fn plan(&self, state: &mut State, budget: u64, fresh: bool) {
        let experts = self.expert_bytes.iter().any(|b| *b > 0);
        if experts {
            // Everything except routed experts stays resident; the experts share what is left.
            state.pinned_layers = self.layers.len();
            let floor: u64 =
                self.layers.iter().zip(&self.expert_bytes).map(|(l, b)| b * l.used as u64 * 2).max().unwrap_or(0);
            state.expert_budget = budget.saturating_sub(self.dense_total).max(floor);
            if fresh {
                for layer in &self.layers {
                    for bytes in &layer.dense {
                        self.need(bytes);
                    }
                }
                for bytes in &self.globals {
                    self.need(bytes);
                }
                self.pin_hot(state);
            }
            self.evict(state);
            return;
        }
        // A dense model streams in a loop, where least-recently-used keeps nothing; a fixed resident prefix of layers
        // plus a short read-ahead window keeps a share of the model hot for every token instead. Layers on the GPU
        // cost the host nothing, so the prefix is counted in host bytes, layer by layer.
        let host: Vec<u64> = self.layers.iter().map(|l| self.host_layer_bytes(l)).collect();
        let widest = host.iter().copied().max().unwrap_or(1).max(1);
        let globals: u64 = self.globals.iter().map(|g| self.host_part(g).len() as u64).sum();
        let room = budget.saturating_sub(globals + widest * (AHEAD as u64 + 1));
        let mut pinned = 0usize;
        let mut used = 0u64;
        while pinned < host.len() && used + host[pinned] <= room {
            used += host[pinned];
            pinned += 1;
        }
        if fresh || pinned != state.pinned_layers {
            for (il, layer) in self.layers.iter().enumerate() {
                for bytes in &layer.dense {
                    if il < pinned {
                        self.need(bytes);
                    } else if il >= pinned + AHEAD {
                        self.drop_pages(bytes);
                    }
                }
            }
        }
        state.pinned_layers = pinned;
    }

    fn pin_hot(&self, state: &mut State) {
        let mut ranked: Vec<(u32, usize, usize)> = Vec::new();
        for (il, heat) in self.heat.iter().enumerate() {
            for (e, h) in heat.iter().enumerate() {
                let h = h.load(Ordering::Relaxed);
                if h > 0 {
                    ranked.push((h, il, e));
                }
            }
        }
        ranked.sort_unstable_by_key(|r| std::cmp::Reverse(r.0));
        let room = (state.expert_budget as f64 * PINNED_SHARE) as u64;
        let mut used = 0u64;
        state.pinned.clear();
        for (_, il, e) in ranked {
            let bytes = self.expert_bytes[il];
            if used + bytes > room {
                break;
            }
            used += bytes;
            state.pinned.insert((il, e));
            for slice in self.expert_slices(il, e) {
                self.need(slice);
            }
        }
        state.resident_bytes = used;
        state.resident.clear();
        let clock = state.clock;
        for key in state.pinned.clone() {
            state.resident.insert(key, clock);
        }
    }

    fn evict(&self, state: &mut State) {
        while state.resident_bytes > state.expert_budget {
            let victim = state
                .resident
                .iter()
                .filter(|(k, _)| !state.pinned.contains(*k))
                .min_by_key(|(_, stamp)| **stamp)
                .map(|(k, _)| *k);
            let Some(key) = victim else { break };
            state.resident.remove(&key);
            state.resident_bytes = state.resident_bytes.saturating_sub(self.expert_bytes[key.0]);
            state.report.evictions += 1;
            for slice in self.expert_slices(key.0, key.1) {
                self.drop_pages(slice);
            }
        }
    }

    /// Called as the forward pass reaches a layer: reads the following layers ahead and lets go of streamed ones behind.
    pub fn enter_layer(&self, layer: usize) {
        if !self.is_active() {
            return;
        }
        let count = self.layers.len();
        if count == 0 {
            return;
        }
        let pinned = self.state.lock().unwrap_or_else(|e| e.into_inner()).pinned_layers;
        for step in 1..=AHEAD {
            let next = (layer + step) % count;
            if next >= pinned {
                for bytes in &self.layers[next].dense {
                    self.need(bytes);
                }
            }
        }
        if layer + 1 == count {
            for bytes in &self.globals {
                self.need(bytes);
            }
        }
        if let Some(behind) = layer.checked_sub(1).filter(|b| *b >= pinned) {
            for bytes in &self.layers[behind].dense {
                self.drop_pages(bytes);
            }
        }
    }

    /// Records the experts a layer routed to, before they run. Misses are requested as whole ranges at once so the
    /// disk reads them in parallel instead of one page fault at a time.
    pub fn fetch(&self, layer: usize, experts: &[usize]) {
        if let Some(heat) = self.heat.get(layer) {
            for e in experts {
                if let Some(h) = heat.get(*e) {
                    h.fetch_add(1, Ordering::Relaxed);
                }
            }
            self.learned.fetch_add(experts.len() as u64, Ordering::Relaxed);
        }
        if !self.is_active() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.clock += 1;
        let clock = state.clock;
        for e in experts {
            let key = (layer, *e);
            if state.guessed.remove(&key) {
                state.report.lookahead_hits += 1;
            }
            if let Some(stamp) = state.resident.get_mut(&key) {
                *stamp = clock;
                state.report.expert_hits += 1;
                continue;
            }
            state.report.expert_misses += 1;
            for slice in self.expert_slices(layer, *e) {
                self.need(slice);
            }
            state.resident.insert(key, clock);
            state.resident_bytes += self.expert_bytes.get(layer).copied().unwrap_or(0);
        }
        self.evict(&mut state);
    }

    /// Guesses the next layer's experts by running its router on the current hidden state, and reads them early.
    pub fn lookahead(&self, layer: usize, hidden: &[f32]) {
        if !self.is_active() {
            return;
        }
        let next = layer + 1;
        let Some(parts) = self.layers.get(next) else { return };
        let Some(router) = parts.router.as_ref() else { return };
        if router.row_length() != hidden.len() || parts.experts.is_empty() {
            return;
        }
        let mut activation = quant::Activation::new();
        activation.fill(hidden);
        let mut logits = vec![0.0f32; router.rows().min(parts.experts.len())];
        if super::forward::project(&mut logits, router, &activation, 0).is_err() {
            return;
        }
        let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(parts.used);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for (e, _) in ranked {
            let key = (next, e);
            if state.resident.contains_key(&key) {
                continue;
            }
            state.report.lookahead_prefetches += 1;
            state.guessed.insert(key);
            for slice in self.expert_slices(next, e) {
                self.need(slice);
            }
        }
    }

    fn save_usage(&self) {
        let Some(path) = &self.usage else { return };
        if self.learned.load(Ordering::Relaxed) == 0 {
            return;
        }
        let heat: Vec<Vec<u32>> =
            self.heat.iter().map(|l| l.iter().map(|h| h.load(Ordering::Relaxed)).collect()).collect();
        let Ok(bytes) = serde_json::to_vec(&Usage { version: USAGE_VERSION, heat }) else { return };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = extras::fs::write_atomic(path, &bytes);
    }
}

impl Drop for Streamer<'_> {
    fn drop(&mut self) {
        self.save_usage();
    }
}

#[cfg(not(unix))]
mod toucher {
    use std::sync::mpsc::{Sender, channel};
    use std::thread::JoinHandle;

    struct Range(usize, usize);

    /// Without madvise, a background thread reads one byte per page so the operating system pulls the range in early.
    pub struct Toucher {
        send: Option<Sender<Range>>,
        thread: Option<JoinHandle<()>>,
    }

    impl Toucher {
        pub fn start() -> Option<Self> {
            let (send, receive) = channel::<Range>();
            let thread = std::thread::Builder::new()
                .name("cascade-prefetch".into())
                .spawn(move || {
                    while let Ok(Range(at, len)) = receive.recv() {
                        let mut offset = 0;
                        while offset < len {
                            // The range belongs to a read-only map that outlives this thread (it is joined on drop).
                            unsafe { std::ptr::read_volatile((at + offset) as *const u8) };
                            offset += 4096;
                        }
                    }
                })
                .ok()?;
            Some(Self { send: Some(send), thread: Some(thread) })
        }

        pub fn touch(&self, bytes: &[u8]) {
            if let Some(send) = &self.send {
                let _ = send.send(Range(bytes.as_ptr() as usize, bytes.len()));
            }
        }
    }

    impl Drop for Toucher {
        fn drop(&mut self) {
            self.send.take();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
}
