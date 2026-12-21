//! A portable GPU backend through wgpu: Vulkan on AMD, Intel and NVIDIA GPUs on Windows and Linux, Metal on Apple
//! Silicon and other Macs, DirectX 12 on Windows, and OpenGL ES 3.1 where Vulkan is missing (BSDs, older and
//! embedded GPUs). Every weight is uploaded once in its GGUF block format and the whole token runs on the device:
//! norms, projections, rotary positions, the key/value cache, attention, the feed-forward and the output, recorded as
//! one command buffer with one read-back of the logits.
//!
//! It takes over when no CUDA device is in use and the model is a dense Llama-family or Qwen model. A model larger
//! than the device keeps its first layers in VRAM and hands the hidden state to the CPU for the rest, which reads
//! them from RAM and streams them from the SSD (the three tiers). The layer count comes from the VRAM budget
//! (`CASCADE_VRAM_BUDGET_MB` or the app's setting), else from retrying smaller shares after an out-of-memory error;
//! `CASCADE_GPU_LAYERS` fixes it. `CASCADE_GPU=off` keeps the CPU path; CPU adapters (software rasterizers) are skipped unless
//! `CASCADE_GPU_ALLOW_CPU=1`, which the tests use with a software Vulkan driver.

#[cfg(feature = "gpu")]
pub use enabled::{AdapterReport, GpuModel, Projector, adapters, project};

#[cfg(all(not(feature = "gpu"), target_arch = "wasm32"))]
pub use browser::GpuModel;

#[cfg(all(not(feature = "gpu"), not(target_arch = "wasm32")))]
pub struct GpuModel;

#[cfg(all(not(feature = "gpu"), not(target_arch = "wasm32")))]
impl GpuModel {
    pub fn open(_: &super::model::LoadedModel, _: usize, _: bool) -> Option<Self> {
        None
    }

    pub fn name(&self) -> &str {
        ""
    }

    pub fn layers(&self) -> usize {
        0
    }

    pub fn is_partial(&self) -> bool {
        false
    }

    pub fn step(
        &mut self,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: f32,
        _: usize,
        _: Option<&mut Vec<f32>>,
    ) -> anyhow::Result<()> {
        anyhow::bail!("this build has no GPU backend")
    }

    pub fn batch_rows(&self) -> usize {
        0
    }

    pub fn step_batch(
        &mut self,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: usize,
        _: Option<&mut Vec<f32>>,
    ) -> anyhow::Result<()> {
        anyhow::bail!("this build has no GPU backend")
    }
}

#[cfg(feature = "gpu")]
mod enabled {
    use super::super::gpu_program as program;
    use super::super::gpu_program::STORAGE_BUFFERS;
    use super::super::gpu_shaders as shaders;
    use super::super::model::{LoadedModel, Tensor};
    use super::block_on;
    use anyhow::{Context, Result, bail, ensure};
    use std::collections::HashMap;
    use wgpu::util::DeviceExt;

    /// What the device report says about one adapter.
    #[derive(Debug, Clone, serde::Serialize)]
    pub struct AdapterReport {
        pub backend: String,
        pub name: String,
        pub kind: String,
        pub driver: String,
        pub usable: bool,
        pub reason: Option<String>,
    }

    impl AdapterReport {
        pub fn describe(&self) -> String {
            let driver = if self.driver.is_empty() { String::new() } else { format!(", driver {}", self.driver) };
            match &self.reason {
                None => format!("{} ({}{driver}), compute usable", self.name, self.kind),
                Some(reason) => format!("{} ({}{driver}), not used: {reason}", self.name, self.kind),
            }
        }
    }

    /// Why the engine cannot run on this adapter, if it cannot. OpenGL ES and old Vulkan drivers on uncommon GPUs may
    /// lack compute shaders or bind fewer storage buffers than the attention shaders need.
    fn unusable(adapter: &wgpu::Adapter) -> Option<String> {
        let downlevel = adapter.get_downlevel_capabilities();
        if !downlevel.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
            return Some("no compute shaders".to_string());
        }
        let storage = adapter.limits().max_storage_buffers_per_shader_stage;
        if storage < STORAGE_BUFFERS {
            return Some(format!("{storage} storage buffers per shader, {STORAGE_BUFFERS} needed"));
        }
        None
    }

    /// Every adapter every compiled-in backend (Vulkan, Metal, DirectX 12, OpenGL/GLES) reports.
    pub fn adapters() -> Vec<AdapterReport> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        block_on(instance.enumerate_adapters(wgpu::Backends::all()))
            .into_iter()
            .map(|adapter| {
                let info = adapter.get_info();
                let mut reason = unusable(&adapter);
                if reason.is_none()
                    && info.device_type == wgpu::DeviceType::Cpu
                    && std::env::var("CASCADE_GPU_ALLOW_CPU").map_or(true, |v| v.trim() != "1")
                {
                    reason = Some("software renderer (CASCADE_GPU_ALLOW_CPU=1 allows it)".to_string());
                }
                AdapterReport {
                    backend: format!("{:?}", info.backend).to_lowercase(),
                    name: info.name,
                    kind: format!("{:?}", info.device_type).to_lowercase(),
                    driver: [info.driver, info.driver_info]
                        .into_iter()
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" "),
                    usable: reason.is_none(),
                    reason,
                }
            })
            .collect()
    }

    /// The adapter to run on: wgpu's high-performance pick when the engine can use it, else the first other adapter
    /// that can (an OpenGL ES device when Vulkan is missing, as on many BSD and embedded systems).
    fn pick(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
        let mut candidates: Vec<wgpu::Adapter> = block_on(instance.enumerate_adapters(wgpu::Backends::all()))
            .into_iter()
            .filter(|a| unusable(a).is_none())
            .collect();
        candidates.sort_by_key(|a| {
            let info = a.get_info();
            let kind = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::Cpu => 2,
                _ => 1,
            };
            let backend = match info.backend {
                wgpu::Backend::Vulkan | wgpu::Backend::Metal => 0,
                wgpu::Backend::Dx12 => 1,
                _ => 2,
            };
            (kind, backend)
        });
        candidates.into_iter().next()
    }

    struct Step {
        pipeline: usize,
        bind: wgpu::BindGroup,
        groups: (u32, u32),
    }

    pub struct GpuModel {
        device: wgpu::Device,
        queue: wgpu::Queue,
        name: String,
        pipelines: Vec<wgpu::ComputePipeline>,
        steps: Vec<Step>,
        x: wgpu::Buffer,
        angles: wgpu::Buffer,
        token: wgpu::Buffer,
        logits: wgpu::Buffer,
        staging: wgpu::Buffer,
        vocab: usize,
        capacity: usize,
        /// The prompt program, when the model fits it (see `program::record_batch`).
        batch: Option<Batch>,
        /// Layers held on the device; fewer than the model's means the read-back is the hidden state, not logits.
        layers: usize,
        partial: bool,
    }

    /// The prompt program on the device: its dispatches and the buffers each run writes and reads.
    struct Batch {
        steps: Vec<Step>,
        x: wgpu::Buffer,
        angles: wgpu::Buffer,
        token: wgpu::Buffer,
        logits: wgpu::Buffer,
        rows: usize,
        stride: usize,
    }

    fn allowed() -> bool {
        !super::super::resources::gpu_disabled() && std::env::var("CASCADE_GPU").map_or(true, |v| v.trim() != "off")
    }

    /// The shared token program's view of a wgpu device.
    struct Wgpu<'d> {
        device: &'d wgpu::Device,
        modules: HashMap<String, usize>,
        pipelines: Vec<wgpu::ComputePipeline>,
        steps: Vec<Step>,
        max_binding: u64,
        /// Weight buffers by the address and length of their bytes in the mapped model, so the prompt program
        /// reuses the token program's copies.
        weights: HashMap<(usize, usize), wgpu::Buffer>,
    }

    impl program::Device for Wgpu<'_> {
        type Buffer = wgpu::Buffer;

        fn floats(&mut self, label: &str, n: usize) -> wgpu::Buffer {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (n.max(1) * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        }

        fn data(&mut self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
            let mut padded;
            let contents = if bytes.len().is_multiple_of(4) && !bytes.is_empty() {
                bytes
            } else {
                padded = bytes.to_vec();
                padded.resize(bytes.len().div_ceil(4).max(1) * 4, 0);
                &padded
            };
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        }

        fn uniform(&mut self, bytes: &[u8], writable: bool) -> wgpu::Buffer {
            let usage = if writable {
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST
            } else {
                wgpu::BufferUsages::UNIFORM
            };
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytes,
                usage,
            })
        }

        fn pipeline(&mut self, key: &str, source: &str) -> usize {
            if let Some(i) = self.modules.get(key) {
                return *i;
            }
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(key),
                source: wgpu::ShaderSource::Wgsl(format!("{}{}", shaders::COMMON, source).into()),
            });
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(key),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            self.pipelines.push(pipeline);
            self.modules.insert(key.to_string(), self.pipelines.len() - 1);
            self.pipelines.len() - 1
        }

        fn step(&mut self, pipeline: usize, buffers: &[&wgpu::Buffer], groups: (u32, u32)) {
            let layout = self.pipelines[pipeline].get_bind_group_layout(0);
            let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect();
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            });
            self.steps.push(Step { pipeline, bind, groups });
        }

        fn max_binding(&self) -> u64 {
            self.max_binding
        }

        fn weight(&mut self, bytes: &[u8]) -> wgpu::Buffer {
            let key = (bytes.as_ptr() as usize, bytes.len());
            if let Some(buffer) = self.weights.get(&key) {
                return buffer.clone();
            }
            let buffer = program::Device::data(self, "weight", bytes);
            self.weights.insert(key, buffer.clone());
            buffer
        }
    }

    /// Matrix products for the generic path (every architecture outside the native one) on any GPU wgpu reaches:
    /// Vulkan, Metal, DirectX 12 or OpenGL ES. The generic graph keeps its norms, attention, recurrences and routing
    /// on the processor and sends each projection here; weights are uploaded the first time they are used, in their
    /// GGUF block layout, and stay until the VRAM budget is reached, after which the rest run on the processor.
    pub struct Projector {
        device: wgpu::Device,
        queue: wgpu::Queue,
        name: String,
        pipelines: Vec<wgpu::ComputePipeline>,
        modules: HashMap<String, usize>,
        /// Uploaded row ranges, keyed by (weight address, first row, row count): the buffers and, for each, its first
        /// row inside the range and its row count (a range larger than one binding is split).
        weights: HashMap<(usize, usize, usize), Vec<(wgpu::Buffer, usize, usize)>>,
        refused: std::collections::HashSet<(usize, usize, usize)>,
        used: u64,
        budget: u64,
        max_binding: u64,
    }

    /// The most tokens one batched product takes (the workgroup grid's third dimension).
    const PROJECTOR_TOKENS: usize = 4096;

    impl Projector {
        pub fn open() -> Option<Self> {
            if !allowed() {
                return None;
            }
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let adapter = pick(&instance)?;
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu
                && std::env::var("CASCADE_GPU_ALLOW_CPU").map_or(true, |v| v.trim() != "1")
            {
                return None;
            }
            let limits = adapter.limits();
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("cascade-projector"),
                required_limits: limits.clone(),
                ..Default::default()
            }))
            .ok()?;
            // wgpu cannot ask the driver for free memory, so without a configured budget a conservative share is used;
            // an out-of-memory error on upload also stops further uploads.
            let budget =
                super::super::device::budget_override().or_else(super::super::resources::vram_bytes).unwrap_or(2 << 30);
            let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
            Some(Self {
                device,
                queue,
                name: format!("{} ({:?})", info.name, info.backend),
                pipelines: Vec::new(),
                modules: HashMap::new(),
                weights: HashMap::new(),
                refused: std::collections::HashSet::new(),
                used: 0,
                budget,
                max_binding,
            })
        }

        pub fn name(&self) -> &str {
            &self.name
        }

        fn pipeline(&mut self, kind: super::super::gguf::GgmlType) -> Result<usize> {
            let key = format!("gemm-batch-{}", kind.name());
            if let Some(i) = self.modules.get(&key) {
                return Ok(*i);
            }
            // The prompt program's tiled kernel: each weight row is read once for every 16 inputs.
            let source =
                shaders::gemm_batch(kind).with_context(|| format!("{} weights have no GPU kernel", kind.name()))?;
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&key),
                source: wgpu::ShaderSource::Wgsl(format!("{}{}", shaders::COMMON, source).into()),
            });
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&key),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            self.pipelines.push(pipeline);
            self.modules.insert(key, self.pipelines.len() - 1);
            Ok(self.pipelines.len() - 1)
        }

        /// Uploads rows `first..first + count` of `tensor` once; false when they do not fit.
        fn upload(&mut self, tensor: &Tensor<'_>, first: usize, count: usize) -> Result<bool> {
            let key = (tensor.bytes.as_ptr() as usize, first, count);
            if self.weights.contains_key(&key) {
                return Ok(true);
            }
            if self.refused.contains(&key) {
                return Ok(false);
            }
            let row_bytes = tensor.row_bytes()?;
            let bytes = (count * row_bytes) as u64;
            if self.used + bytes > self.budget {
                self.refused.insert(key);
                return Ok(false);
            }
            let per = ((self.max_binding as usize / row_bytes.max(1)).max(1)).min(count);
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let mut parts = Vec::new();
            let mut at = 0;
            while at < count {
                let n = per.min(count - at);
                let slice = &tensor.bytes[(first + at) * row_bytes..(first + at + n) * row_bytes];
                let padded;
                let contents = if slice.len().is_multiple_of(4) {
                    slice
                } else {
                    let mut copy = slice.to_vec();
                    copy.resize(slice.len().div_ceil(4) * 4, 0);
                    padded = copy;
                    &padded
                };
                let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("weight"),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                });
                parts.push((buffer, at, n));
                at += n;
            }
            if block_on(scope.pop()).is_some() {
                // Out of memory: keep what is already there and run this weight (and later ones) on the processor.
                self.budget = self.used;
                self.refused.insert(key);
                return Ok(false);
            }
            self.used += bytes;
            self.weights.insert(key, parts);
            Ok(true)
        }

        /// Rows `first..first + count` of `tensor` times each of `tokens` inputs laid end to end in `xs`; the result
        /// is token-major (`count` values per token). None when this weight cannot run here (no kernel for its format,
        /// rows not in groups of 32, or no room left), and the caller computes it on the processor.
        pub fn project(
            &mut self,
            tensor: &Tensor<'_>,
            first: usize,
            count: usize,
            xs: &[f32],
            tokens: usize,
        ) -> Result<Option<Vec<f32>>> {
            let cols = tensor.row_length();
            // The kernels do not apply a per-tensor output scale (FP8 and NVFP4 conversions carry one).
            if tensor.scale != 1.0
                || tokens == 0
                || count == 0
                || tokens > PROJECTOR_TOKENS
                || xs.len() != cols * tokens
                || !cols.is_multiple_of(32)
                || !shaders::supported(tensor.kind)
                || first + count > tensor.rows()
            {
                return Ok(None);
            }
            if !self.upload(tensor, first, count)? {
                return Ok(None);
            }
            let pipeline = self.pipeline(tensor.kind)?;
            let row_bytes = tensor.row_bytes()?;
            let input = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let size = (tokens * count * 4) as u64;
            let output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y-read"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let parts = &self.weights[&(tensor.bytes.as_ptr() as usize, first, count)];
            let layout = self.pipelines[pipeline].get_bind_group_layout(0);
            let tiles = tokens.div_ceil(16) as u32;
            let mut batch = [0u8; 16];
            batch[4..8].copy_from_slice(&(tokens as u32).to_le_bytes());
            let batch = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("batch"),
                contents: &batch,
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let mut binds = Vec::with_capacity(parts.len());
            for (buffer, offset, n) in parts {
                let mut params = Vec::with_capacity(48);
                for v in [
                    *n as u32,
                    cols as u32,
                    row_bytes as u32,
                    0,
                    *offset as u32,
                    program::DISPATCH_ROWS,
                    count as u32,
                    tokens as u32,
                ] {
                    params.extend_from_slice(&v.to_le_bytes());
                }
                params.extend_from_slice(&(tiles as f32).to_le_bytes());
                params.extend_from_slice(&[0u8; 12]);
                let uniform = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: &params,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let entries = [
                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: input.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: output.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: batch.as_entire_binding() },
                ];
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &entries,
                });
                let groups =
                    ((*n as u32).min(program::DISPATCH_ROWS), (*n as u32).div_ceil(program::DISPATCH_ROWS) * tiles);
                binds.push((bind, groups));
            }
            let mut encoder =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("project") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("project"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines[pipeline]);
                for (bind, groups) in &binds {
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(groups.0, groups.1, 1);
                }
            }
            encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
            self.queue.submit([encoder.finish()]);
            let slice = staging.slice(..);
            let (send, receive) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = send.send(r);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow::anyhow!("the GPU stopped responding: {e}"))?;
            receive
                .recv()
                .context("the GPU read-back was dropped")?
                .map_err(|e| anyhow::anyhow!("the GPU read-back failed: {e}"))?;
            let values = {
                let data = slice.get_mapped_range().map_err(|e| anyhow::anyhow!("the GPU read-back failed: {e:?}"))?;
                data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
            };
            staging.unmap();
            Ok(Some(values))
        }
    }

    /// One matrix-vector product on the GPU, for checking a kernel against the CPU.
    #[doc(hidden)]
    pub fn project(tensor: &Tensor<'_>, x: &[f32]) -> Result<Option<Vec<f32>>> {
        use program::Device as _;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Some(adapter) = pick(&instance) else {
            return Ok(None);
        };
        let limits = adapter.limits();
        let (device, queue) = block_on(
            adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits.clone(), ..Default::default() }),
        )?;
        let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let rows = tensor.rows();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (rows * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut b = Wgpu {
            device: &device,
            modules: HashMap::new(),
            pipelines: Vec::new(),
            steps: Vec::new(),
            max_binding,
            weights: HashMap::new(),
        };
        let xb = b.data("x", &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let out = b.floats("out", rows);
        program::gemv(&mut b, tensor, &xb, &out, false)?;
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &b.steps {
                pass.set_pipeline(&b.pipelines[step.pipeline]);
                pass.set_bind_group(0, &step.bind, &[]);
                pass.dispatch_workgroups(step.groups.0, step.groups.1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, (rows * 4) as u64);
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow::anyhow!("{e}"))?;
        let data = slice.get_mapped_range().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(Some(data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()))
    }

    impl GpuModel {
        pub fn name(&self) -> &str {
            &self.name
        }

        pub fn layers(&self) -> usize {
            self.layers
        }

        /// Only the first `layers()` layers run here; the CPU runs the rest and the output.
        pub fn is_partial(&self) -> bool {
            self.partial
        }

        /// The device and the uploaded model, or nothing when there is no usable GPU or the model is not eligible.
        pub fn open(model: &LoadedModel, capacity: usize, interleaved: bool) -> Option<Self> {
            if !allowed() || model.recipe.is_some() || model.config.is_mixture() {
                return None;
            }
            let blocks = model.config.blocks;
            let fixed = std::env::var("CASCADE_GPU_LAYERS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|n| n.min(blocks));
            let budget = super::super::device::budget_override().map(|b| program::layers_within(model, capacity, b));
            for count in program::layer_tries(blocks, fixed.or(budget)) {
                if count == 0 {
                    eprintln!("the GPU backend is not used: no layer fits the VRAM budget");
                    return None;
                }
                match Self::build(model, capacity, interleaved, count) {
                    Ok(found) => {
                        if let Some(unit) = &found
                            && unit.partial
                        {
                            eprintln!("{}: {count} of {blocks} layers on the GPU, the rest on the CPU", unit.name);
                        }
                        return found;
                    }
                    Err(error) if format!("{error:#}").contains("does not fit") => {
                        eprintln!("{count} layers on the GPU: {error:#}")
                    }
                    Err(error) => {
                        eprintln!("the GPU backend is not used: {error:#}");
                        return None;
                    }
                }
            }
            eprintln!("the GPU backend is not used: the model does not fit the GPU");
            None
        }

        fn build(model: &LoadedModel, capacity: usize, interleaved: bool, count: usize) -> Result<Option<Self>> {
            if !program::eligible(model, count)? {
                return Ok(None);
            }
            let partial = count < model.config.blocks;
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let Some(adapter) = pick(&instance) else { return Ok(None) };
            let info = adapter.get_info();
            let software = info.device_type == wgpu::DeviceType::Cpu;
            if software && std::env::var("CASCADE_GPU_ALLOW_CPU").map_or(true, |v| v.trim() != "1") {
                return Ok(None);
            }
            let limits = adapter.limits();
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("cascade"),
                required_limits: limits.clone(),
                ..Default::default()
            }))?;
            let failures = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let seen = failures.clone();
            device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
                seen.lock().unwrap_or_else(|p| p.into_inner()).push(e.to_string())
            }));
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
            let mut b = Wgpu {
                device: &device,
                modules: HashMap::new(),
                pipelines: Vec::new(),
                steps: Vec::new(),
                max_binding,
                weights: HashMap::new(),
            };
            let recorded = program::record(&mut b, model, capacity, interleaved, count)?;
            let steps = std::mem::take(&mut b.steps);
            // The prompt program shares the token program's weights and caches, so it costs activations only.
            let batch = if program::batch_eligible(model, count) && recorded.caches.len() == model.config.blocks {
                let prompt = program::record_batch(
                    &mut b,
                    model,
                    capacity,
                    interleaved,
                    program::PROMPT_ROWS,
                    &recorded.caches,
                )?;
                Some(Batch {
                    steps: std::mem::take(&mut b.steps),
                    x: prompt.x,
                    angles: prompt.angles,
                    token: prompt.token,
                    logits: prompt.output,
                    rows: prompt.rows,
                    stride: prompt.angle_stride,
                })
            } else {
                None
            };
            let pipelines = b.pipelines;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: (recorded.output_len * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let oom = block_on(scope.pop());
            if let Some(error) = oom {
                bail!("the model does not fit the GPU: {error}");
            }
            if let Some(error) = failures.lock().unwrap_or_else(|p| p.into_inner()).first() {
                bail!("the GPU rejected the model: {error}");
            }
            let program::Recorded { x, angles, token, output, output_len, .. } = recorded;
            Ok(Some(Self {
                device,
                queue,
                name: format!("{} ({:?})", info.name, info.backend),
                pipelines,
                steps,
                x,
                angles,
                token,
                logits: output,
                staging,
                vocab: output_len,
                capacity,
                batch,
                layers: count,
                partial,
            }))
        }

        /// Rows one prompt run takes, or 0 when this model runs prompts through the token program.
        pub fn batch_rows(&self) -> usize {
            self.batch.as_ref().map_or(0, |b| b.rows)
        }

        /// Runs prompt rows `xs` (embeddings, one row per token) at positions `start..start + rows`, with each row's
        /// sines, cosines and query sharpening; with `logits`, waits and returns the last row's output.
        pub fn step_batch(
            &mut self,
            xs: &[f32],
            sin: &[f32],
            cos: &[f32],
            sharpen: &[f32],
            start: usize,
            logits: Option<&mut Vec<f32>>,
        ) -> Result<()> {
            let batch = self.batch.as_ref().context("this model has no prompt program")?;
            let rows = sharpen.len();
            ensure!(rows > 0 && rows <= batch.rows, "a prompt run takes 1 to {} rows", batch.rows);
            ensure!(start + rows <= self.capacity, "context window of {} tokens is full", self.capacity);
            let (x, angles, token) = program::batch_inputs(xs, sin, cos, sharpen, start, batch.stride);
            self.queue.write_buffer(&batch.x, 0, &x);
            self.queue.write_buffer(&batch.angles, 0, &angles);
            self.queue.write_buffer(&batch.token, 0, &token);
            let mut encoder =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("prompt") });
            {
                let mut pass = encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prompt"), timestamp_writes: None });
                for step in &batch.steps {
                    pass.set_pipeline(&self.pipelines[step.pipeline]);
                    pass.set_bind_group(0, &step.bind, &[]);
                    pass.dispatch_workgroups(step.groups.0, step.groups.1, 1);
                }
            }
            let Some(out) = logits else {
                self.queue.submit([encoder.finish()]);
                self.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| anyhow::anyhow!("the GPU stopped responding: {e}"))?;
                return Ok(());
            };
            encoder.copy_buffer_to_buffer(&batch.logits, 0, &self.staging, 0, (self.vocab * 4) as u64);
            self.queue.submit([encoder.finish()]);
            let slice = self.staging.slice(..);
            let (send, receive) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = send.send(r);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow::anyhow!("the GPU stopped responding: {e}"))?;
            receive
                .recv()
                .context("the GPU read-back was dropped")?
                .map_err(|e| anyhow::anyhow!("the GPU read-back failed: {e}"))?;
            {
                let data = slice.get_mapped_range().map_err(|e| anyhow::anyhow!("the GPU read-back failed: {e:?}"))?;
                out.resize(self.vocab, 0.0);
                for (o, b) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            self.staging.unmap();
            Ok(())
        }

        /// Runs one token whose embedding is `x` at `position`; with `logits`, waits and returns the output row (the
        /// hidden state after the device's layers when the model is partial).
        pub fn step(
            &mut self,
            x: &[f32],
            sin: &[f32],
            cos: &[f32],
            sharpen: f32,
            position: usize,
            logits: Option<&mut Vec<f32>>,
        ) -> Result<()> {
            ensure!(position < self.capacity, "context window of {} tokens is full", self.capacity);
            let (x, angles, token) = program::token_inputs(x, sin, cos, sharpen, position);
            self.queue.write_buffer(&self.x, 0, &x);
            self.queue.write_buffer(&self.angles, 0, &angles);
            self.queue.write_buffer(&self.token, 0, &token);
            let mut encoder =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("token") });
            {
                let mut pass = encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("token"), timestamp_writes: None });
                for step in &self.steps {
                    pass.set_pipeline(&self.pipelines[step.pipeline]);
                    pass.set_bind_group(0, &step.bind, &[]);
                    pass.dispatch_workgroups(step.groups.0, step.groups.1, 1);
                }
            }
            let Some(out) = logits else {
                self.queue.submit([encoder.finish()]);
                return Ok(());
            };
            encoder.copy_buffer_to_buffer(&self.logits, 0, &self.staging, 0, (self.vocab * 4) as u64);
            self.queue.submit([encoder.finish()]);
            let slice = self.staging.slice(..);
            let (send, receive) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = send.send(r);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow::anyhow!("the GPU stopped responding: {e}"))?;
            receive
                .recv()
                .context("the GPU read-back was dropped")?
                .map_err(|e| anyhow::anyhow!("the GPU read-back failed: {e}"))?;
            {
                let data = slice.get_mapped_range().map_err(|e| anyhow::anyhow!("the GPU read-back failed: {e:?}"))?;
                out.resize(self.vocab, 0.0);
                for (o, b) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            self.staging.unmap();
            Ok(())
        }
    }
}

/// The browser's WebGPU, for the WebAssembly build. The page's worker (`web/www/worker.js`) answers these imports by
/// passing each call to a second worker that owns the GPU device (`web/www/gpu.js`); calls that need an answer (the
/// checks after upload, a token's logits) wait on shared memory, so the engine stays an ordinary blocking program and
/// runs the same token program and the same WGSL shaders as wgpu does natively.
#[cfg(all(not(feature = "gpu"), target_arch = "wasm32"))]
mod browser {
    use super::super::gpu_program as program;
    use super::super::gpu_shaders as shaders;
    use super::super::model::LoadedModel;
    use anyhow::{Result, bail, ensure};
    use std::collections::HashMap;

    #[link(wasm_import_module = "cascade_gpu")]
    unsafe extern "C" {
        /// The device's largest storage binding in bytes, or 0 when the page has no WebGPU.
        fn gpu_max_binding() -> u32;
        fn gpu_name(pointer: *mut u8, capacity: usize) -> usize;
        /// Drops every buffer, pipeline and dispatch (before a retry with fewer layers).
        fn gpu_reset();
        fn gpu_floats(bytes: u32) -> u32;
        fn gpu_data(pointer: *const u8, length: usize) -> u32;
        fn gpu_uniform(pointer: *const u8, length: usize, writable: u32) -> u32;
        fn gpu_pipeline(pointer: *const u8, length: usize) -> u32;
        fn gpu_step(pipeline: u32, buffers: *const u32, count: usize, x: u32, y: u32);
        /// 0 when everything so far succeeded, 1 when the device ran out of memory, 2 for another error; the
        /// message goes to `pointer`.
        fn gpu_check(pointer: *mut u8, capacity: usize, length: *mut usize) -> i32;
        fn gpu_write(buffer: u32, pointer: *const u8, length: usize);
        /// Runs every dispatch once; with a buffer other than `u32::MAX`, waits and copies `bytes` of it to `out`.
        fn gpu_run(readback: u32, bytes: usize, out: *mut u8) -> i32;
    }

    struct Host {
        modules: HashMap<String, usize>,
        max_binding: u64,
    }

    impl program::Device for Host {
        type Buffer = u32;

        fn floats(&mut self, _: &str, n: usize) -> u32 {
            unsafe { gpu_floats((n.max(1) * 4) as u32) }
        }

        fn data(&mut self, _: &str, bytes: &[u8]) -> u32 {
            unsafe { gpu_data(bytes.as_ptr(), bytes.len()) }
        }

        fn uniform(&mut self, bytes: &[u8], writable: bool) -> u32 {
            unsafe { gpu_uniform(bytes.as_ptr(), bytes.len(), u32::from(writable)) }
        }

        fn pipeline(&mut self, key: &str, source: &str) -> usize {
            if let Some(i) = self.modules.get(key) {
                return *i;
            }
            let text = format!("{}{}", shaders::COMMON, source);
            let id = unsafe { gpu_pipeline(text.as_ptr(), text.len()) } as usize;
            self.modules.insert(key.to_string(), id);
            id
        }

        fn step(&mut self, pipeline: usize, buffers: &[&u32], groups: (u32, u32)) {
            let ids: Vec<u32> = buffers.iter().map(|b| **b).collect();
            unsafe { gpu_step(pipeline as u32, ids.as_ptr(), ids.len(), groups.0, groups.1) }
        }

        fn max_binding(&self) -> u64 {
            self.max_binding
        }
    }

    pub struct GpuModel {
        name: String,
        recorded: program::Recorded<u32>,
        capacity: usize,
        layers: usize,
        partial: bool,
    }

    fn check() -> Result<()> {
        let mut message = vec![0u8; 512];
        let mut length = 0usize;
        match unsafe { gpu_check(message.as_mut_ptr(), message.len(), &mut length) } {
            0 => Ok(()),
            code => {
                message.truncate(length.min(512));
                let text = String::from_utf8_lossy(&message);
                if code == 1 {
                    bail!("the model does not fit the GPU: {text}")
                } else {
                    bail!("the GPU rejected the model: {text}")
                }
            }
        }
    }

    impl GpuModel {
        pub fn name(&self) -> &str {
            &self.name
        }

        pub fn layers(&self) -> usize {
            self.layers
        }

        pub fn is_partial(&self) -> bool {
            self.partial
        }

        pub fn open(model: &LoadedModel, capacity: usize, interleaved: bool) -> Option<Self> {
            let max_binding = u64::from(unsafe { gpu_max_binding() });
            if max_binding == 0
                || super::super::resources::gpu_disabled()
                || model.recipe.is_some()
                || model.config.is_mixture()
            {
                return None;
            }
            let mut name = vec![0u8; 256];
            let length = unsafe { gpu_name(name.as_mut_ptr(), name.len()) }.min(256);
            let name = format!("{} (WebGPU)", String::from_utf8_lossy(&name[..length]));
            let blocks = model.config.blocks;
            for count in program::layer_tries(blocks, None) {
                if !program::eligible(model, count).unwrap_or(false) {
                    return None;
                }
                unsafe { gpu_reset() };
                let mut host = Host { modules: HashMap::new(), max_binding };
                let built = program::record(&mut host, model, capacity, interleaved, count)
                    .and_then(|recorded| check().map(|_| recorded));
                match built {
                    Ok(recorded) => {
                        if count < blocks {
                            eprintln!("{name}: {count} of {blocks} layers on the GPU, the rest on the CPU");
                        }
                        return Some(Self { name, recorded, capacity, layers: count, partial: count < blocks });
                    }
                    Err(error) if format!("{error:#}").contains("does not fit") => {
                        eprintln!("{count} layers on the GPU: {error:#}")
                    }
                    Err(error) => {
                        eprintln!("the GPU backend is not used: {error:#}");
                        break;
                    }
                }
            }
            unsafe { gpu_reset() };
            None
        }

        /// The browser runs prompts through the token program.
        pub fn batch_rows(&self) -> usize {
            0
        }

        pub fn step_batch(
            &mut self,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
            _: Option<&mut Vec<f32>>,
        ) -> Result<()> {
            bail!("the browser runs prompts one token at a time")
        }

        pub fn step(
            &mut self,
            x: &[f32],
            sin: &[f32],
            cos: &[f32],
            sharpen: f32,
            position: usize,
            logits: Option<&mut Vec<f32>>,
        ) -> Result<()> {
            ensure!(position < self.capacity, "context window of {} tokens is full", self.capacity);
            let (x, angles, token) = program::token_inputs(x, sin, cos, sharpen, position);
            let r = &self.recorded;
            unsafe {
                gpu_write(r.x, x.as_ptr(), x.len());
                gpu_write(r.angles, angles.as_ptr(), angles.len());
                gpu_write(r.token, token.as_ptr(), token.len());
            }
            let Some(out) = logits else {
                ensure!(unsafe { gpu_run(u32::MAX, 0, std::ptr::null_mut()) } == 0, "the GPU stopped responding");
                return Ok(());
            };
            out.resize(r.output_len, 0.0);
            let status = unsafe { gpu_run(r.output, r.output_len * 4, out.as_mut_ptr().cast()) };
            ensure!(status == 0, "the GPU read-back failed");
            Ok(())
        }
    }
}

/// Waits for a future on this thread (wgpu's adapter and device requests finish without an async runtime).
#[cfg(feature = "gpu")]
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::task::{Context, Poll, Wake, Waker};
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(std::sync::Arc::new(Unpark(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}
