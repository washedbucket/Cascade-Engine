# How the engine is made fast

Every technique below is in the code today, with the file that holds it. Measured numbers and the experiments behind
them are in [ENGINE.md](ENGINE.md); this page explains what each part does and why.

## Reading the model

- **Memory-mapped weights** (`src/engine/loader.rs`, `src/engine/gguf.rs`). A GGUF file is mapped, not read, so a model
  opens in a fraction of a second and the operating system pages weights in as they are used.
- **Safetensors without copies** (`src/engine/hf.rs`). Hugging Face shards are mapped where they lie. Only tensors whose
  layout differs (Llama query and key rows, stacked experts, PyTorch files) are converted once into a side file.
- **Quantized weights stay quantized** on every backend. The GPUs receive the GGUF blocks as they are and decode them in
  the kernels, so VRAM use equals the file size.

## CPU

- **Integer dot products** (`src/engine/quant.rs`). Activations are quantized to 8 bits per group, and each quantized
  weight block is multiplied with integer instructions: AVX2 and FMA on Intel and AMD, NEON `sdot` on ARM (Apple
  Silicon, Snapdragon, Raspberry Pi, phones). Per-group activation sums are computed once and reused.
- **Low-bit formats** (`src/engine/lowbit.rs`, `src/engine/grids.rs`): the 1- to 3-bit IQ, TQ, MXFP4 and K-quant formats
  are read directly.
- **Grouped projections**: query, key and value run in one parallel region, gate and up in another, so a token has
  fewer synchronization points.
- **A dedicated thread pool** (`src/engine/pool.rs`). The whole token enters the pool once; work is cut into chunks
  sized from the thread count; pool threads run one priority class above normal, so background work on the machine
  does not starve decoding. On chips with efficiency cores only the performance cores are used, and threads are pinned
  to them.
- **Batched prefill**: the prompt runs in batches, each weight row read once for the whole batch.
- **NEON float helpers** (`src/engine/simd.rs`) for dot products, the attention accumulate and half-to-float widening.

## NVIDIA and AMD GPUs (CUDA and ROCm)

`src/engine/device.rs` and `cuda/cascade_kernels.cu` (one source for both; a compatibility block maps CUDA onto HIP).

- **The whole token on the device** for dense models: norms, rotary positions, the attention cache, attention, the
  fused feed-forward (gate, up, SiLU, down) and residual adds, with one synchronization per token.
- **Batched prefill as matrix-matrix products** for Q4_K and Q6_K, 32 tokens at a time.
- **Pinned staging buffers** so uploads and downloads do not block.
- **Split projections** when the model does not fit: the resident rows run on the GPU while the CPU computes the rest at
  the same time.
- **One fat binary** for every NVIDIA generation from Turing (sm_75) to Blackwell (sm_121), plus PTX for newer cards.
  Launch shapes are chosen from the card's multiprocessor count.

## Other GPUs (wgpu: Vulkan, Metal, DirectX 12)

`src/engine/gpu.rs` and `src/engine/gpu_shaders.rs`.

- **One command buffer per token**, with one read-back of the logits.
- **Three memory tiers**: a model larger than the GPU keeps its first layers in VRAM and hands the hidden state to the
  CPU, which reads the rest from RAM and streams what does not fit from the SSD.

## Phones and tablets

`src/engine/npu.rs`: on Android the batched projections (prefill, draft checks) can run on the neural accelerator
through NNAPI (Hexagon, Tensor TPU, MediaTek APU, Samsung NPU). Each compiled matrix is checked against the CPU once
and dropped if it disagrees. Single-token decode stays on the CPU, where it is memory bound. Off unless `CASCADE_NPU=1`.

## Models larger than memory

`src/engine/stream.rs`, after the ideas Colibri uses for huge mixture-of-experts models.

- RAM and disk act as one hierarchy. It switches on only while the weights do not fit; otherwise every hook costs one
  atomic load.
- **Mixture of experts**: shared weights stay resident; experts are read on demand as whole byte ranges; the next
  layer's experts are guessed by running its router one layer early; the experts a workload keeps choosing are counted,
  saved and pinned next time; cold ones are released.
- **Dense models**: the first layers that fit stay resident and the rest stream through a read-ahead window.
- **Expert pruning** (`src/engine/prune.rs`): `cascade engine prune-experts` writes a model with only the experts a
  workload uses.

## The attention cache

`src/engine/kvstore.rs` (CPU), `KV_STORE_PACKED` and `ATTENTION_PACKED` in `src/engine/gpu_shaders.rs` (wgpu),
`cascade_kv_append_packed` and `cascade_attention_packed` in `cuda/cascade_kernels.cu` (CUDA and ROCm).

- **Compressed to 4 bits by default** (8 or 16 in the settings, `CASCADE_KV_BITS` to compare). About 31 percent of the
  half-precision size at 4 bits, 56 percent at 8.
- The first 4 positions and the newest 128 stay in half precision, because attention leans on them the most.
- Older rows are cut into groups of 32 values, each turned by a Walsh-Hadamard transform so a few large channels do
  not set the step size, then stored as steps above a per-group minimum.
- On the GPUs, a packed key group is scored against the turned query and packed values are summed turned and turned
  back once, so nothing is unpacked into a full row.
- The half-precision window is a ring whose slots record the position that wrote them, so a cache cut back to an
  earlier length (a rewound chat) never reads a row written after the cut.
- **Prompt reuse**: a new message reuses the cache of everything the previous turn already processed.

## Decoding

- **Drafted tokens** (`src/engine/draft.rs`). Several next tokens are guessed and checked in one batched pass; the
  output is exactly what one-at-a-time decoding gives, under greedy decoding and under sampling. Guesses come from
  repeated text, from a smaller model of the same family (a helper), or from the model's own multi-token prediction
  head. The draft length grows after accepted drafts and shrinks after rejected ones.
- **Sampling without a full sort** (`src/engine/sampler.rs`): top-k selects the k best with a partial selection and
  sorts only those.

## Longer context than the model was trained on

`Reach` in `src/engine/recipe.rs`: when a file declares no scaling of its own, each rotary pair is slowed by how many
turns it made during training, and queries past the trained length are sharpened by the log of how far they reach.

## Tried and not kept

Measured, found to give no gain or a loss, and removed rather than kept behind a switch:

- AVX-512 VNNI byte dot products in place of the AVX2 pair (no change on the test machine, which was memory bound).
- Unpacking each K-quant row once per prefill batch on the CPU.
- Drafted tokens on the CPU (a batch of two to five tokens is not cheaper per token there).
- Padding Q6_K blocks for wider GPU loads (2.5 percent slower).

## Written but not connected

`src/engine/prefix.rs`, `paged_kv.rs`, `scheduler.rs`, `runtime.rs`, `prefetch.rs`, `telemetry.rs`, `kv.rs` and
`cache.rs` hold a prefix cache, a paged cache pool, a request scheduler, a priority queue, a prefetch queue, telemetry
counters, a ring buffer and a byte-bounded LRU. They have tests but nothing in the engine calls them yet.
