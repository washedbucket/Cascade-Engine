# Cascade inference engine

The engine that runs language models inside Cascade, written in Rust with no other inference runtime underneath. It
reads GGUF files and Hugging Face checkpoints, tokenizes with the vocabulary in the file, runs the forward pass and
samples tokens, on:

- CPUs: AVX2 and FMA on Intel and AMD, NEON on ARM (Apple Silicon, Snapdragon, Raspberry Pi, phones);
- NVIDIA GPUs through CUDA, and AMD GPUs through ROCm from the same kernels;
- any GPU with Vulkan, Metal or DirectX 12 (AMD, Intel, Apple, NVIDIA) through wgpu;
- Android neural accelerators through NNAPI.

More than a hundred architectures run: see docs/ARCHITECTURES.md.

## Documentation

| Document | What it covers |
| --- | --- |
| docs/ARCHITECTURES.md | Every supported architecture, weight format and vision projector, and which backend runs it |
| docs/OPTIMIZATIONS.md | Every speed and memory technique in the engine, file by file |
| docs/ENGINE.md | The pipeline, measured results, the profiler, GPU offload rules, streaming, drafting, vision, Hugging Face models |
| docs/KERNELS.md | The CUDA and ROCm kernel layer |
| docs/PORTABILITY.md | Uncommon processors, GPUs and systems: portable kernels, `cascade engine devices`, byte order, OpenGL ES, building every port |
| docs/TPU.md | Google TPUs (Kaggle, Colab, Cloud TPU) through the PJRT plugin libtpu |
| docs/TUNING.md | `cascade engine tune`: CPU and GPU power and clock limits on Linux, the BSDs, macOS and Windows, with a restore |
| docs/OPTIMIZATION_SOURCES.md | Papers and projects the techniques come from |
| `docs/history/` | Earlier performance designs and audits, kept for reference |

## Source map

| Path | What it holds |
| --- | --- |
| `src/engine/gguf.rs`, `loader.rs`, `writer.rs` | Reading, mapping and writing GGUF files |
| `src/engine/hf.rs` | Hugging Face safetensors and PyTorch checkpoints |
| `src/engine/model.rs` | The loaded model: configuration, tensors, tokenizer, chat template |
| `src/engine/tokenizer.rs`, `pretokenize.rs`, `unicode.rs`, `chat.rs` | Tokenizers (BPE, SentencePiece), pre-tokenizer rules, chat templates |
| `src/engine/forward.rs` | The native forward pass (Llama, Qwen2, Qwen3, Qwen3-MoE, Gemma 2 and 3) and the `Runtime` every caller drives |
| `src/engine/recipe.rs`, `generic.rs`, `extend.rs` | Per-architecture recipes, the generic forward pass, mod-defined architectures |
| `src/engine/quant.rs`, `lowbit.rs`, `grids.rs`, `simd.rs`, `pool.rs` | CPU kernels and the thread pool |
| `src/engine/device.rs`, `cuda/cascade_kernels.cu`, `src/kernels/` | The CUDA and ROCm backend |
| `src/engine/gpu.rs`, `gpu_shaders.rs` | The wgpu backend |
| `src/engine/npu.rs` | The Android NNAPI backend |
| `src/engine/kvstore.rs` | The compressed attention cache |
| `src/engine/stream.rs`, `prune.rs` | Weight streaming and expert pruning |
| `src/engine/draft.rs`, `sampler.rs` | Drafted tokens and sampling |
| `src/engine/local.rs`, `service.rs` | Generation loops and the chat service the apps call |
| `src/engine/profile.rs` | The profiler behind `cascade engine profile` |
| `src/engine/resources.rs` | Settings the apps pass in: threads, memory share, GPU, cache bits, streaming |
| `src/hardware/` | CPU features, core clusters, memory, GPUs, phone chips |
| `src/vision/` | Vision projectors, image and video preparation, video storyboards |
| `src/torchfile.rs` | A restricted reader for PyTorch checkpoints; nothing in them is executed |
| `tests/` | Integration tests (see below) |
| `scripts/` | The llama.cpp fixture builder, CUDA build helpers and mobile checks |

## Building

```sh
cargo build --release -p inference-engine                    # CPU
cargo build --release -p inference-engine --features gpu     # + Vulkan, Metal, DirectX 12
cargo build --release -p inference-engine --features cuda    # + NVIDIA (needs nvcc on PATH)
cargo build --release -p inference-engine --features rocm    # + AMD (needs hipcc)
```

`CASCADE_CUDA_ARCH=sm_89` (or `CASCADE_AMD_ARCH=gfx1100`) builds for one architecture only, which is much faster.

## Using it

From the command line, through the harness's `cascade`:

```sh
cascade run model.gguf "Write a haiku about cascade" --tokens 128 --stats
cascade engine inspect model.gguf
cascade engine bench model.gguf --prompt-tokens 128 --tokens 64
cascade engine profile model.gguf --prompt-tokens 512 --tokens 64
cascade engine perplexity model.gguf --file text.txt --context 2048
```

From Rust:

```rust
use inference_engine::engine::local::{generate, GenerateOptions};
use inference_engine::engine::model::LoadedModel;

let model = LoadedModel::open("model.gguf".as_ref())?;
let stats = generate(&model, "Write a haiku about cascade", &GenerateOptions::default(), |text| print!("{text}"))?;
eprintln!("{:.1} tokens/s", stats.decode_tokens_per_second);
```

For lower-level control, `engine::forward::Runtime` steps one token or a batch at a time and exposes the logits.

## Settings

The apps set these through `engine::resources::apply`; the environment variables override them for testing.

| Variable | Effect |
| --- | --- |
| `CASCADE_THREADS` | CPU threads for the forward pass |
| `CASCADE_KV_BITS` | Attention cache precision: 16, 8 or 4 (default 4) |
| `CASCADE_STREAM` | `on` or `off` forces weight streaming |
| `CASCADE_GPU` | `off` keeps the wgpu backend off |
| `CASCADE_DISABLE_GPU` | Keeps every GPU backend off |
| `CASCADE_GPU_LAYERS` | Layers the wgpu backend puts on the GPU |
| `CASCADE_VRAM_BUDGET_MB` | VRAM the GPU backends may use |
| `CASCADE_PREFILL_BATCH` | Prompt batch size (1 to 512, default 128 on the CPU; device batches stop at 64) |
| `CASCADE_CUDA_MMA` | `off` keeps CUDA prompt batches on the CUDA cores instead of the tensor cores (Volta and newer) |
| `CASCADE_AUTOTUNE` | `off` ignores the thread count, row split and prompt batch that `cascade engine autotune <model>` saved for this processor |
| `CASCADE_LEGACY_BATCH` | `off` returns Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 rows to their per-format one-token kernels |
| `CASCADE_DECODED_BATCH` | `on` decodes K-quant blocks once per prompt batch on x86 too (always on for Arm), for comparing results |
| `CASCADE_NPU` | `1` turns on the Android NNAPI backend; `CASCADE_NPU_BUDGET` caps its weight copies |
| `CASCADE_POOL`, `CASCADE_ROW_CHUNK`, `CASCADE_THREAD_PRIORITY`, `CASCADE_SPLIT_GROUPS` | Thread-pool and split-projection switches, for measuring alternatives |
| `CASCADE_CONVERTED_DIR`, `CASCADE_USAGE_DIR` | Where converted Hugging Face tensors and learned expert usage are kept |

## Tests

```sh
cargo test -p inference-engine
```

Tests that need a real model look for `.cascade/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` at the repository root and skip
when it is missing. GPU tests run on a software Vulkan driver with `CASCADE_GPU_ALLOW_CPU=1`; CUDA tests need an NVIDIA GPU
and `--features cuda`.

## License

License: BSD 3-Clause, see [LICENSE.md](../LICENSE.md). No warranty.
