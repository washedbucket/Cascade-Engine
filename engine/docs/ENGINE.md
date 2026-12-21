# Cascade Engine

The engine runs GGUF models locally in Rust. It parses the model file, tokenizes with the vocabulary embedded in that file, runs the transformer forward pass, and samples tokens. Nothing in the inference path calls out to another runtime.

## Pipeline

```text
GGUF file
  -> bounds-checked metadata and tensor index (engine::gguf)
  -> memory-mapped weights (engine::loader)
  -> architecture config and tensor binding (engine::model)
  -> tokenizer from embedded vocabulary (engine::tokenizer)
  -> forward pass with KV cache (engine::forward)
  -> sampling (engine::sampler)
  -> generation and perplexity (engine::local)
```

## Supported models

Dense Llama-family and Qwen2/Qwen3 architectures, plus the mixture-of-experts variants that use the `ffn_*_exps` tensor layout. The loader reads grouped-query attention, optional attention biases (Qwen2), optional per-head query/key norms (Qwen3), tied output embeddings, and the `rope_freqs.weight` frequency table that Llama 3.1/3.2 conversions carry.

Weight types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K. Unsupported types are rejected at load time with the tensor name, never silently approximated.

RoPE layout follows the architecture: interleaved pairs for Llama, split halves for Qwen.

### Batched prompts on Metal, Vulkan and DirectX 12

Apple GPUs (Metal), AMD and Intel GPUs without ROCm, and phone and tablet GPUs (Qualcomm Adreno, Samsung Xclipse,
Arm Mali, all through Vulkan) run the model through wgpu. Their prompts used to go through the token program one
token at a time, so a prompt was as slow per token as generation. The prompt program (`record_batch` in
`src/engine/gpu_program.rs`) runs up to 64 prompt rows per pass: each weight row is read once for every 16 rows
(`gemm_batch` in `src/engine/gpu_shaders.rs`), norms, rotary positions, Reach's sharpening and the cache writes run
per row, and causal attention gives each row the cache up to its own position, with the half-precision or the packed
4/8-bit cache. It shares the token program's weights and caches, so it adds only activations. The half-precision
window of the packed cache keeps one prompt run more than the 128 rows attention reads (`KV_RING`), so no row of a
run overwrites a row another row of the same run still reads.

`cascade engine prefill-check` on SmolLM2-135M (Q4_K_M) through Mesa's software Vulkan driver (lavapipe, a debug
build, so only the ratio means anything): 100 prompt tokens 5.3x faster, 300 tokens 6.0x, logits identical to the
token-by-token run (largest difference 0.0) with the packed and with the half-precision cache. On a real GPU the gain
is larger, because the weights, which dominate a prompt's memory traffic, are read 16 times less often.
`CASCADE_GPU_PROMPT=off` runs prompts through the token program.

### Every llama.cpp architecture, checked against llama.cpp

Beyond the native path above, the generic path runs the architectures llama.cpp supports from per-architecture recipes (`src/engine/recipe.rs`, forward in `src/engine/generic.rs`). They include:

- the GPT-2/NeoX/Falcon/BLOOM/MPT/StarCoder/Jais families (ALiBi, learned positions, embedding norms, parallel residuals);
- Baichuan, ChatGLM, CodeShell, OpenELM, PLaMo 1/2/3, Refact, OLMo, DBRX, Phi-2, PhiMoE, Arctic, Ling 1/2/3, SmallThinker and Grok;
- Mamba 1/2, Jamba, MiniMax-01 (lightning attention) and MiniMax-M3;
- MiniCPM3, MiMo-V2, dots3, Hunyuan V4 and HRM;
- DeepSeek V4 (compressed attention, lightning indexer, hash-routed experts, Sinkhorn hyper-connections);
- GLM-5-Next (KDA plus latent attention with hyper-connections);
- Qwen4-exp (gated delta net, gated low-rank hyper-connections, n-gram embeddings);
- the diffusion models Dream, LLaDA, LLaDA-MoE and RND1 (bidirectional forward).

How it was checked: `scripts/arch_fixtures.sh` builds llama.cpp's `test-llama-archs` with a small patch, saves a random tiny model for each architecture, and records llama.cpp's logits for 12 tokens. The patch sets random `.scale` and rope-factor tensors to 1. `CASCADE_ARCH_FIXTURES=<folder> cargo test --release --test architectures` runs each model token by token and compares with the normalized mean squared error, using llama.cpp's own threshold of 1e-4. Result: 127 of 128 fixtures pass. The one failure is `refact-moe`, whose fixture is not a real model: llama.cpp's Refact graph ignores the expert tensors it saves.

Limits:

- The sparse indexers of DeepSeek V3.2 / GLM-DSA, GLM-5-Next, Qwen4-exp and Hunyuan V4 are not run, so their attention is dense. That is exact while the context fits the tokens the indexer would keep, and an approximation beyond that. DeepSeek V4's indexer does run.
- For diffusion models only the forward pass exists. There is no diffusion sampler.
- Qwen4-exp agrees to about 4e-5, not about 1e-7 like the rest. The error is already about 1e-6 on the first token, where attention returns the value row unchanged. That points at llama.cpp storing that model's attention cache at reduced precision, but this was not confirmed.

## Commands

```text
cascade run <model.gguf> "<prompt>" --tokens 128 --temperature 0.7 --stats
cascade engine inspect <model.gguf>
cascade engine perplexity <model.gguf> --text "..." --context 512
cascade engine bench <model.gguf> --prompt-tokens 128 --tokens 64
```

`--raw` skips the chat template. Built-in templates cover the Llama 3 and ChatML special-token families; a model whose template is only present as a Jinja string in metadata falls back to the raw prompt.

## Measured results

Hardware: Intel Core i5-12450H (8 cores, 12 threads), 32 GB DDR4, NVIDIA RTX 4050 Laptop (6 GB, CUDA 13.3), Windows 11. Model: Llama-3.2-1B-Instruct-Q4_K_M (807,694,464 bytes, 147 tensors, Q4_K and Q6_K tensors only).

Every number comes from these two commands on that machine and model:

```text
cascade engine bench <model> --tokens 24 --prompt-tokens 32 --context 1024
cascade engine perplexity <model> --text "<292 characters of English prose>" --context 512
```

| Build | Decode | Prefill | Perplexity |
| --- | --- | --- | --- |
| CPU, baseline at commit 0acb4f0 | 27.4 tokens/s | 36.6 tokens/s | 16.36 |
| CPU, current (`CASCADE_DISABLE_GPU=1`) | 28.4 to 29.6 tokens/s | 38.4 tokens/s | 16.36 |
| `--features cuda`, current | 153.0 to 168.4 tokens/s | 252.9 tokens/s | 16.14 |

Three consecutive runs are quoted for the current rows because run-to-run spread on this laptop is about 10 percent. At `--tokens 128` the CUDA rows read 164.5, 164.5 and 168.1 tokens/s, so the short run is not flattering the result.

Decode is 5.6x the baseline and prefill is 6.9x, with output that is closer to the reference rather than further from it: the CUDA kernels dequantize each weight to f32 and accumulate in f32, skipping the 8-bit activation quantization the CPU kernels use, and 16.14 is what the original f32 CPU path produced. That equality is what proves the GPU kernels compute the right thing.

## What the profiler showed, and what each change did

`cascade engine profile` reports the executing backend, model open and graph resolve time, tokenize, prefill, decode, sampling and detokenize time, a per-stage decode breakdown, host-to-device and device-to-host and launch and synchronization time, CPU busy threads, resident and KV bytes, VRAM delta and GPU utilization, and the effective weight bandwidth per token. Nothing below was guessed.

The first profile proved the forward pass never touched the GPU: the `cuda` feature was off by default, `crate::kernels` exposed only `name`, `available` and `benchmark` so nothing in it could join a matmul, all four device timers read exactly zero, and Cascade's VRAM delta was zero. The 43 percent GPU utilization visible during that run belonged to other processes.

| Change | Decode | What the profile said next |
| --- | --- | --- |
| Baseline | 27.4 tokens/s | feed-forward 48.7%, output projection 32.2%, 8.13 of 12 threads busy, 19.5 GB/s |
| K-quant AVX2 kernels accumulate in one float vector with FMA instead of eight horizontal integer sums; per-group activation sums precomputed | 29.4 tokens/s | output projection 13.42 to 6.85 ms per token |
| q/k/v in one rayon region, gate/up in another | 30.4 tokens/s | busy threads 9.2 of 12, 23.5 GB/s |
| CUDA quantized GEMV, weights resident in VRAM | 49.6 tokens/s | 271 synchronizations per token, CPU idle at 1.1 busy threads |
| One activation upload and one synchronization per projection group | 53.6 tokens/s | 65 synchronizations per token, 1973 KB downloaded per token |
| Feed-forward fused on device: gate, up, silu-multiply and down without leaving VRAM | 56.6 tokens/s | 949 KB per token, feed-forward 8.03 to 5.45 ms |
| Pinned staging buffers, one per output slot | 63.5 tokens/s | 49 synchronizations per token, h2d 3.1 ms, d2h 8.5 ms |
| Q4_K kernel reads four weight bytes and four activations per lane per step | 71.3 tokens/s | feed-forward 5.7 to 4.2 ms per token |
| Residual stream resident on the device: norms, rope, KV append, attention and residual adds all run there | 157.7 tokens/s | 1 synchronization per token, h2d 0.055 ms, 226 launches per token |

At the last row a token costs 5.98 ms: 4.34 ms waiting for the device and copying 501 KB of logits back, 1.31 ms of host-side launch cost for 226 kernel launches, 0.19 ms sampling, 0.055 ms of uploads. The CPU is down to 0.91 busy threads because it now only samples and detokenizes. Model setup is 0.124 s to open and validate the file plus 0.366 s to resolve the graph and upload 833.7 MB to VRAM.

When the device stream is active the per-stage decode numbers are enqueue costs, not execution costs, because every launch is asynchronous and the single wait happens at the logits download. The report says so in its own notes rather than leaving the reader to assume otherwise.

## Batched prefill

When the device stream is active, the prompt goes through the GPU in batches of up to 32 tokens instead of one token at a time. Each quantized projection runs as a GEMM: every output row's lanes read a weight block once and apply it to all tokens in the batch, so the batch costs one pass over the weights rather than one pass per token. RMSNorm runs per row, RoPE takes one sine and cosine table per token, the KV cache takes the whole batch in one append, and attention is causal inside the batch, with each token attending to the cache up to its own position. The score buffer is capped at 64 MB, and a long context is split into several attention launches rather than allocating more. A layer is 16 launches for the whole batch when attention fits in one launch, and the batch ends with one synchronization.

Q4_K and Q6_K have GEMM kernels. On Volta and newer NVIDIA GPUs a batch of 16 or more tokens in those formats goes to the tensor cores instead (`cascade_quant_gemm_mma`): a block of 256 threads takes 64 rows and 64 tokens, decodes half a superblock of each row to fp16 in shared memory, and multiplies the tiles with WMMA 16x16x16 into fp32 accumulators. `CASCADE_CUDA_MMA=off` returns to the CUDA-core kernels. It has not been timed yet, because no NVIDIA GPU or nvcc was available where it was written. Other types run the existing per-token kernel once for each token inside the same call, so a model mixing types still batches correctly. `CASCADE_PREFILL_BATCH` sets the batch size between 1 and 64, and 1 restores token-at-a-time prefill.

### Anchors for recurrent models

Attention caches roll back by cutting rows. Recurrent state (RWKV, Mamba, DeepSeek V4's compressors and the other layers `Generic::recurrent` names) cannot step back, and used to start from the first token whenever a conversation was edited or a draft was rejected. As FreeToken does with its anchor checkpoints, `Generic` now copies that state at the start and end of every batch and every 256 decoded tokens (16 anchors, thinned where they crowd). `truncate` returns to the last anchor at or before the requested length; `position()` tells the caller where that is, and the service, the draft helper and draft verification feed the tokens after it again.

### Tuning for the machine

`cascade engine autotune <model>` spends up to a minute and a half on the chip the engine runs on, as Magnitude does when a model is downloaded. It runs a short benchmark in a fresh process for each candidate thread count (physical cores, logical cores, half), row split (`CASCADE_ROW_CHUNK`) and prompt batch (`CASCADE_PREFILL_BATCH`), and keeps a change only when it is at least 4 percent faster without costing the other side (prompt or decode) as much. None of these knobs changes which products are computed. The result is saved per processor in `autotune.json` in the data folder and used wherever the same environment variable is not set; `CASCADE_AUTOTUNE=off` ignores it.

### On the CPU

Without a device, the prompt goes through in batches of 128 tokens (`CASCADE_PREFILL_BATCH`, up to 512). K-quants on Arm decode each block once per batch (`dot_decoded_many`). Every product of Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 rows, one token or a batch, one row or a whole projection, goes through `legacy_tiles`, built the way llamafile's tinyBLAS works inside llama.cpp:

- A tile of rows and tokens (4 by 3 with AVX2, 4 by 4 on Arm) keeps one vector accumulator per pair across all blocks. Each block adds its integer products times weight scale times activation scale with one fused multiply-add, and each vector is summed once at the end instead of once per 32 values.
- With more tokens than a tile holds, each strip of four rows is decoded to signed bytes once (`decode_strip`) and every group of tokens sweeps over it.
- With AVX-512 VNNI (Intel since Ice Lake, AMD since Zen 4) the activations are packed once per projection, two tokens to a 512-bit register, and a tile covers 4 rows by 8 tokens. The weight bytes are shifted by 128 so `dpbusd` takes them, and its sums start from minus 128 times the activation groups, which gives exactly the signed products the AVX2 kernel forms.

Every pair takes the same steps whatever the tile and instruction set, so batched and one-token runs give the same logits bit for bit, which drafts verified in a batch rely on, and AVX-512 machines agree with AVX2 ones. The activation quantizer (`Activation::fill`) runs in AVX2 or NEON with the scalar rounding rule (half away from zero), about eight times faster than the scalar loop. Attention for a batch widens the cached keys and values once, then runs the rows in parallel (`attend_rows`). Both attention paths take their softmax exponentials from `simd::exp_shifted`, llama.cpp's `ggml_v_expf` polynomial in AVX2, NEON and a scalar twin built from the same fused operations, so every element gets the same value on every path. The KV store only takes as many rows at once as it can keep before packing its oldest ones (`batch_room`), so packing happens at the same positions either way.

On SmolLM2-135M Q4_K_M (mostly Q5_0), 300-token prompt, a 4-core Xeon (AVX-512 VNNI), 16-bit KV cache:

| Path | Prompt tokens/s | Decode tokens/s | Largest logit difference from one token at a time |
| --- | --- | --- | --- |
| One token at a time | 55 | 61 to 66 | |
| Legacy batch kernel, batch 32 | 81 | | 0.0 |
| Decode once per batch, batch 64 | 125 | | 0.0 |
| Batch 128 with parallel batch attention | 223 to 240 | 61 to 66 | 0.0 |
| Register tiles (one horizontal sum per pair) | 283 to 317 | 70 to 78 | 0.0 |
| Strips decoded once per batch | 352 | | 0.0 |
| AVX-512 VNNI tiles, activations packed once | 489 | | 0.0 |
| Vector activation quantizer | 500 to 610 | 86 to 92 | 0.0 |

With four threads this machine streams weights at about 10.5 GB/s, so decoding this 105 MB model cannot pass about 100 tokens/s; 86 to 92 is most of that. A first version of the legacy batch kernel summed in a different order from the one-token kernel and moved the logits by up to 0.9; scaling every one-token product by 1 + 1e-6 moved them as much, so that was the small model's sensitivity, and sharing one arithmetic removed it.

`cascade engine prefill-check <model> --prompt-tokens N` prefills the same prompt both ways in one process, then compares the logits of the next token and times both runs. On this machine:

| Prompt | Batched | One token at a time | Speedup | Cosine similarity | Largest logit difference | Same top-5 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 tokens | 662.7 to 675.3 tokens/s | 235.7 to 236.6 tokens/s | 2.80 to 2.86x | 0.99999999 | 0.0033 | yes |
| 256 tokens | 672.0 to 676.1 tokens/s | 228.9 to 230.2 tokens/s | 2.92 to 2.94x | 0.99999993 | 0.0031 | yes |
| 512 tokens | 640.2 to 642.2 tokens/s | 218.9 to 219.4 tokens/s | 2.92 to 2.93x | 0.99999991 | 0.0041 | yes |

The logit numbers repeated exactly across three runs. The remaining difference comes from summing floats in a different order.

`--trace` adds a per-operation breakdown. It synchronizes after every operation, so the total is slower than a normal run, but the shares are real device time. At 512 prompt tokens: up 19.6 percent, gate 19.5, down in the Q6_K layers 16.8, attention 12.7, down in the Q4_K layers 9.2, attention output 6.1, query 5.4, and every other operation under 2.2 percent each. The same down shape costs 0.295 ms per token in Q6_K against 0.163 ms in Q4_K. Attention is 2.6 percent at 64 tokens and 12.7 percent at 512, so its share grows with the prompt.

Batch size sweep at 512 prompt tokens: 8 gives 543.9 tokens/s, 16 gives 607.7, 32 gives 639.3, 48 gives 648.2 and 64 gives 647.6. Past 32 the gain is inside run-to-run spread, so 32 stays the default and keeps the batch buffers and the latency of one batch small.

End to end with `cascade engine profile --prompt-tokens 512 --tokens 64`: time to first token for the 528-token prompt went from 2.555 s to 0.827 s, and decode read 150.6 tokens/s batched against 149.5 one token at a time in the same session, so decode is unaffected. Perplexity is unchanged at 18.5723 on the reference text.

### Prefill on the CPU and in hybrid mode

The CPU forward pass batches the same way. For each output row it reads the quantized weight row once and runs the integer block dot product against every token's quantized activation, so the logits are bit-identical to token-at-a-time prefill: `prefill-check` reports a largest difference of exactly 0 at 3, 64 and 256 tokens. With `CASCADE_DISABLE_GPU=1`, alternating batch sizes over two rounds, prefill measured 39.5 and 39.0 tokens/s one token at a time against 50.8 and 53.2 batched at 64 tokens, and 38.8 and 38.9 against 49.6 and 49.9 at 256 tokens. That is 1.28 to 1.36x. The stage breakdown shows why the gain is smaller than on the GPU: the feed-forward is 70.3 percent of prefill one token at a time and still 70.8 percent batched. Batching only brought it from 4.82 s to 3.63 s, which says this laptop's CPU is limited by integer dot-product throughput here rather than by reading the weights.

When the model is only partly resident, each batched projection launches a GEMM over the resident rows on the GPU, computes the remaining rows on the CPU at the same time, and then synchronizes once for each group of independent projections. From `prefill-check` at 600 MB (79 percent resident): 186.4 against 72.2 tokens/s at 64 tokens and 142.7 against 71.7 at 256. At 400 MB (52 percent): 102.3 against 59.4 and 86.3 against 53.3.

The two hybrid paths do not produce identical logits: the largest difference is 0.15 to 0.40. That was traced rather than assumed. Every batched projection matched its token-at-a-time counterpart, the GPU rows to within 2e-6 and the CPU rows exactly. The divergence comes from the CPU rows quantizing their inputs to 8 bits: a 1e-6 change from the GPU's summation order moves some values across a rounding boundary, and that adds up over 16 layers to quantization-noise size. To check which path is closer to the truth, `prefill-check --dump` wrote the logits of every mode, and each was compared with the full-GPU logits, which never quantize activations:

| Prompt | Budget | KL from the f32 reference, batched | KL, one token at a time |
| --- | --- | --- | --- |
| 3 tokens | 600 MB | 0.00086 | 0.00172 |
| 3 tokens | 400 MB | 0.00536 | 0.00637 |
| 64 tokens | 600 MB | 0.000050 | 0.000072 |
| 64 tokens | 400 MB | 0.000198 | 0.000089 |
| 256 tokens | 600 MB | 0.00192 | 0.00476 |
| 256 tokens | 400 MB | 0.00338 | 0.00878 |

Batched hybrid prefill is closer to the reference in five of the six cases. For scale, pure CPU prefill sits at 0.00037 to 0.024 from the same reference.

Building this exposed a bug in the existing token-at-a-time GPU prefill. Prefill tokens do not download logits, so nothing synchronized the stream between them. The next token overwrote the pinned staging buffers while the previous token's copy could still be queued, and the device then read the wrong embedding. The damage depended on timing: the same check read cosine similarity 0.83, 0.82, 0.78 and 0.72 on consecutive runs. Perplexity never caught it because it downloads logits after every token, which synchronizes. The stream now synchronizes before staging new inputs whenever the previous token did not, which is what the one-token-at-a-time numbers above include. `tests/batch_kernels.rs` checks every batched kernel against the per-token kernel at the model's real shapes.

## Threading

The CPU side of the forward pass runs in one dedicated rayon pool instead of the global one, and the whole token enters that pool once rather than once per projection. A token issues about 112 parallel regions, so entering the pool per projection meant 112 hand-offs from the calling thread; now `Runtime::step` installs itself into the pool and every nested region already runs on a pool thread, which is detected with a thread-local flag rather than by asking rayon.

Row chunks are sized from the thread count instead of being fixed at 32: each projection aims for six tasks per thread, clamped to between 8 and 64 rows. Equal, large chunks are what hurts under load, because the slowest chunk holds the barrier, and on this hybrid part the P-cores and E-cores are not equally fast even when the machine is idle.

Pool threads are raised one priority class above normal on Windows. This is the difference between usable and unusable when something else is compiling or playing a game: at normal priority the decode threads lose their quantum to background work and busy threads collapse to under 1 of 12.

Measured with `cascade engine profile <model> --tokens 48 --prompt-tokens 32 --context 1024`, `CASCADE_DISABLE_GPU=1`, alternating configurations back to back in one binary. Background load is six CPU-bound processes:

| Configuration | Idle | Six background workers |
| --- | --- | --- |
| Dedicated pool, adaptive chunks, raised priority | 29.02, 24.26 tokens/s (9.13 busy threads) | 22.10, 19.26 tokens/s (6.77 busy threads) |
| Dedicated pool, adaptive chunks, normal priority | not measured separately | 1.08, 2.62 tokens/s (0.26 busy threads) |
| Global pool, fixed 32-row chunks (`CASCADE_ROW_CHUNK=32 CASCADE_POOL=global`) | 19.24, 19.12 tokens/s (6.63 busy threads) | 5.34, 3.97 tokens/s (1.64 busy threads) |

The device-stream path is not affected by CPU background load, which the same test confirms rather than assumes: with eight background workers decode measured 171.30 and 170.81 tokens/s against 174.04 and 173.72 with the priority boost off, both inside run-to-run spread. When every weight is resident the host only enqueues kernels and waits, so there is nothing for the background load to steal.

`CASCADE_THREADS` sets the thread count, `CASCADE_POOL=global` uses the global rayon pool, `CASCADE_ROW_CHUNK` pins a fixed chunk size, and `CASCADE_THREAD_PRIORITY=off` leaves the pool threads at normal priority. All four exist so the alternatives can be measured in the same binary, and the profile report prints which is in effect.

## Models larger than VRAM

When the weights do not fit, `plan` uploads the same fraction of every projection's rows and the forward pass splits each projection: the resident rows run on the device while the remaining rows run on the CPU concurrently, and only then is the stream waited on. Independent projections are grouped, so the three attention projections are one launch set, one CPU region and one synchronization, and gate and up are another. That cuts 113 synchronizations per token to 65.

Measured with `CASCADE_VRAM_BUDGET_MB` limiting the budget, alternating in one binary, `CASCADE_SPLIT_GROUPS=off` issuing each projection separately as before:

| Budget | Resident | Grouped | One projection at a time |
| --- | --- | --- | --- |
| 600 MB | 79% | 63.89, 60.55 tokens/s | 45.01, 47.89 tokens/s |
| 400 MB | 52% | 35.95, 35.79 tokens/s | 26.75, 27.81 tokens/s |
| 200 MB | 26% | 30.83 tokens/s | not measured |

CPU-only decode on the same machine in the same batch is 28 to 30 tokens/s, so a quarter of the model resident is already ahead of the CPU, and four fifths resident is roughly twice it. The ceiling is the non-resident fraction: the CPU has to read those bytes at CPU bandwidth every token, and streaming them over PCIe instead would cost more than computing them locally.

## GPU offload rules

Weights are uploaded verbatim in their GGUF block layout, so there is no repacking step and no second copy of the format to keep in sync. Each tensor is uploaded once, keyed by its mapped address, and only if its type has a kernel and it still fits the VRAM budget, which is free VRAM minus a 384 MB reserve. Anything that does not fit stays on the CPU, and the profile reports how many output rows ran on each side and which types were refused. On this machine 113 tensors totalling 833.7 MB are resident, including the KV cache, and no rows fall back.

The device stream is chosen once per model, and only when every block is eligible: no attention biases, no per-head query or key norms, and a dense feed-forward. A Qwen2 model with attention biases or a mixture-of-experts model therefore uses the mixed path, where projections go to the GPU and attention stays on the CPU, and both are visible in the profile. If residency cannot be established the engine falls back to the CPU for the whole session rather than half-committing, and it refuses to switch after the first token so a partially written device KV cache can never be read.

## Hardware coverage

`build.rs` asks the installed `nvcc --list-gpu-arch` what it supports, intersects that with the architectures Cascade targets, and emits one fat binary covering all of them plus PTX for the newest, so a card newer than the toolchain still runs through JIT. With CUDA 13.3 the built library contains, verified with `cuobjdump --list-elf`:

| Architecture | Hardware |
| --- | --- |
| sm_75 | T4, RTX 20 series |
| sm_80 | A100 |
| sm_86 | RTX 30 series, A10 |
| sm_87 | Jetson AGX Orin |
| sm_89 | RTX 4090, RTX 4050, L4 |
| sm_90 | H100, H200 |
| sm_100 | B200 |
| sm_110 | Jetson Thor |
| sm_120 | RTX 5090 |
| sm_121 | DGX Spark (GB10) |
| sm_121 PTX | anything newer, through driver JIT |

AMD is built from the same `cascade_kernels.cu`. The file opens with a compatibility block that maps the CUDA runtime calls onto HIP and swaps the warp shuffle for the width-32 HIP form, so the kernels are correct on both 32-wide RDNA and 64-wide CDNA wavefronts: the lane arithmetic only assumes that groups of 32 threads advance together, which holds for both. `cargo build --features rocm` compiles with `hipcc` for gfx906, gfx908, gfx90a, gfx942 (MI300), gfx1030, gfx1100, gfx1101 and gfx1102 (Radeon RX 6000/7000). `CASCADE_AMD_ARCH` pins one.

ARM gets NEON kernels using the `dotprod` instructions present on Apple Silicon and Jetson Orin, selected at runtime with `is_aarch64_feature_detected`, with the scalar integer path as the fallback. This is the path Apple Silicon uses, including M Pro, M Max and M Ultra. The `SDOT` instruction is issued through stable inline assembly because the `vdotq_s32` intrinsic is still unstable, which had kept every AArch64 build from compiling on stable Rust. The float helpers every model uses (dot products, the attention accumulate and half-to-single widening) also have NEON versions, which every AArch64 core has, so phones, Raspberry Pi 4 and 5, Snapdragon laptops and Apple Silicon no longer fall back to scalar loops there.

Kernel launch shape is chosen per device: the number of warps per block comes from the multiprocessor count and the row count, so a 132-multiprocessor H100 spreads a 512-row projection across more blocks than a 20-multiprocessor laptop part would. The VRAM reserve is one sixteenth of total memory clamped to between 256 MB and 2 GB, and a quarter of total memory on parts that report integrated memory, where VRAM is system RAM.

`CASCADE_CUDA_ARCH` overrides the architecture list with a single one. `CASCADE_DISABLE_GPU` forces the CPU path in the same binary, which is how the CPU row above was measured.

### What is verified and what is not

Only the RTX 4050 (sm_89) is present on this machine, so that is the only hardware where any of these numbers were produced. For everything else the honest claim is narrower: the kernels compile for the architecture and the code paths are selected by runtime detection, and nothing has been run on the device.

| Target | Status |
| --- | --- |
| RTX 4050 Laptop, sm_89 | measured, all numbers in this document |
| T4, A100, RTX 4090, RTX 5090, H100, B200, Jetson Orin, Jetson Thor, DGX Spark | compiled into the fat binary, verified with `cuobjdump`, never executed |
| MI300, Radeon RX | HIP source path written; `hipcc` is not installed here, so not even compiled |
| Apple Silicon, Jetson CPU side, Raspberry Pi, phones | builds for `aarch64-unknown-linux-gnu` on stable Rust; the quantization, SIMD, engine and streaming tests pass under `qemu-aarch64` (every half value widened bit-exactly); not timed on real ARM hardware |
| Apple Metal GPU, AMD and Intel GPUs | the wgpu backend below (Metal, Vulkan, DirectX 12); verified for correctness on a software Vulkan driver, not timed on real GPUs |
| x86-64 CPU | measured, AVX2 and FMA path; the scalar fallback is covered by the test suite |

CUDA kernel microbenchmarks on the same machine, measured with CUDA events:

| Kernel | Shape | Time | Derived rate |
| --- | --- | --- | --- |
| vector add | 16.7M elements | 1.203 ms | 167 GB/s |
| tiled GEMM, FP32 | 1024x1024x1024 | 1.985 ms | 1.08 TFLOP/s |

## Known performance gaps

Decode reads 799.6 MB of weights per token. At 5.98 ms per token the device is sustaining roughly 134 GB/s against a card that can do about 192 GB/s, so the quantized GEMV kernels are now at about 70 percent of the achievable rate. The ordered work list is:

1. Replay the token as a CUDA graph. 226 launches cost 1.31 to 1.66 ms of host time per token and the sequence is identical every step, but the host enqueues while the device is already executing, so the gain is bounded by the per-kernel cost on the device rather than by that host time. Fusing rope with the KV append, and the residual add with the projection that feeds it, removes 64 of the 226 launches without a graph and should be measured first.
2. Faster batched projection kernels. The trace shows batched GPU prefill is spent in gate and up (39 percent) and down (26 percent), and CPU prefill is limited by dot-product throughput. Batched prefill for mixture-of-experts models is also not implemented; they still prefill one token at a time.
3. Measure weight streaming (below) on a real model larger than RAM. It is implemented and tested for correctness, but this machine has not run a model that does not fit.
4. ROCm and Metal backends behind the same device interface the CUDA path uses.
5. Attention biases, per-head query and key norms, and mixture routing on the device, so Qwen and MoE models get the device stream instead of the mixed path.

## Drafted tokens

Decode on the GPU is limited by reading the weights once per token, so checking several tokens in one batched pass is cheaper per token than stepping them one at a time. The engine takes that route without a second model: `engine::draft` looks for the most recent earlier occurrence of the last four, three or two tokens and proposes the tokens that followed it. The model verifies `[next, draft...]` in one batched pass (`Runtime::verify`), every row is judged in order, and the cache is rolled back to the last accepted position (`Runtime::truncate`). The number of drafted tokens starts at `--draft` (default 4), grows by one after a fully accepted draft and halves after a draft whose first token is rejected.

The output does not change. Under greedy decoding a draft token is kept only when it is the argmax of its row. Under sampling a draft token `d` is kept with probability `p(d)` of the fully processed distribution (repeat penalty, temperature, top-k, top-p), and on rejection the replacement is drawn from that distribution with `d` removed, which yields exactly `p`. `tests/speculative.rs` checks this empirically over 200,000 draws per case, and it fails if the rejected token is left in the replacement distribution. The same file checks that every verified row is bit-identical to one-token steps on the real model and that a rolled-back cache replays identically.

Measured with `cascade run <model> "<prompt>" --tokens 96 --temperature 0 --repeat-penalty 1.0 --draft N --stats`, same machine and model as above, alternating runs in one binary:

| Build | Prompt | `--draft 0` | `--draft 4` | Accepted |
| --- | --- | --- | --- | --- |
| `--features cuda` | copy two Rust functions | 156.0, 157.3 tokens/s | 197.3, 198.5 tokens/s | 38 of 59 |
| `--features cuda` | short story, 128 tokens | 162.3, 163.3, 162.1 tokens/s | 159.0, 158.8, 158.5 tokens/s | 1 of 11 |
| CPU | copy two Rust functions | 17.5, 16.1, 17.1, 14.0, 15.7 tokens/s | 13.3, 14.2, 18.3, 13.3, 14.2 tokens/s | 38 of 59 |

The generated text was byte-identical with and without drafts in every run, on the GPU and on the CPU. When the text repeats earlier context, as in copying, editing or quoting, the GPU gains 26 percent; when nothing repeats, a draft is rarely found and the cost is about 2 percent. On the CPU a batch of two to five tokens is not cheaper per token than a single step, so drafting there was slower in four of five runs and is therefore only enabled when the whole model runs in the device stream. Verified logits are computed lazily on the host, one row at a time, so a rejected draft never pays for its output projection.

## Sampling cost

The sampler used to sort all 128,256 logits on every token before applying top-k. It now selects the top k with `select_nth_unstable_by` and sorts only those. With `--temperature 0.7 --seed 7 --tokens 128` on the short-story prompt, CUDA decode measured 120.8, 116.3 and 112.9 tokens/s before and 166.7, 167.7 and 167.0 after, which is the greedy rate: sampling no longer costs throughput.

## Tried and rejected

Vectorizing the Q6_K GEMV the way Q4_K is vectorized. A Q6_K block is 210 bytes, so four-byte loads need the upload to pad each block, which was implemented at 216 bytes per block with the kernel deriving the padded stride from the row stride. Perplexity was unchanged at 18.571 against 18.572, so the kernel was correct, and decode measured 154.14 and 153.63 tokens/s padded against 158.42 and 156.70 unpadded in the same binary. Resident weights grew from 795 MB to 804 MB, and that 1.1 percent of extra traffic is close to the 2.5 percent of throughput that was lost, which says the kernel was already bandwidth-bound rather than load-instruction-bound. Both the padding and the second kernel were removed instead of being kept behind a flag.

Decoding each row's quantized weights once into a per-thread float array and then walking the batch token by token, so that each token's activations are read sequentially. The GEMM kernels matched the per-token kernels and the logits were unchanged, but batched prefill fell from 603.9 to 166.6 tokens/s at 64 tokens and from 606.9 to 161.7 at 512, alternating the two binaries. A 512-float array for every thread is far slower memory than the handful of weights the original kernel keeps in registers while it loops over tokens, so the original kernel was kept.

## Benchmark rules

Every number in this document was produced by the command shown next to it on the hardware listed above. Theoretical peaks are labelled as such. No comparison against another runtime is recorded here, because no other runtime has been benchmarked on this machine under the same conditions.

## Vision: images and video

A vision-language model is two GGUF files: the language model and its vision projector (`mmproj`). Cascade runs the projector's ViT encoder natively: with a GPU present its linear layers run through the same resident GEMM kernels as the language model, 64 tokens per launch, while layer norms, activations and attention stay on the CPU thread pool. Without a GPU, or when a matrix type has no kernel or does not fit, that layer runs on the CPU. The projected image embeddings enter the language model through `Runtime::prefill_embeddings`, which uses the same batched CPU, hybrid and GPU prefill paths as text tokens.

```bash
cascade vision inspect mmproj.gguf
cascade vision encode mmproj.gguf photo.jpg clip.gif --frames 8
cascade run model.gguf "What is in this picture?" --mmproj mmproj.gguf --image photo.jpg
cascade run model.gguf "What happens here?" --mmproj mmproj.gguf --video clip.gif --frames 8
```

Supported projectors:

| Projector | Models | Encoder output | Prompt markers |
| --- | --- | --- | --- |
| `mlp` | LLaVA 1.5 style | all blocks but the last, class token dropped, linear + GELU + linear | none |
| `idefics3` | SmolVLM, SmolVLM2 | all blocks, pixel shuffle by `scale_factor`, one linear | `<fake_token_around_image><global-img>` ... `<fake_token_around_image>` |
| `internvl` | InternVL 2.5 / 3 with the 300M ViT | all blocks, class token dropped, pixel shuffle, LayerNorm + linear + GELU + linear | `<img>` ... `</img>` |

Any other projector type is refused by name.

How it works:

- The language model's architecture must also be supported (Llama, Qwen2, Qwen3). The projector's output width must equal the model's embedding width, or the run stops before encoding.
- FFN up/down tensors are identified by shape, not by name, because older conversions swapped the names.
- Float matrices (F32/F16/BF16) are decoded one linear layer at a time and dropped after use, so peak weight memory is one matrix, not the whole encoder. Quantized matrices use the same Q8 activation kernels as the language model.
- Frames of a video are encoded together, so each layer's weights are decoded once per group. Groups are sized to keep encoder activations under 512 MiB.

Video:

- Animated GIF, WebP and APNG are decoded in-process by pure-Rust decoders. Frames are sampled evenly across the whole animation, with real timestamps from the frame delays.
- A folder of frames is sampled by file name order.
- Container formats (mp4, mkv, webm, mov) are read by Cascade's own media framework (`rust-media-framework`): H.264, HEVC, VP8/VP9 and AV1 video and the common audio codecs decode in Rust, and no outside program runs.
- Consecutive frames whose 16x16 luma thumbnails differ by less than 1.5/255 on average are dropped before encoding, so a static shot costs one frame.
- Each frame is labeled with its position and timestamp in the prompt.

Measured on this machine (CPU build, `target/cpu-release`). The projector is synthetic, SigLIP-base shaped (768 wide, 12 heads, 12 blocks used, 224 px, 16 px patches, 196 tokens, F16 matrices, random weights), feeding Llama 3.2 1B Q4_K_M:

| Run | Result |
| --- | --- |
| encode 1 image | 1.12-1.16 s |
| encode 8 GIF frames in one group | 4.77 s (0.60 s per frame) |
| `cascade run` with 1 image (211 prompt positions) | prefill 44.2 tok/s, decode 26.2 tok/s |
| `cascade run` with 4 frames (855 prompt positions) | prefill 35.2 tok/s, decode 19.6 tok/s |

The same projector and inputs with the encoder's linear layers on the RTX 4050, alternating with the CPU build in the same session. The GPU times include opening the device and uploading the 190 MB of projector weights:

| Run | CPU build | `--features cuda` |
| --- | --- | --- |
| encode 1 image | 0.896, 0.935, 0.968 s | 0.443, 0.451, 0.438 s |
| encode 8 GIF frames | 7.927 s | 1.995 s |
| `cascade run` with 1 image, 24 tokens | encode 0.994 s, prefill 24.9 tok/s, decode 12.8 tok/s | encode 0.481 s, prefill 571.1 tok/s, decode 145.7 tok/s |

The CPU was slower in this session than in the table above (7.9 s against 4.8 s for the same eight frames), so compare the two columns with each other rather than with the earlier table. The embedding RMS printed by `cascade vision encode` was identical on both builds. `tests/vision.rs` runs every projector reference check through both `encode` and `encode_on_host`, and under `--features cuda` a deliberately corrupted device output fails those checks, which shows the device path is the one being tested.

What is verified:

- `tests/vision.rs` checks all three projectors against a separate plain double-precision implementation on random weights. Deliberately breaking pixel shuffle order or the attention scale makes those tests fail.
- The same file checks that prefilling embedding rows reproduces token prefill bit for bit on the real Llama 3.2 1B.

Not verified, stated plainly:

- No real vision-language checkpoint was available on this machine, so no answer quality or agreement with llama.cpp or transformers outputs has been measured. The generated text in the runs above is meaningless by construction.
- Where the references differ, Cascade follows transformers: the class token goes first, with position 0. llama.cpp appends it last.
- Image splitting into tiles (SmolVLM, InternVL dynamic resolution) is not implemented; every image or frame is one global view at the projector's `image_size`.
- LLaVA 1.6 any-resolution, Qwen2-VL (M-RoPE), Gemma 3, MiniCPM-V, and audio projectors are not implemented.
- Attention, layer norms and activations in the vision encoder still run on the CPU; only the linear layers use the GPU.


## Hugging Face models: safetensors and PyTorch

`cascade run`, the engine commands and the desktop open a Hugging Face model folder (or one `.safetensors` shard, a `model.safetensors.index.json`, a `pytorch_model.bin`, `.pt` or `.pth`) the same way they open a GGUF file. The folder needs the `config.json` and `tokenizer.json` that came with the weights; `tokenizer_config.json` adds the chat template and the special tokens.

Supported `model_type`s: `llama`, `mistral`, `mixtral`, `qwen2`, `qwen3` and `qwen3_moe`. Weights may be F32, F16 or BF16; FP8 and integer checkpoints are refused with a message rather than approximated.

Safetensors tensors are not copied: each shard is memory-mapped and the engine reads the tensors where they lie, including unaligned ones. Only tensors whose layout differs from the engine's are written once to a side file under the Cascade data folder (`converted/`, or `CASCADE_CONVERTED_DIR`), keyed by the source files' paths, sizes and times:

- Llama-family query and key rows, reordered from split halves to the interleaved rotary pairs (the same permutation the reference converter applies),
- experts, stacked into one tensor per layer and projection,
- Llama 3 rotary scaling, turned into `rope_freqs.weight` factors,
- everything from a PyTorch file, since those are pickled zips rather than flat tensors (read with Cascade's restricted unpickler; nothing is executed).

A dense Qwen2 or Qwen3 folder therefore opens with no side file at all.

Checked against `transformers` 5.18 on random tiny models of every supported type, feeding the same token ids: the largest logit difference over eight positions was 0.00011 (Llama, and Llama from a PyTorch `.bin`), 0.00015 (Qwen2 with biases), 0.00019 (Qwen3), 0.00014 (Qwen3-MoE), 0.0012 (Mixtral) and 0.0018 (Llama 3.1 rotary scaling). Set `CASCADE_HF_REFERENCE` to such a folder of models with a `reference.json` to repeat it (`tests/hf.rs`). `tokenizer.json` was checked token for token against the `tokenizers` library for Qwen2.5, Llama 3.2, TinyLlama and Mistral 7B v0.2 (`CASCADE_HF_TOKENIZERS`). One difference is known and shared with llama.cpp: SentencePiece tokenizers whose Metaspace adds the leading space only when the text does not already start with one get an extra space marker on text that begins with spaces.

`cascade engine convert <model or folder> <out.gguf> --store q8_0|q4_0|f16` writes any model the engine opens as one GGUF file and can quantize the large matrices on the way, which is how a BF16 checkpoint becomes small and fast for a low-end machine. Q4_0 keeps the embedding and output at Q8_0.

## Weight streaming for models that do not fit

When the weights are larger than the memory Cascade may use, the engine streams them in the spirit of [Colibri](https://github.com/JustVugg/colibri), which runs very large mixture-of-experts models on small machines by treating RAM and disk as one hierarchy. It is dynamic: the decision is re-made about once a second from free memory (85 percent of available RAM, or the share set in the resource settings), it switches on above that and off again below 85 percent of it, and while it is off every hook returns after one atomic load, so a model that fits keeps exactly the resident path and its speed. A model held whole in VRAM never streams. `CASCADE_STREAM=on|off` (or `stream` in the resource settings) overrides the decision.

For mixture-of-experts models:

- everything that every token needs (attention, norms, routers, shared tensors, the output) is kept resident and read in once,
- experts come in on demand: the experts a layer routes to are requested as whole byte ranges before they run, so the disk reads them in parallel instead of one page fault at a time,
- the next layer's experts are guessed by running its router on the current hidden state, and read one layer early,
- experts are kept in a least-recently-used set sized to the memory that is left, and the coldest are released (`madvise(DONTNEED)`; the map is read-only and file-backed, so a released page is read back from the file if it is needed again),
- how often each expert is chosen is counted, saved per model under the Cascade data folder (`usage/`, or `CASCADE_USAGE_DIR`), and the hottest are pinned the next time streaming starts, so repeated workloads get faster.

For dense models every layer is used for every token, which makes least-recently-used keep nothing. Instead the first layers that fit stay resident, the rest stream through a two-layer read-ahead window, and the layer just finished is released.

Streaming only moves pages; it never changes what is computed. `tests/stream.rs` runs a mixture-of-experts and a dense model with streaming forced on and off and requires bit-identical logits, and checks that hits, misses and look-ahead reads are counted. `cascade engine profile` reports the streamer's state (`stream`: active, budget, pinned layers and experts, hits, misses, look-ahead reads and hits, evictions and switches).

On Windows, where there is no `madvise`, a background thread reads one byte per page of each requested range instead, and nothing is released explicitly.

This mirrors the parts of Colibri that apply to Cascade's file formats; its own int4 expert format, multi-SSD striping and `O_DIRECT` reads are not reproduced.

## Compressed key/value cache

The attention cache is stored at 4 bits by default (8 or 16 in the resource settings, `CASCADE_KV_BITS` to compare them in one binary). This applies to every path: the Llama, Mistral, Qwen2, Qwen3 and Mixtral CPU path, the generic path for the other architectures, the wgpu GPU backend and the CUDA (and ROCm) device stream, one token at a time and in batched prefill. Heads whose size is not a multiple of 32, or larger than 256, keep the half-precision cache on the GPUs.

- The first 4 positions and the newest 128 or more stay in half precision; attention leans on them the most.
- Older rows are cut into groups of 32 values, each turned by a Walsh-Hadamard transform so a few loud channels do not set the scale, and stored as 4- or 8-bit steps above a per-group minimum.
- 4 bits take about 31 percent of the half-precision bytes, 8 bits about 56 percent.
- The CPU path reads each cached row once per key head and shares it with every query head of the group.
- On the GPU, a packed key group's dot product is taken with the turned query, and packed values are summed turned and turned back once per head, so nothing is unpacked into a full row. The half-precision window is a ring whose slots record the position that wrote them; after the cache is cut back to an earlier length, a slot written after the cut is not read and the packed row is used instead.

`tests/gpu.rs` (`the_compressed_gpu_cache_stays_close_to_half_precision`, software Vulkan) compares the last logits after 193 tokens of Llama 3.2 1B Q4_K_M with the half-precision cache: cosine 0.999999 at 8 bits and 0.999586 at 4 bits, and 0.999932 after cutting the cache back 40 tokens and continuing.

The CUDA kernels (`cascade_kv_append_packed`, `cascade_attention_packed` in `cuda/cascade_kernels.cu`) use the same layout and the same window tags as the wgpu shaders. They compile with CUDA 12.9 for sm_89, but no NVIDIA GPU was available when they were written, so they have not been run: `tests/batch_kernels.rs` (`compressed_cache_attention_stays_close_to_half_precision`) checks them against the half-precision kernels, including after a cut, on a machine that has one.

On the CPU path, `cascade engine perplexity` on 3,133 tokens of this repository's README and engine notes (Llama 3.2 1B Q4_K_M, context 2048, 4-core Xeon, alternating `CASCADE_KV_BITS` in one binary): 36.56 at 16 bits, 36.51 at 8 and 36.72 at 4, at 9.38, 9.00 and 8.85 tokens/s. 4 bits cost 0.4 percent in perplexity and about 6 percent in speed there, for a cache under a third of the size.

## GPU backend for AMD, Intel and Apple GPUs (wgpu)

Built with `--features gpu` (the desktop app turns it on by default), the engine runs on any GPU that has Vulkan, Metal or DirectX 12 through [wgpu](https://wgpu.rs): AMD Radeon and Instinct, Intel Arc and integrated graphics, Apple Silicon (M1 to M4, through Metal), and NVIDIA through Vulkan when Cascade is not built with CUDA. CUDA stays first when it is present.

Each weight is uploaded once in its GGUF block format and decoded in the shader (F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K), so VRAM use equals the file size. Tensors larger than the device's largest binding are split by rows. The whole token runs on the device: RMS norms, projections (with attention biases for Qwen2 and per-head norms for Qwen3), rotary positions from the CPU's own sine and cosine table, the key/value cache (compressed, see below), attention, the SiLU feed-forward, the residual adds and the output. It is recorded as one command buffer per token with a single read-back of the logits. Prompt tokens are submitted back to back without waiting.

It is used for dense Llama-family, Qwen2 and Qwen3 models whose formats all have kernels; mixture-of-experts and the architectures handled by the generic path stay on the CPU (with streaming when they do not fit). `CASCADE_GPU=off` or turning the GPU off in the resource settings keeps the CPU path. Software adapters are skipped unless `CASCADE_GPU_ALLOW_CPU=1`.

### Dense models larger than VRAM: VRAM, RAM and SSD

A dense model that does not fit is split into three tiers instead of falling back to the CPU entirely:

- **VRAM:** the first layers, as many as fit, run on the GPU in the same command buffer as before; the read-back is the hidden state after the last of them instead of the logits.
- **RAM:** the CPU takes that hidden state and runs the remaining layers and the output.
- **SSD:** the streamer releases the host pages of the layers the GPU holds and plans RAM for the rest only. When those still do not fit, it pins as many leading host layers as the budget holds (counted per layer, so offloaded ones cost nothing) and reads the others ahead from the SSD while the current one computes.

The layer count comes from the VRAM budget (the app's VRAM setting or `CASCADE_VRAM_BUDGET_MB`): each layer's weights plus its key/value cache, with the output layer counted when every layer fits. Without a budget the backend tries all layers, then 75, 50, 30 and 15 percent after an out-of-memory error. `CASCADE_GPU_LAYERS` fixes the count. On CUDA, where weights are split by rows, the rows held on the device are released from RAM the same way, and the stream report gives `device_layers` and `device_bytes`.

Verified on llvmpipe with half the layers on the GPU and the CPU streaming the rest: the tiny F16 Llama matches the CPU exactly (cosine 1.000000), and Qwen2.5 0.5B Q8_0 picks the same next token as the CPU at all ten positions, with cosine 0.993 (the same 8-bit activation difference as above).

Verified on the software Vulkan driver (llvmpipe), since this machine has no GPU (`tests/gpu.rs`):

- every kernel against the CPU's float dot product on Llama 3.2 1B Q4_K_M, including the 128,256-row Q6_K output split across buffers: largest difference 0.000006,
- the full model converted to F16, where both sides use float activations: largest logit difference 0.005 over ten positions,
- the Q4_K_M model itself: cosine similarity 0.998 against the CPU, whose 8-bit activation rounding is the difference (the GPU, like the CUDA path, keeps activations in float),
- tiny Llama, Qwen2 (biases) and Qwen3 (per-head norms) models in F32: largest difference 0.000002; Q8_0 and Q4_0: 0.006.

Speed has not been measured on real GPU hardware. The kernels read weights byte by byte and use one workgroup per output row; they are written for correctness first, and the CUDA path remains the faster one on NVIDIA.

## Phones and tablets: Apple A/M, Snapdragon, Tensor, Dimensity, Exynos

`cascade engine chip` prints what the engine found. It reports:

- the chip;
- its core clusters (prime, performance, efficiency);
- the instruction-set extensions (`neon`, `fp16`, `dotprod`, `i8mm`, `bf16`, `sve`, `sve2`);
- the neural accelerator;
- the NNAPI devices.

`src/hardware/soc.rs` identifies the chip from different sources per platform:

- **Apple:** `sysctl` (`machdep.cpu.brand_string`, `hw.machine`). It also maps iPhone and iPad model identifiers to A14–A19 and M1–M5.
- **Android:** `getprop ro.soc.model` and `ro.board.platform`. These name the Snapdragon (SM8x50, 8 Elite), Tensor (G1–G5), Dimensity and Exynos chips.
- **Linux:** `/proc/cpuinfo` and the device tree.

The optimizations, in order of what each one buys:

- **Performance cores only.** On a chip with efficiency cores, the compute pool uses the performance and prime cores and pins its threads to them: CPU affinity on Linux and Android, user-interactive QoS on Apple. Every matrix product is split evenly across threads, so one efficiency core would make all the others wait. Chips with identical cores and an explicit `CASCADE_THREADS` behave as before.
- **NEON dot-product kernels.** The quantized integer kernels were already in `quant.rs` and run on every AArch64 phone.
- **GPU.** On iPhone and iPad, Metal runs through the wgpu backend (`--features gpu`). On Android, Vulkan (Adreno, Mali, Xclipse) runs through the same backend.
- **NPU/TPU (Android).** `src/engine/npu.rs` opens `libneuralnetworks.so` at run time. NNAPI reaches the Hexagon NPU, the Tensor TPU, the MediaTek APU and the Samsung NPU through the vendor drivers. With `CASCADE_NPU=1`, batched projections (prefill, drafted-token checks) run there:
  - Each weight matrix becomes one compiled fully-connected model, in half precision with a fixed batch.
  - It is compiled for the accelerator device only, so nothing quietly falls back to NNAPI's CPU driver.
  - Each compiled matrix is checked once against the CPU kernels. A matrix that disagrees, does not compile, or does not fit `CASCADE_NPU_BUDGET` (default 1.5 GB of half-precision copies) stays on the CPU.
  - Single-token decode stays on the CPU, where it is memory bound.

What is not done, and why:

- **Apple Neural Engine.** It is reachable only through Core ML models, not through a matrix API, so Apple devices use Metal.
- **Qualcomm QNN and MediaTek NeuroPilot.** Their SDKs are proprietary. NNAPI is the route into those NPUs here.
- **No phone was available.** Nothing in this section was run on a real phone or tablet, so the NNAPI path and the core pinning are unmeasured on hardware. What was checked:
  - The library type-checks for `aarch64-linux-android` and `aarch64-apple-ios`, with and without the GPU backend (`scripts/mobile/check.sh`).
  - The chip and cluster tests pass on AArch64 under QEMU (`-cpu max` reports `neon fp16 dotprod i8mm bf16 sve sve2`).
- **No i8mm kernels.** i8mm (`smmla`) pays off in matrix-matrix products, but the CPU kernels here are matrix-vector, so they still use `sdot`.

## Intel and AMD processors

The x86 path uses AVX2 and FMA, which every Intel processor since Haswell and every AMD processor since Zen has, with F16C for half precision. On this 4-core Xeon decode reads 800 MB per token at about 10 GB/s, which is the memory bandwidth the virtual machine gets, so decode is bound by memory rather than arithmetic. Two attempts at more arithmetic speed were measured and not kept: AVX-512 VNNI byte dot products (`vpdpbusd`) in place of the AVX2 pair, and unpacking each k-quant row once per prefill batch; neither changed decode or prefill beyond run-to-run noise. Speculative decoding with prompt-lookup drafts was also tried on the CPU and made decode slower because the drafts were rarely accepted. For large models on small machines the levers that do work are fewer bytes per token (`engine convert --store q4_0`, or a smaller quantization) and weight streaming.

## Ideas from Strata, for every model family

Strata runs one large Qwen mixture-of-experts model on a consumer PC. The parts of it that are not tied to that model are built into the engine for every architecture it runs:

- **Helper model (speculative decoding).** A smaller model of the same family guesses the next few tokens and the large model checks them in one batched pass, so the answer is unchanged and usually comes faster (`src/engine/draft.rs`, `Helper`). The pairing is found by name and checked by vocabulary, with no list of families: Qwen3 0.6B drafts for Qwen3 32B, Llama 3.2 1B for Llama 3.1 70B, Gemma, Mistral, DeepSeek and the rest the same way. Chats pick the smallest installed model of the family that is at most a quarter of the main model's size (Settings → Helper model, `engine.helper`); `cascade run --helper <gguf>` and `cascade engine bench --helper <gguf>` name one directly. Without a helper, guesses still come from repeated text where the batched check is cheap.
- **Hot experts in fast memory.** The weight streamer already learns which experts each layer keeps choosing, keeps those resident and leaves the rest on disk, for any mixture-of-experts model (`src/engine/stream.rs`).
- **Expert pruning (Strata's Coder variant).** `cascade engine prune-experts big.gguf small.gguf --keep 0.5 --calibrate code.txt` keeps the experts a workload uses and writes the model again with fewer of them (`src/engine/prune.rs`). It cuts every tensor laid out along the expert dimension (routers and their biases and scales, expert weights, biases and scales) and leaves shared experts alone, so it works for Qwen, DeepSeek, Mixtral, GPT-OSS, GLM, Llama 4, Granite and every other MoE layout the engine reads. Without `--calibrate` it uses the usage learned from earlier answers.
- **Compatible endpoints.** The local API answers `/v1/chat/completions`, Anthropic's `/v1/messages` (set `ANTHROPIC_BASE_URL` for Claude Code; the key may come in `x-api-key`) and OpenAI's `/v1/responses` (Codex), with any installed model.
- **Chunked prefill and thinking levels** were already general: long prompts are read in batches and reasoning effort maps to each model's own thinking style.
