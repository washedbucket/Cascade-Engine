# Supported model architectures

The engine reads a model's architecture from its GGUF file (`general.architecture`) or from the `model_type` in a
Hugging Face `config.json`. This page lists every architecture name it accepts, which path runs it, and which
hardware backends can take it. The list in code is `SUPPORTED` in `src/engine/recipe.rs`. A mod can add more by
mapping a new name onto one of these layouts.

## How a model runs

| Path | Architectures | CPU | NVIDIA (CUDA) / AMD (ROCm) | Vulkan, Metal, DirectX 12 (wgpu) | Android NPU (NNAPI) |
| --- | --- | --- | --- | --- | --- |
| Native | `llama`, `qwen2`, `qwen3`, `qwen3moe`, and every other architecture whose recipe fits it (see below: today `gemma`, `gemma2`, `gemma3`, `ernie4_5`, `mistral3`, `internlm2`, `xverse`, `exaone`, `maincoder`, and Llama or Qwen files with sliding windows or an attention scale) | Yes | Plain Llama and Qwen layouts: the whole token on the device. Models with attention biases, per-head norms, experts or Gemma's layout: projections on the device, attention on the CPU. | Dense models: the whole token on the device, or the first layers when the model is larger than the GPU. Also in the browser through WebGPU. | Batched projections (prefill, draft checks) when `CASCADE_NPU=1` |
| Generic | every other name below | Yes | Projections on the device (quantized GEMV and, for prompts, GEMM), the rest on the CPU | Projections on the device, the rest on the CPU | No |

The native path is the fast one: the whole token runs as one program. The generic path builds the forward pass from a
per-architecture recipe (`src/engine/recipe.rs`, run by `src/engine/generic.rs`), so new layouts need a recipe entry,
not new code. Both paths share tokenizers, chat templates, sampling, drafting, the compressed attention cache and
weight streaming.

Every architecture has a GPU fast path. Recipes that fit the native path join it; the rest keep their own graph and
send its matrix products, where nearly all of their time goes, to the GPU through `src/engine/accel.rs`: a CUDA or
ROCm device when the build has one (with the native path's planner placing dense weights first and experts in the
room left), else any GPU wgpu reaches. Weights that do not fit stay on the CPU, row for row. `CASCADE_GENERIC_GPU=off`
keeps the generic path on the CPU.

Architectures join the native path through `Variant` (`src/engine/model.rs`), filled from their recipe: embeddings
scaled by the root of the width, GELU or SiLU, norms after attention and after the feed-forward, attention and final
softcaps, sliding-window layers with their own rotary base, and rotation in halves or in adjacent pairs. A recipe is
admitted only when every other field holds its neutral value and every tensor in the file is one the native graph
binds, so nothing a model needs can be skipped; a recipe with nothing Gemma-like runs as a plain Llama or Qwen layout.
A file the variant cannot describe (changed by a profile, missing a post norm, a fused projection) stays on the
generic path, as does every file with `CASCADE_NATIVE_FAST=off` and Gemma files with `CASCADE_GEMMA_FAST=off`. On
Gemma 3 1B (Q4_K_M) the fast path matches the generic graph (lowest logit cosine 0.9987, perplexity 23.82 against
23.99) and runs about 10% faster on the CPU; `tests/gemma.rs` checks it and the GPU.

Mistral, Mixtral, Vicuna, CodeLlama, TinyLlama, DeepSeek-R1 distills on Llama and most other Llama fine-tunes are
stored as `llama` and run on the native path.

## Every architecture name

How the list was checked: `scripts/arch_fixtures.sh` builds llama.cpp's `test-llama-archs`, saves a random tiny model
for each architecture and records llama.cpp's logits. `tests/architectures.rs` runs each model token by token and
compares, with llama.cpp's own threshold. 127 of 128 fixtures pass; the exception (`refact-moe`) is a fixture
llama.cpp itself does not run. Rows marked "limits" have notes at the end of this page.

### Dense decoder transformers

| GGUF name | Model family |
| --- | --- |
| `llama` | Llama 1, 2, 3, 3.1, 3.2, 3.3; Mistral 7B and Nemo; most Llama-based fine-tunes |
| `mistral3` | Mistral Small 3 and later |
| `qwen` | Qwen 1 |
| `qwen2` | Qwen 2 and 2.5 (also Coder and Math), DeepSeek-R1 distills on Qwen |
| `qwen3` | Qwen 3 |
| `qwen35` | Qwen 3.5 |
| `gemma`, `gemma2`, `gemma3`, `gemma4` | Gemma 1 to 4 |
| `gemma3n` | Gemma 3n E2B and E4B (AltUp streams, Laurel, per-layer inputs, shared caches) |
| `phi2`, `phi3` | Phi-2; Phi-3, 3.5 and 4 |
| `granite`, `granite_swa` | IBM Granite 3 (and its sliding-window variant) |
| `olmo`, `olmo2` | OLMo 1 and 2 |
| `smollm3` | SmolLM3 |
| `exaone`, `exaone4` | EXAONE 3 and 4 |
| `command-r`, `cohere2` | Command R; Command R7B and Command A |
| `starcoder`, `starcoder2` | StarCoder 1 and 2 |
| `stablelm` | StableLM |
| `glm4`, `chatglm` | GLM-4; ChatGLM |
| `deepseek` | DeepSeek LLM and Coder (first generation) |
| `internlm2` | InternLM 2 |
| `minicpm`, `minicpm3` | MiniCPM; MiniCPM3 (latent attention) |
| `ernie4_5` | ERNIE 4.5 |
| `seed_oss` | Seed-OSS |
| `arcee` | Arcee AFM |
| `xverse` | XVERSE |
| `orion` | Orion |
| `nemotron` | Nemotron |
| `codeshell` | CodeShell |
| `plamo`, `plamo3` | PLaMo 1 and 3 |
| `openelm` | OpenELM |
| `falcon` | Falcon |
| `gptneox` | GPT-NeoX and Pythia |
| `gpt2` | GPT-2 |
| `bloom` | BLOOM |
| `mpt` | MPT |
| `jais`, `jais2` | Jais |
| `refact` | Refact |
| `baichuan` | Baichuan |
| `hrm_text` | HRM |
| `mimo2` | MiMo-V2 |
| `muse-glimmer`, `laguna`, `spark2_5`, `talkie` | Recent llama.cpp architectures of these names |
| `qwen2vl`, `qwen3vl` | Qwen2-VL and Qwen3-VL language models (images through a vision projector, below) |
| `cascade` | Cascade Mini, the built-in trainable model (`harness/docs/CASCADE_MINI.md`) |
| `maincoder` | Maincoder |
| `pangu-embed` | openPangu Embedded |
| `pockettts` | PocketTTS's language model |
| `bitnet` | BitNet b1.58 |
| `apertus` | Apertus (xIELU feed-forward) |
| `deci` | Llama-3.1 Nemotron 51B and Ultra 253B (layers without attention or feed-forward) |
| `hunyuan_vl`, `hunyuan-dense` | Hunyuan VL and Hunyuan Dense language models |
| `plm` | PLM (latent attention, ReLU² feed-forward) |
| `paddleocr` | PaddleOCR-VL's language model |
| `chameleon` | Chameleon (text generation; image tokens suppressed) |
| `cogvlm` | CogVLM's language model (text tokens) |
| `nanbeige` | Nanbeige (looped layers) |

### Mixture of experts

| GGUF name | Model family |
| --- | --- |
| `qwen2moe`, `qwen3moe`, `qwen35moe`, `qwen3vlmoe` | Qwen 1.5/2 MoE; Qwen 3 MoE (30B-A3B, 235B-A22B, Coder); Qwen 3.5 MoE; Qwen3-VL MoE |
| `llama4` | Llama 4 |
| `deepseek2`, `deepseek32` | DeepSeek V2, V2.5, V3, V3.1, V3.2 and R1 (latent attention; V3.2's lightning indexer runs) |
| `glm-dsa` | GLM-5, 5.1 and 5.2 (latent attention with the lightning indexer, shared indexer layers on 5.2) |
| `deepseek4` | DeepSeek V4 (compressed attention, lightning indexer, hash-routed experts, Sinkhorn hyper-connections) |
| `openai-moe`, `gpt-oss` | gpt-oss |
| `glm4moe` | GLM-4.5 and 4.6 |
| `granitemoe` | Granite 3 MoE |
| `olmoe` | OLMoE |
| `ernie4_5-moe` | ERNIE 4.5 MoE |
| `cohere2moe` | Cohere MoE |
| `dbrx` | DBRX |
| `phimoe` | Phi-3.5 MoE |
| `arctic` | Snowflake Arctic |
| `grok` | Grok |
| `bailingmoe`, `bailingmoe2`, `bailingmoe3` | Ling 1, 2 and 3 |
| `smallthinker` | SmallThinker |
| `dots1`, `dots3note` | dots.llm1; dots3 |
| `kimi-k3` | Kimi K3 |
| `lfm2moe` | LFM2 MoE |
| `nemotron_h_moe` | Nemotron-H MoE |
| `minimax-m2` | MiniMax-M2 |
| `exaone-moe` | EXAONE MoE |
| `flint` | Flint |
| `hunyuan-moe` | Hunyuan-A13B |
| `mistral4` | Mistral 4 (DeepSeek V2's latent attention) |
| `deepseek2ocr` | DeepSeek-OCR's decoder |
| `maple` | Maple |
| `kolibri1` | Kolibri |
| `afmoe` | Arcee AFMoE (Trinity) |

### Recurrent and hybrid (state-space, linear and lightning attention)

| GGUF name | Model family |
| --- | --- |
| `mamba`, `mamba2` | Mamba 1 and 2 |
| `rwkv6`, `rwkv7` | RWKV 6 (Finch) and RWKV 7 (Goose) |
| `rwkv6qwen2`, `arwkv7` | RWKV6-Qwen2 (QRWKV) and ARWKV7 hybrids |
| `jamba` | Jamba |
| `falcon-h1` | Falcon-H1 |
| `granitehybrid` | Granite 4 hybrid |
| `nemotron_h` | Nemotron-H |
| `lfm2` | LFM2 |
| `lfm3` | LFM3 (short convolutions and gated sliding attention) |
| `plamo2` | PLaMo 2 |
| `qwen3next` | Qwen3-Next (gated delta net) |
| `qwen4exp` | Qwen4-exp (gated delta net, low-rank hyper-connections, n-gram embeddings; limits) |
| `kimi-linear` | Kimi Linear |
| `minimax-01`, `minimax-m3` | MiniMax-01 (lightning attention) and MiniMax-M3 |
| `hy_v4` | Hunyuan V4 (limits) |
| `glm5-next` | GLM-5-Next (KDA with latent attention and hyper-connections; limits) |

### Diffusion language models

| GGUF name | Model family |
| --- | --- |
| `dream` | Dream |
| `llada`, `llada-moe` | LLaDA and LLaDA-MoE |
| `rnd1` | RND1 |

These generate text with llama.cpp's diffusion sampler (`src/engine/diffusion.rs`): the answer starts as mask
tokens, every step runs the whole sequence, and the masked positions the model is surest of are filled in (Dream
style: a timestep schedule over logits shifted by one; LLaDA style: blocks of 32 left to right).

## Hugging Face checkpoints

Safetensors folders and PyTorch files open directly for these `model_type`s: `llama`, `mistral`, `mixtral`, `qwen2`,
`qwen3`, `qwen3_moe`. Weights may be F32, F16 or BF16. Other families: convert to GGUF first (with llama.cpp's
converter, or `cascade engine convert` for the types above).

## Weight formats

| Where | Formats |
| --- | --- |
| CPU | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 |
| CUDA / ROCm | F32, F16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K (hand-tuned), plus BF16, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 (per-group kernels); the IQ1/IQ2/IQ3 types run on the CPU |
| wgpu (Vulkan, Metal, DirectX 12, OpenGL ES) and WebGPU (browser) | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 (a model with another type stays on the CPU) |
| TPU (PJRT) and NPU (NNAPI) | every type above: weights are dequantized once to bfloat16 or float16 on upload |

On the CPU, a format with more than one kernel (table lookups, its own SIMD kernel, the decode-once integer kernel)
has them timed on a synthetic row the first time it is used, and the fastest one that agrees with the plain kernel is
kept (`quant::kernel_for`). `CASCADE_KERNEL=table|native|integer|scalar` forces one, `CASCADE_KERNEL_TUNE=off`
keeps the fixed order, and `cascade engine bench` lists the choices under `kernels`.

The CPU's 8-bit integer kernel takes the IQ types and TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0 and Q2_0 (each decodes
exactly to bytes with one scale per 16 values); the K-quants and legacy types have their own SIMD kernels. FP8
safetensors (E4M3 and E5M2, with `weight_scale_inv` blocks or one `weight_scale`) open as BF16. `cascade engine
quantize --type` writes MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 and the IQ1/IQ2/IQ3 grid types besides the llama.cpp mixes. The CUDA kernels were not
compiled here (no nvcc); they were checked with clang in CUDA mode. The wgpu kernels match the CPU to 1e-5 on every
type (`tests/gpu.rs`, run on a software Vulkan driver).

Measured on this repository's 4-core Xeon VM (shared, so about 10% run to run), Llama 3.2 1B re-quantized from its
Q4_K_M file, perplexity on 1,336 tokens of an English design document, `cascade engine bench --prompt-tokens 128
--tokens 64`:

| File | Size | Perplexity | Prefill | Decode |
| --- | --- | --- | --- | --- |
| Q4_K_M (source) | 808 MB | 17.61 | 45.8 tokens/s | 14.6 tokens/s |
| NVFP4 | 771 MB | 19.97 | 15.9 tokens/s | 10.2 tokens/s (4.6 before the table kernel) |
| MXFP4 | 741 MB | 19.74 | 16.6 tokens/s | 8.8 tokens/s (4.6 before the table kernel) |

The FP4 files carry a second round of quantization error (from Q4_K_M, not from the original weights), and their
prefill has no batched SIMD kernel yet, unlike Q4_K.

## Vision projectors

| Projector | Models |
| --- | --- |
| `mlp` | LLaVA 1.5 style |
| `idefics3` | SmolVLM, SmolVLM2 |
| `internvl` | InternVL 2.5 and 3 with the 300M ViT |

Video frames are encoded by the same projectors; `src/vision/watch.rs` turns long videos into storyboards for models
that only see pictures.

## Image, video and sound models

These run in the harness (`harness/src/imagegen`, `harness/src/audiogen`), on top of the engine's tensors and
tokenizers:

- Pictures: Stable Diffusion 1.x and 2.x (and their Turbo and LCM distills), SDXL (and Turbo), SD 3 and 3.5,
  FLUX.1 dev and schnell, Z-Image Turbo and Base (prompt read with Qwen3 through this engine).
- Picture tools: Euler, Euler ancestral, Heun, DPM2, DPM++ 2M, DPM++ 2S ancestral and LCM samplers; LoRAs
  (`--lora`); TAESD decoders (`--taesd`); ESRGAN upscaling (`cascade image upscale`).
- Video: Wan 2.1 and 2.2; LTX-2 and LTX-2.3 (video with sound).
- Sound: Orpheus speech and voice cloning with the SNAC codec, MusicGen, Hybrid Transformer Demucs (stems), and
  speech to text with Whisper (tiny to large-v3 and fine-tunes in its layout such as CrisperWhisper;
  `cascade audio transcribe`).

## Not yet supported

llama.cpp names this engine does not open yet (checked against llama.cpp's architecture list of November 2026):
`mistral-large4`, `step35`, `mellum`, `hy-v3`, `granite-switch`, `deepseek41`, `muse-spark`, `grovemoe`,
`k2-horizon`, `beam`, `limite`, `clef`, `sensenova-u1`, `vllm-decision2`, `gptj`; the encoders and embedding models
(`bert`, `modern-bert`, `nomic-bert`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`,
`gemma-embedding`, `gemma-embedding2`, `llama-embed`, `t5`, `t5encoder`); and the draft heads (`eagle3`, `dflash`,
`gemma4-assistant`) and audio decoders (`wavtokenizer-dec`) that only work beside another model.

## Limits

- The sparse attention indexers of GLM-5-Next, Qwen4-exp and Hunyuan V4 are not run, so their attention is dense.
  That is exact while the context fits what the indexer would keep, and an approximation beyond it. The DSA indexer
  of DeepSeek V3.2 and GLM-5 runs (each query keeps its top `attention.indexer.top_k` keys), as does DeepSeek V4's.
- Qwen4-exp agrees with llama.cpp to about 4e-5 instead of about 1e-7.
- The generic path runs on the CPU only.
