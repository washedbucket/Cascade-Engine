//! The Cascade inference engine. It reads GGUF files and Hugging Face checkpoints, tokenizes with the vocabulary in the
//! file, runs the forward pass and samples tokens, on the CPU (AVX2, NEON), on NVIDIA and AMD GPUs (CUDA, ROCm), on
//! any Vulkan, Metal or DirectX 12 GPU (wgpu) and on Android neural accelerators (NNAPI).
//!
//! - [`engine`]: model files, tokenizers, chat templates, the forward passes, sampling, drafting, the compressed
//!   attention cache, weight streaming and the chat service the apps call.
//! - [`kernels`]: the CUDA/ROCm device layer and kernel benchmarks.
//! - [`hardware`]: what the computer has (CPU features, core clusters, memory, GPUs, phone chips).
//! - [`vision`]: vision projectors (image and video encoders) for vision-language models.
//! - [`torchfile`]: a restricted reader for PyTorch checkpoint files; nothing in them is executed.
//!
//! `docs/` in this folder explains each part in depth.
#![allow(clippy::type_complexity)]

pub mod engine;
pub use inference_hardware::hardware;
pub use inference_kernels::kernels;
#[cfg(feature = "native")]
pub mod torchfile;
pub mod vision;
