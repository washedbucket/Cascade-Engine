//! Sound models: Whisper, MusicGen, Orpheus with SNAC, Demucs.

pub(crate) use inference_engine::{engine, torchfile};
pub(crate) use inference_ops as imagegen;
pub(crate) mod train {
    pub use inference_gemm::{device, gemm};
}

pub mod demucs;
pub mod musicgen;
pub mod nn;
pub mod orpheus;
pub mod snac;
pub mod whisper;
