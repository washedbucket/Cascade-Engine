//! Weights, tensor operations and the T5 text encoder shared by the picture, video and sound models.

pub(crate) use inference_engine::{engine, vision};
pub(crate) mod train {
    pub use inference_gemm::{device, gemm};
}

pub mod ops;
pub mod progress;
pub mod store;
pub mod t5;

pub use progress::{Noise, Silent, Watch};
