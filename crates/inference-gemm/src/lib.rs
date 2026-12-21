//! Matrix multiplication and the device it runs on, for training and the media models.

pub(crate) use inference_engine::engine;

pub mod device;
pub mod gemm;
