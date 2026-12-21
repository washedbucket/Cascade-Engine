//! Kernel backends: the processor and CUDA, and which one to prefer.

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum KernelKind {
    VectorAdd,
    RmsNorm,
    RoPe,
    GemmF32,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct KernelBenchmark {
    pub kind: KernelKind,
    pub milliseconds: f64,
    pub operations: u64,
    pub bandwidth_bytes: u64,
}

pub trait KernelBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn available(&self) -> bool;
    fn benchmark(&self, kind: KernelKind) -> anyhow::Result<KernelBenchmark>;
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub mod cuda;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn preferred_backend() -> Box<dyn KernelBackend> {
    Box::new(cuda::CudaBackend::new())
}

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub fn preferred_backend() -> Box<dyn KernelBackend> {
    Box::new(cpu::CpuBackend)
}

pub mod benchmark;
pub mod cpu;
