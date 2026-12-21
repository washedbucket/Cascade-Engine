//! Timing the kernels of a backend.

use super::{KernelBackend, KernelKind};
use anyhow::Result;

#[derive(Debug, Clone)]
pub struct KernelProfile {
    pub backend: String,
    pub vector_add_ms: Option<f64>,
    pub gemm_ms: Option<f64>,
    pub rmsnorm_ms: Option<f64>,
    pub rope_ms: Option<f64>,
}

pub fn profile(backend: &dyn KernelBackend) -> Result<KernelProfile> {
    let mut out = KernelProfile {
        backend: backend.name().to_string(),
        vector_add_ms: None,
        gemm_ms: None,
        rmsnorm_ms: None,
        rope_ms: None,
    };
    for kind in [KernelKind::VectorAdd, KernelKind::GemmF32, KernelKind::RmsNorm, KernelKind::RoPe] {
        let value = backend.benchmark(kind);
        match (kind, value) {
            (KernelKind::VectorAdd, Ok(v)) => out.vector_add_ms = Some(v.milliseconds),
            (KernelKind::GemmF32, Ok(v)) => out.gemm_ms = Some(v.milliseconds),
            (KernelKind::RmsNorm, Ok(v)) => out.rmsnorm_ms = Some(v.milliseconds),
            (KernelKind::RoPe, Ok(v)) => out.rope_ms = Some(v.milliseconds),
            (_, Err(_)) => {}
        }
    }
    Ok(out)
}
