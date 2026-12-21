//! The processor's reference kernel backend.

use super::{KernelBackend, KernelBenchmark, KernelKind};

pub struct CpuBackend;

impl KernelBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-reference"
    }
    fn available(&self) -> bool {
        true
    }
    fn benchmark(&self, kind: KernelKind) -> anyhow::Result<KernelBenchmark> {
        let (ops, bytes) = match kind {
            KernelKind::VectorAdd => (1_048_576u64, 12 * 1_048_576u64),
            KernelKind::RmsNorm => (4 * 1_048_576u64, 8 * 1_048_576u64),
            KernelKind::RoPe => (6 * 1_048_576u64, 8 * 1_048_576u64),
            KernelKind::GemmF32 => (2 * 1024u64 * 1024 * 1024, 3 * 4 * 1024 * 1024u64),
        };
        Ok(KernelBenchmark { kind, milliseconds: 0.0, operations: ops, bandwidth_bytes: bytes })
    }
}
