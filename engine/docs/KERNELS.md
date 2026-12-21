# Cascade Native Kernel Backend

Cascade has a native Rust kernel abstraction with a CPU fallback and an optional CUDA backend.

CUDA is enabled with:

```text
cargo build --release --features cuda
```

The CUDA build invokes `nvcc` through the Rust build script. The default target is `sm_70`. Override it for the local GPU when needed:

```text
CASCADE_CUDA_ARCH=sm_120 cargo build --release --features cuda
```

The backend contains:

```text
vector add
RMSNorm
RoPE
FP32 tiled GEMM
Q4_0 GEMV
```

The Rust CUDA backend keeps a non-blocking CUDA stream and reuses device allocations. Host to device and device to host transfers are asynchronous on that stream and synchronization happens only at the public operation boundary.

The Q4_0 GEMV layout matches the common 32-value block representation used by local LLM runtimes: one FP16 scale per block and 16 bytes of packed 4-bit values per 32 input values.

Use:

```text
cascade engine kernel device
cascade engine kernel benchmark
cascade engine kernel benchmark --kind vector-add
cascade engine kernel benchmark --kind gemm
```

Benchmark output is device-local and must be recorded together with GPU model, driver, architecture, tensor shape and build flags before comparing runtimes.
