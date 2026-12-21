# Cascade Backend Roadmap

The runtime layer is structured so native GPU kernels can be added without changing the CLI or agent runtime.

Priority order

1. CPU SIMD backend with architecture detection and packed-weight reuse.
2. CUDA backend with fused attention and GEMM dispatch.
3. Paged KV device allocator backed by the runtime block manager.
4. Pinned host staging and asynchronous H2D/D2H transfer.
5. CUDA graph capture for stable decode shapes.
6. Speculative decoding with a bounded draft budget.
7. FlashAttention or FlashInfer-style kernel adapters where their measured result is positive.
8. Quantized matmul dispatch for supported weight formats.
9. Optional ROCm and Metal backends using the same execution interface.

The engine must reject a backend optimization when its measured latency, memory use, or correctness is worse than the current backend on the target workload.
