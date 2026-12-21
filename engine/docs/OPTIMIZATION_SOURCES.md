# Cascade Optimization Sources

Cascade incorporates measured, model-agnostic patterns from established inference runtimes.

vLLM currently emphasizes PagedAttention, continuous batching, chunked prefill, prefix caching, GPU graph execution, optimized attention/GEMM kernels, speculative decoding, and disaggregated execution. Cascade adopts the scheduling and memory-management concepts that fit a local-first runtime: unified token budgets, chunked prefill, bounded prefix caching, decode-aware priority, and KV headroom. It does not assume server-scale concurrency for a single-user local session. 

TensorRT-LLM documents paged KV reuse for requests with shared prefixes. Cascade uses a reusable paged KV pool and a block-aligned prefix cache so released storage can be returned to a free list rather than reallocating a whole cache.

MLC LLM exposes local, interactive, and server engine modes with different concurrency and KV-cache targets. Cascade follows the same high-level idea because it avoids forcing users to tune low-level knobs for common workloads.

llama.cpp is used as a reference for lightweight local inference, memory mapping, quantized model execution, and a low-overhead single-process path. Backend-specific kernels remain behind Cascade's backend interface until they can be measured on the target machine.

Optimization policy

Every future optimization should record baseline latency, tokens per second, peak RAM, peak VRAM, allocation count, and correctness status. An optimization is disabled when it adds overhead or complexity without a measured win on the relevant workload.
