# Cascade Engine Performance Audit

Cascade uses several proven inference-engine patterns while keeping the runtime model-agnostic.

vLLM patterns adopted: unified token budgeting, continuous-style scheduling, chunked prefill, priority-aware admission, KV headroom watermarking, and prefix caching. These reduce prefill monopolization, protect decode latency, and avoid KV thrashing. The runtime planner exposes these as bounded policies instead of hard-coded global limits.

TensorRT-LLM pattern adopted: reusable paged KV blocks and prefix-oriented cache reuse. Cascade keeps blocks in a reusable pool so session release returns storage to the free list instead of reallocating the whole cache.

MLC LLM pattern adopted: explicit local, interactive, and server execution modes. Cascade changes concurrency, KV capacity targets, and batching policy from the mode rather than making the user tune low-level flags.

llama.cpp-inspired principles retained: mmap-oriented model loading, low-overhead single-user execution, quantization-aware backend abstraction, and avoiding heavyweight orchestration for local interactive workloads.

Performance rules

1. Do not allocate inside token scheduling hot paths unless admission requires it.
2. Reuse KV blocks instead of resizing whole caches.
3. Prefer chunked prefill when long prompts compete with decode work.
4. Reserve KV headroom to avoid eviction and repeated preemption.
5. Keep prefix cache bounded and reuse model+mode scoped prefixes only.
6. Reuse HTTP clients and keep network I/O out of inference hot paths.
7. Detect static hardware once per process and refresh only on explicit inspection.
8. Select conservative memory budgets before maximizing occupancy.
9. Treat GPU-specific kernel features as capabilities until a backend reports support.
10. Benchmark every new optimization against single-user latency, throughput, peak RAM, peak VRAM, and allocation count.
