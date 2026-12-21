# Cascade Native Engine v1.5 Performance Design

Cascade v1.5 focuses on reducing memory pressure, avoiding unnecessary hot-path work, and keeping interactive latency stable under mixed workloads.

Core scheduling

The scheduler uses one token budget per engine step. Decode receives priority over long prefill work, while prefill is chunked to a bounded token count. This follows the current vLLM design where chunked prefill balances compute-bound prefill against memory-bound decode work and prioritizes decode latency.

KV management

The engine has a reusable paged KV block pool. Request release returns blocks to a free list and new requests reuse those blocks. The prefix cache is bounded and uses lazy heap eviction instead of a full linear scan. Prefix matching is block-aligned so a longer request can reuse completed prefix blocks.

Memory planning

Model residency uses conservative free-memory budgets instead of filling VRAM or RAM to the reported maximum. Local, interactive, and server profiles change token budgets, concurrency targets, cache size, and speculative eligibility without requiring the user to tune raw engine knobs.

I/O and networking

Hardware probing is cached for process lifetime and can be refreshed explicitly. Network requests reuse a process-wide connection pool, disable redirects, cap response size, and remain subject to Cascade's domain policy. Model files use memory mapping where appropriate, while metadata parsing avoids loading full model payloads.

Future native hot paths

The backend boundary is ready for CPU SIMD, fused GPU attention/GEMM, asynchronous pinned-memory transfer, CUDA graph capture, quantized kernels, and speculative decoding. These features are treated as capabilities until a concrete backend proves the optimization on real hardware.
