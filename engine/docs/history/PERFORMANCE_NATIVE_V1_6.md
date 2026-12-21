# Cascade Native Performance v1.6

## Runtime

Cascade uses a unified token budget with decode-priority scheduling, bounded chunked prefill, per-step request admission, reusable schedule buffers, and conservative KV watermarking.

## Memory

Model weights are memory-mapped. Paged KV allocation is block-based. KV append validates required free blocks before mutation. Prefix and byte caches use lazy heaps with bounded heap compaction. Hybrid residency keeps VRAM and RAM headroom instead of filling either pool to the edge.

## I/O

Model discovery uses bounded directory traversal without the recursive walker dependency. Model downloads use the shared HTTP connection pool, managed network policy, no redirects, SHA-256 verification, and resumable range requests when a server provides a valid `Content-Range`.

## CPU startup

CPU parallelism is read from `available_parallelism()` instead of forcing a full CPU refresh through sysinfo. GPU discovery remains cached.

## Network

The HTTP client is shared by model and provider traffic. DNS safety checks are cached briefly to reduce repeated resolver work while private, loopback, link-local, and unspecified destinations remain blocked.

## Build

The normal release profile stays portable. `release-fast` uses fat LTO, one codegen unit, symbol stripping, and can be built with the provided native build scripts using `-C target-cpu=native`.

## Reference designs

Cascade's scheduler and memory plan is informed by current vLLM unified scheduling, chunked prefill, prefix caching, and KV watermarking; TensorRT-LLM paged KV reuse and KV memory budgeting; and llama.cpp continuous batching, flash attention, mmap, CPU priority, and speculative decoding capabilities. These are design references, not copied implementations.
