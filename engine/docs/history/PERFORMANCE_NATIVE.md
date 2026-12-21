# Native Performance

Cascade avoids per-pop sorting in the priority queue by using a binary heap. Pinned cache entries are protected while byte pressure evicts the least recently touched unpinned entry. Session discovery uses a compact summary index after the first rebuild.

Model metadata inspection avoids reading full SafeTensors files. Read-only model mapping uses memory mapping so the operating system can page cold data instead of copying it into Cascade-managed heap memory.

The residency planner leaves explicit headroom in VRAM and available RAM and falls back to streaming when the model cannot fit in either tier. The design is compatible with bandwidth-adaptive CPU-GPU execution, double-buffer staging, hot expert caching, layer-ahead prefetch and elastic memory reallocation. These policies should remain benchmark-gated before becoming aggressive defaults.

Real GPU throughput is not reported without a CUDA-capable machine.


## Network fast path

Managed network requests use a process-wide reusable client instead of constructing a client per request. Connection pooling, bounded idle lifetime, per-host idle limits, TCP keepalive, and HTTP/2 adaptive flow control reduce repeated setup overhead. Policy-controlled generic GET requests do not follow redirects, which removes an extra request decision path and avoids connecting to an unvalidated redirect target. API providers use a separate reusable client with the same connection reuse strategy.

## Config fast path

Mode instructions are loaded once when the mode settings screen opens. Normal chat turns resolve the effective instruction set through one config read and a map lookup; built-in instructions remain the fallback.
