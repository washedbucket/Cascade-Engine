# Benchmarks

Compared with: llama.cpp.

Measured on Windows 11, 12 threads, 32 GB RAM, RTX 4050, with other programs running. Lower is better.

Model: qwen2.5-0.5b, Q4_K_M GGUF, 414 token prompt, 128 generated tokens. Tokens per second, higher is better.

| case | ours | llama.cpp |
|---|---|---|
| CPU, generate | 37 | 54 |
| CPU, read the prompt | 102 | 115 |
| CUDA, generate | 201 | 359 |
| CUDA, read the prompt | 4127 | 18704 |
| Vulkan, generate | 80 | 314 |
| Vulkan, read the prompt | 2202 | 13673 |
