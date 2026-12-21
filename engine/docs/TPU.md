# Google TPUs (Kaggle, Colab, Cloud TPU)

The engine uses TPUs through the PJRT C API. PyTorch/XLA and JAX use the same plugin interface: `libtpu.so` exports
`GetPjrtApi`, and the engine opens it at run time. Python is not involved while the model runs.

## On Kaggle

1. Choose a TPU accelerator for the notebook (TPU VM v3-8 or v5e-8). Its image already has `libtpu`, installed with
   JAX or PyTorch/XLA. If it is missing, run `pip install libtpu`.
2. Download the Linux x86_64 `cascade` release and a GGUF model.
3. Run:

```
!./cascade engine tpu                                   # which plugin, which TPU
!CASCADE_TPU=1 ./cascade engine run model.gguf --prompt "..."
```

Only one process can hold the TPU. Stop JAX or PyTorch/XLA in the notebook first: restart the kernel, or do not
import them.

## What runs where

Batched projections go to the TPU: prompt prefill and checking drafted tokens.

- Each weight matrix is dequantized once to bfloat16 and kept in TPU memory.
- Each shape gets one StableHLO program. It multiplies activations converted to bfloat16 by the weights, and adds up
  in f32 on the matrix units.
- Matrices with the same shape share the compiled program.

Before a matrix is used, one run on a random input is compared with the CPU kernels. If they disagree, that matrix
stays on the CPU.

Decoding one token at a time stays on the CPU. A TPU VM's host has dozens of cores, and a single matrix-vector product
costs less there than a trip to the TPU and back.

## Settings

| Variable | Meaning |
| --- | --- |
| `CASCADE_TPU=1` | Turns the TPU path on. |
| `CASCADE_PJRT_PLUGIN` | Path to the plugin. Without it, the engine tries `TPU_LIBRARY_PATH`, then the `libtpu` Python package, then `/usr/local/lib`, `/usr/lib` and `/lib`. |
| `CASCADE_TPU_BUDGET` | Bytes of bfloat16 weights to keep on the TPU. The default, 12 GiB, fits a 16 GiB v3 or v5e core. |

## How it was checked

No TPU was available, so this path has not run on one.

What was checked:

- The C structure layouts and the function-table positions were taken from `pjrt_c_api.h` (API 0.117) by compiling
  it with gcc. The unit tests check every size against those numbers.
- The StableHLO program and the hand-encoded compile options were compiled with JAX's CPU compiler (jax 0.10.2). The
  results matched the reference within 2e-6.
- `CASCADE_PJRT_PLUGIN=/path/to/libtpu.so cargo test -p inference-engine tpu` loads a real plugin. It checks that the
  plugin loads and that opening a client either succeeds or fails with the plugin's own message. This was not run
  here: the sandbox does not allow loading a downloaded binary.
