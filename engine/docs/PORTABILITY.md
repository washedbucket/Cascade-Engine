# Portability: uncommon processors, GPUs and systems

The engine follows a few habits of NetBSD, whose motto is "of course it runs NetBSD".

## Machine-independent code and machine-dependent extras (MI/MD)

Everything is portable Rust. The hand-written SIMD kernels are optional extras: AVX2 and AVX-512 VNNI on x86_64,
NEON and the dot-product extension on aarch64, and SIMD128 on WebAssembly. They are chosen at run time in
`src/engine/machdep.rs`, and every one of them has a portable Rust twin that any other processor uses. That covers
RISC-V, POWER, s390x, LoongArch, MIPS, SPARC, 32-bit ARM and i686.

`CASCADE_CPU=generic` turns every SIMD kernel off, like booting NetBSD's GENERIC kernel. This lets the path an
uncommon processor takes be run and tested on any machine. On Llama 3.2 1B Q4_K_M over 673 tokens, the three kernel
families agree within 1%:

| Kernels | Perplexity |
| --- | --- |
| AVX-512 VNNI | 12.66 |
| AVX2 | 12.67 |
| Portable | 12.56 |

## Autoconfiguration messages

`cascade engine devices` prints what the engine found and what each part attached to, in the style of NetBSD's
dmesg (`--json` gives the same as data). It shows:

- The processor: architecture, word size, byte order, system and threads.
- The processor features the kernels use.
- The kernel family that was picked.
- Every GPU adapter of every compiled-in graphics backend, with why it is or is not used.

## Byte order

GGUF files are little-endian. Every multi-byte field is read with `from_le_bytes`, NetBSD's `le32toh`, and no
tensor bytes are reinterpreted in place. So big-endian machines read models correctly. The test that proves it
loads the real model and checks its perplexity on s390x under qemu: `tests/portable.rs`.

## GPUs without Vulkan

The wgpu backend is built with Vulkan, Metal, DirectX 12 and OpenGL ES. The adapter is chosen like this:

1. wgpu's high-performance pick is taken if the engine can use it.
2. Otherwise the next adapter that has compute shaders and binds the six storage buffers the attention shaders need.
   This is often an OpenGL ES 3.1 driver on BSDs and on older or embedded GPUs.
3. Software renderers are used only with `CASCADE_GPU_ALLOW_CPU=1`.

When no GPU qualifies, the CPU path runs.

## Building every port from one machine

`inference-engine/tools/ports.sh` is the engine's `build.sh`. It runs `cargo check` for each target. With `--run`, it
also runs the tests under qemu for every target whose cross linker is installed, and it runs the portable kernels
on the host.

Results on this repository:

| Target | Result |
| --- | --- |
| x86_64 Linux (glibc and musl), Windows, aarch64 Android and macOS | builds |
| aarch64 Linux | builds; the unit, kernel and SIMD tests pass under qemu, and the model test passes on the NEON kernels (perplexity 101.62) |
| i686, armv7 (32-bit ARM), riscv64, powerpc64le, loongarch64, sparc64 Linux | builds |
| s390x Linux (big-endian) | builds; the engine's unit tests pass under qemu, and the model scores the same perplexity as x86_64's portable kernels to the last digit (103.4921) |
| NetBSD, FreeBSD, illumos (x86_64) | builds |

OpenBSD, DragonFly BSD and MIPS are Rust tier-3 targets with no prebuilt standard library. They need
`cargo +nightly build -Z build-std`. The engine itself needs nothing extra for them.

The media framework's AV1 decoder and encoder are its own plain Rust and build on every target.
