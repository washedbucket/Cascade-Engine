#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
: "${CASCADE_CUDA_ARCH:=sm_89}"
export CASCADE_CUDA_ARCH
if [ -z "${CUDA_PATH:-}" ] && [ -d /usr/local/cuda ]; then CUDA_PATH=/usr/local/cuda; export CUDA_PATH; fi
if [ -n "${CUDA_PATH:-}" ]; then PATH="$CUDA_PATH/bin:$PATH"; export PATH; fi
command -v nvcc >/dev/null || { echo "nvcc not found; install the CUDA Toolkit" >&2; exit 1; }
cargo build --release --features cuda
./target/release/cascade engine kernel device
./target/release/cascade engine kernel benchmark --kind vector-add
./target/release/cascade engine kernel benchmark --kind gemm
