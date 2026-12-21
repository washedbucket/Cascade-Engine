#!/bin/sh
# Builds llama.cpp's random-architecture fixtures with reference logits for tests/architectures.rs.
#
#   scripts/arch_fixtures.sh <work dir> [arch regex]
#
# Clones llama.cpp (at the commit the engine was last checked against unless LLAMA_CPP_REF is set), patches
# test-llama-archs to write each model's logits for twelve tokens next to it and to keep FP8/NVFP4 tensor scales
# neutral (graphs apply different subsets of them), builds it for the CPU, saves every architecture and rewrites
# the tokenizer so Cascade opens them. Then:
#
#   CASCADE_ARCH_FIXTURES=<work dir>/fixtures cargo test --release --test architectures -- --nocapture
set -e
WORK=$(realpath -m "${1:?usage: arch_fixtures.sh <work dir> [arch regex]}")
HERE=$(cd "$(dirname "$0")" && pwd)
REF=${LLAMA_CPP_REF:-d89651a7b205c03c4a0b13cd0646d400dc929f79}
mkdir -p "$WORK"
if [ ! -d "$WORK/llama.cpp" ]; then
    git clone https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
    git -C "$WORK/llama.cpp" checkout -q "$REF"
    git -C "$WORK/llama.cpp" apply "$HERE/arch_fixtures/test-llama-archs.patch"
fi
cd "$WORK/llama.cpp"
cmake -B build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build --target test-llama-archs -j "$(nproc)"
rm -rf "$WORK/raw" && mkdir -p "$WORK/raw"
if [ -n "$2" ]; then ./build/bin/test-llama-archs -a "$2" -o "$WORK/raw"; else ./build/bin/test-llama-archs -o "$WORK/raw"; fi
PYTHONPATH="$WORK/llama.cpp/gguf-py" python3 "$HERE/arch_fixtures/retok.py" "$WORK/raw" "$WORK/fixtures"
rm -rf "$WORK/raw"
