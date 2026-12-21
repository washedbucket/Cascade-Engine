#!/bin/sh
# Type-checks the library for phones and tablets: Android (NNAPI, Vulkan) and iOS/iPadOS (Metal),
# with and without the GPU backend, from any Linux machine with clang and llvm-mc.
#   rustup target add aarch64-linux-android aarch64-apple-ios
set -e
here=$(cd "$(dirname "$0")" && pwd)
export PATH="$here:$PATH" IPHONEOS_DEPLOYMENT_TARGET=14.0
export CC_aarch64_apple_ios="$here/nullcc" AR_aarch64_apple_ios=llvm-ar
export CC_aarch64_linux_android="$here/nullcc" AR_aarch64_linux_android=llvm-ar
cd "$here/../.."
for target in aarch64-linux-android aarch64-apple-ios; do
  for features in "" "--features gpu"; do
    echo "== $target $features"
    cargo check --lib --no-default-features $features --target $target
  done
done
