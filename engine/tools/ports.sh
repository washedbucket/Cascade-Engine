#!/bin/sh
# Builds the engine for every processor and system it supports from this one machine, like NetBSD's build.sh does for
# its ports: `cargo check` for each target, and with --run, the tests of the targets whose cross linker and qemu are
# installed (s390x is the big-endian one, so its run catches byte-order mistakes).
#
#   inference-engine/tools/ports.sh            check every port
#   inference-engine/tools/ports.sh --run      also run the tests under qemu where possible
#   PORTS="s390x-unknown-linux-gnu" inference-engine/tools/ports.sh --run
set -u
cd "$(dirname "$0")/../.." || exit 1

PORTS=${PORTS:-"x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu armv7-unknown-linux-gnueabihf i686-unknown-linux-gnu
riscv64gc-unknown-linux-gnu powerpc64le-unknown-linux-gnu s390x-unknown-linux-gnu loongarch64-unknown-linux-gnu
sparc64-unknown-linux-gnu x86_64-unknown-linux-musl x86_64-unknown-netbsd x86_64-unknown-freebsd x86_64-unknown-illumos
x86_64-pc-windows-gnu aarch64-apple-darwin aarch64-linux-android"}
RUN=0
[ "${1:-}" = "--run" ] && RUN=1
failed=""

for target in $PORTS; do
    rustup target add "$target" >/dev/null 2>&1
    if cargo check -q -p inference-engine --target "$target" 2>/dev/null; then
        echo "$target: builds"
    else
        echo "$target: FAILED (cargo check -p inference-engine --target $target shows why)"
        failed="$failed $target"
        continue
    fi
    [ "$RUN" = 1 ] || continue
    # The cross compiler and qemu name some processors differently from Rust.
    gcc_arch=${target%%-*}
    case "$gcc_arch" in riscv64gc) gcc_arch=riscv64 ;; armv7) gcc_arch=arm ;; esac
    qemu_arch=$gcc_arch
    case "$gcc_arch" in powerpc64le) qemu_arch=ppc64le ;; i686) qemu_arch=i386 ;; esac
    case "$target" in *gnueabihf) abi=gnueabihf ;; *) abi=gnu ;; esac
    linker="$gcc_arch-linux-$abi-gcc"
    case "$target" in *-linux-gnu*) ;; *) continue ;; esac
    if [ "$target" = "x86_64-unknown-linux-gnu" ]; then
        CASCADE_CPU=generic cargo test -q -p inference-engine --lib --test portable >/dev/null 2>&1 && echo "$target: generic kernels pass" || { echo "$target: generic kernels FAIL"; failed="$failed $target-generic"; }
        continue
    fi
    if ! command -v "$linker" >/dev/null || ! command -v "qemu-$qemu_arch" >/dev/null; then
        echo "$target: not run (needs $linker and qemu-$qemu_arch)"
        continue
    fi
    upper=$(echo "$target" | tr 'a-z-' 'A-Z_')
    if env "CARGO_TARGET_${upper}_LINKER=$linker" "CARGO_TARGET_${upper}_RUNNER=qemu-$qemu_arch -L /usr/$gcc_arch-linux-$abi" \
        cargo test -q -p inference-engine --lib --test portable --target "$target" >/dev/null 2>&1; then
        echo "$target: tests pass under qemu"
    else
        echo "$target: tests FAIL under qemu"
        failed="$failed $target-run"
    fi
done

[ -z "$failed" ] || { echo "failed:$failed"; exit 1; }
