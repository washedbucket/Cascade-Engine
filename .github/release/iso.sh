#!/usr/bin/env bash
# A bootable Linux ISO that starts one program: the runner's kernel, a busybox initramfs with the program and the
# libraries it links, and GRUB. Needs grub-pc-bin, grub-efi-amd64-bin, xorriso, mtools, busybox-static.
#   iso.sh <built program> <out.iso> [arguments the program starts with]
set -euo pipefail
program="$1" out="$2"
shift 2
name="$(basename "$program")"
work="$(mktemp -d)"
root="$work/root"
mkdir -p "$root"/{bin,proc,sys,dev,tmp,root,etc} "$work/iso/boot/grub"
cp /bin/busybox "$root/bin/busybox"
cp "$program" "$root/bin/$name"
ldd "$program" | grep -o '/[^ ]*' | while read -r library; do install -D "$library" "$root$library"; done
cat > "$root/init" <<EOF
#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev
mount -t cgroup2 none /sys/fs/cgroup
ip link set lo up
udhcpc -i eth0 -n -q || true
export HOME=/root
/bin/$name $* || true
exec setsid cttyhack sh
EOF
chmod +x "$root/init"
(cd "$root" && find . | cpio -o -H newc --quiet | gzip -9) > "$work/iso/boot/initramfs.gz"
sudo cp "/boot/vmlinuz-$(uname -r)" "$work/iso/boot/vmlinuz"
cat > "$work/iso/boot/grub/grub.cfg" <<EOF
set timeout=3
menuentry "$name" {
  linux /boot/vmlinuz console=tty0
  initrd /boot/initramfs.gz
}
EOF
grub-mkrescue -o "$out" "$work/iso"
