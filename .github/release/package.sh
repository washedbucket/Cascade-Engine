#!/usr/bin/env bash
# Packages one built command-line program into out/ in the formats of the system this runs on.
#   package.sh <program> <version> <msi upgrade code> <cargo release folder>
set -euo pipefail
bin="$1" version="${2%%-*}" upgrade="$3" release="$4"
license="$PWD/LICENSE.md"
mkdir -p out pkg

case "$(uname -s)" in
  Linux)
    arch="$(uname -m)"
    case "$arch" in x86_64) deb=amd64 ;; aarch64) deb=arm64 ;; *) deb="$arch" ;; esac
    tar -czf "out/$bin-$version-linux-$arch.tar.gz" -C "$release" "$bin" -C "$(dirname "$license")" LICENSE.md

    # deb, rpm and the Arch package.
    cat > pkg/nfpm.yaml <<EOF
name: $bin
arch: $deb
version: $version
maintainer: washedbucket
description: $bin
license: see /usr/share/doc/$bin/LICENSE.md
contents:
  - { src: $release/$bin, dst: /usr/bin/$bin }
  - { src: $license, dst: /usr/share/doc/$bin/LICENSE.md }
EOF
    for format in deb rpm archlinux; do nfpm package -f pkg/nfpm.yaml -p "$format" -t out/; done

    # AppImage.
    app="pkg/$bin.AppDir"
    mkdir -p "$app"
    cp "$release/$bin" "$app/$bin"
    printf '#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/%s" "$@"\n' "$bin" > "$app/AppRun"
    chmod +x "$app/AppRun"
    printf '[Desktop Entry]\nType=Application\nName=%s\nExec=%s\nIcon=%s\nTerminal=true\nCategories=Development;\n' "$bin" "$bin" "$bin" > "$app/$bin.desktop"
    printf '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><rect width="256" height="256" rx="48" fill="#141414"/></svg>' > "$app/$bin.svg"
    ARCH="$arch" appimagetool --appimage-extract-and-run "$app" "out/$bin-$version-$arch.AppImage"

    # Flatpak, as a single-file bundle.
    id="io.github.washedbucket.$(echo "$bin" | tr -- - _)"
    cat > pkg/flatpak.json <<EOF
{ "app-id": "$id", "runtime": "org.freedesktop.Platform", "runtime-version": "25.08", "sdk": "org.freedesktop.Sdk",
  "command": "$bin", "finish-args": ["--share=network", "--filesystem=host"],
  "modules": [{ "name": "$bin", "buildsystem": "simple", "build-commands": ["install -Dm755 $bin /app/bin/$bin"],
    "sources": [{ "type": "file", "path": "../$release/$bin" }] }] }
EOF
    flatpak-builder --user --force-clean --install-deps-from=flathub --repo=pkg/repo pkg/build pkg/flatpak.json
    flatpak build-bundle pkg/repo "out/$bin-$version-$arch.flatpak" "$id"
    ;;
  Darwin)
    tar -czf "out/$bin-$version-macos-$(basename "$(dirname "$release")" | cut -d- -f1).tar.gz" -C "$release" "$bin" -C "$(dirname "$license")" LICENSE.md
    ;;
  *)
    # From the folder that was built: on Windows on Arm, `uname` can report the emulated x86_64 shell.
    case "$release" in *aarch64-*) winarch=arm64 label=aarch64 ;; *) winarch=x64 label=x86_64 ;; esac
    exe="out/$bin-$version-windows-$label.exe"
    cp "$release/$bin.exe" "$exe"
    cat > pkg/installer.wxs <<EOF
<Wix xmlns="http://wixtoolset.org/schemas/v4/wxs">
  <Package Name="$bin" Manufacturer="washedbucket" Version="$version" UpgradeCode="$upgrade" Scope="perMachine">
    <MajorUpgrade DowngradeErrorMessage="A newer version is already installed." />
    <MediaTemplate EmbedCab="yes" />
    <StandardDirectory Id="ProgramFiles64Folder">
      <Directory Id="INSTALLFOLDER" Name="$bin">
        <Component Id="Program">
          <File Source="$release/$bin.exe" />
          <Environment Id="Path" Name="PATH" Value="[INSTALLFOLDER]" Part="last" Action="set" System="yes" />
        </Component>
      </Directory>
    </StandardDirectory>
    <Feature Id="Main"><ComponentRef Id="Program" /></Feature>
  </Package>
</Wix>
EOF
    wix build -arch "$winarch" pkg/installer.wxs -o "out/$bin-$version-windows-$label.msi"
    # Signed when a certificate is given in the environment.
    if [ -n "${WINDOWS_CERTIFICATE:-}" ]; then
      echo "$WINDOWS_CERTIFICATE" | base64 -d > pkg/certificate.pfx
      signtool="$(ls -d '/c/Program Files (x86)/Windows Kits/10/bin/'10.*/x64/signtool.exe | tail -1)"
      MSYS2_ARG_CONV_EXCL='*' "$signtool" sign /fd SHA256 /f pkg/certificate.pfx /p "$WINDOWS_CERTIFICATE_PASSWORD" /tr http://timestamp.digicert.com /td SHA256 "$exe" "out/$bin-$version-windows-$label.msi"
      rm pkg/certificate.pfx
    fi
    ;;
esac
rm -rf pkg
