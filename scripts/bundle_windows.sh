#!/bin/bash
# Builds the viewer for Windows and zips it with Microsoft's shader compiler
# (DXC; wgpu's DX12 backend finds dxcompiler.dll beside the program) for a
# GitHub release: dist/continuum-viewer-<version>-windows-x64.zip. Runs in
# Git Bash on a Windows machine (.github/workflows/release.yml); $1 is the
# folder of an unpacked DXC release.
set -euo pipefail
dxc=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
version=$(grep -m1 '^version' Cargo.toml | sed 's/.*"\(.*\)"/\1/')
cargo build --release -p viewer
name="continuum-viewer-$version-windows-x64"
rm -rf "dist/$name" "dist/$name.zip"
mkdir -p "dist/$name"
cp target/release/viewer.exe "dist/$name/Continuum Viewer.exe"
cp "$dxc/bin/x64/dxcompiler.dll" "$dxc/bin/x64/dxil.dll" "dist/$name/"
for f in "$dxc"/LICENSE*; do cp "$f" "dist/$name/DXC-$(basename "$f")"; done
cp LICENSE.md "dist/$name/"
sed "s/@VERSION@/$version/g" apps/viewer/windows/README.txt > "dist/$name/README.txt"
(cd dist && 7z a -tzip "$name.zip" "$name" > /dev/null)
ls -l "dist/$name" dist
