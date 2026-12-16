#!/bin/sh
# Run as the rootless Linux Runtime account in an isolated build directory.
set -eu
umask 022
test "$(id -u)" -ne 0
test "$(uname -m)" = x86_64
mkdir -p ctx/lean
cp Containerfile init.py sage ctx/
if [ ! -f lean.tar.zst ]; then
    curl -fsSL --retry 3 --max-time 400 -o lean.tar.zst https://github.com/leanprover/lean4/releases/download/v4.24.0/lean-4.24.0-linux.tar.zst
fi
echo 'b14f5e5159219dd1a1956c3b806813319f5e94ccd5bdfd56f54520609a5bb5ec  lean.tar.zst' | sha256sum -c -
tar --zstd -tf lean.tar.zst | grep -E '^lean-4.24.0-linux/(bin/lean|LICENSE[^/]*|lib/lean/.*\.(olean|olean\.(private|server)|ir|so)|lib/lib(c\+\+|c\+\+abi|unwind|atomic|z|gcc_s)\.so[^/]*)$' > files.list
tar --zstd -xf lean.tar.zst -C ctx/lean --strip-components=1 -T files.list
podman build --layers --pull=missing -t localhost/contractor-math:g50 ctx
podman image inspect localhost/contractor-math:g50 --format 'localhost/contractor-math@{{.Digest}}'
