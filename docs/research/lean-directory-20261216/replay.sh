#!/bin/sh
# Use the original checker, two bounded files and a fresh rootless sandbox.
set -eu
test "$(id -u)" -ne 0
test "$#" -eq 1
img=localhost/contractor-math@sha256:9668496882f4c5d944efc8e51e0e0477eba9cdf6802fc80996efad563abdcc10
tar -cf - -C "$1" check.py proof/Proof.lean proof/README.md |
podman run --pull=never --rm -i --network=none --read-only --read-only-tmpfs=false \
    --cap-drop=ALL --security-opt=no-new-privileges --userns=keep-id \
    --user="$(id -u):$(id -g)" --pids-limit=256 --cpus=2 --memory=2147483648 \
    --memory-swap=2147483648 --tmpfs /tmp:rw,noexec,nosuid,nodev,size=268435456 \
    --env HOME=/tmp --workdir /tmp --timeout=56 --entrypoint /bin/sh "$img" -ec '
        tar xf -
        lean --version
        python3 -I -B check.py
        lean -j1 proof/Proof.lean'
