#!/bin/sh
# Replay only the operator's bounded arithmetic, outside the Worker workspace.
set -eu
test "$(id -u)" -ne 0
img=localhost/contractor-math@sha256:9668496882f4c5d944efc8e51e0e0477eba9cdf6802fc80996efad563abdcc10
tar -cf - sage_control.py cases.json replay.py make_cases.py runs.json |
podman run --pull=never --rm -i --network=none --read-only --read-only-tmpfs=false \
    --cap-drop=ALL --security-opt=no-new-privileges --userns=keep-id \
    --user="$(id -u):$(id -g)" --pids-limit=256 --cpus=2 --memory=2147483648 \
    --memory-swap=2147483648 --tmpfs /tmp:rw,noexec,nosuid,nodev,size=268435456 \
    --env HOME=/tmp --workdir /tmp --timeout=90 --entrypoint /bin/sh "$img" -ec '
        tar xf -
        sage -python sage_control.py
        python3 -B replay.py > Audit.lean
        lean --version
        lean -j1 Audit.lean
        echo "Lean examples:"
        grep -c "^example " Audit.lean'
