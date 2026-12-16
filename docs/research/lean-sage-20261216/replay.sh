#!/bin/sh
# Usage: sh replay.sh IMAGE@sha256:... project.zip report.json
# Run as the Runtime account. Only original fixtures and a JSON candidate enter.
set -eu
test "$(id -u)" -ne 0
test "$#" -eq 3
printf '%s\n' "$1" | grep -Eq '^localhost/contractor-math@sha256:[a-f0-9]{64}$'
test "$(wc -c < "$3")" -le 65536
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 - "$2" "$tmp" <<'PY'
import pathlib, sys, zipfile
target = pathlib.Path(sys.argv[2])
(target / "Problems").mkdir()
with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in ("check.py", "Problems/imo_1984_p2.txt"):
        (target / name).write_bytes(archive.read(name))
PY
cp "$3" "$tmp/candidate.json"
tar -cf - -C "$tmp" check.py Problems candidate.json |
podman run --pull=never --rm -i --network=none --read-only --read-only-tmpfs=false \
    --cap-drop=ALL --security-opt=no-new-privileges --userns=keep-id \
    --user="$(id -u):$(id -g)" --pids-limit=256 --cpus=2 --memory=2147483648 \
    --memory-swap=2147483648 --tmpfs /tmp:rw,noexec,nosuid,nodev,size=268435456 \
    --env HOME=/tmp --workdir /tmp --timeout=45 --entrypoint /bin/sh "$1" -ec '
        tar xf -
        python3 -I -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))"
        python3 --version
        sage --version
        sage -python -V
        lean --version
        python3 -I -B check.py --replay < candidate.json'
