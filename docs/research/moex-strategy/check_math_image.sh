#!/bin/sh
# Quick standalone check before running the Runtime test with its real supervisor.
set -eu
test "$#" -eq 1
test "$(id -u)" -ne 0
test "$(uname -sm)" = "Linux x86_64"
echo "$1" | grep -Eq '^[a-z0-9][a-z0-9._:/-]*@sha256:[0-9a-f]{64}$'
test "$(podman image inspect "$1" --format '{{.Os}}/{{.Architecture}}@{{.Digest}}')" = "linux/amd64@${1##*@}"
cd "$(dirname "$0")/../../../runtime/tests/fixtures/math-data/project"
tar -cf - probe.py input.parquet |
podman run --pull=never --rm -i --network=none --read-only --read-only-tmpfs=false \
    --cap-drop=ALL --security-opt=no-new-privileges --userns=keep-id \
    --user="$(id -u):$(id -g)" --pids-limit=256 --cpus=2 --memory=2147483648 \
    --memory-swap=2147483648 --tmpfs /tmp:rw,noexec,nosuid,nodev,size=268435456 \
    --unsetenv-all --http-proxy=false --env PATH=/usr/local/bin:/usr/bin:/bin \
    --env HOME=/tmp --env LANG=C.UTF-8 --workdir /tmp --timeout=60 \
    --entrypoint /bin/sh "$1" -ec 'tar xf - && python3 -I -B probe.py'
