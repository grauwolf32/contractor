#!/bin/sh
# Use a dedicated wheel directory. No downloads or image pulls at build time.
set -eu
test "$#" -eq 1
test "$(id -u)" -ne 0
test "$(uname -sm)" = "Linux x86_64"
wheels=$(cd "$1" && pwd -P)
cd "$(dirname "$0")"
tag=localhost/contractor-math-data:v584
if podman image exists "$tag"; then
    echo "Use a fresh store or preserve the installed image and build under a new tag." >&2
    exit 1
fi
root=$(podman info --format '{{.Store.GraphRoot}}')
# Budget one image miss including staging and the policy's free-space reserve.
free=$(df --output=avail -B1 "$root" | tail -1)
test "$free" -ge 34359738368 || { echo "Need 32 GiB free in graph root" >&2; exit 1; }
podman build --format=oci --layers=false --identity-label=false --timestamp 1797465600 \
    --network=none --http-proxy=false --pull=never --force-rm \
    --volume "$wheels:/dist:ro,Z" --tag "$tag" .
podman image inspect "$tag" --format 'localhost/contractor-math-data@{{.Digest}}'
