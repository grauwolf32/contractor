#!/usr/bin/env bash
# The build binds both fields to the package before publication.
set -euo pipefail

install_contractor() {
    local url='@URL@' digest='@SHA256@'
    local archive=contractor-linux-amd64.tgz
    if [[ $(uname -sm) != 'Linux x86_64' || $EUID == 0 ]]; then
        echo 'Run as a regular user on Linux x86_64.' >&2
        exit 1
    fi
    if [[ -e contractor || -L contractor ]]; then
        echo 'Destination exists. Restart with ./contractor/start.sh or choose an empty directory.' >&2
        exit 1
    fi
    umask 077
    tmp=$(mktemp -d ./.contractor.XXXXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    if [[ -n $url && $# == 0 ]]; then
        archive=$tmp/$archive
        curl -fSL --retry 3 --max-time 900 "$url" -o "$archive"
    else
        archive=${1:-$archive}
    fi
    printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
    tar -xzf "$archive" -C "$tmp" --no-same-owner
    mv -Tn "$tmp/contractor" contractor
    [[ ! -e $tmp/contractor ]]
    rm -rf "$tmp"
    trap - EXIT
    exec ./contractor/start.sh
}

install_contractor "$@"
