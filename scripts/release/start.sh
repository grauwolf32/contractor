#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if (( EUID == 0 )); then
    echo 'Start Contractor as a regular user.' >&2
    exit 1
fi
mkdir -p .local/secrets
exec 9>.local/stack.lock
flock -n 9 || { echo 'Contractor is already running.' >&2; exit 1; }

auth=.local/secrets/local-auth.yaml
if [[ ! -e $auth ]]; then
    echo 'Choose the local admin password (at least 12 bytes).'
    bin/contractor server auth hash-password --user-id=local-user --username=admin \
        </dev/tty > "$auth.new"
    mv "$auth.new" "$auth"
fi
token=.local/secrets/api-token
if [[ ! -e $token ]]; then
    python/bin/python3 -IB -c 'import secrets; print(secrets.token_urlsafe(32))' > "$token.new"
    mv "$token.new" "$token"
fi
[[ -s $token ]]
if [[ ! -e .local/pki ]]; then
    staging=$(mktemp -d .local/pki.XXXXXXXX)
    bin/contractor pki init-ca --root "$staging"
    bin/contractor pki issue-control-plane --root "$staging"
    bin/contractor pki issue-runtime --name agent-local --root "$staging"
    mv "$staging" .local/pki
fi

db=$PWD/.local/postgres
pg() {
    local command=$1
    shift
    LD_LIBRARY_PATH="$PWD/postgres/lib" "postgres/bin/$command" "$@" 9>&-
}
if [[ ! -e $db ]]; then
    staging=$(mktemp -d .local/postgres.XXXXXXXX)
    pg initdb -D "$staging" --locale=C --encoding=UTF8 --auth-host=reject --auth-local=peer
    mv "$staging" "$db"
fi
if pg pg_ctl -D "$db" status >/dev/null; then
    echo 'The database is already running.' >&2
    exit 1
fi
socket=$(mktemp -d /tmp/contractor.XXXXXXXX)
# shellcheck disable=SC2329 # Invoked by the EXIT trap.
cleanup() {
    trap - INT TERM HUP
    for pid in ${agent:-} ${server:-}; do
        kill "$pid" 2>/dev/null || true
    done
    wait || true
    if [[ -e $db/postmaster.pid ]]; then
        pg pg_ctl -D "$db" -m fast -w stop
    fi
    rmdir "$socket"
}
trap 'cleanup' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
pg pg_ctl -D "$db" -l "$PWD/.local/postgres.log" -o "-h '' -k $socket" -w start
export CONTRACTOR_DATABASE_URL="postgres:///postgres?host=$socket&sslmode=disable"
bin/contractor server migrate
CONTRACTOR_PUBLIC_BEARER_TOKEN=$(<"$token") bin/contractor server run \
    --config ./configs/server.local.yaml 9>&- &
server=$!
unset CONTRACTOR_DATABASE_URL CONTRACTOR_LLM_GATEWAY_TOKEN CONTRACTOR_PLANNER_LLM_GATEWAY_TOKEN

# Wait for migrations and the active Server lease before registering the Agent.
ready() {
    for ((attempt=0; attempt<60; attempt++)); do
        kill -0 "$server" || return 1
        if python/bin/python3 -IB -c '
from http.client import HTTPConnection
conn = HTTPConnection("127.0.0.1", 8080, timeout=2)
try:
    conn.request("GET", "/readyz")
    raise SystemExit(conn.getresponse().status != 200)
except OSError:
    raise SystemExit(1)'; then
            return 0
        fi
        sleep 1
    done
    echo 'Server readiness timed out.' >&2
    return 1
}
ready
bin/contractor-runtime \
    --control-plane-url https://127.0.0.1:8443 \
    --advertised-control-url https://127.0.0.1:9443 \
    --advertised-a2a-url https://127.0.0.1:9443 \
    --ca-file .local/pki/ca.crt \
    --certificate-file .local/pki/agents/agent-local.crt \
    --private-key-file .local/pki/agents/agent-local.key \
    --listen 127.0.0.1:9443 --work-root "$PWD/.local/runtime/work" 9>&- &
agent=$!
echo 'API http://127.0.0.1:8080 | token in .local/secrets/api-token | Ctrl-C to stop'
wait -n "$server" "$agent" || exit $?
echo 'A service exited unexpectedly.' >&2
exit 1
