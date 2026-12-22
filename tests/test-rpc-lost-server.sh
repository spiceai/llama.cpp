#!/usr/bin/env bash
set -euo pipefail

server=$1
client=$2
port=$((40000 + $$ % 10000))
endpoint="127.0.0.1:${port}"
test_dir=$(mktemp -d)

cleanup() {
    kill "${pid:-}" 2>/dev/null || true
    kill "$(cat "$test_dir/restarted.pid" 2>/dev/null)" 2>/dev/null || true
    rm -rf "$test_dir"
}
trap cleanup EXIT

wait_for_port() {
    local port=$1
    for _ in {1..600}; do
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            return 0
        fi
        sleep 0.05
    done
    return 1
}

"$server" --device CPU --host 127.0.0.1 --port "$port" >"$test_dir/server.log" 2>&1 &
pid=$!
wait_for_port "$port"

# the client stops the server itself, once it has computed a graph there
status=0
"$client" "$endpoint" "$pid" "$server" "$test_dir/restarted.pid" 2>"$test_dir/client.log" || status=$?
cat "$test_dir/client.log" >&2
[ "$status" -eq 0 ] || exit "$status"
wait "$pid" 2>/dev/null || true

# only the last backend, made once nothing holds the failed connection, tries to connect again
attempts=$(grep -c "Failed to connect" "$test_dir/client.log" || true)
if [ "$attempts" -ne 1 ]; then
    echo "expected 1 connection attempt after the server stopped, got $attempts" >&2
    exit 1
fi
