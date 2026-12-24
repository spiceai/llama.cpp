#!/usr/bin/env bash
# Starts three CPU RPC servers on loopback and passes their endpoints to the client command.
set -euo pipefail

server=$1
shift
port_a=$((20000 + 3 * ($$ % 4000)))
ports=("$port_a" $((port_a + 1)) $((port_a + 2)))
test_dir=$(mktemp -d)
pids=()

cleanup() {
    kill "${pids[@]}" 2>/dev/null || true
    rm -rf "$test_dir"
}
trap cleanup EXIT

wait_for_port() {
    local port=$1 pid=$2
    for _ in {1..600}; do
        kill -0 "$pid" 2>/dev/null || return 1
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            # A concurrent build may already own the port. Only our server can write this log.
            if grep -q 'Accepted client connection' "$test_dir/server-$port.log"; then
                return 0
            fi
        fi
        sleep 0.05
    done
    return 1
}

endpoints=()
for port in "${ports[@]}"; do
    "$server" --device CPU --threads 2 --host 127.0.0.1 --port "$port" >"$test_dir/server-$port.log" 2>&1 &
    pids+=($!)
    endpoints+=("127.0.0.1:$port")
done
for i in "${!ports[@]}"; do
    port=${ports[i]}
    if ! wait_for_port "$port" "${pids[i]}"; then
        cat "$test_dir/server-$port.log" >&2
        exit 1
    fi
done

if ! "$@" "${endpoints[@]}"; then
    for port in "${ports[@]}"; do
        echo "--- server $port"
        cat "$test_dir/server-$port.log"
    done
    exit 1
fi
