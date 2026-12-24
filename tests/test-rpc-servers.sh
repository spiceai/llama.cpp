#!/usr/bin/env bash
# Source this with the RPC server binary, device, rank count and optional server flags. It sets endpoints and owns the server processes.
set -euo pipefail

server=$1
device=$2
ranks=$3
shift 3
# The RPC backend also listens at port_a + 1000 + rank during all-reduce.
# Use the first half of each 2000-port block for servers and leave the second
# for those listeners, below the default Linux ephemeral range.
case "$ranks" in
    2) base=10000; blocks=5 ;;
    3) base=20000; blocks=6 ;;
    *) echo "Unexpected RPC test rank count: $ranks" >&2; exit 1 ;;
esac
slots=$((1000 / ranks))
port_a=$((base + 2000 * (($$ / slots) % blocks) + ranks * ($$ % slots)))
ports=()
for ((i=0; i<ranks; i++)); do
    ports+=("$((port_a + i))")
done
test_dir=$(mktemp -d)
pids=()

cleanup() {
    if (( $? != 0 )); then
        for port in "${ports[@]}"; do
            echo "--- server $port" >&2
            cat "$test_dir/server-$port.log" >&2 || true
        done
    fi
    kill "${pids[@]}" 2>/dev/null || true
    rm -rf "$test_dir"
}
trap cleanup EXIT

wait_for_port() {
    local port=$1 pid=$2
    for _ in {1..600}; do
        kill -0 "$pid" 2>/dev/null || return 1
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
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
    "$server" --device "$device" "$@" --host 127.0.0.1 --port "$port" >"$test_dir/server-$port.log" 2>&1 &
    pids+=($!)
    endpoints+=("127.0.0.1:$port")
done
for i in "${!ports[@]}"; do
    port=${ports[i]}
    wait_for_port "$port" "${pids[i]}"
done
