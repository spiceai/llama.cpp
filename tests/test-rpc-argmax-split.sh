#!/usr/bin/env bash
# Starts two RPC servers on loopback, both on one device (RPC_TEST_DEVICE, default CPU), and runs test-rpc-argmax-split
# against them. RPC_TEST_DEVICE=MTL0 runs them on Metal, which has neither ARGMAX_PART nor ARGMAX_MERGE.
set -euo pipefail

source "$(dirname "$0")/test-rpc-servers.sh" "$1" "${RPC_TEST_DEVICE:-CPU}" 2
"$2" "${endpoints[@]}" "$device"
