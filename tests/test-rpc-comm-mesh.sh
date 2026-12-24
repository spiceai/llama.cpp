#!/usr/bin/env bash
# Starts three CPU RPC servers on loopback and passes their endpoints to the client command.
set -euo pipefail
source "$(dirname "$0")/test-rpc-servers.sh" "$1" CPU 3 --threads 2
shift
"$@" "${endpoints[@]}"
