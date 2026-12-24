#!/usr/bin/env bash
# Compare the split model to CPU and check that mirroring the entire model cannot pass.
set -euo pipefail

client=$1
rpc="$2,$3,$4"
log=$(mktemp)
trap 'rm -f "$log"' EXIT

# Eight heads over three ranks split 2/3/3. Block 2 rotates the short shard to rank 2.
# Its second visit (cache slot 5) reuses the weights but writes a separate window.
export GGML_SCHED_DEBUG_REALLOC=1
if ! GGML_META_DEBUG=1 "$client" --rpc "$rpc" -a '^glm-loop$' -s 1 -v 5 >"$log" 2>&1; then
    tail -n 60 "$log"
    exit 1
fi
check() {
    grep -F -m1 -- " -> $1[NONE, $2]" "$log" || { echo "Expected $1 split as $2" >&2; exit 1; }
}
check blk.2.attn_q_b.weight    '1, {768x1, 768x1, 512x1}'
check blk.2.attn_k_b.weight    '2, {3x1, 3x1, 2x1}'
check blk.2.attn_v_b.weight    '2, {3x1, 3x1, 2x1}'
check blk.2.attn_output.weight '0, {768x1, 768x1, 512x1}'
check blk.0.ffn_up.weight      '1, {128x1, 128x1, 256x1}'
check blk.0.ffn_down.weight    '0, {128x1, 128x1, 256x1}'
for expert in exps shexp; do
    check "blk.2.ffn_up_$expert.weight"   '1, {128x1, 256x1, 128x1}'
    check "blk.2.ffn_down_$expert.weight" '0, {128x1, 256x1, 128x1}'
done
for tensor in blk.2.attn_q_a.weight blk.2.indexer.attn_q_b.weight cache_k_l2 cache_k_l5 loop_gate_0.weight loop_gate_1.weight; do
    check "$tensor" 'MIRRORED, {0x1, 0x1, 0x1}'
done

if ! LLAMA_GRAPH_SLOTS=4 LLAMA_KV_PAD=pow2 LLAMA_KV_PROMPT_PAD=512 \
    "$client" --rpc "$rpc" -a '^glm-loop$' -s 1 --graph-slots >"$log" 2>&1; then
    tail -n 60 "$log"
    exit 1
fi
cat "$log"
# Require both the ordinary and the sequence-restore comparisons to exercise graph reuse.
test "$(grep -Ec 'Meta \(RPC\).*\([1-9][0-9]* of [0-9]+ decodes reused, .*logits identical' "$log")" = 2
