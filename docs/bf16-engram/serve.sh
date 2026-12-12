#!/usr/bin/env bash
# Run with bash. The final exec keeps signals and process supervision simple.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
dir=/var/lib/llama/models/qwen4-35b-a3b-ninfer
model="$dir/qwen4_35b_a3b.ninfer"
table="$dir/engram/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
id=qwen4-35b-a3b-volta
port=${2:-8095}
case ${1:-bf16} in
  bf16) id+=-bf16; ple=(--ngram-table "$table" --ple-placement host) ;;
  nf4) ple=(--ple-placement auto) ;;
  nf4-host) ple=(--ple-placement host) ;;
  *) echo 'Expected bf16, nf4 or nf4-host' >&2; exit 2 ;;
esac
case ${3:-preferred} in
  preferred) memory=--preferred=0 ;;
  strict) memory=--membind=0 ;;
  interleave) memory=--interleave=0,1 ;;
  *) echo 'Expected preferred, strict or interleave' >&2; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
exec /usr/bin/numactl --cpunodebind=0 "$memory" \
  "$root/build/v100-release/apps/ninfer-serve" "$model" \
  --host 127.0.0.1 --port "$port" --model-id "$id" \
  --max-context 131072 --max-concurrency 1 --context-capacity auto \
  --kv-dtype fp8 --linear-state-dtype fp32 "${ple[@]}" \
  --memory-headroom 512MiB --prefill-chunk 4096 --host-cache-capacity 0B \
  --prefix-reuse --cuda-graph --spec dflash2 --draft-tokens 7 \
  --proposal-head full --preserve-thinking --vision --vision-memory-budget 1GiB \
  --pending-timeout 600s --gpu-timing
