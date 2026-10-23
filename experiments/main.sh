#!/usr/bin/env bash
# Formal comparison: 3 workloads x 2 GPU idle-cache budgets x 6 policies x 3 repeats.
# The GPU budget is an artificial cap on *idle* session KV (the card has 12 GB);
# CPU budget = pinned arena size. Policy order rotates per repeat.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/main}
scripts/run_guarded.sh .venv/bin/python scripts/bench.py \
  --workloads hot,interleaved,cold \
  --policies full-prefill,gpu-lru-recompute,gpu-cpu-lru-sync,gpu-cpu-lru-sync-pinned,gpu-cpu-lru-async,gpu-cpu-lru-async-prefetch \
  --gpu-budgets-mb 512,1536 --cpu-budget-mb 3072 --repeats 3 --out "$OUT"
