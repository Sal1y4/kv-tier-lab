#!/usr/bin/env bash
# Remove each async stream-safety rule in turn and check that the GPU tests fail.
# A test suite that still passes with a rule deleted would not protect it.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
backup=$(mktemp)
declare -A MUTANTS=(
  ["rule1: no d2h wait_stream"]='kvtier/transfer.py|s/        self.d2h_stream.wait_stream(compute)  # rule 1: see the final KV/        pass/'
  ["rule2: no record_stream"]='kvtier/transfer.py|s/            r.flat_gpu.record_stream(compute)/            pass/'
  ["rule1: drop GPU source early"]='kvtier/session_cache.py|s/                    e.state = State.D2H/                    e.gpu_kv = None; e.state = State.D2H/'
)
status=0
for name in "${!MUTANTS[@]}"; do
  IFS='|' read -r file expr <<<"${MUTANTS[$name]}"
  cp "$file" "$backup"
  sed -i "$expr" "$file"
  if cmp -s "$file" "$backup"; then echo "SKIP  $name (pattern not found)"; status=1; continue; fi
  if $PY -m pytest -q tests/test_gpu_transfer.py >/dev/null 2>&1; then
    echo "SURVIVED  $name"; status=1
  else
    echo "KILLED    $name"
  fi
  cp "$backup" "$file"
done
rm -f "$backup"
exit $status
