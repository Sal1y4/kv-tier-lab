#!/usr/bin/env bash
# Run a command and kill it if host MemAvailable drops below MIN_AVAIL_MB
# (default 1500). Protects the shared 15 GB WSL2 machine from the OOM killer.
MIN_AVAIL_MB=${MIN_AVAIL_MB:-1500}
"$@" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$avail" -lt "$MIN_AVAIL_MB" ]; then
    echo "[run_guarded] MemAvailable ${avail} MB < ${MIN_AVAIL_MB} MB, killing $pid" >&2
    kill -9 "$pid"
    exit 137
  fi
  sleep 0.5
done
wait "$pid"
