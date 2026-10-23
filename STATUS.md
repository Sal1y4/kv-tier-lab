# Status

Last updated: 2026-10-23. Facts only; plans live in PROJECT_BRIEF.md.

| Milestone | State | Evidence |
|---|---|---|
| M0 environment + minimal real path | done | `results/env.json` (RTX 5070 12 GB, sm_120, driver 610.88, torch 2.11.0+cu128, transformers 4.57.1, Qwen3-0.6B @ c1899de) |
| M1 full-prefill + GPU LRU recompute | done | `tests/test_manager.py`, `tests/test_gpu_model.py` |
| M2 CPU tier, sync restore | done | bitwise restore test, `results/correctness/` |
| M3 async (pinned arena, streams, events, prefetch) | done | `tests/test_gpu_transfer.py`, `scripts/mutation_check.sh`, `results/profile/overlap.json`, `results/duplex_check.json` |
| M4 report / demo / interview doc | done | `docs/REPORT.md`, `scripts/demo.py`, `results/logs/demo.txt`; interview prep is a separate Claude Doc |

## Verification levels
- CPU unit tests (policy/state logic only): `pytest tests/test_manager.py` — 15 pass.
- Real GPU correctness: `pytest tests/test_gpu_transfer.py tests/test_gpu_model.py` — 15 pass on the RTX 5070.
- Mutation check of the three async stream-safety rules: all three mutants killed.
- Real GPU performance: `results/cost_curve/`, `results/main/` (formal: 108 runs, 0 failed), `results/smoke/` (single-repeat smoke, superseded).

## Incidents
- 2026-10-23: two host OOM kills during the cost-curve run (pinned memory piled
  up in PyTorch's CachingHostAllocator). Fixed by the registered pinned arena
  (DECISIONS D10); experiments now run under `scripts/run_guarded.sh`.
- 2026-10-23 22:52 JST: third OOM kill, this time the profiler (CPU+CUDA trace of
  16 requests grew to 11 GB). The formal benchmark had already finished. The
  profiler now records CUDA activity only over 4 requests.

## Known limits / open items
- Serial executor: no batching, no queueing delay; results are not serving throughput.
- HF eager forward has a ~17 ms floor, so decode (~18 ms/token) dominates end-to-end time.
- Pinned arena: 64 KB alignment + first-fit fragmentation give slightly fewer CPU hits than exact pageable accounting.
- LRU under round-robin access is the worst case once the working set exceeds GPU+CPU; a lookahead-aware eviction policy is an optional follow-up.
