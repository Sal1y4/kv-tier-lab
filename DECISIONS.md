# Decisions

Each entry: what was decided, why, and what it costs. Newest last.

## D1. Session-level entries, not pages
The cache unit is one session's whole history KV (per-layer tensors). This is
what the brief scopes, it keeps the executor/manager boundary simple, and it is
enough to study tiering and transfer. Cost: no sharing of common prefixes
between sessions, and an entry must fit in one contiguous pinned range.
We do not claim PagedAttention or block-level management.

## D2. Exclusive ownership hand-off
`acquire()` removes the entry from the manager and returns its KV; `release()`
gives it back. While a request runs the manager holds no reference, so
eviction can never touch active KV, and HF's per-step `torch.cat` cannot
alias a cached entry. Cost: a session cannot be "shared" by two concurrent
requests, which a serial executor never needs.

## D3. Reuse is keyed on tokens, verified per request
Entries store the exact token ids their KV covers plus a model identity
(model id, revision, dtype, attention impl, layer/head shape, transformers
version). On acquire we compute the longest common prefix with the new input;
a shorter prefix crops the KV, zero means drop. At most `len(input) - 1`
positions are reused so at least one token is fed. Measured reason: re-applying
Qwen3's chat template to the whole conversation diverges from the
incrementally built token history after 17 tokens (the template rewrites past
assistant turns), so text- or message-level keys would silently be wrong.

## D4. Last-token alignment
After a turn with outputs o[0..m-1], the KV covers `input + o[:m-1]`; the
final sampled token was never fed. It is the first token fed next turn.
Tested with real greedy chat: each turn reuses `history - 1` tokens and
prefills `new + 1`.

## D5. Fixed ("forced") outputs in benchmarks
The decode loop feeds the trace's output tokens, so every policy processes the
same sequence of the same length. Greedy argmax is still computed (same work,
and a numerics check). The demo uses real greedy generation.

## D6. Three transfer backends behind one interface
`sync_pageable` (naive `.copy_` into ordinary host tensors), `sync_pinned`
(pinned memory, host blocks), `async` (pinned + dedicated D2H/H2D streams +
events). The middle one separates "pinned memory helps" from "overlap helps".

## D7. Stream-safety rules (async)
1. D2H stream `wait_stream(compute)` before reading KV; the GPU source stays
   referenced until the D2H event completes.
2. H2D destination is allocated while the H2D stream is current; the compute
   stream `wait_event`s the H2D event and `record_stream`s the buffer.
3. A pinned range is reused only after every copy touching it has completed.
Each rule has a test that fails when the rule is removed (mutation-checked):
`test_async_d2h_waits_for_producer_kernels`,
`test_async_restored_buffer_not_recycled_while_compute_reads_it`, and the
round-trip/stress tests for rule 1's reference holding.

## D8. Budgets include in-flight bytes
GPU idle budget counts GPU-resident, D2H-in-flight and H2D-in-flight entries.
One relaxation in async mode: offloads issued during `release()` are not
waited for, so idle bytes can exceed the budget by the in-flight victims until
their copies finish (recorded as `gpu_overshoot_max`). The next operation that
needs GPU room waits. CPU budget = the pinned arena (D10).

## D9. Prefetched entries are pinned until acquired
With lookahead-1 prefetch, the running request's `release()` used to
LRU-evict the entry that had just been prefetched for the next request
(5 of 8 prefetches wasted in a small test). Prefetch targets are now exempt
from eviction until their request acquires them.

## D10. Pinned memory: one registered arena
See `kvtier/pinned_pool.py`. `torch.empty(pin_memory=True)` rounds to powers
of two and caches freed blocks forever (this OOM-killed the 15 GB host once);
per-buffer `cudaHostRegister` was exact but paid registration on every
offload. The CPU budget is now registered once and sub-allocated first-fit
with coalescing.

## D11. Prefill and decode use HF eager with SDPA
No CUDA graphs or custom kernels. Consequence, measured: a forward has a
~17 ms floor (Python + 28 layers of launches), so short prefills are
overhead-bound and the TTFT benefit of reuse only shows at longer histories.

## D12. Async alone is not a TTFT win here; prefetch is
Measured: on this WSL2 machine H2D and D2H on two streams do not run
concurrently (`scripts/duplex_check.py`: 3.8 + 5.0 ms serial vs 8.4 ms
together). Async offload issued at `release()` therefore delays the next
request's restore, and async without prefetch has a ~3 ms higher revisit TTFT
than sync-pinned (34.0 vs 30.7 ms, interleaved/512 MB). Its benefit is the
host no longer blocking (11.5 s → 0 total). Prefetch during the previous
request's decode is what takes the restore off the critical path (27.0 ms).
We keep all variants in the comparison instead of reporting only the best.
