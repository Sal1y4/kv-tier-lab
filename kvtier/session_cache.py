"""Session-level KV cache manager: index, LRU, byte budgets, tiering.

Scope (see PROJECT_BRIEF.md): we manage the *idle* history KV of multi-turn
sessions between requests. The unit is one whole session entry; tensors are
copied layer by layer. This is not a paged / block-level engine.

Ownership protocol
------------------
* ``acquire(sid, tokens)`` removes the session's entry from the manager and
  hands its KV to the executor (exclusive ownership). While a request runs,
  the manager holds no reference, so eviction can never touch active KV and
  HF's in-place growth cannot corrupt a cached entry.
* ``release(sid, tokens, kv)`` gives the KV back after the request; it becomes
  an idle entry and the budgets are enforced.

Entry states
------------
GPU      resident in GPU memory, idle
D2H      being offloaded: GPU source still held, pinned destination reserved
CPU      resident in host memory only
H2D      being restored (prefetch): GPU destination held, pinned source held
(evicted entries are simply removed from the index; the executor still keeps
the session's token history, so a miss means "recompute", never data loss)

Budgets
-------
``gpu_budget`` bounds the bytes of idle entries that hold GPU memory, *including*
in-flight D2H sources and H2D destinations. ``cpu_budget`` is enforced by the
transfer backend and covers in-use, pending and cached pinned buffers.
The one deliberate relaxation: in async mode an offload issued during
``release`` is not waited for, so until its D2H completes the GPU idle bytes can
exceed the budget by the victims' size. ``stats['gpu_overshoot_max']`` records
how far; the next operation that needs GPU room waits for those copies.
"""

from __future__ import annotations

import enum
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

import torch

from .kv import KV, common_prefix_len, kv_crop, kv_seq_len, kv_storage_bytes
from .transfer import CpuKV, GpuRestore, Transfer


class State(enum.Enum):
    GPU = "gpu"
    D2H = "d2h"
    CPU = "cpu"
    H2D = "h2d"


@dataclass(eq=False)
class Entry:
    sid: str
    tokens: list[int]  # tokens whose KV is stored, len == seq_len
    identity: tuple
    nbytes: int
    state: State
    gpu_kv: KV | None = None
    cpu: CpuKV | None = None
    restore: GpuRestore | None = None  # for H2D
    prefetched: bool = False  # restored ahead of its request


@dataclass
class CacheConfig:
    gpu_budget_bytes: int = 0
    cpu_budget_bytes: int = 0
    transfer: str = "none"  # none | sync_pageable | sync_pinned | async
    prefetch: bool = False


@dataclass
class AcquireResult:
    kv: KV | None
    reused_tokens: int
    action: str  # gpu_hit | cpu_hit | prefetch_hit | d2h_hit | miss | evicted_miss | mismatch_miss
    cached_tokens: int = 0  # tokens the entry had before prefix check
    partial: bool = False  # entry cropped to a shorter common prefix


class SessionCacheManager:
    def __init__(self, cfg: CacheConfig, identity: tuple, transfer: Transfer | None):
        self.cfg = cfg
        self.identity = identity
        self.transfer = transfer
        self.entries: "OrderedDict[str, Entry]" = OrderedDict()  # LRU: oldest first
        self.known: set[str] = set()  # sessions that were ever cached (miss attribution)
        # A prefetched entry is pinned until its request acquires it; otherwise
        # the release of the current request would LRU-evict it right away.
        self.pinned: set[str] = set()
        self.stats: dict[str, float] = defaultdict(float)

    # ------------------------------------------------------------------ helpers
    @property
    def cpu_enabled(self) -> bool:
        return self.transfer is not None and self.cfg.cpu_budget_bytes > 0

    def gpu_bytes(self) -> int:
        return sum(e.nbytes for e in self.entries.values() if e.state in (State.GPU, State.D2H, State.H2D))

    def cpu_bytes(self) -> int:
        return self.transfer.cpu_reserved() if self.transfer is not None else 0

    def count(self, state: State) -> int:
        return sum(1 for e in self.entries.values() if e.state is state)

    def _drop(self, e: Entry, reason: str) -> None:
        if e.state is State.D2H and not e.cpu.d2h_event.query():
            # The GPU source is still being read by the copy stream.
            e.cpu.d2h_event.synchronize()
            self.stats["drop_wait_d2h"] += 1
        if e.cpu is not None:
            after = e.restore.event if e.restore is not None else None
            self.transfer.free_cpu(e.cpu, after)
        e.gpu_kv = e.cpu = e.restore = None
        self.entries.pop(e.sid, None)
        self.stats[f"drop_{reason}"] += 1

    def poll(self) -> None:
        """Advance in-flight entries whose CUDA events have completed."""
        for e in list(self.entries.values()):
            if e.state is State.D2H and e.cpu.d2h_event.query():
                e.gpu_kv = None  # rule 1: GPU source may be freed only now
                e.state = State.CPU
            elif e.state is State.H2D and e.restore.event.query():
                self.transfer.free_cpu(e.cpu)
                e.cpu = None
                # consume() also record_stream()s the buffer on the compute stream.
                e.gpu_kv = self.transfer.consume(e.restore)
                e.restore = None
                e.state = State.GPU
        if self.transfer is not None:
            self.transfer.collect_timings()

    def _wait_oldest_inflight(self) -> bool:
        for e in self.entries.values():
            if e.state is State.D2H:
                t0 = time.perf_counter()
                e.cpu.d2h_event.synchronize()
                self.stats["wait_d2h_ms"] += (time.perf_counter() - t0) * 1e3
                self.poll()
                return True
        return False

    # ----------------------------------------------------------------- tiering
    def _make_cpu_room(self, nbytes: int, protect: str | None, num_layers: int = 1) -> bool:
        while not self.transfer.can_alloc(nbytes, num_layers):
            victim = next(
                (e for e in self.entries.values() if e.state is State.CPU and e.sid != protect), None
            )
            if victim is not None:
                self._drop(victim, "cpu_lru")
                continue
            if self.transfer.has_pending():
                self.transfer.wait_one_pending()
                continue
            if self._wait_oldest_inflight():
                continue
            return False
        return True

    def _evict_from_gpu(self, e: Entry, protect: str | None) -> None:
        if self.cpu_enabled and e.nbytes <= self.cfg.cpu_budget_bytes and self._make_cpu_room(e.nbytes, protect, len(e.gpu_kv)):
            cpu = self.transfer.offload(e.gpu_kv)
            if cpu is not None:
                e.cpu = cpu
                if cpu.d2h_event is None:
                    e.gpu_kv = None
                    e.state = State.CPU
                else:
                    e.state = State.D2H
                self.stats["offload"] += 1
                return
        self._drop(e, "gpu_lru")

    def _make_gpu_room(self, nbytes: int, protect: str | None, wait_inflight: bool) -> bool:
        """Evict LRU GPU entries until ``nbytes`` more fit under the GPU budget."""
        budget = self.cfg.gpu_budget_bytes
        while True:
            self.poll()
            used = sum(
                x.nbytes
                for x in self.entries.values()
                if x.state in (State.GPU, State.H2D) or (wait_inflight and x.state is State.D2H)
            )
            if used + nbytes <= budget:
                return True
            victim = next(
                (
                    x
                    for x in self.entries.values()
                    if x.state is State.GPU and x.sid != protect and x.sid not in self.pinned
                ),
                None,
            )
            if victim is not None:
                self._evict_from_gpu(victim, protect)
                continue
            if wait_inflight and self._wait_oldest_inflight():
                continue
            return False

    # -------------------------------------------------------------- public API
    def acquire(self, sid: str, tokens: list[int]) -> AcquireResult:
        """Take ownership of the reusable prefix KV for ``tokens``.

        At most ``len(tokens) - 1`` positions are reused so that the executor
        always feeds at least one token and gets logits for the next one.
        """
        self.poll()
        self.pinned.discard(sid)
        e = self.entries.get(sid)
        if e is None:
            action = "evicted_miss" if sid in self.known else "miss"
            self.stats[action] += 1
            return AcquireResult(None, 0, action)
        if e.identity != self.identity:
            self._drop(e, "identity")
            self.stats["mismatch_miss"] += 1
            return AcquireResult(None, 0, "mismatch_miss")

        cached = len(e.tokens)
        reuse = min(common_prefix_len(e.tokens, tokens), len(tokens) - 1)
        if reuse <= 0:
            self._drop(e, "prefix_mismatch")
            self.stats["mismatch_miss"] += 1
            return AcquireResult(None, 0, "mismatch_miss", cached_tokens=cached)

        self.entries.pop(sid)
        if e.state is State.GPU:
            kv, action = e.gpu_kv, ("prefetch_hit" if e.prefetched else "gpu_hit")
        elif e.state is State.D2H:
            # Requested again while still being offloaded: the GPU copy is
            # still valid, so use it and let the pinned buffer be reclaimed
            # once the D2H finishes.
            kv, action = e.gpu_kv, "d2h_hit"
            self.transfer.free_cpu(e.cpu)
        elif e.state is State.H2D:
            # Pinned source is reusable only after the H2D event.
            self.transfer.free_cpu(e.cpu, e.restore.event)
            kv, action = self.transfer.consume(e.restore), "prefetch_hit"
        else:  # CPU
            r = self.transfer.restore(e.cpu)
            self.transfer.free_cpu(e.cpu, r.event)
            kv, action = self.transfer.consume(r), "cpu_hit"
        e.gpu_kv = e.cpu = e.restore = None

        partial = reuse < cached
        if partial:
            kv = kv_crop(kv, reuse)
            self.stats["partial_reuse"] += 1
        self.stats[action] += 1
        return AcquireResult(kv, reuse, action, cached_tokens=cached, partial=partial)

    def release(self, sid: str, tokens: list[int], kv: KV) -> str:
        """Return a session's KV after its request. Returns where it ended up."""
        assert kv_seq_len(kv) == len(tokens), (kv_seq_len(kv), len(tokens))
        self.known.add(sid)
        old = self.entries.get(sid)
        if old is not None:  # a newer KV replaces a stale entry (e.g. re-run)
            self._drop(old, "replaced")
        nbytes = kv_storage_bytes(kv)
        e = Entry(sid, list(tokens), self.identity, nbytes, State.GPU, gpu_kv=kv)
        if self.cfg.gpu_budget_bytes <= 0 and not self.cpu_enabled:
            self.stats["drop_no_cache"] += 1
            return "dropped"
        is_async = self.transfer is not None and self.transfer.is_async
        if nbytes > self.cfg.gpu_budget_bytes:
            # Oversized entry: never resident as idle GPU cache.
            self.entries[sid] = e
            self.stats["oversize_gpu"] += 1
            self._evict_from_gpu(e, protect=None)
            return self.entries[sid].state.value if sid in self.entries else "dropped"
        room = self._make_gpu_room(nbytes, protect=sid, wait_inflight=not is_async)
        self.entries[sid] = e
        if not room:
            # Everything else is pinned or in flight: this entry goes down a tier.
            self.stats["release_no_room"] += 1
            self._evict_from_gpu(e, protect=None)
            return self.entries[sid].state.value if sid in self.entries else "dropped"
        over = self.gpu_bytes() - self.cfg.gpu_budget_bytes
        if over > 0:
            self.stats["gpu_overshoot_max"] = max(self.stats["gpu_overshoot_max"], over)
        return "gpu"

    def prefetch(self, sid: str) -> bool:
        """Start restoring a CPU entry ahead of its request (async only)."""
        if self.transfer is None or not self.transfer.is_async:
            return False
        self.poll()
        e = self.entries.get(sid)
        if e is None or e.state is not State.CPU:
            return False
        if not self._make_gpu_room(e.nbytes, protect=sid, wait_inflight=True):
            self.stats["prefetch_no_room"] += 1
            return False
        e.restore = self.transfer.restore(e.cpu)
        e.state = State.H2D
        e.prefetched = True
        self.entries.move_to_end(sid)
        self.pinned = {sid}  # lookahead of one request
        self.stats["prefetch"] += 1
        return True

    def touch(self, sid: str) -> None:
        if sid in self.entries:
            self.entries.move_to_end(sid)

    def clear(self) -> None:
        if self.transfer is not None:
            self.transfer.synchronize()
        self.poll()
        for e in list(self.entries.values()):
            self._drop(e, "clear")
        if self.transfer is not None:
            self.transfer.synchronize()
        self.stats.clear()
        self.known.clear()
        self.pinned.clear()

