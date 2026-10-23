"""GPU <-> CPU transfer backends for idle session KV.

Three backends share one interface so the cache manager's policy code is
identical across them and only the copy mechanics differ:

* ``sync_pageable``: ordinary (pageable) host tensors, host blocks on every copy.
  Pageable copies are staged by the driver through an internal pinned buffer,
  which is why they reach ~10 GB/s instead of ~35-50 GB/s on this machine.
* ``sync_pinned``: pinned buffers from ``PinnedPool``, copies issued on the
  compute stream and the host then blocks until they finish. Isolates the
  effect of pinned memory from the effect of overlap.
* ``async``: pinned buffers plus dedicated D2H/H2D CUDA streams. Copies are
  ordered with CUDA events; the host never blocks unless the manager has to
  wait for memory to be freed.

Stream-safety rules implemented in ``AsyncTransfer`` (see DECISIONS.md):

1. D2H: the copy stream first waits on the compute stream so it reads the
   final KV. The GPU source tensors stay referenced by the cache entry until
   the D2H event completes; only then may they be dropped.
2. H2D: the destination GPU buffer is allocated *while the H2D stream is
   current*, so the caching allocator associates it with that stream and no
   pending compute kernel can still be using that memory. Before the compute
   stream consumes it, it ``wait_event``s the H2D event and the buffer is
   ``record_stream``-ed on the compute stream so it is not recycled early.
3. A pinned buffer returns to the pool only after every copy touching it has
   completed (``PinnedPool.free(buf, event)``).
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import torch

from .kv import KV, KVLayout
from .pinned_pool import PinnedBuf, PinnedPool


@dataclass(eq=False)
class CpuKV:
    layout: KVLayout
    flat: torch.Tensor | None = None  # pageable: one flat uint8 host buffer
    bufs: list[PinnedBuf] | None = None  # pinned: one arena range per layer (k|v)
    d2h_event: torch.cuda.Event | None = None  # completes when the data is valid

    @property
    def nbytes(self) -> int:
        if self.bufs is not None:
            return sum(b.size for b in self.bufs)
        return self.flat.numel()

    def layer_views(self) -> KV:
        if self.bufs is None:
            return self.layout.views(self.flat)
        per = self.layout.tensor_bytes
        out = []
        for b in self.bufs:
            t = b.tensor[: 2 * per].view(self.layout.dtype).view(2, *self.layout.shape)
            out.append((t[0], t[1]))
        return out


@dataclass(eq=False)
class GpuRestore:
    kv: KV  # views into flat_gpu
    flat_gpu: torch.Tensor
    event: torch.cuda.Event | None = None  # H2D completion (async only)


class Transfer:
    name = "base"
    is_async = False

    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.stats: dict[str, float] = defaultdict(float)
        self._timed: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    # --- capacity -----------------------------------------------------------
    def cpu_reserved(self) -> int:
        raise NotImplementedError

    def can_alloc(self, nbytes: int, num_layers: int = 1) -> bool:
        raise NotImplementedError

    def has_pending(self) -> bool:
        return False

    def warmup(self) -> None:
        """Pre-allocate host memory so it is not paid inside a timed request."""
        pool = getattr(self, "pool", None)
        if pool is not None:
            pool.warmup()

    def wait_one_pending(self) -> None:
        pass

    # --- copies -------------------------------------------------------------
    def offload(self, kv: KV) -> CpuKV | None:
        raise NotImplementedError

    def restore(self, cpu: CpuKV) -> GpuRestore:
        raise NotImplementedError

    def free_cpu(self, cpu: CpuKV, after: torch.cuda.Event | None = None) -> None:
        raise NotImplementedError

    def consume(self, r: GpuRestore) -> KV:
        """Make ``r.kv`` safe to use on the current (compute) stream."""
        return r.kv

    # --- timing -------------------------------------------------------------
    def _cuda(self) -> bool:
        return self.device.type == "cuda"

    def collect_timings(self) -> None:
        still = []
        for kind, s, e in self._timed:
            if e.query():
                self.stats[f"{kind}_dev_ms"] += s.elapsed_time(e)
            else:
                still.append((kind, s, e))
        self._timed = still

    def synchronize(self) -> None:
        if self._cuda():
            torch.cuda.synchronize(self.device)
        self.collect_timings()
        pool = getattr(self, "pool", None)
        if pool is not None:
            pool.reclaim()


class SyncPageableTransfer(Transfer):
    name = "sync_pageable"

    def __init__(self, device, capacity_bytes: int):
        super().__init__(device)
        self.capacity = capacity_bytes
        self.used = 0

    def cpu_reserved(self) -> int:
        return self.used

    def can_alloc(self, nbytes: int, num_layers: int = 1) -> bool:
        return self.used + nbytes <= self.capacity

    def _sync(self):
        if self._cuda():
            torch.cuda.current_stream(self.device).synchronize()

    def offload(self, kv: KV) -> CpuKV | None:
        layout = KVLayout.of(kv)
        if not self.can_alloc(layout.total_bytes):
            return None
        t0 = time.perf_counter()
        flat = torch.empty(layout.total_bytes, dtype=torch.uint8)
        for (dk, dv), (k, v) in zip(layout.views(flat), kv):
            dk.copy_(k)
            dv.copy_(v)
        self._sync()
        ms = (time.perf_counter() - t0) * 1e3
        self.used += layout.total_bytes
        self.stats["d2h_bytes"] += layout.total_bytes
        self.stats["d2h_host_block_ms"] += ms
        self.stats["d2h_count"] += 1
        return CpuKV(layout, flat=flat)

    def restore(self, cpu: CpuKV) -> GpuRestore:
        t0 = time.perf_counter()
        n = cpu.layout.total_bytes
        flat_gpu = torch.empty(n, dtype=torch.uint8, device=self.device)
        flat_gpu.copy_(cpu.flat[:n])
        self._sync()
        self.stats["h2d_bytes"] += n
        self.stats["h2d_host_block_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["h2d_count"] += 1
        return GpuRestore(cpu.layout.views(flat_gpu), flat_gpu)

    def free_cpu(self, cpu: CpuKV, after=None) -> None:
        self.used -= cpu.layout.total_bytes


class _PinnedTransfer(Transfer):
    """Shared arena handling. Each layer's k|v pair gets its own arena range:
    a whole-entry contiguous range fragmented the arena badly (entries of
    varying length; ~15% fewer CPU hits than exact byte accounting)."""

    def __init__(self, device, capacity_bytes: int):
        super().__init__(device)
        self.pool = PinnedPool(capacity_bytes, alignment=64 << 10)

    def cpu_reserved(self) -> int:
        return self.pool.reserved_bytes

    def can_alloc(self, nbytes: int, num_layers: int = 1) -> bool:
        self.pool.reclaim()
        return self.pool.can_alloc_chunks(nbytes // num_layers, num_layers)

    def _alloc(self, layout: KVLayout) -> list[PinnedBuf] | None:
        bufs = []
        for _ in range(layout.num_layers):
            b = self.pool.alloc(2 * layout.tensor_bytes)
            if b is None:
                for x in bufs:
                    self.pool.free(x)
                return None
            bufs.append(b)
        return bufs

    def _free_bufs(self, cpu: CpuKV, ev) -> None:
        for b in cpu.bufs:
            self.pool.free(b, ev)

    @staticmethod
    def _h2d(cpu: CpuKV, flat_gpu: torch.Tensor) -> None:
        per = 2 * cpu.layout.tensor_bytes
        for i, b in enumerate(cpu.bufs):
            flat_gpu[i * per : (i + 1) * per].copy_(b.tensor[:per], non_blocking=True)

    @staticmethod
    def _d2h(cpu: CpuKV, kv: KV) -> None:
        for (dk, dv), (k, v) in zip(cpu.layer_views(), kv):
            dk.copy_(k, non_blocking=True)
            dv.copy_(v, non_blocking=True)


class SyncPinnedTransfer(_PinnedTransfer):
    name = "sync_pinned"

    def offload(self, kv: KV) -> CpuKV | None:
        layout = KVLayout.of(kv)
        t0 = time.perf_counter()
        bufs = self._alloc(layout)
        if bufs is None:
            return None
        cpu = CpuKV(layout, bufs=bufs)
        self._d2h(cpu, kv)
        torch.cuda.current_stream(self.device).synchronize()
        self.stats["d2h_bytes"] += layout.total_bytes
        self.stats["d2h_host_block_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["d2h_count"] += 1
        return cpu

    def restore(self, cpu: CpuKV) -> GpuRestore:
        t0 = time.perf_counter()
        n = cpu.layout.total_bytes
        flat_gpu = torch.empty(n, dtype=torch.uint8, device=self.device)
        self._h2d(cpu, flat_gpu)
        torch.cuda.current_stream(self.device).synchronize()
        self.stats["h2d_bytes"] += n
        self.stats["h2d_host_block_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["h2d_count"] += 1
        return GpuRestore(cpu.layout.views(flat_gpu), flat_gpu)

    def free_cpu(self, cpu: CpuKV, after=None) -> None:
        self._free_bufs(cpu, after)


class AsyncTransfer(_PinnedTransfer):
    name = "async"
    is_async = True

    def __init__(self, device, capacity_bytes: int):
        super().__init__(device, capacity_bytes)
        self.d2h_stream = torch.cuda.Stream(self.device)
        self.h2d_stream = torch.cuda.Stream(self.device)

    def has_pending(self) -> bool:
        return self.pool.has_pending()

    def wait_one_pending(self) -> None:
        t0 = time.perf_counter()
        self.pool.wait_one_pending()
        self.stats["wait_pinned_ms"] += (time.perf_counter() - t0) * 1e3

    def offload(self, kv: KV) -> CpuKV | None:
        layout = KVLayout.of(kv)
        t0 = time.perf_counter()
        bufs = self._alloc(layout)
        if bufs is None:
            return None
        cpu = CpuKV(layout, bufs=bufs)
        compute = torch.cuda.current_stream(self.device)
        start = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        self.d2h_stream.wait_stream(compute)  # rule 1: see the final KV
        with torch.cuda.stream(self.d2h_stream):
            start.record()
            self._d2h(cpu, kv)
            done.record()
        self._timed.append(("d2h", start, done))
        self.stats["d2h_bytes"] += layout.total_bytes
        self.stats["d2h_issue_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["d2h_count"] += 1
        cpu.d2h_event = done
        return cpu

    def restore(self, cpu: CpuKV) -> GpuRestore:
        t0 = time.perf_counter()
        n = cpu.layout.total_bytes
        start = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.h2d_stream):
            if cpu.d2h_event is not None:
                # Restoring data whose offload may still be in flight.
                self.h2d_stream.wait_event(cpu.d2h_event)
            flat_gpu = torch.empty(n, dtype=torch.uint8, device=self.device)  # rule 2
            start.record()
            self._h2d(cpu, flat_gpu)
            done.record()
        self._timed.append(("h2d", start, done))
        self.stats["h2d_bytes"] += n
        self.stats["h2d_issue_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["h2d_count"] += 1
        return GpuRestore(cpu.layout.views(flat_gpu), flat_gpu, event=done)

    def consume(self, r: GpuRestore) -> KV:
        compute = torch.cuda.current_stream(self.device)
        if r.event is not None:
            compute.wait_event(r.event)
            r.flat_gpu.record_stream(compute)
            r.event = None
        return r.kv

    def free_cpu(self, cpu: CpuKV, after=None) -> None:
        # The buffer may still be read by an H2D copy (``after``) or written by
        # its own D2H copy; release it only once the later one has finished.
        ev = after if after is not None else cpu.d2h_event
        self._free_bufs(cpu, ev)


def make_transfer(name: str, device, cpu_capacity_bytes: int) -> Transfer | None:
    if name in ("none", None):
        return None
    cls = {
        "sync_pageable": SyncPageableTransfer,
        "sync_pinned": SyncPinnedTransfer,
        "async": AsyncTransfer,
    }[name]
    return cls(device, cpu_capacity_bytes)
