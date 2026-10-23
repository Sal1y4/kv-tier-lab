"""Pinned (page-locked) host memory for offloaded KV: one registered arena.

Design history, both steps measured on the lab machine:

1. ``torch.empty(pin_memory=True)`` per buffer. PyTorch's CachingHostAllocator
   rounds every request up to a power of two and keeps freed blocks cached
   instead of returning them to the OS. A cost-curve run piled up >8 GB of
   pinned memory and the OOM killer fired on this 15 GB WSL2 host.
2. Per-buffer ``cudaHostRegister`` with size-class free lists. The footprint
   was exact, but KV sizes vary per session, so size classes were rarely
   reused and every offload paid a registration (~1.2 ms per MB here), which
   made the "async" offload slower than the copy itself.

Current design: the whole CPU budget is allocated and registered once (an
arena, the same idea as LMCache's preallocated pinned buffer). Entries get
contiguous byte ranges from a first-fit allocator with coalescing. The real
footprint is exactly the arena size, and allocation is O(#free ranges).

Lifetime rule: a range that is the source or destination of an async copy may
only be reused after that copy's CUDA event has completed. ``free(buf, event)``
parks it on a pending list; ``reclaim()`` returns it to the free list once
``event.query()`` is true.
"""

from __future__ import annotations

import bisect
import weakref
from collections import defaultdict
from dataclasses import dataclass

import torch

MB = 1 << 20


@dataclass(eq=False)
class PinnedBuf:
    tensor: torch.Tensor  # flat uint8 view into the arena
    size: int  # bytes reserved (aligned, >= requested)
    offset: int = 0


def _unregister(ptr: int) -> None:
    torch.cuda.cudart().cudaHostUnregister(ptr)


class PinnedPool:
    def __init__(self, capacity_bytes: int, alignment: int = 1 * MB, pin: bool = True):
        self.alignment = alignment
        self.capacity = capacity_bytes // alignment * alignment
        self.pin = pin
        self._arena: torch.Tensor | None = None
        self._finalizer = None
        self._free: list[tuple[int, int]] = []  # sorted (offset, size)
        self._pending: list[tuple[PinnedBuf, torch.cuda.Event]] = []
        self.in_use_bytes = 0
        self.pending_bytes = 0
        self.stats = defaultdict(float)

    # ------------------------------------------------------------- arena
    def warmup(self) -> None:
        """Allocate and page-lock the arena now (outside any timed region)."""
        if self._arena is not None or self.capacity == 0:
            return
        t = torch.empty(self.capacity, dtype=torch.uint8)
        if self.pin:
            err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), self.capacity, 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister failed: {int(err)} {err}")
            self._finalizer = weakref.finalize(t, _unregister, t.data_ptr())
        self._arena = t
        self._free = [(0, self.capacity)]

    @property
    def arena_bytes(self) -> int:
        return 0 if self._arena is None else self.capacity

    @property
    def reserved_bytes(self) -> int:
        """Logical usage counted against the CPU budget (in use + pending)."""
        return self.in_use_bytes + self.pending_bytes

    def largest_free(self) -> int:
        return max((s for _, s in self._free), default=0)

    # --------------------------------------------------------- allocation
    def _round(self, n: int) -> int:
        a = self.alignment
        return (n + a - 1) // a * a

    def reclaim(self) -> None:
        still = []
        for buf, ev in self._pending:
            if ev.query():
                self.pending_bytes -= buf.size
                self._insert_free(buf.offset, buf.size)
            else:
                still.append((buf, ev))
        self._pending = still

    def has_pending(self) -> bool:
        return bool(self._pending)

    def wait_one_pending(self) -> None:
        if self._pending:
            self._pending[0][1].synchronize()
            self.reclaim()

    def can_alloc(self, nbytes: int) -> bool:
        self.warmup()
        size = self._round(nbytes)
        return any(s >= size for _, s in self._free)

    def can_alloc_chunks(self, chunk_bytes: int, n: int) -> bool:
        """Would n first-fit allocations of chunk_bytes succeed right now?"""
        self.warmup()
        size = self._round(chunk_bytes)
        need = n
        for _, s in self._free:
            need -= s // size
            if need <= 0:
                return True
        return False

    def alloc(self, nbytes: int) -> PinnedBuf | None:
        """First-fit allocation; None if no free range is large enough."""
        self.warmup()
        self.reclaim()
        size = self._round(nbytes)
        for i, (off, s) in enumerate(self._free):
            if s >= size:
                if s == size:
                    self._free.pop(i)
                else:
                    self._free[i] = (off + size, s - size)
                self.in_use_bytes += size
                self.stats["alloc"] += 1
                return PinnedBuf(self._arena[off : off + size], size, off)
        if self.in_use_bytes + self.pending_bytes + size <= self.capacity:
            self.stats["fragmentation_fail"] += 1
        return None

    def _insert_free(self, off: int, size: int) -> None:
        i = bisect.bisect(self._free, (off, size))
        # coalesce with the next and previous ranges
        if i < len(self._free) and off + size == self._free[i][0]:
            size += self._free[i][1]
            self._free.pop(i)
        if i > 0 and self._free[i - 1][0] + self._free[i - 1][1] == off:
            off, size = self._free[i - 1][0], self._free[i - 1][1] + size
            self._free.pop(i - 1)
            i -= 1
        self._free.insert(i, (off, size))

    def free(self, buf: PinnedBuf, event: torch.cuda.Event | None = None) -> None:
        self.in_use_bytes -= buf.size
        if event is not None and not event.query():
            self._pending.append((buf, event))
            self.pending_bytes += buf.size
        else:
            self._insert_free(buf.offset, buf.size)

    def clear(self) -> None:
        """Wait for pending copies and release the arena back to the OS."""
        for _, ev in self._pending:
            ev.synchronize()
        self._pending.clear()
        self.pending_bytes = 0
        self.in_use_bytes = 0
        self._free = []
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        self._arena = None


def process_rss() -> dict:
    """Resident memory of this process. On WSL2 pinned memory can show up as RssShmem."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("RssAnon", "RssShmem")):
                    k, v = line.split(":")
                    out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def mem_available() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    return 0
