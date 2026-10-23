"""Capacity-bounded pool of page-locked (pinned) host buffers.

Why a pool: ``cudaHostAlloc`` is slow (measured ~200 ms for 512 MB on the lab
machine), so allocating pinned memory per offload would dominate the transfer
itself. Buffers are rounded up to a size class and kept on free lists.

Lifetime rule: a buffer that is the source or destination of an async copy may
only be reused after that copy's CUDA event has completed. ``free(buf, event)``
therefore parks the buffer on a pending list; ``reclaim()`` moves it to the
free list once ``event.query()`` is true.

The capacity covers everything the pool holds: buffers in use, buffers pending
on an event and idle buffers cached for reuse.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

MB = 1 << 20


@dataclass(eq=False)
class PinnedBuf:
    tensor: torch.Tensor  # flat uint8, pinned
    size: int  # size-class bytes (>= requested)


class PinnedPool:
    def __init__(self, capacity_bytes: int, granularity: int = 2 * MB, pin: bool = True):
        self.capacity = capacity_bytes
        self.granularity = granularity
        self.pin = pin
        self._free: dict[int, list[PinnedBuf]] = defaultdict(list)
        self._pending: list[tuple[PinnedBuf, torch.cuda.Event]] = []
        self.in_use_bytes = 0
        self.pending_bytes = 0
        self.free_bytes = 0
        self.stats = defaultdict(float)

    @property
    def reserved_bytes(self) -> int:
        return self.in_use_bytes + self.pending_bytes + self.free_bytes

    def _round(self, n: int) -> int:
        g = self.granularity
        return (n + g - 1) // g * g

    def reclaim(self) -> None:
        still = []
        for buf, ev in self._pending:
            if ev.query():
                self.pending_bytes -= buf.size
                self._free[buf.size].append(buf)
                self.free_bytes += buf.size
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
        size = self._round(nbytes)
        if self._free.get(size):
            return True
        return self.in_use_bytes + self.pending_bytes + size <= self.capacity

    def alloc(self, nbytes: int) -> PinnedBuf | None:
        """Return a buffer of >= nbytes, or None if the capacity would be exceeded.

        Idle cached buffers of other sizes are released to make room before
        giving up; buffers still pending on an event are never touched.
        """
        self.reclaim()
        size = self._round(nbytes)
        lst = self._free.get(size)
        if lst:
            buf = lst.pop()
            self.free_bytes -= size
            self.in_use_bytes += size
            self.stats["reuse"] += 1
            return buf
        if self.in_use_bytes + self.pending_bytes + size > self.capacity:
            return None
        # Drop idle buffers until the new one fits under capacity.
        while self.reserved_bytes + size > self.capacity:
            k = max((s for s, l in self._free.items() if l), default=None)
            if k is None:
                return None
            self._free[k].pop()
            self.free_bytes -= k
            self.stats["release_idle"] += 1
        t = torch.empty(size, dtype=torch.uint8, pin_memory=self.pin)
        self.in_use_bytes += size
        self.stats["new_alloc"] += 1
        return PinnedBuf(t, size)

    def free(self, buf: PinnedBuf, event: torch.cuda.Event | None = None) -> None:
        self.in_use_bytes -= buf.size
        if event is not None and not event.query():
            self._pending.append((buf, event))
            self.pending_bytes += buf.size
        else:
            self._free[buf.size].append(buf)
            self.free_bytes += buf.size

    def clear(self) -> None:
        for _, ev in self._pending:
            ev.synchronize()
        self._pending.clear()
        self._free.clear()
        self.pending_bytes = 0
        self.free_bytes = 0
