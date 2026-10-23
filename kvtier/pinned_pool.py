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

Pitfall (it OOM-killed the lab machine once): ``torch.empty(pin_memory=True)``
goes through PyTorch's CachingHostAllocator, which (a) rounds every request up
to a power of two and (b) keeps freed blocks cached instead of returning them
to the OS. A 130 MB buffer really costs 256 MB, and freeing it changes nothing.
So the pool allocates ordinary host memory and page-locks it itself with
``cudaHostRegister``; releasing a buffer ``cudaHostUnregister``s it. The real
footprint then equals the accounted bytes (tested against /proc RssAnon).
"""

from __future__ import annotations

import weakref
from collections import defaultdict
from dataclasses import dataclass

import torch

MB = 1 << 20


@dataclass(eq=False)
class PinnedBuf:
    tensor: torch.Tensor  # flat uint8, pinned
    size: int  # size-class bytes (>= requested)
    registered: bool = False

    _finalizer: object = None

    @staticmethod
    def allocate(size: int, pin: bool) -> "PinnedBuf":
        t = torch.empty(size, dtype=torch.uint8)
        buf = PinnedBuf(t, size)
        if pin:
            err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), size, 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister failed: {int(err)} {err}")
            buf.registered = True
            # The memory must be unregistered before it goes back to malloc,
            # even if the pool is garbage-collected without clear(); otherwise
            # a later allocation at the same address fails as "already registered".
            buf._finalizer = weakref.finalize(t, _unregister, t.data_ptr())
        return buf

    def release(self) -> None:
        if self._finalizer is not None:
            self._finalizer()  # unregisters exactly once
        self.registered = False
        self.tensor = None


def _unregister(ptr: int) -> None:
    torch.cuda.cudart().cudaHostUnregister(ptr)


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
            self._free[k].pop().release()
            self.free_bytes -= k
            self.stats["release_idle"] += 1
        buf = PinnedBuf.allocate(size, self.pin)
        self.in_use_bytes += size
        self.stats["new_alloc"] += 1
        return buf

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
        for buf, _ in self._pending:
            buf.release()
        for lst in self._free.values():
            for buf in lst:
                buf.release()
        self._pending.clear()
        self._free.clear()
        self.pending_bytes = 0
        self.free_bytes = 0


def process_rss() -> dict:
    """Resident memory of this process. On WSL2 pinned memory shows up as RssShmem."""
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
