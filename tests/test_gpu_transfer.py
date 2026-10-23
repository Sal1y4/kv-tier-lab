"""Real CUDA tests for the transfer backends and in-flight states (no model)."""

import random

import pytest
import torch

from kvtier.session_cache import CacheConfig, SessionCacheManager, State
from kvtier.transfer import make_transfer

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

# Real Qwen3-0.6B layout: 28 layers, 8 KV heads, head_dim 128, bf16.
L, H, D = 28, 8, 128
BPT = 2 * L * H * D * 2
ID = ("fake", "rev", "bfloat16")
BACKENDS = ["sync_pageable", "sync_pinned", "async"]


def make_kv(T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [
        (
            torch.randn(1, H, T, D, generator=g, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, H, T, D, generator=g, device="cuda", dtype=torch.bfloat16),
        )
        for _ in range(L)
    ]


def clone(kv):
    return [(k.clone(), v.clone()) for k, v in kv]


def assert_kv_equal(a, b):
    assert len(a) == len(b)
    for (k1, v1), (k2, v2) in zip(a, b):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)


def mgr(backend, gpu_tokens, cpu_tokens):
    cfg = CacheConfig(gpu_tokens * BPT, cpu_tokens * BPT, backend)
    tr = make_transfer(backend, "cuda", cfg.cpu_budget_bytes)
    tr.warmup()  # register the pinned arena up front, as the benchmark does;
    # lazily registering inside the first offload stalls the host long enough
    # to hide the stream races the tests below are meant to catch.
    return SessionCacheManager(cfg, ID, tr)


def scribble(n_tensors=40, T=512):
    """Allocate and overwrite fresh GPU memory on the compute stream.

    If any backend freed a buffer that a copy stream was still reading or
    writing, the caching allocator would hand that memory out here and the
    restored KV would be corrupted.
    """
    junk = [torch.full((1, H, T, D), 7.0, device="cuda", dtype=torch.bfloat16) for _ in range(n_tensors)]
    return junk


@pytest.mark.parametrize("backend", BACKENDS)
def test_offload_restore_roundtrip_bitwise(backend):
    m = mgr(backend, gpu_tokens=600, cpu_tokens=4000)
    ref = {}
    for i, s in enumerate("abcd"):
        kv = make_kv(500, seed=i)
        ref[s] = clone(kv)
        m.release(s, list(range(500)), kv)
        del kv
        scribble()
    m.transfer.synchronize()
    m.poll()
    assert m.entries["d"].state is State.GPU
    assert all(m.entries[s].state is State.CPU for s in "abc")
    for s in "abcd":
        r = m.acquire(s, list(range(501)))
        assert r.action in ("gpu_hit", "cpu_hit")
        scribble()
        torch.cuda.synchronize()
        assert_kv_equal(r.kv, ref[s])


def test_async_reacquire_during_d2h_uses_gpu_copy():
    m = mgr("async", gpu_tokens=1000, cpu_tokens=8000)
    kv_a = make_kv(900, seed=1)
    ref = clone(kv_a)
    m.release("a", list(range(900)), kv_a)
    del kv_a
    m.release("b", list(range(900)), make_kv(900, seed=2))  # evicts a via async D2H
    assert m.entries["a"].state in (State.D2H, State.CPU)
    was_inflight = m.entries["a"].state is State.D2H
    r = m.acquire("a", list(range(901)))
    assert r.action == ("d2h_hit" if was_inflight else "cpu_hit")
    scribble()
    torch.cuda.synchronize()
    assert_kv_equal(r.kv, ref)


def test_async_prefetch_then_acquire():
    m = mgr("async", gpu_tokens=1000, cpu_tokens=8000)
    kv_a = make_kv(900, seed=1)
    ref = clone(kv_a)
    m.release("a", list(range(900)), kv_a)
    del kv_a
    m.release("b", list(range(900)), make_kv(900, seed=2))
    m.transfer.synchronize()
    m.poll()
    # Prefetching a needs room: b must be offloaded first (prefetch waits for it).
    assert m.prefetch("a")
    assert m.entries["a"].state is State.H2D
    assert m.entries["b"].state in (State.D2H, State.CPU)
    junk = scribble()
    r = m.acquire("a", list(range(901)))
    assert r.action == "prefetch_hit"
    # Compute-stream kernels that read r.kv must see the restored data.
    s = sum(float(k.float().sum()) for k, _ in r.kv)
    s_ref = sum(float(k.float().sum()) for k, _ in ref)
    assert s == s_ref
    assert_kv_equal(r.kv, ref)
    del junk


@pytest.mark.parametrize("backend", ["sync_pinned", "async"])
def test_stress_random_cycles_with_buffer_reuse(backend):
    """Many offload/restore cycles of varying sizes through a tight pinned pool."""
    rng = random.Random(0)
    m = mgr(backend, gpu_tokens=1200, cpu_tokens=2500)
    ref, lengths = {}, {}
    sessions = [f"s{i}" for i in range(8)]
    for step in range(120):
        s = rng.choice(sessions)
        if s in lengths:
            r = m.acquire(s, list(range(lengths[s] + 1)))
            if r.kv is not None:
                assert r.reused_tokens == lengths[s]
                torch.cuda.synchronize()
                assert_kv_equal(r.kv, ref[s]), (step, s, r.action)
        T = rng.randint(64, 700)
        kv = make_kv(T, seed=step)
        ref[s], lengths[s] = clone(kv), T
        m.release(s, list(range(T)), kv)
        del kv
        if rng.random() < 0.5 and backend == "async":
            m.prefetch(rng.choice(sessions))
        scribble(8, 256)
        assert m.cpu_bytes() <= m.cfg.cpu_budget_bytes
    pool = m.transfer.pool
    assert pool.stats["alloc"] > 20 and pool.arena_bytes == pool.capacity  # ranges recycled in one arena
    m.clear()
    assert m.gpu_bytes() == 0 and pool.in_use_bytes == 0 and pool.pending_bytes == 0


def _busy_compute(n=30, size=4096):
    """Queue a few hundred ms of work on the current (compute) stream."""
    a = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)
    for _ in range(n):
        a = (a @ a).clamp_(-1, 1)
    return a


def test_async_d2h_waits_for_producer_kernels():
    """Rule 1: the copy stream must not read KV before compute finishes writing it."""
    _busy_compute(2)
    m = mgr("async", gpu_tokens=1000, cpu_tokens=8000)
    torch.cuda.synchronize()
    kv = [(torch.zeros(1, H, 900, D, device="cuda", dtype=torch.bfloat16),
           torch.zeros(1, H, 900, D, device="cuda", dtype=torch.bfloat16)) for _ in range(L)]
    _busy_compute()
    for i, (k, v) in enumerate(kv):  # queued behind the busy work
        k.fill_(i + 1)
        v.fill_(-(i + 1))
    m.release("a", list(range(900)), kv)
    del kv
    m.release("b", list(range(900)), make_kv(900, seed=2))  # async D2H of a, host does not wait
    m.transfer.synchronize()
    m.poll()
    assert m.entries["a"].state is State.CPU
    r = m.acquire("a", list(range(901)))
    torch.cuda.synchronize()
    for i, (k, v) in enumerate(r.kv):
        assert bool((k == i + 1).all()) and bool((v == -(i + 1)).all())


def test_async_restored_buffer_not_recycled_while_compute_reads_it():
    """Rule 2: record_stream keeps the H2D buffer alive for pending compute reads."""
    _busy_compute(2)  # warm up cuBLAS so the timed section really queues asynchronously
    torch.cuda.synchronize()
    m = mgr("async", gpu_tokens=1000, cpu_tokens=8000)
    ref = {}
    for i, s in enumerate("abc"):
        kv = make_kv(900, seed=10 + i)
        ref[s] = clone(kv)
        m.release(s, list(range(900)), kv)
        del kv
    m.transfer.synchronize()
    m.poll()
    assert m.entries["a"].state is State.CPU and m.entries["b"].state is State.CPU
    r = m.acquire("a", list(range(901)))  # H2D on the copy stream, compute waits on the event
    _busy_compute()
    # Keep the number of queued kernels small: on this WSL2 machine a deep
    # launch queue delays copy-stream submission and would hide the race.
    k_last = r.kv[-1][1]  # last bytes of the restored buffer
    total = k_last.float().sum()  # queued behind the busy work
    del r, k_last  # host drops the last reference while compute has not read it yet
    m.acquire("b", list(range(901)))  # next H2D allocation on the copy stream
    expected = float(ref["a"][-1][1].float().sum())
    torch.cuda.synchronize()
    assert abs(float(total) - expected) <= 1e-3 * max(1.0, abs(expected))


def test_prefetched_entry_is_pinned_until_acquired():
    m = mgr("async", gpu_tokens=1000, cpu_tokens=8000)
    m.release("a", list(range(900)), make_kv(900, seed=1))
    m.release("b", list(range(900)), make_kv(900, seed=2))  # a -> CPU
    m.transfer.synchronize()
    m.poll()
    assert m.prefetch("a")  # b -> CPU to make room
    # The running request (c) finishes before a's request arrives.
    placed = m.release("c", list(range(900)), make_kv(900, seed=3))
    assert placed in ("d2h", "cpu") and m.stats["release_no_room"] == 1
    assert m.entries["a"].state in (State.H2D, State.GPU)
    assert m.acquire("a", list(range(901))).action == "prefetch_hit"


def test_pinned_pool_real_footprint_stays_within_capacity():
    """Freed pinned memory must go back to the OS, not pile up in PyTorch's host cache."""
    from kvtier.pinned_pool import PinnedPool, process_rss

    rss = lambda: sum(process_rss().values())  # noqa: E731  (RssAnon + RssShmem)
    base = rss()
    cap = 512 << 20
    pool = PinnedPool(cap)
    rng = random.Random(0)
    for _ in range(40):
        b = pool.alloc(rng.randint(8, 240) << 20)  # many different size classes
        assert b is not None
        b.tensor[::4096].fill_(1)  # touch pages so they are resident
        pool.free(b)
        assert pool.reserved_bytes <= cap
    grown = rss() - base
    assert grown <= cap + (64 << 20), grown / 2**20
    pool.clear()
