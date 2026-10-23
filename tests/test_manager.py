"""Policy/state tests for SessionCacheManager with small fake KV tensors.

These run on CPU (``device='cpu'``, sync_pageable backend) and verify index,
LRU, budgets and prefix logic only. They do NOT count as CUDA correctness;
see test_gpu_transfer.py and test_gpu_model.py for that.
"""

import pytest
import torch

from kvtier.kv import KVLayout, kv_crop, kv_storage_bytes
from kvtier.session_cache import CacheConfig, SessionCacheManager, State
from kvtier.transfer import SyncPageableTransfer

L, H, D = 2, 2, 4
ID = ("fake-model", "rev", "float32")


def make_kv(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(1, H, T, D, generator=g), torch.randn(1, H, T, D, generator=g)) for _ in range(L)]


def nbytes(T):
    return 2 * L * H * T * D * 4


def mgr(gpu_tokens, cpu_tokens=0):
    tr = SyncPageableTransfer("cpu", nbytes(cpu_tokens)) if cpu_tokens else None
    cfg = CacheConfig(nbytes(gpu_tokens), nbytes(cpu_tokens), "sync_pageable" if cpu_tokens else "none")
    return SessionCacheManager(cfg, ID, tr)


def toks(T, base=0):
    return list(range(base, base + T))


def test_no_cache_policy_drops_everything():
    m = mgr(0)
    assert m.release("a", toks(10), make_kv(10)) == "dropped"
    r = m.acquire("a", toks(12))
    assert r.kv is None and r.action == "evicted_miss"


def test_gpu_hit_reuses_prefix_and_transfers_ownership():
    m = mgr(100)
    kv = make_kv(10)
    m.release("a", toks(10), kv)
    r = m.acquire("a", toks(15))
    assert r.action == "gpu_hit" and r.reused_tokens == 10
    assert r.kv[0][0] is kv[0][0]  # zero-copy hand-off
    assert "a" not in m.entries  # executor now owns it exclusively
    assert m.acquire("a", toks(15)).action == "evicted_miss"


def test_reuse_capped_so_one_token_is_fed():
    m = mgr(100)
    m.release("a", toks(10), make_kv(10))
    r = m.acquire("a", toks(10))  # identical tokens: must still feed one
    assert r.reused_tokens == 9 and r.partial
    assert r.kv[0][0].shape[-2] == 9


def test_partial_prefix_mismatch_crops_and_full_mismatch_misses():
    m = mgr(100)
    kv = make_kv(10)
    m.release("a", toks(10), kv)
    new = toks(6) + [999, 998, 997, 996]
    r = m.acquire("a", new)
    assert r.reused_tokens == 6 and r.partial
    assert torch.equal(r.kv[1][1], kv[1][1][..., :6, :])
    assert kv_storage_bytes(r.kv) == nbytes(6)  # crop owns its memory, no hidden view

    m.release("b", toks(10), make_kv(10))
    r = m.acquire("b", [5] + toks(9))
    assert r.kv is None and r.action == "mismatch_miss"


def test_session_isolation():
    m = mgr(100)
    m.release("a", toks(10), make_kv(10, seed=1))
    m.release("b", toks(10, base=50), make_kv(10, seed=2))
    r = m.acquire("b", toks(12, base=50))
    assert torch.equal(r.kv[0][0], make_kv(10, seed=2)[0][0])


def test_identity_mismatch_is_never_reused():
    m = mgr(100)
    m.release("a", toks(10), make_kv(10))
    m.identity = ("other-model", "rev", "float32")
    assert m.acquire("a", toks(12)).action == "mismatch_miss"


def test_lru_eviction_drops_oldest_within_budget():
    m = mgr(25)  # room for two entries of 10
    for s in "abc":
        m.release(s, toks(10), make_kv(10))
    assert list(m.entries) == ["b", "c"]
    assert m.gpu_bytes() <= nbytes(25)
    assert m.acquire("a", toks(11)).action == "evicted_miss"


def test_lru_respects_recency_after_hit():
    m = mgr(25)
    m.release("a", toks(10), make_kv(10))
    m.release("b", toks(10), make_kv(10))
    r = m.acquire("a", toks(10) + [7])
    m.release("a", toks(10) + [7, 8], [(torch.cat([k, k[..., :2, :]], -2), torch.cat([v, v[..., :2, :]], -2)) for k, v in r.kv])
    m.release("c", toks(10), make_kv(10))  # evicts b, not a
    assert "a" in m.entries and "b" not in m.entries


def test_budget_boundary_exact_fit():
    m = mgr(20)
    m.release("a", toks(10), make_kv(10))
    m.release("b", toks(10), make_kv(10))
    assert set(m.entries) == {"a", "b"} and m.gpu_bytes() == nbytes(20)


def test_offload_to_cpu_and_restore_bitwise():
    m = mgr(15, cpu_tokens=40)
    kv_a = make_kv(10, seed=3)
    ref = [(k.clone(), v.clone()) for k, v in kv_a]
    m.release("a", toks(10), kv_a)
    m.release("b", toks(10), make_kv(10))
    assert m.entries["a"].state is State.CPU and m.entries["b"].state is State.GPU
    r = m.acquire("a", toks(12))
    assert r.action == "cpu_hit" and r.reused_tokens == 10
    for (k, v), (rk, rv) in zip(r.kv, ref):
        assert torch.equal(k, rk) and torch.equal(v, rv)
    assert m.cpu_bytes() == 0  # CPU copy released after restore


def test_cpu_tier_lru_and_final_miss():
    m = mgr(10, cpu_tokens=20)  # GPU: 1 entry, CPU: 2 entries
    for s in "abcd":
        m.release(s, toks(10), make_kv(10))
    states = {s: e.state for s, e in m.entries.items()}
    assert states == {"b": State.CPU, "c": State.CPU, "d": State.GPU}
    assert m.cpu_bytes() <= nbytes(20)
    assert m.acquire("a", toks(11)).action == "evicted_miss"


def test_oversize_entry_goes_to_cpu_or_is_dropped():
    m = mgr(10, cpu_tokens=40)
    assert m.release("big", toks(30), make_kv(30)) == "cpu"
    assert m.gpu_bytes() == 0
    m2 = mgr(10, cpu_tokens=20)
    assert m2.release("big", toks(30), make_kv(30)) == "dropped"
    assert m2.cpu_bytes() == 0


def test_replace_and_clear_release_resources():
    m = mgr(15, cpu_tokens=40)
    m.release("a", toks(10), make_kv(10))
    m.release("b", toks(10), make_kv(10))
    m.release("a", toks(12), make_kv(12))  # replaces the CPU copy of a
    assert m.entries["a"].tokens == toks(12)
    m.clear()
    assert m.gpu_bytes() == 0 and m.cpu_bytes() == 0 and not m.entries


def test_layout_views_roundtrip():
    kv = make_kv(7)
    lay = KVLayout.of(kv)
    flat = torch.empty(lay.total_bytes, dtype=torch.uint8)
    for (dk, dv), (k, v) in zip(lay.views(flat), kv):
        dk.copy_(k)
        dv.copy_(v)
    for (dk, dv), (k, v) in zip(lay.views(flat), kv):
        assert torch.equal(dk, k) and torch.equal(dv, v)
    assert lay.total_bytes == nbytes(7)


def test_kv_crop_is_owned():
    kv = make_kv(10)
    c = kv_crop(kv, 4)
    assert c[0][0].untyped_storage().data_ptr() != kv[0][0].untyped_storage().data_ptr()
