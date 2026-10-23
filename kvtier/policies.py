"""Named policies compared in the experiments."""

from __future__ import annotations

from .session_cache import CacheConfig, SessionCacheManager
from .transfer import make_transfer

GB = 1 << 30
MB = 1 << 20

# name -> (uses gpu cache, transfer backend, prefetch)
POLICIES = {
    "full-prefill": (False, "none", False),
    "gpu-lru-recompute": (True, "none", False),
    "gpu-cpu-lru-sync": (True, "sync_pageable", False),
    "gpu-cpu-lru-sync-pinned": (True, "sync_pinned", False),
    "gpu-cpu-lru-async": (True, "async", False),
    "gpu-cpu-lru-async-prefetch": (True, "async", True),
}


def build_manager(policy: str, identity: tuple, device, gpu_budget: int, cpu_budget: int):
    use_gpu, transfer_name, prefetch = POLICIES[policy]
    cfg = CacheConfig(
        gpu_budget_bytes=gpu_budget if use_gpu else 0,
        cpu_budget_bytes=cpu_budget if transfer_name != "none" else 0,
        transfer=transfer_name,
        prefetch=prefetch,
    )
    transfer = make_transfer(transfer_name, device, cfg.cpu_budget_bytes)
    return SessionCacheManager(cfg, identity, transfer), prefetch
