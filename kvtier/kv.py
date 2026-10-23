"""KV tensor helpers shared by the cache manager and transfer backends.

A session's KV is represented as ``list[tuple[key, value]]`` with one pair per
decoder layer, each tensor shaped ``[batch=1, kv_heads, seq_len, head_dim]``.
This mirrors HF ``DynamicLayer.keys/values`` but is independent of HF classes,
so everything below the model adapter stays version-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

KV = list[tuple[torch.Tensor, torch.Tensor]]


def kv_storage_bytes(kv: KV) -> int:
    """Bytes actually held by the KV tensors' storages (deduplicated).

    Counting ``numel * element_size`` would under-count views of a larger
    buffer (e.g. after ``crop``) and double-count tensors that share storage.
    """
    seen: dict[int, int] = {}
    for k, v in kv:
        for t in (k, v):
            s = t.untyped_storage()
            seen[s.data_ptr()] = s.nbytes()
    return sum(seen.values())


def kv_seq_len(kv: KV) -> int:
    return 0 if not kv else kv[0][0].shape[-2]


def kv_crop(kv: KV, n: int) -> KV:
    """Keep the first ``n`` positions, materialised as new owned tensors.

    ``.contiguous()`` alone would return the view unchanged when it already is
    contiguous in memory, so we clone to drop the reference to the old storage.
    """
    return [(k[..., :n, :].clone(), v[..., :n, :].clone()) for k, v in kv]


@dataclass(frozen=True)
class KVLayout:
    """Shape/dtype of a session's KV, used to pack it into one flat buffer."""

    num_layers: int
    shape: tuple[int, int, int, int]  # (1, kv_heads, seq_len, head_dim)
    dtype: torch.dtype

    @staticmethod
    def of(kv: KV) -> "KVLayout":
        k = kv[0][0]
        return KVLayout(len(kv), tuple(k.shape), k.dtype)

    @property
    def seq_len(self) -> int:
        return self.shape[2]

    @property
    def tensor_bytes(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n * torch.empty((), dtype=self.dtype).element_size()

    @property
    def total_bytes(self) -> int:
        return 2 * self.num_layers * self.tensor_bytes

    def views(self, flat_u8: torch.Tensor) -> KV:
        """Interpret ``flat_u8[:total_bytes]`` as per-layer (k, v) views.

        Layout is [layer][k|v][1, H, T, D], so each view is contiguous.
        """
        t = flat_u8[: self.total_bytes].view(self.dtype).view(self.num_layers, 2, *self.shape)
        return [(t[i, 0], t[i, 1]) for i in range(self.num_layers)]


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    ta = torch.as_tensor(a[:n])
    tb = torch.as_tensor(b[:n])
    diff = (ta != tb).nonzero()
    return n if diff.numel() == 0 else int(diff[0])
