"""Model adapter: the only module that touches HF Transformers cache classes.

Pinned to transformers==4.57.1, where ``DynamicCache.layers[i]`` is a
``DynamicLayer`` holding ``.keys`` / ``.values`` of shape [B, H, T, D] and
``update()`` grows them with ``torch.cat`` (so every step produces new tensors
and nothing we hand out is mutated in place).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

from .kv import KV

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"


class ModelAdapter:
    def __init__(self, spec: ModelSpec = ModelSpec(), device: str = "cuda"):
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = getattr(torch, spec.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            dtype=self.dtype,
            attn_implementation=spec.attn_implementation,
        ).to(self.device)
        self.model.eval()
        cfg = self.model.config
        self.num_layers = cfg.num_hidden_layers
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        elem = torch.empty((), dtype=self.dtype).element_size()
        self.bytes_per_token = 2 * self.num_layers * self.kv_heads * self.head_dim * elem
        # Cache identity: KV is only reusable by the same weights, dtype and
        # attention layout. The token prefix is checked separately per entry.
        self.identity = (
            spec.model_id,
            spec.revision,
            spec.dtype,
            spec.attn_implementation,
            self.num_layers,
            self.kv_heads,
            self.head_dim,
            transformers.__version__,
        )

    # ------------------------------------------------------------ cache glue
    def new_cache(self, kv: KV | None = None) -> DynamicCache:
        """Wrap owned KV tensors in a DynamicCache without copying them.

        ``DynamicCache(ddp_cache_data=...)`` would call ``update()``, which does
        ``torch.cat([empty, k])`` and copies every layer once more.
        """
        if kv is None:
            return DynamicCache()
        layers = []
        for k, v in kv:
            layer = DynamicLayer()
            layer.lazy_initialization(k)
            layer.keys, layer.values = k, v
            layers.append(layer)
        return _cache_from_layers(layers)

    @staticmethod
    def kv_of(cache: DynamicCache) -> KV:
        return [(layer.keys, layer.values) for layer in cache.layers]

    # ---------------------------------------------------------------- forward
    @torch.inference_mode()
    def forward(self, ids: list[int], cache: DynamicCache, logits_to_keep: int = 1) -> torch.Tensor:
        """Run ids through the model, appending to ``cache``. Returns float logits [n, V]."""
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=logits_to_keep)
        return out.logits[0].float()


def _cache_from_layers(layers: list[DynamicLayer]) -> DynamicCache:
    cache = DynamicCache()
    cache.layers = layers
    return cache
