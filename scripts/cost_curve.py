"""Recompute vs. transfer cost as a function of history length.

For each history length T we measure, on the real model:
* prefill_ms        : prefill T tokens from scratch (cost of a miss = recompute)
* turn_cached_ms    : prefill a 256-token new turn on top of T cached tokens
* turn_recompute_ms : prefill T + 256 tokens from scratch (same turn after a miss)
* d2h/h2d ms        : moving T tokens of KV between GPU and pageable/pinned host memory
Each value is the median of N timed repetitions after warmup, measured with
torch.cuda.synchronize() + perf_counter (host wall time).

Output: results/cost_curve/cost_curve.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvtier.adapter import ModelAdapter  # noqa: E402
from kvtier.gpu_lock import gpu_lock  # noqa: E402
from kvtier.kv import KVLayout  # noqa: E402
from kvtier.provenance import provenance  # noqa: E402


def timed(fn, reps):
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="128,256,512,1024,2048,4096,8192")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--turn", type=int, default=256)
    ap.add_argument("--out", default="results/cost_curve")
    args = ap.parse_args()

    with gpu_lock():
        ad = ModelAdapter()
        g = torch.Generator().manual_seed(0)
        rows = []
        lengths = [int(x) for x in args.lengths.split(",")]
        max_bytes = max(lengths) * ad.bytes_per_token
        # One host buffer of each kind, reused for every length (see pinned_pool.py:
        # freed pinned memory is cached by PyTorch, per-length buffers piled up).
        pinned_all = torch.empty(max_bytes, dtype=torch.uint8, pin_memory=True)
        pageable_all = torch.empty(max_bytes, dtype=torch.uint8)
        warm = torch.randint(1000, 150000, (512,), generator=g).tolist()
        for _ in range(3):
            ad.forward(warm, ad.new_cache())
        for T in lengths:
            ids = torch.randint(1000, 150000, (T + args.turn,), generator=g).tolist()
            hist, turn = ids[:T], ids[T:]
            prefill_ms, prefill_all = timed(lambda: ad.forward(hist, ad.new_cache()), args.reps)
            c = ad.new_cache()
            ad.forward(hist, c)
            kv = ad.kv_of(c)
            cached_ms, _ = timed(lambda: ad.forward(turn, ad.new_cache(list(kv))), args.reps)
            recompute_ms, _ = timed(lambda: ad.forward(ids, ad.new_cache()), args.reps)

            lay = KVLayout.of(kv)
            n = lay.total_bytes
            pinned = pinned_all[:n]
            pageable = pageable_all[:n]
            gpu_flat = torch.empty(n, dtype=torch.uint8, device="cuda")

            def d2h(dst):
                for (dk, dv), (k, v) in zip(lay.views(dst), kv):
                    dk.copy_(k, non_blocking=True)
                    dv.copy_(v, non_blocking=True)

            res = {}
            for name, buf in [("pinned", pinned), ("pageable", pageable)]:
                res[f"d2h_{name}_ms"] = timed(lambda: d2h(buf), args.reps)[0]
                res[f"h2d_{name}_ms"] = timed(lambda: gpu_flat.copy_(buf, non_blocking=True), args.reps)[0]
            torch._C._host_emptyCache()
            t0 = time.perf_counter()
            tmp = torch.empty(n, dtype=torch.uint8, pin_memory=True)
            res["pin_alloc_ms"] = (time.perf_counter() - t0) * 1e3
            del tmp
            torch._C._host_emptyCache()
            row = dict(history_tokens=T, kv_bytes=n, prefill_ms=prefill_ms, prefill_samples=prefill_all,
                       turn_tokens=args.turn, turn_cached_ms=cached_ms, turn_recompute_ms=recompute_ms, **res)
            row["h2d_pinned_GBps"] = n / res["h2d_pinned_ms"] / 1e6
            row["d2h_pinned_GBps"] = n / res["d2h_pinned_ms"] / 1e6
            rows.append(row)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k != "prefill_samples"}))
            del c, kv, pinned, pageable, gpu_flat
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cost_curve.json").write_text(json.dumps(dict(provenance=provenance(ad), args=vars(args), rows=rows), indent=2))


if __name__ == "__main__":
    main()
