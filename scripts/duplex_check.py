"""Do H2D and D2H copies on two streams run concurrently on this machine?

On the lab machine (RTX 5070 under WSL2) they do not: 150 MB H2D 3.3 ms,
D2H 5.0 ms, both at once 8.1 ms (serial 8.3 ms). This explains why async
offload without prefetch has a slightly *higher* TTFT than sync-pinned: the
restore of the next session queues behind the previous request's offload.
Writes results/duplex_check.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvtier.provenance import provenance  # noqa: E402

N = 150 << 20


def pinned():
    t = torch.empty(N, dtype=torch.uint8)
    torch.cuda.cudart().cudaHostRegister(t.data_ptr(), N, 0)
    return t


def timed(f):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def main():
    pa, pb = pinned(), pinned()
    ga = torch.empty(N, dtype=torch.uint8, device="cuda")
    gb = torch.empty(N, dtype=torch.uint8, device="cuda")
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

    def both():
        with torch.cuda.stream(s1):
            ga.copy_(pa, non_blocking=True)
        with torch.cuda.stream(s2):
            pb.copy_(gb, non_blocking=True)

    rows = []
    for _ in range(5):
        h = timed(lambda: ga.copy_(pa, non_blocking=True))
        d = timed(lambda: pb.copy_(gb, non_blocking=True))
        b = timed(both)
        rows.append(dict(h2d_ms=h, d2h_ms=d, concurrent_ms=b, serial_sum_ms=h + d))
    rows = rows[1:]  # first iteration is warmup
    out = dict(provenance=provenance(), bytes=N, rows=rows)
    Path("results/duplex_check.json").write_text(json.dumps(out, indent=2))
    for r in rows:
        print({k: round(v, 2) for k, v in r.items()})


if __name__ == "__main__":
    main()
