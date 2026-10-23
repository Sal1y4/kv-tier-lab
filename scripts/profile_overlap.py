"""Profiler evidence for (or against) copy/compute overlap.

Runs the same trace segment under two policies with torch.profiler and
measures, from the CUDA timeline, how much memcpy time ran concurrently with
kernels on another stream:

  overlap_ratio = |memcpy intervals ∩ kernel intervals| / |memcpy intervals|

sync_pinned should be ~0 (the host waits for each copy before launching more
compute); async-prefetch should be > 0 if the hardware/driver overlaps.

Outputs results/profile/<policy>.trace.json (open in chrome://tracing or
https://ui.perfetto.dev) and results/profile/overlap.json.
"""

import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvtier.adapter import ModelAdapter  # noqa: E402
from kvtier.gpu_lock import gpu_lock  # noqa: E402
from kvtier.policies import MB, build_manager  # noqa: E402
from kvtier.provenance import provenance  # noqa: E402
from kvtier.runner import Executor  # noqa: E402
from kvtier.workload import WORKLOADS, generate  # noqa: E402


def union(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def analyze(trace_path: Path) -> dict:
    ev = json.loads(trace_path.read_text())["traceEvents"]
    copies = {"HtoD": [], "DtoH": []}
    kernels = []
    for e in ev:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat, name = e.get("cat", ""), e.get("name", "")
        iv = (e["ts"], e["ts"] + e["dur"])
        if cat == "gpu_memcpy":
            if "HtoD" in name:
                copies["HtoD"].append(iv)
            elif "DtoH" in name:
                copies["DtoH"].append(iv)
        elif cat == "kernel":
            kernels.append(iv)
    k = union(kernels)
    res = {}
    for d, ivs in copies.items():
        u = union(ivs)
        res[d] = dict(copy_us=length(u), overlapped_us=intersect(u, k),
                      overlap_ratio=(intersect(u, k) / length(u)) if u else None, n=len(ivs))
    res["kernel_us"] = length(k)
    return res


def main():
    out = Path("results/profile")
    out.mkdir(parents=True, exist_ok=True)
    with gpu_lock():
        ad = ModelAdapter()
        trace = generate(WORKLOADS["interleaved"])
        # Fill caches first, then profile a short steady-state window. Only CUDA
        # activity is recorded: a 16-request CPU+CUDA trace grew the process to
        # 11 GB and was OOM-killed on this 15 GB host.
        warm, seg = trace[:48], trace[48:52]
        report = dict(provenance=provenance(ad), window="interleaved requests 48..51, GPU budget 512 MB, CPU 3072 MB")
        for pol in ["gpu-cpu-lru-sync-pinned", "gpu-cpu-lru-async", "gpu-cpu-lru-async-prefetch"]:
            mgr, pf = build_manager(pol, ad.identity, ad.device, 512 * MB, 3072 * MB)
            mgr.transfer.warmup()
            ex = Executor(ad, mgr, prefetch_lookahead=pf)
            ex.run_trace(warm)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                recs = ex.run_trace(seg)
                torch.cuda.synchronize()
            p = out / f"{pol}.trace.json"
            prof.export_chrome_trace(str(p))
            r = analyze(p)
            r["ttft_ms"] = [round(x["ttft_ms"], 2) for x in recs]
            r["actions"] = [x["action"] for x in recs]
            report[pol] = r
            print(pol, json.dumps({k: v for k, v in r.items() if k in ("HtoD", "DtoH")}))
            ex.reset()
            del ex, mgr
        (out / "overlap.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
