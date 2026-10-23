"""Replay workloads under each policy and record every request.

Example (the formal run in experiments/main.sh):
  python scripts/bench.py --workloads hot,interleaved,cold \
      --policies full-prefill,gpu-lru-recompute,gpu-cpu-lru-sync,gpu-cpu-lru-async \
      --gpu-budgets-mb 512,1536 --cpu-budget-mb 3072 --repeats 3 --out results/main

Each (workload, gpu budget, repeat) runs all policies in a rotated order, every
run starts from an empty cache (manager cleared, histories reset, allocator
cache emptied). Outputs:
  <out>/requests.jsonl  one line per request (+ run_id and config)
  <out>/runs.jsonl      one line per run (summary)
  <out>/meta.json       provenance, args, trace summaries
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
from kvtier.pinned_pool import mem_available  # noqa: E402
from kvtier.policies import MB, build_manager  # noqa: E402
from kvtier.provenance import provenance  # noqa: E402
from kvtier.runner import Executor  # noqa: E402
from kvtier.workload import WORKLOADS, WorkloadSpec, generate, trace_summary  # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(recs, wall_ms):
    ok = [r for r in recs if r.get("ok")]
    ttft = [r["ttft_ms"] for r in ok]
    revisit = [r for r in ok if r["turn"] > 0]
    actions = {}
    for r in ok:
        actions[r["action"]] = actions.get(r["action"], 0) + 1
    tr = lambda k: sum(r["transfer"].get(k, 0) for r in ok)  # noqa: E731
    mg = lambda k: sum(r["mgr"].get(k, 0) for r in ok)  # noqa: E731
    return dict(
        n=len(recs),
        n_ok=len(ok),
        n_failed=len(recs) - len(ok),
        wall_ms=wall_ms,
        sum_e2e_ms=sum(r["e2e_ms"] for r in ok),
        ttft_p50=pct(ttft, 50),
        ttft_p95=pct(ttft, 95),
        ttft_mean=statistics.mean(ttft) if ttft else None,
        revisit_ttft_p50=pct([r["ttft_ms"] for r in revisit], 50),
        revisit_ttft_p95=pct([r["ttft_ms"] for r in revisit], 95),
        release_ms_sum=sum(r["release_ms"] for r in ok),
        prefill_tokens=sum(r["prefill_tokens"] for r in ok),
        recompute_tokens=sum(r["recompute_tokens"] for r in ok),
        reused_tokens=sum(r["reused_tokens"] for r in ok),
        actions=actions,
        d2h_bytes=tr("d2h_bytes"),
        h2d_bytes=tr("h2d_bytes"),
        d2h_host_block_ms=tr("d2h_host_block_ms"),
        h2d_host_block_ms=tr("h2d_host_block_ms"),
        d2h_dev_ms=tr("d2h_dev_ms"),
        h2d_dev_ms=tr("h2d_dev_ms"),
        wait_d2h_ms=mg("wait_d2h_ms"),
        offloads=mg("offload"),
        prefetches=mg("prefetch"),
        drops_gpu=mg("drop_gpu_lru"),
        drops_cpu=mg("drop_cpu_lru"),
        peak_allocated=max((r["peak_allocated"] for r in ok), default=0),
        peak_reserved=max((r["peak_reserved"] for r in ok), default=0),
        max_gpu_idle_bytes=max((r["gpu_idle_bytes"] for r in ok), default=0),
        max_cpu_reserved_bytes=max((r["cpu_reserved_bytes"] for r in ok), default=0),
        max_rss_shmem=max((r["rss_shmem"] or 0 for r in ok), default=0),
        max_rss_anon=max((r["rss_anon"] or 0 for r in ok), default=0),
        greedy_match_rate=sum(r["greedy_match"] for r in ok) / max(1, sum(r["output_tokens"] for r in ok)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default="hot,interleaved,cold")
    ap.add_argument("--policies", default="full-prefill,gpu-lru-recompute,gpu-cpu-lru-sync,gpu-cpu-lru-async")
    ap.add_argument("--gpu-budgets-mb", default="512,1536")
    ap.add_argument("--cpu-budget-mb", type=int, default=3072)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = args.policies.split(",")
    # Host RAM guard: pinned memory exhausted the 15 GB WSL2 machine once.
    need = args.cpu_budget_mb * MB + 4 * 1024 * MB
    avail = mem_available()
    if avail < need:
        sys.exit(f"MemAvailable {avail/2**30:.1f} GiB < cpu budget + 4 GiB headroom ({need/2**30:.1f} GiB)")
    with gpu_lock():
        ad = ModelAdapter()
        traces = {}
        for w in args.workloads.split(","):
            spec = WORKLOADS[w]
            spec = WorkloadSpec(**{**spec.__dict__, "seed": args.seed})
            traces[w] = (spec, generate(spec))
        meta = dict(provenance=provenance(ad), args=vars(args),
                    workloads={w: dict(spec=s.__dict__, summary=trace_summary(t, ad.bytes_per_token))
                               for w, (s, t) in traces.items()})
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

        # warmup: kernels, cuBLAS handles, allocator, pinned pool code paths
        warm_spec = WorkloadSpec("warm", 3, 2, 2, 32, 64, 128, 8, "round_robin_shuffle", seed=123)
        for pol in policies:
            mgr, pf = build_manager(pol, ad.identity, ad.device, 64 * MB, 256 * MB)
            Executor(ad, mgr, prefetch_lookahead=pf).run_trace(generate(warm_spec))
            mgr.clear()

        freq = open(out / "requests.jsonl", "a")
        fruns = open(out / "runs.jsonl", "a")
        for w, (spec, trace) in traces.items():
            for budget_mb in [int(x) for x in args.gpu_budgets_mb.split(",")]:
                for rep in range(args.repeats):
                    order = policies[rep % len(policies):] + policies[: rep % len(policies)]
                    for pol in order:
                        run_id = f"{w}-g{budget_mb}-{pol}-r{rep}"
                        mgr, pf = build_manager(pol, ad.identity, ad.device, budget_mb * MB, args.cpu_budget_mb * MB)
                        ex = Executor(ad, mgr, prefetch_lookahead=pf)
                        if mgr.transfer is not None:
                            mgr.transfer.warmup()  # pinned arena registration is setup, not request cost
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        recs = ex.run_trace(trace)
                        wall = (time.perf_counter() - t0) * 1e3
                        cfg = dict(run_id=run_id, workload=w, policy=pol, gpu_budget_mb=budget_mb,
                                   cpu_budget_mb=args.cpu_budget_mb, repeat=rep)
                        for r in recs:
                            freq.write(json.dumps({**cfg, **r}) + "\n")
                        s = summarize(recs, wall)
                        pool = getattr(mgr.transfer, "pool", None)
                        s["pinned_pool"] = dict(pool.stats, arena_bytes=pool.arena_bytes) if pool is not None else None
                        s["mgr_stats_final"] = dict(mgr.stats)
                        fruns.write(json.dumps({**cfg, **s}) + "\n")
                        freq.flush()
                        fruns.flush()
                        print(f"{run_id:48s} wall={wall/1e3:6.2f}s ttft_p50={s['ttft_p50']:7.2f} p95={s['ttft_p95']:7.2f} "
                              f"recompute={s['recompute_tokens']:6d} h2d={s['h2d_bytes']/2**30:5.2f}G "
                              f"d2h={s['d2h_bytes']/2**30:5.2f}G fail={s['n_failed']} {s['actions']}", flush=True)
                        ex.reset()
                        del ex, mgr
        freq.close()
        fruns.close()


if __name__ == "__main__":
    main()
