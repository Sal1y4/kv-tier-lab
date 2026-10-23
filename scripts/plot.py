"""Figures and summary tables from results/ (cost curve + bench runs).

  python scripts/plot.py --bench results/main --cost results/cost_curve --out docs/figures
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (dataviz skill, light mode), fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
POLICY_ORDER = [
    "full-prefill",
    "gpu-lru-recompute",
    "gpu-cpu-lru-sync",
    "gpu-cpu-lru-sync-pinned",
    "gpu-cpu-lru-async",
    "gpu-cpu-lru-async-prefetch",
]
COLOR = {p: SERIES[i] for i, p in enumerate(POLICY_ORDER)}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_cost(cost_dir: Path, out: Path):
    d = json.loads((cost_dir / "cost_curve.json").read_text())
    rows = d["rows"]
    T = [r["history_tokens"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    style(ax)
    series = [
        ("Recompute: prefill history", "prefill_ms", SERIES[0]),
        ("Restore: H2D pinned", "h2d_pinned_ms", SERIES[1]),
        ("Restore: H2D pageable", "h2d_pageable_ms", SERIES[2]),
        ("Offload: D2H pinned", "d2h_pinned_ms", SERIES[3]),
    ]
    for label, key, c in series:
        y = [r[key] for r in rows]
        ax.plot(T, y, color=c, linewidth=2, marker="o", markersize=5, label=label)
        ax.annotate(f"{y[-1]:.0f} ms", (T[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(T, [str(t) for t in T])
    ax.set_xlabel("history length (tokens)", color=TEXT2)
    ax.set_ylabel("ms (log scale)", color=TEXT2)
    ax.set_title("Recompute vs. transfer cost, Qwen3-0.6B bf16, RTX 5070", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "cost_curve.png", dpi=160)
    plt.close(fig)

    lines = ["| history tokens | KV MB | recompute prefill ms | H2D pinned ms | H2D pageable ms | D2H pinned ms | D2H pageable ms | recompute / H2D pinned |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['history_tokens']} | {r['kv_bytes']/2**20:.0f} | {r['prefill_ms']:.1f} | {r['h2d_pinned_ms']:.2f} | "
                     f"{r['h2d_pageable_ms']:.2f} | {r['d2h_pinned_ms']:.2f} | {r['d2h_pageable_ms']:.2f} | "
                     f"{r['prefill_ms']/r['h2d_pinned_ms']:.0f}x |")
    return "\n".join(lines)


def load_runs(bench: Path):
    runs = [json.loads(l) for l in (bench / "runs.jsonl").read_text().splitlines() if l.strip()]
    groups = defaultdict(list)
    for r in runs:
        groups[(r["workload"], r["gpu_budget_mb"], r["policy"])].append(r)
    return runs, groups


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def plot_bench(bench: Path, out: Path, metric: str, title: str, fname: str):
    runs, groups = load_runs(bench)
    workloads = list(dict.fromkeys(r["workload"] for r in runs))
    budgets = sorted({r["gpu_budget_mb"] for r in runs})
    policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in runs)]
    fig, axes = plt.subplots(1, len(workloads), figsize=(4.0 * len(workloads), 4.0), facecolor=SURFACE, squeeze=False)
    width = 0.8 / len(policies)
    for ax, w in zip(axes[0], workloads):
        style(ax)
        for i, p in enumerate(policies):
            xs, ys, es = [], [], []
            for j, b in enumerate(budgets):
                m, s = agg([r[metric] for r in groups.get((w, b, p), [])])
                if m is None:
                    continue
                xs.append(j + (i - (len(policies) - 1) / 2) * width)
                ys.append(m)
                es.append(s)
            ax.bar(xs, ys, width=width * 0.9, color=COLOR[p], label=p, yerr=es,
                   error_kw=dict(ecolor=TEXT2, lw=0.8, capsize=2))
        ax.set_xticks(range(len(budgets)), [f"GPU idle budget\n{b} MB" for b in budgets])
        ax.set_title(w, color=TEXT, fontsize=10, loc="left")
        ax.set_ylabel("ms", color=TEXT2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=len(policies),
               frameon=False, fontsize=8, labelcolor=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out / fname, dpi=160)
    plt.close(fig)


def history_recompute(bench: Path) -> dict:
    """Prior-context tokens prefilled again, per run. The runner's
    ``recompute_tokens`` also counts the one last generated token of the previous
    turn, which never has KV and is always fed; that token is excluded here."""
    out = defaultdict(int)
    with open(bench / "requests.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("ok") and r["history_tokens"] > 0:
                out[r["run_id"]] += max(0, r["history_tokens"] - 1 - r["reused_tokens"])
    return out


def bench_table(bench: Path) -> str:
    runs, groups = load_runs(bench)
    hr = history_recompute(bench)
    keys = sorted(groups, key=lambda k: (k[0], k[1], POLICY_ORDER.index(k[2]) if k[2] in POLICY_ORDER else 99))
    lines = ["| workload | GPU budget MB | policy | runs | wall s | TTFT p50 ms | TTFT p95 ms | revisit TTFT p50 | history tokens recomputed | H2D GB | D2H GB | host blocked on copies ms | failed |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in keys:
        g = groups[k]
        f = lambda m: agg([r[m] for r in g])  # noqa: E731
        wall, ws = f("wall_ms")
        p50, s50 = f("ttft_p50")
        p95, s95 = f("ttft_p95")
        rv, _ = f("revisit_ttft_p50")
        blocked = statistics.mean(r["d2h_host_block_ms"] + r["h2d_host_block_ms"] + r["wait_d2h_ms"] for r in g)
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {len(g)} | {wall/1e3:.2f} ± {ws/1e3:.2f} | {p50:.1f} ± {s50:.1f} | {p95:.1f} ± {s95:.1f} | "
            f"{rv:.1f} | {statistics.mean(hr[r['run_id']] for r in g):.0f} | "
            f"{statistics.mean(r['h2d_bytes'] for r in g)/2**30:.2f} | {statistics.mean(r['d2h_bytes'] for r in g)/2**30:.2f} | "
            f"{blocked:.0f} | {sum(r['n_failed'] for r in g)} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="results/main")
    ap.add_argument("--cost", default="results/cost_curve")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = []
    if Path(args.cost, "cost_curve.json").exists():
        md += ["## Cost curve", "", plot_cost(Path(args.cost), out), ""]
    if Path(args.bench, "runs.jsonl").exists():
        b = Path(args.bench)
        plot_bench(b, out, "revisit_ttft_p50", "TTFT p50 of revisits (turn > 0), mean ± sd over repeats", "ttft_revisit_p50.png")
        plot_bench(b, out, "ttft_p95", "TTFT p95 (all requests), mean ± sd over repeats", "ttft_p95.png")
        plot_bench(b, out, "wall_ms", "Total trace wall time, mean ± sd over repeats", "wall_time.png")
        md += ["## Bench", "", bench_table(b), ""]
    (out / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
