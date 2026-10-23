"""Terminal demo: three real chat sessions interleaved on a tight GPU budget.

  python scripts/demo.py                       # async + prefetch, narrated
  python scripts/demo.py --policy full-prefill # same script without caching
  python scripts/demo.py --compare             # both, then a TTFT table

Each turn prints where the session's history KV came from (GPU hit, CPU
restore, prefetched, or recomputed), how many tokens were reused vs prefilled,
TTFT, and the GPU/CPU tier occupancy afterwards. Generation is real greedy
decoding with Qwen3-0.6B.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvtier.adapter import ModelAdapter  # noqa: E402
from kvtier.gpu_lock import gpu_lock  # noqa: E402
from kvtier.policies import MB, build_manager  # noqa: E402
from kvtier.runner import Executor, Request  # noqa: E402
from kvtier.session_cache import State  # noqa: E402

SYSTEM = "You are a concise assistant. Answer in at most three sentences."
# Long opening context per session so that history recompute is expensive.
DOCS = {
    "alice": "Here are my notes on GPU memory hierarchies: " + "registers, shared memory, L2 cache, HBM; " * 120,
    "bob": "Here is a log from my training job: " + "step loss=2.31 lr=3e-4 grad_norm=1.02; " * 120,
    "carol": "Here is my reading list on serving systems: " + "vLLM, SGLang, TensorRT-LLM, LMCache; " * 120,
}
SCRIPT = [
    ("alice", "Summarize my notes in one sentence."),
    ("bob", "Is the loss going down in this log?"),
    ("carol", "Which of these systems focuses on KV cache storage?"),
    ("alice", "Which level is the fastest?"),
    ("bob", "What learning rate am I using?"),
    ("carol", "Which one is from Berkeley?"),
    ("alice", "And which one is the largest?"),
    ("bob", "Suggest one thing to try next."),
    ("carol", "Give me a one-line summary of the list."),
]

C = dict(gpu_hit="\033[32m", prefetch_hit="\033[36m", cpu_hit="\033[33m", d2h_hit="\033[33m",
         miss="\033[90m", evicted_miss="\033[31m", mismatch_miss="\033[31m")
LABEL = dict(gpu_hit="GPU hit", prefetch_hit="prefetched", cpu_hit="CPU restore", d2h_hit="GPU (offload in flight)",
             miss="new session", evicted_miss="recomputed", mismatch_miss="prefix mismatch")
RST = "\033[0m"


def build_requests(tok):
    reqs, started = [], set()
    for i, (sid, text) in enumerate(SCRIPT):
        if sid not in started:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": DOCS[sid] + "\n\n" + text}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
            started.add(sid)
        else:
            # token-level continuation: "\n" after the previous <|im_end|>, then the new user turn
            ids = tok.encode("\n", add_special_tokens=False) + tok.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
        reqs.append(Request(sid, i, ids, None, max_new_tokens=48, eos_token_id=tok.eos_token_id))
    return reqs


def tiers(mgr):
    parts = []
    for sid, e in mgr.entries.items():
        parts.append(f"{sid}:{'GPU' if e.state in (State.GPU, State.H2D) else 'CPU'}")
    return " ".join(parts) or "-"


def run(ad, policy, gpu_mb, cpu_mb, narrate=True):
    mgr, pf = build_manager(policy, ad.identity, ad.device, gpu_mb * MB, cpu_mb * MB)
    if mgr.transfer is not None:
        mgr.transfer.warmup()
    ex = Executor(ad, mgr, prefetch_lookahead=pf)
    reqs = build_requests(ad.tokenizer)
    rows = []
    if narrate:
        print(f"\n=== policy={policy}  GPU idle budget={gpu_mb} MB  CPU={cpu_mb} MB  "
              f"(KV = {ad.bytes_per_token/1024:.0f} KB/token) ===")
    for i, r in enumerate(reqs):
        rec = ex.run(r, reqs[i + 1] if i + 1 < len(reqs) else None)
        rows.append(rec)
        if narrate:
            a = rec["action"]
            text = ad.tokenizer.decode(rec["out_tokens"], skip_special_tokens=True).strip().replace("\n", " ")
            print(f"[{i}] {r.sid:6s} {C.get(a, '')}{LABEL.get(a, a):24s}{RST} reused {rec['reused_tokens']:5d}  "
                  f"prefilled {rec['prefill_tokens']:5d}  TTFT {rec['ttft_ms']:6.1f} ms  | tiers: {tiers(mgr)}")
            print(f"      > {text[:110]}")
    ex.reset()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="gpu-cpu-lru-async-prefetch")
    ap.add_argument("--gpu-mb", type=int, default=350)
    ap.add_argument("--cpu-mb", type=int, default=1024)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    with gpu_lock():
        ad = ModelAdapter()
        # warmup: both code paths (full prefill, and prefill on top of a cache),
        # so lazily loaded CUDA kernels are not charged to the first narrated turns
        run(ad, "full-prefill", 0, 0, narrate=False)
        run(ad, args.policy, args.gpu_mb, args.cpu_mb, narrate=False)
        if not args.compare:
            run(ad, args.policy, args.gpu_mb, args.cpu_mb)
            return
        a = run(ad, "full-prefill", 0, 0)
        b = run(ad, args.policy, args.gpu_mb, args.cpu_mb)
        print(f"\n{'turn':>4} {'session':8} {'full-prefill TTFT':>18} {args.policy + ' TTFT':>36}")
        for x, y in zip(a, b):
            print(f"{x['turn']:>4} {x['sid']:8} {x['ttft_ms']:>15.1f} ms {y['ttft_ms']:>33.1f} ms  ({LABEL.get(y['action'], y['action'])})")
        same = [x["out_tokens"] == y["out_tokens"] for x, y in zip(a, b)]
        print(f"\nidentical greedy outputs: {sum(same)}/{len(a)} turns"
              + ("" if all(same) else f" (differs at turn {[i for i, v in enumerate(same) if not v]}: bf16 reduction order"
                 " differs between incremental and full prefill, see tests/test_gpu_model.py)"))


if __name__ == "__main__":
    main()
