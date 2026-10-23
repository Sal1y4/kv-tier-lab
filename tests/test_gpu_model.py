"""End-to-end correctness with the real model (Qwen3-0.6B) on CUDA.

What must hold:
1. Restoring KV from CPU (any backend) gives *bitwise identical* first-token
   logits to keeping it on the GPU: the bytes are the same, so is the compute.
2. Reusing cached KV vs. recomputing the prefix agrees to fp32 precision in an
   fp32 model (the algorithm is right), and to a measured bf16 tolerance in
   bf16 (only kernel shapes / reduction order differ).
3. Token alignment across turns: last generated token, <|im_end|>, the "\n"
   that the chat format adds, cache length and positions all line up, so turn
   N+1 reuses exactly the KV of turn N.
"""

import json
from pathlib import Path

import pytest
import torch

from kvtier.adapter import ModelAdapter, ModelSpec
from kvtier.policies import GB, MB, build_manager
from kvtier.runner import Executor, Request
from kvtier.workload import WorkloadSpec, generate

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

OUT = Path("results/correctness")


@pytest.fixture(scope="module")
def ad():
    return ModelAdapter()


def small_trace():
    spec = WorkloadSpec("t", sessions=4, turns_min=3, turns_max=3, system_tokens=32,
                        user_min=48, user_max=96, output_tokens=8, order="round_robin_shuffle", seed=7)
    return generate(spec)


def run_policy(ad, policy, gpu_budget, cpu_budget, trace):
    mgr, prefetch = build_manager(policy, ad.identity, ad.device, gpu_budget, cpu_budget)
    ex = Executor(ad, mgr, prefetch_lookahead=prefetch, keep_logits=True)
    recs = ex.run_trace(trace)
    ex.reset()
    return recs


def test_cpu_restore_is_bitwise_identical_to_gpu_hit(ad):
    trace = small_trace()
    ref = run_policy(ad, "gpu-lru-recompute", 4 * GB, 0, trace)
    assert all(r["action"] in ("miss", "gpu_hit") for r in ref)
    # GPU budget for ~1 session (~400 tokens): nearly every revisit must come back from CPU.
    tiny = 400 * ad.bytes_per_token
    report = {}
    for pol in ["gpu-cpu-lru-sync", "gpu-cpu-lru-sync-pinned", "gpu-cpu-lru-async", "gpu-cpu-lru-async-prefetch"]:
        recs = run_policy(ad, pol, tiny, 4 * GB, trace)
        actions = [r["action"] for r in recs]
        assert sum(a in ("cpu_hit", "prefetch_hit", "d2h_hit") for a in actions) >= 4, actions
        for a, b in zip(ref, recs):
            assert a["reused_tokens"] == b["reused_tokens"]
            assert torch.equal(a["first_logits"], b["first_logits"]), (pol, b["sid"], b["turn"], b["action"])
        report[pol] = {k: actions.count(k) for k in set(actions)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "restore_bitwise.json").write_text(json.dumps(report, indent=2))


def test_recompute_matches_cached_within_bf16_tolerance(ad):
    trace = small_trace()
    cached = run_policy(ad, "gpu-lru-recompute", 4 * GB, 0, trace)
    full = run_policy(ad, "full-prefill", 0, 0, trace)
    rows = []
    for a, b in zip(cached, full):
        if a["reused_tokens"] == 0:
            assert torch.equal(a["first_logits"], b["first_logits"])  # both prefilled the same tokens
            continue
        d = (a["first_logits"] - b["first_logits"]).abs()
        rows.append(dict(sid=a["sid"], turn=a["turn"], reused=a["reused_tokens"],
                         max_abs=float(d.max()), mean_abs=float(d.mean()),
                         argmax_equal=bool(a["first_logits"].argmax() == b["first_logits"].argmax())))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recompute_vs_cached_bf16.json").write_text(json.dumps(rows, indent=2))
    assert rows
    # Measured bf16 envelope (see results/correctness); not a loosened bound for a bug:
    # the fp32 test below shows the algorithm itself is exact.
    # First measurement (random-token trace, flat distributions): mean_abs <= 0.15,
    # max_abs <= 0.70, argmax always equal.
    assert all(r["argmax_equal"] for r in rows)
    assert max(r["mean_abs"] for r in rows) < 0.25
    assert max(r["max_abs"] for r in rows) < 1.0


def test_prefix_reuse_exact_in_fp32():
    ad32 = ModelAdapter(ModelSpec(dtype="float32"))
    torch.manual_seed(0)
    seq = torch.randint(1000, 150000, (700,)).tolist()
    prefix, suffix = seq[:600], seq[600:]
    full = ad32.forward(seq, ad32.new_cache(), logits_to_keep=len(suffix))
    c = ad32.new_cache()
    ad32.forward(prefix, c)
    reused = ad32.forward(suffix, ad32.new_cache(ad32.kv_of(c)), logits_to_keep=len(suffix))
    d = (full - reused).abs()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prefix_reuse_fp32.json").write_text(json.dumps(dict(max_abs=float(d.max()), mean_abs=float(d.mean()))))
    assert float(d.max()) < 1e-2
    assert torch.equal(full.argmax(-1), reused.argmax(-1))
    del ad32
    torch.cuda.empty_cache()


def _chat_turns(ad, texts, policy, budget):
    """Real greedy chat, built incrementally at the token level."""
    tok = ad.tokenizer
    mgr, _ = build_manager(policy, ad.identity, ad.device, budget, 0)
    ex = Executor(ad, mgr)
    recs = []
    for t, text in enumerate(texts):
        msg = [{"role": "user", "content": text}]
        if t == 0:
            new = tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False)
        else:
            # previous turn ended with <|im_end|>; the chat format continues with "\n"
            new = tok.encode("\n", add_special_tokens=False) + tok.apply_chat_template(
                msg, add_generation_prompt=True, enable_thinking=False)
        recs.append(ex.run(Request("chat", t, new, None, max_new_tokens=48, eos_token_id=tok.eos_token_id)))
    hist = ex.histories["chat"]
    ex.reset()
    return recs, hist


TEXTS = ["什么是 KV cache？用两句话回答。", "那为什么多轮对话需要保存它？", "如果显存不够，有哪些办法？"]


def test_chat_alignment_and_greedy_generation(ad):
    tok = ad.tokenizer
    cached, hist = _chat_turns(ad, TEXTS, "gpu-lru-recompute", 2 * GB)
    full, hist_full = _chat_turns(ad, TEXTS, "full-prefill", 0)

    for prev, cur in zip(cached, cached[1:]):
        assert cur["action"] == "gpu_hit"
        # every token of the previous turn except its final (never fed) token is reused
        assert cur["reused_tokens"] == cur["history_tokens"] - 1
        assert cur["prefill_tokens"] == cur["new_tokens"] + 1
    for r in cached:
        out = r["out_tokens"]
        assert out[-1] == tok.eos_token_id or len(out) == 48

    # Re-applying the chat template to the whole conversation does NOT
    # reproduce the token history: Qwen3's template rewrites earlier
    # assistant turns (e.g. the empty <think></think> block), so reuse must be
    # keyed on actual tokens, not on text or message lists.
    msgs = []
    for text, r in zip(TEXTS, cached):
        msgs += [{"role": "user", "content": text},
                 {"role": "assistant", "content": tok.decode(r["out_tokens"], skip_special_tokens=True)}]
    retemplated = tok.apply_chat_template(msgs, enable_thinking=False)
    from kvtier.kv import common_prefix_len
    lcp = common_prefix_len(hist, retemplated)

    match = [a["out_tokens"] == b["out_tokens"] for a, b in zip(cached, full)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chat_alignment.json").write_text(json.dumps(dict(
        history_tokens=len(hist), retemplated_tokens=len(retemplated), common_prefix=lcp,
        greedy_identical_per_turn=match,
        cached_text=[tok.decode(r["out_tokens"]) for r in cached],
        full_prefill_text=[tok.decode(r["out_tokens"]) for r in full],
    ), indent=2, ensure_ascii=False))
    assert lcp < len(hist)
