"""Deterministic synthetic multi-turn traces.

Tokens are random ids wrapped in the Qwen chat markers, so the model sees the
same structure as a real conversation. Attention/MLP cost does not depend on
token values, and output tokens are fixed ("forced") so every policy processes
an identical sequence of identical lengths.

Three workloads (PROJECT_BRIEF.md):
* hot          few sessions, revisited constantly; idle KV fits the GPU budget
* interleaved  many sessions, round-robin with shuffle, growing contexts;
               working set > GPU budget, partly/fully fits in CPU
* cold         many one-shot or rarely revisited sessions (thrash / wasted offload)
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass

from .runner import Request

# Qwen2/3 tokenizer special ids
IM_START, IM_END, NL = 151644, 151645, 198
USER, ASSISTANT, SYSTEM = 872, 77091, 8948
VOCAB_LO, VOCAB_HI = 1000, 150000


@dataclass
class WorkloadSpec:
    name: str
    sessions: int
    turns_min: int
    turns_max: int
    system_tokens: int
    user_min: int
    user_max: int
    output_tokens: int
    order: str  # "round_robin_shuffle" | "random" | "sequential"
    seed: int = 0


WORKLOADS = {
    "hot": WorkloadSpec("hot", 4, 10, 10, 64, 128, 256, 32, "random"),
    "interleaved": WorkloadSpec("interleaved", 16, 8, 8, 128, 192, 320, 32, "round_robin_shuffle"),
    "cold": WorkloadSpec("cold", 48, 1, 3, 128, 384, 768, 32, "random"),
}


def _rand(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(n)]


def generate(spec: WorkloadSpec) -> list[Request]:
    rng = random.Random(spec.seed)
    per_session: list[list[Request]] = []
    for s in range(spec.sessions):
        sid = f"{spec.name}-s{s:03d}"
        turns = rng.randint(spec.turns_min, spec.turns_max)
        reqs = []
        for t in range(turns):
            user = [IM_START, USER, NL] + _rand(rng, rng.randint(spec.user_min, spec.user_max)) + [IM_END, NL]
            user += [IM_START, ASSISTANT, NL]
            if t == 0:
                user = [IM_START, SYSTEM, NL] + _rand(rng, spec.system_tokens) + [IM_END, NL] + user
            else:
                user = [NL] + user  # "\n" after the previous assistant <|im_end|>
            out = _rand(rng, spec.output_tokens - 1) + [IM_END]
            reqs.append(Request(sid, t, user, out))
        per_session.append(reqs)

    trace: list[Request] = []
    if spec.order == "round_robin_shuffle":
        cursor = [0] * spec.sessions
        while any(c < len(r) for c, r in zip(cursor, per_session)):
            live = [i for i in range(spec.sessions) if cursor[i] < len(per_session[i])]
            rng.shuffle(live)
            for i in live:
                trace.append(per_session[i][cursor[i]])
                cursor[i] += 1
    elif spec.order == "random":
        cursor = [0] * spec.sessions
        remaining = sum(len(r) for r in per_session)
        while remaining:
            live = [i for i in range(spec.sessions) if cursor[i] < len(per_session[i])]
            i = rng.choice(live)
            trace.append(per_session[i][cursor[i]])
            cursor[i] += 1
            remaining -= 1
    else:
        for r in per_session:
            trace.extend(r)
    return trace


def trace_summary(trace: list[Request], bytes_per_token: int) -> dict:
    ctx: dict[str, int] = {}
    peak_ws = 0
    for r in trace:
        ctx[r.sid] = ctx.get(r.sid, 0) + len(r.user_tokens) + len(r.output_tokens or [])
        peak_ws = max(peak_ws, sum(ctx.values()))
    return dict(
        requests=len(trace),
        sessions=len(ctx),
        max_context_tokens=max(ctx.values()),
        final_working_set_tokens=sum(ctx.values()),
        final_working_set_bytes=sum(ctx.values()) * bytes_per_token,
        total_new_tokens=sum(len(r.user_tokens) for r in trace),
        total_output_tokens=sum(len(r.output_tokens or []) for r in trace),
    )


def save_trace(trace: list[Request], path: str) -> None:
    with open(path, "w") as f:
        for r in trace:
            f.write(json.dumps(asdict(r)) + "\n")
