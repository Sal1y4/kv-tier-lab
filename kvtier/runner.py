"""Serial executor that replays multi-turn session traces.

Each request = (session, new user tokens, output tokens). The executor keeps
every session's full token history, so dropping cached KV never truncates
context: a miss just means the history is prefilled again.

Alignment rule: after a turn that produced output o[0..m-1], the KV covers
``input + o[:m-1]``. The last generated token was sampled but never fed, so
its KV does not exist yet; it is the first token fed on the next turn.

Generation modes:
* forced (``output_tokens`` given): the decode loop feeds the trace's tokens,
  so every policy does exactly the same work on the same sequence. Greedy
  argmax is still computed and compared, for numerics bookkeeping.
* greedy (``output_tokens`` None): real generation, used by the demo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .adapter import ModelAdapter
from .kv import kv_seq_len
from .pinned_pool import process_rss
from .session_cache import SessionCacheManager


@dataclass
class Request:
    sid: str
    turn: int
    user_tokens: list[int]
    output_tokens: list[int] | None = None
    max_new_tokens: int = 32
    eos_token_id: int | None = None


class Executor:
    def __init__(
        self,
        adapter: ModelAdapter,
        manager: SessionCacheManager,
        prefetch_lookahead: bool = False,
        keep_logits: bool = False,
    ):
        self.adapter = adapter
        self.keep_logits = keep_logits
        self.mgr = manager
        self.prefetch_lookahead = prefetch_lookahead
        self.histories: dict[str, list[int]] = {}

    def reset(self) -> None:
        self.mgr.clear()
        self.histories.clear()

    def _snapshot(self):
        t = self.mgr.transfer
        return dict(self.mgr.stats), (dict(t.stats) if t is not None else {})

    @staticmethod
    def _delta(after: dict, before: dict) -> dict:
        return {k: v - before.get(k, 0) for k, v in after.items() if v - before.get(k, 0)}

    @torch.inference_mode()
    def run(self, req: Request, next_req: Request | None = None) -> dict:
        ad = self.adapter
        dev = ad.device
        cuda = dev.type == "cuda"
        history = self.histories.get(req.sid, [])
        inp = history + req.user_tokens
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        s_mgr0, s_tr0 = self._snapshot()

        t0 = time.perf_counter()  # request accepted by the executor
        res = self.mgr.acquire(req.sid, inp)
        t_acq = time.perf_counter()
        cache = ad.new_cache(res.kv)
        feed = inp[res.reused_tokens :]
        logits = ad.forward(feed, cache)
        tok = int(logits[-1].argmax())  # .item() synchronises: first token is on the host
        t_first = time.perf_counter()
        first_logits = logits[-1].cpu() if self.keep_logits else None

        if self.prefetch_lookahead and next_req is not None and next_req.sid != req.sid:
            self.mgr.prefetch(next_req.sid)

        forced = req.output_tokens
        out = [forced[0] if forced else tok]
        greedy_match = int(forced is None or tok == forced[0])
        n_out = len(forced) if forced else req.max_new_tokens
        while len(out) < n_out:
            if forced is None and req.eos_token_id is not None and out[-1] == req.eos_token_id:
                break
            logits = ad.forward([out[-1]], cache)
            tok = int(logits[-1].argmax())
            if forced:
                greedy_match += int(tok == forced[len(out)])
                out.append(forced[len(out)])
            else:
                out.append(tok)
        t_decode = time.perf_counter()

        new_hist = inp + out
        kv = ad.kv_of(cache)
        assert kv_seq_len(kv) == len(new_hist) - 1
        placed = self.mgr.release(req.sid, new_hist[:-1], kv)
        del cache, kv
        t_end = time.perf_counter()
        self.histories[req.sid] = new_hist

        s_mgr1, s_tr1 = self._snapshot()
        rec = dict(
            sid=req.sid,
            turn=req.turn,
            input_tokens=len(inp),
            history_tokens=len(history),
            new_tokens=len(req.user_tokens),
            output_tokens=len(out),
            cached_tokens=res.cached_tokens,
            reused_tokens=res.reused_tokens,
            prefill_tokens=len(feed),
            # prior-context tokens prefilled again (the previous turn's last token never has KV and is not counted)
            recompute_tokens=max(0, len(history) - 1 - res.reused_tokens) if history else 0,
            action=res.action,
            partial=res.partial,
            placed=placed,
            acquire_ms=(t_acq - t0) * 1e3,
            ttft_ms=(t_first - t0) * 1e3,
            decode_ms=(t_decode - t_first) * 1e3,
            release_ms=(t_end - t_decode) * 1e3,
            e2e_ms=(t_end - t0) * 1e3,
            greedy_match=greedy_match,
            gpu_idle_bytes=self.mgr.gpu_bytes(),
            cpu_reserved_bytes=self.mgr.cpu_bytes(),
            mgr=self._delta(s_mgr1, s_mgr0),
            transfer=self._delta(s_tr1, s_tr0),
            out_tokens=out if forced is None else None,
        )
        if first_logits is not None:
            rec["first_logits"] = first_logits
        rss = process_rss()
        rec["rss_anon"], rec["rss_shmem"] = rss.get("RssAnon"), rss.get("RssShmem")
        if cuda:
            rec["peak_allocated"] = torch.cuda.max_memory_allocated(dev)
            rec["peak_reserved"] = torch.cuda.max_memory_reserved(dev)
        return rec

    def run_trace(self, trace: list[Request], on_record=None) -> list[dict]:
        recs = []
        for i, req in enumerate(trace):
            nxt = trace[i + 1] if i + 1 < len(trace) else None
            try:
                rec = self.run(req, nxt)
                rec["ok"] = True
            except torch.cuda.OutOfMemoryError as e:  # report, never hide
                torch.cuda.empty_cache()
                rec = dict(sid=req.sid, turn=req.turn, ok=False, error=f"OOM: {e}"[:300])
            rec["idx"] = i
            recs.append(rec)
            if on_record:
                on_record(rec)
        if self.mgr.transfer is not None:
            self.mgr.transfer.synchronize()
        return recs
