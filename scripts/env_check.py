"""M0: record the environment and run the minimal real path on the GPU.

1. a real CUDA op, 2. model forward, 3. a short greedy generation,
4. history-prefix reuse: logits from (cached prefix + suffix) vs full prefill.

Writes results/env.json.
"""

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvtier.adapter import ModelAdapter  # noqa: E402


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def main():
    env = dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        python=sys.version.split()[0],
        platform=platform.platform(),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        transformers=transformers.__version__,
        nvidia_smi=sh("nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader"),
        cpu=sh("lscpu | grep 'Model name' | sed 's/.*: *//'"),
        mem_total=sh("free -g | awk '/Mem:/{print $2\" GiB\"}'"),
    )
    p = torch.cuda.get_device_properties(0)
    env.update(gpu_name=p.name, capability=f"{p.major}.{p.minor}", total_memory=p.total_memory, sm_count=p.multi_processor_count)

    a = torch.randn(1024, 1024, device="cuda")
    env["cuda_matmul_ok"] = bool(torch.isfinite(a @ a).all())

    ad = ModelAdapter()
    env.update(model=ad.spec.model_id, revision=ad.spec.revision, dtype=ad.spec.dtype,
               attn=ad.spec.attn_implementation, bytes_per_token=ad.bytes_per_token,
               weights_bytes=sum(t.numel() * t.element_size() for t in ad.model.parameters()))

    tok = ad.tokenizer
    msgs = [{"role": "user", "content": "用一句话解释什么是 KV cache。"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    out = ad.model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=40, do_sample=False)
    env["generation_sample"] = tok.decode(out[0, len(ids):], skip_special_tokens=True)

    # prefix reuse check
    torch.manual_seed(0)
    seq = torch.randint(1000, 150000, (600,)).tolist()
    prefix, suffix = seq[:500], seq[500:]
    full = ad.forward(seq, ad.new_cache(), logits_to_keep=len(suffix))
    c = ad.new_cache()
    ad.forward(prefix, c)
    kv = ad.kv_of(c)
    reused = ad.forward(suffix, ad.new_cache(kv), logits_to_keep=len(suffix))
    diff = (full - reused).abs()
    env["prefix_reuse"] = dict(
        max_abs_logit_diff=float(diff.max()),
        mean_abs_logit_diff=float(diff.mean()),
        argmax_agree=float((full.argmax(-1) == reused.argmax(-1)).float().mean()),
        logit_scale=float(full.abs().mean()),
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False))
    print(json.dumps(env, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
