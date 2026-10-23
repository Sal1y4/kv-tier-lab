"""Identifiers stored with every result file so it can be traced to its inputs."""

import subprocess
import time

import torch
import transformers


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def provenance(adapter=None) -> dict:
    p = dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--untracked-files=no")),
        torch=torch.__version__,
        transformers=transformers.__version__,
    )
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        p.update(gpu=prop.name, gpu_uuid=str(getattr(prop, "uuid", "")), gpu_total_memory=prop.total_memory)
    if adapter is not None:
        p.update(model=adapter.spec.model_id, revision=adapter.spec.revision, dtype=adapter.spec.dtype,
                 attn=adapter.spec.attn_implementation, bytes_per_token=adapter.bytes_per_token)
    return p
