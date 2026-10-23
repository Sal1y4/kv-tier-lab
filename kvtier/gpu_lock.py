"""Machine-wide lock so only one experiment of this project uses the GPU at a time.

Different worktrees or threads share one physical GPU, so branch isolation is
not enough; an ``flock`` on a fixed path is visible to every process here.
"""

import contextlib
import fcntl
import os
import sys

LOCK_PATH = os.environ.get("KV_TIER_GPU_LOCK", "/tmp/kv-tier-lab-gpu.lock")


@contextlib.contextmanager
def gpu_lock(path: str = LOCK_PATH):
    f = open(path, "w")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[gpu_lock] waiting for {path} ...", file=sys.stderr)
            fcntl.flock(f, fcntl.LOCK_EX)
        f.write(str(os.getpid()))
        f.flush()
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()
