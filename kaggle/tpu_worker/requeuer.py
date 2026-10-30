"""CPU re-queuer for the TPU worker (doc/V2_32M_ROADMAP.md §1.4.4). Kaggle allows one batch TPU session per account
(running and queued together), so a draining TPU session cannot queue its own successor. At its drain the worker pushes
this small CPU notebook instead; it retries the TPU push every RETRY_S until the slot frees, i.e. until the TPU session
has ended, then exits. Gives up after DEADLINE_S, leaving the re-queue to the engineer's router.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

JOB = {}  # replaced by scripts/tpu_router.py (the TPU worker substitutes it at its drain)
RETRY_S, DEADLINE_S = 30, 45 * 60
BUSY = "Maximum batch TPU session"


def log(msg: str) -> None:
    print(f"[tpu-requeuer] [{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def requeue(push, folder: str, sleep=time.sleep, clock=time.monotonic) -> str:
    """'queued vN' once the push is accepted; 'gave up' at the deadline. Only the busy-slot refusal is retried
    indefinitely; any other refusal is retried 3 times."""
    t0, other = clock(), 0
    while clock() - t0 < DEADLINE_S:
        try:
            return f"queued v{push(folder)}"
        except Exception as e:
            if BUSY not in str(e):
                other += 1
                if other >= 3:
                    return f"failed: {e}"
            log(f"push refused ({e}); retry in {RETRY_S}s")
            sleep(RETRY_S)
    return "gave up"


def stage(job: dict, d: Path) -> None:
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "worker.py").write_text(job["worker_code"])
    (d / "kernel-metadata.json").write_text(json.dumps(job["metadata"], indent=1))


def main() -> None:
    if not JOB:
        sys.exit("JOB is empty")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.4"], check=False)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        if not os.environ.get(name):
            try:
                from kaggle_secrets import UserSecretsClient
                os.environ[name] = UserSecretsClient().get_secret(name)
            except Exception:
                pass
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    def push(folder: str) -> int:
        r = api.kernels_push(folder)
        if getattr(r, "error", None) or not getattr(r, "version_number", None):
            raise RuntimeError(getattr(r, "error", None) or "no version created")
        return int(r.version_number)

    d = Path("/kaggle/temp/requeue")
    stage(JOB, d)
    result = requeue(push, str(d))
    Path("/kaggle/working/requeue.json").write_text(json.dumps({"slug": JOB["metadata"]["id"], "result": result}))
    log(f"{JOB['metadata']['id']}: {result}")


if __name__ == "__main__":
    main()
