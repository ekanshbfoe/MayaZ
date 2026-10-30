"""First TPU job: record what the session offers (accelerator devices and memory, host RAM, disk, library versions),
so the teacher extractor is designed against measured facts. Usage (by the worker): python tpu_probe.py --out DIR"""
import argparse
import json
import os
import shutil
import subprocess
import sys


def run(code: str) -> str:
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
        return (r.stdout + r.stderr).strip()[-2000:]
    except Exception as e:
        return f"failed: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    info = {"python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    with open("/proc/meminfo") as f:
        info["meminfo_kb"] = {ln.split(":")[0]: int(ln.split()[1]) for ln in f if ln.startswith(("MemTotal",
                                                                                                    "MemAvailable"))}
    info["disk_free_gb"] = {p: round(shutil.disk_usage(p).free / 2**30, 1) for p in ("/kaggle/temp", "/kaggle/working",
                                                                                      "/tmp") if os.path.exists(p)}
    info["jax"] = run("import jax; ds = jax.devices(); print(jax.__version__, len(ds), ds[0].device_kind); "
                      "print([d.memory_stats() for d in ds][:1])")
    info["torch_xla"] = run("import torch, torch_xla, torch_xla.core.xla_model as xm; "
                            "print(torch.__version__, torch_xla.__version__, xm.xla_device(), "
                            "xm.get_memory_info(xm.xla_device()))")
    info["pip"] = run("import importlib.metadata as m; print({p: m.version(p) for p in ('jax', 'jaxlib', 'flax', "
                      "'torch', 'torch_xla', 'transformers', 'vllm', 'safetensors', 'huggingface_hub') "
                      "if __import__('importlib.util').util.find_spec(p.replace('-', '_'))})")
    info["env"] = {k: v for k, v in os.environ.items() if k.startswith(("TPU", "XLA", "PJRT"))}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "probe.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info)[:3000])


if __name__ == "__main__":
    main()
