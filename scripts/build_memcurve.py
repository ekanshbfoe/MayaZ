"""Build a release's memcurve.json (32M roadmap 0.5) from scripts/microbench_onnx.py cells, for the server's dynamic
token cap (server/app/memcap.py; engineer decision 2026-10-31).

Usage: python scripts/build_memcurve.py --bench B1.json[,B2.json...] --model mayaz_fp32.onnx --out memcurve.json
Points are (rendered sequence length, peak VmHWM in bytes), the worst cell at each length over every bench file (e.g.
two seeds of the same graph, K = 2 and K = 64). rss_ref_mb is the bare process's steady VmRSS after its shortest cell
(the lowest over files), the counterpart of the server's RSS after its warm-up: overhead = server RSS - rss_ref_mb is
never underestimated (the VmHWM after loading includes a transient session-creation peak and would hide it).
graph_size_bytes ties the curve to the graph it was measured on
(same architecture and export: same size); every cell must share one allocator policy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build(bench: list[Path], model: Path, margin: float = 0.10) -> dict:
    cells = [c for b in bench for c in json.loads(Path(b).read_text())["cells"]]
    ok = [c for c in cells if "error" not in c]
    allocs = {c.get("allocator") for c in ok}
    if len(allocs) != 1:
        raise SystemExit(f"cells were measured under more than one allocator: {sorted(map(str, allocs))}")
    peak: dict[int, float] = {}
    for c in ok:
        peak[int(c["seq_len"])] = max(peak.get(int(c["seq_len"]), 0.0), float(c["vmhwm_mb"]))
    return {"graph_size_bytes": Path(model).stat().st_size, "allocator": allocs.pop(), "margin": margin,
            "rss_ref_mb": min(float(c["vmrss_end_mb"]) for c in ok if c["seq_len"] == min(x["seq_len"] for x in ok)),
            "points": [[n, mb * 2**20] for n, mb in sorted(peak.items())], "errors": len(cells) - len(ok),
            "source": [Path(b).name for b in bench]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = build([Path(b) for b in a.bench.split(",")], Path(a.model))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "points"}), len(out["points"]), "points")


if __name__ == "__main__":
    main()
