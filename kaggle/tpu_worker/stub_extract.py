"""Stub sharded child for the TPU worker's tests and its Kaggle CPU dry run: speaks the worker's JSON-lines shard
protocol and writes one deterministic fake row per item (no model). --sleep-s simulates per-item compute.

Usage (by the worker): python stub_extract.py --items ITEMS.jsonl [--sleep-s 0.0]
"""
import argparse
import hashlib
import json
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--sleep-s", type=float, default=0.0)
    a = ap.parse_args()
    items = [json.loads(x) for x in open(a.items)]
    for line in sys.stdin:
        req = json.loads(line)
        t = time.time()
        with open(req["out"], "w") as f:
            for it in items[req["start"]:req["end"]]:
                h = int(hashlib.sha1(it["id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                f.write(json.dumps({"id": it["id"], "p": [h, 1 - h]}) + "\n")
                time.sleep(a.sleep_s)
        print(json.dumps({"shard": req["shard"], "ok": True, "n": req["end"] - req["start"],
                          "s": round(time.time() - t, 3)}), flush=True)


if __name__ == "__main__":
    main()
