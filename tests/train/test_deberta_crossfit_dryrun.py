"""kaggle/dualteacher/deberta_crossfit.py on CPU with a tiny random DeBERTa: one fold end to end; its out-of-fold
rows are exactly its own fold's items and none of them is in its training ids (the disjointness invariant)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
@pytest.mark.parametrize("attempt", [0, 1])  # 1 = the retry: half batch, double accumulation, checkpointing
def test_one_fold_on_cpu(tmp_path, attempt):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.DebertaV2Config(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                       intermediate_size=64, max_position_embeddings=256, relative_attention=True,
                                       position_buckets=32, pos_att_type=["p2c", "c2p"])
    transformers.DebertaV2Model(cfg).save_pretrained(tmp_path / "deb")
    rng = np.random.default_rng(0)
    rows, seqs = [], []
    for i in range(160):
        kind, fold = (("pool", -1) if i < 60 else ("item", i % 5) if i < 140 else ("agree_paws", -2))
        task = i % 3
        rows.append({"id": f"r{i}", "kind": kind, "task": ["paws", "boolq", "nli"][task], "source": "x", "fold": fold})
        seqs.append(rng.integers(1, 64, rng.integers(5, 40)))
    lens = np.array([len(s) for s in seqs], np.int32)
    (tmp_path / "tok").mkdir()
    np.savez(tmp_path / "tok/tokens.npz", ids=np.concatenate(seqs).astype(np.int32),
             offsets=np.r_[0, np.cumsum(lens)].astype(np.int64), lens=lens,
             task=np.array([i % 3 for i in range(160)], np.int8),
             label=np.array([rng.integers(0, 2 if i % 3 < 2 else 3) for i in range(160)]),
             fold=np.array([r["fold"] for r in rows], np.int8))
    (tmp_path / "tok/rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    job = {"deberta_dir": str(tmp_path / "deb"), "max_len": 64,
           "train": {"epochs": 1, "phys_batch": 8, "eff_batch": 16, "lr": 1e-4, "llrd": 0.9, "head_lr": 1e-3,
                     "warmup": 0.1}}
    (tmp_path / "job.json").write_text(json.dumps(job))
    p = subprocess.run([sys.executable, str(ROOT / "kaggle/dualteacher/deberta_crossfit.py"), "--work", str(tmp_path),
                        "--job", str(tmp_path / "job.json"), "--fold", "2", "--attempt", str(attempt)],
                       capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    oof = [json.loads(x) for x in open(tmp_path / "deberta_oof_2.jsonl")]
    want = {r["id"] for r in rows if r["kind"] == "item" and r["fold"] == 2}
    assert {r["id"] for r in oof} == want
    train_ids = set((tmp_path / "train_ids_2.txt").read_text().split())
    assert not train_ids & want and len(train_ids) == 60 + 64
    assert all(len(r["logits"]) == (3 if r["task"] == "nli" else 2) for r in oof)
    st = json.loads((tmp_path / "fold_2.json").read_text())
    assert st["phys_batch"] * st["accum"] == 16 and st["grad_checkpointing"] == (attempt == 1)
    assert st["n_agree"] == 20 and st["steps"] > 0 and set(st["T"]) <= {"paws", "boolq", "nli"}
    assert st["parity_max_abs_dynamic_vs_256"] < 1e-4  # fp32 on CPU: padding must not change the logits
