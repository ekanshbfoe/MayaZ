"""scripts/kaggle_stage_dualteacher.py: private, 2x T4, oceanhave; the full job keeps the approved fidelity contract."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("sdt", ROOT / "scripts/kaggle_stage_dualteacher.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_full_job_keeps_the_fidelity_contract():
    j = S.job_for("full")
    assert sum(j["pool"].values()) == 30000 and list(j["pool"])[-1] == "mnli"
    assert j["folds"] == [0, 1, 2, 3, 4] and j["max_len"] == 256 and not j["smoke"]
    assert j["train"]["epochs"] == 2 and j["train"]["eff_batch"] == 32
    assert j["train"]["eff_batch"] % j["train"]["phys_batch"] == 0 and j["train"]["phys_batch"] % 2 == 0


def test_staged_kernel_is_private_on_two_t4s(tmp_path):
    folds = tmp_path / "f"
    folds.mkdir()
    for f in ("items.jsonl", "agree_paws.jsonl", "agree_boolq.jsonl", "exclusion_keys.txt", "manifest.json"):
        (folds / f).write_text("")
    ds, k = S.stage("smoke", folds, tmp_path / "out")
    km = json.loads((k / "kernel-metadata.json").read_text())
    dm = json.loads((ds / "dataset-metadata.json").read_text())
    assert km["is_private"] and km["machine_shape"] == "NvidiaTeslaT4" and km["enable_gpu"]
    assert dm["isPrivate"] and km["dataset_sources"] == [dm["id"]] and km["id"].startswith(S.USER + "/")
    assert {p.name for p in (ds / "code").iterdir()} == {Path(c).name for c in S.CODE}
    assert json.loads((ds / "job.json").read_text())["smoke"]
