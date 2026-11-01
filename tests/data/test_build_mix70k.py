"""scripts/build_mix70k.py: drops whole blocks from the audited 100k mix, every kept line byte-identical."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_mix70k", ROOT / "scripts/build_mix70k.py")
BM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BM)


def _line(i, block, kd=True):
    meta = {"block": block, **({"label_source": "teacher", "kd": {"alpha": 0.5, "tau": 2.0}} if kd else {})}
    return json.dumps({"id": f"x/{i}", "target": {"true": 0.6125, "false": 0.3875}, "meta": meta},
                      ensure_ascii=False) + "\n"


def _files(tmp_path, base_blocks, new_blocks):
    base = [_line(i, b) for i, b in enumerate(base_blocks)]
    new = [_line(100 + i, b, kd=False) for i, b in enumerate(new_blocks)]
    (tmp_path / "r9.jsonl").write_text("".join(base))
    (tmp_path / "mix.jsonl").write_text("".join(base + new))
    return base, new


def test_drop_keeps_r9_and_the_other_blocks_byte_identical_in_order(tmp_path):
    base, new = _files(tmp_path, ["base", "paws", "ood"], ["intent32", "musique32", "yesno32", "paws32"])
    kept, info = BM.derive(tmp_path / "mix.jsonl", tmp_path / "r9.jsonl", {"intent32", "yesno32"})
    assert kept == base + [new[1], new[3]]
    assert info["base_items"] == 3 and info["base_teacher_targets"] == 3
    assert info["dropped"] == {"intent32": 1, "yesno32": 1} and info["by_block"]["musique32"] == 1


def test_refuses_to_drop_an_r9_block_or_an_unknown_block(tmp_path):
    _files(tmp_path, ["base", "paws"], ["intent32"])
    with pytest.raises(SystemExit, match="r9"):
        BM.derive(tmp_path / "mix.jsonl", tmp_path / "r9.jsonl", {"paws"})
    with pytest.raises(SystemExit, match="not in the mix"):
        BM.derive(tmp_path / "mix.jsonl", tmp_path / "r9.jsonl", {"tools32"})


def test_refuses_a_mix_whose_head_is_not_r9(tmp_path):
    base, new = _files(tmp_path, ["base", "paws"], ["intent32"])
    (tmp_path / "mix.jsonl").write_text(base[0] + base[1].replace("0.6125", "0.6126") + new[0])
    with pytest.raises(SystemExit, match="byte-identical"):
        BM.derive(tmp_path / "mix.jsonl", tmp_path / "r9.jsonl", {"intent32"})
