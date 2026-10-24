"""scripts/build_nodrop.py: the no-drop mix (g20)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_nodrop", ROOT / "scripts" / "build_nodrop.py")
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)


def _line(i, block, source, extra=""):
    return (json.dumps({"id": f"{source}/{i}", "source": source, "meta": {"block": block}}, ensure_ascii=False)
            + extra + "\n").encode()


def test_restores_only_h3_base_items_missing_from_the_file_and_keeps_every_line_byte_identical():
    h3 = [_line(i, "base", "snli" if i % 2 else "cfpb") for i in range(6)] + [_line(9, "paws", "paws")]
    train = [h3[0], h3[1], _line(20, "wanli", "wanli", "  "), _line(21, "needle", "née")]
    out, info = N.restore(train, h3, {"cfpb": 2, "snli": 2})
    assert out[:4] == train and out[4:] == [h3[2], h3[3], h3[4], h3[5]]
    assert info == {"restored": 4, "restored_by_source": {"cfpb": 2, "snli": 2}}


def test_a_count_that_differs_from_r4s_manifest_fails_the_build():
    h3 = [_line(i, "base", "snli") for i in range(3)]
    with pytest.raises(ValueError, match="dropped"):
        N.restore(h3[:1], h3, {"snli": 1})
    assert sum(N.DROPPED.values()) == 3800
