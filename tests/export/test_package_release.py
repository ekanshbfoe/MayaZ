"""Family step 7: release audit never lets eval-only set names or data files through."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from package_release import EVAL_ONLY_NOTE, audit  # noqa: E402


def test_audit_allows_the_fixed_note(tmp_path):
    (tmp_path / "README.md").write_text(f"# card\n{EVAL_ONLY_NOTE}\n")
    audit(tmp_path)


@pytest.mark.parametrize("text", ["Evaluated on AG News.", "sst5 accuracy 0.42", '{"dair_emotion": 0.5}'])
def test_audit_rejects_eval_only_names(tmp_path, text):
    (tmp_path / "README.md").write_text(text)
    with pytest.raises(SystemExit, match="eval-only"):
        audit(tmp_path)


def test_audit_rejects_data_files(tmp_path):
    (tmp_path / "x.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="data files"):
        audit(tmp_path)
