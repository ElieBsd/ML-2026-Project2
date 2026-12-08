import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from experiments import context_mask


@pytest.fixture
def no_data(monkeypatch):
    """A main() test must never reach real data."""

    def refuse(*args, **kwargs):
        raise AssertionError("a main() test reached the data")

    for name in ("run_indigo", "run_scantrust", "load_compact", "load_scantrust"):
        monkeypatch.setattr(context_mask, name, refuse)


def _config(tmp_path, freeze):
    path = tmp_path / "context_mask.yaml"
    path.write_text(yaml.safe_dump({"data_dir": "dataset", "seed": 0, "freeze_commit": freeze}))
    return path


def test_test_stage_needs_a_real_freeze_commit(tmp_path, no_data):
    with pytest.raises(SystemExit, match="freeze_commit"):
        context_mask.main(["--config", str(_config(tmp_path, None)), "--stage", "test"])
    with pytest.raises(SystemExit, match="not a commit"):
        context_mask.main(["--config", str(_config(tmp_path, "abc")), "--stage", "test"])


def test_the_test_result_is_never_overwritten(tmp_path, monkeypatch, no_data):
    monkeypatch.setattr(context_mask, "RESULTS", tmp_path / "results")
    path = _config(tmp_path, "abc")
    text = path.read_text()
    dev, test = context_mask.result_path(text, "dev"), context_mask.result_path(text, "test")
    assert dev != test and test.name.endswith("_test.json") and dev.name.startswith("context_mask_")
    test.parent.mkdir()
    test.write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        context_mask.main(["--config", str(path), "--stage", "test"])
    assert test.read_text() == "{}"
