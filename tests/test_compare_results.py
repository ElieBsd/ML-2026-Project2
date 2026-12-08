import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "compare_results", Path(__file__).resolve().parents[1] / "scripts" / "compare_results.py"
)
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)

RESULT = {
    "experiment": "flip_models",
    "git": "abc",
    "seconds": 12,
    "config": {"seed": 0},
    "rates": {"a": [0.1, 0.2], "b": {"p_fa": 0.05}},
    "sources": {"x": {"file": "x_1.json", "git": "abc"}},
}


def _copy(**changes):
    out = json.loads(json.dumps(RESULT))
    out.update(changes)
    return out


def test_git_and_seconds_are_left_out():
    assert cr.differences(RESULT, _copy(git="def", seconds=99)) == []


def test_any_other_change_is_found():
    other = _copy(rates={"a": [0.1, 0.20001], "b": {"p_fa": 0.05}})
    assert cr.differences(RESULT, other) == ["rates.a.1"]
    assert cr.differences(RESULT, _copy(experiment="noise_sources")) == ["experiment"]
    assert cr.differences(RESULT, _copy(rates={"a": [0.1], "b": {"p_fa": 0.05}})) == [
        "rates.a (lengths 2 and 1)"
    ]


def test_a_missing_key_is_found_on_either_side():
    extra = _copy(new=1)
    assert cr.differences(RESULT, extra) == ["new (only in the second)"]
    assert cr.differences(extra, RESULT) == ["new (only in the first)"]


def test_types_must_match():
    assert cr.differences({"k": 1}, {"k": 1.0}) == ["k"]
    assert cr.differences({"k": True}, {"k": 1}) == ["k"]


def test_ignore_takes_wildcards_per_part():
    other = _copy(sources={"x": {"file": "y_1.json", "git": "def"}})
    assert cr.differences(RESULT, other) == ["sources.x.file", "sources.x.git"]
    assert cr.differences(RESULT, other, ["sources.*.file", "sources.*.git"]) == []
    assert cr.differences(RESULT, other, ["sources.*"]) == []  # a whole subtree
    assert cr.differences(RESULT, other, ["*.file"]) == ["sources.x.file", "sources.x.git"]


def test_main_exit_status(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(RESULT))
    b.write_text(json.dumps(_copy(seconds=3)))
    assert cr.main([str(a), str(b)]) == 0
    b.write_text(json.dumps(_copy(config={"seed": 1})))
    assert cr.main([str(a), str(b)]) == 1
    assert "config.seed" in capsys.readouterr().out
