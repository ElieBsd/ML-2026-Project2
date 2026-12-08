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
    "counts": {"n": 120},
    "loglik": -1234567.89,
    "sources": {"x": {"file": "x_1.json", "git": "abc"}},
    "indigo": {"seconds": 30, "value": 0.5},
}


def _copy(**changes):
    out = json.loads(json.dumps(RESULT))
    out.update(changes)
    return out


def test_git_and_seconds_are_left_out_at_any_depth():
    other = _copy(git="def", seconds=99, indigo={"seconds": 1, "value": 0.5})
    other["sources"]["x"]["git"] = "def"
    assert cr.compare(RESULT, other) == ([], [])


def test_last_digits_are_rounding_not_a_difference():
    other = _copy(rates={"a": [0.1, 0.20001], "b": {"p_fa": 0.0501}}, loglik=-1234567.95)
    rounding, real = cr.compare(RESULT, other)
    assert [p for p, _, _ in rounding] == ["loglik", "rates.a.1", "rates.b.p_fa"]
    assert real == []
    assert cr.differences(RESULT, other) == []
    assert cr.differences(RESULT, other, exact=True) == ["loglik", "rates.a.1", "rates.b.p_fa"]


def test_larger_changes_are_real_differences():
    other = _copy(rates={"a": [0.1, 0.2003], "b": {"p_fa": 0.05}}, loglik=-1234590.0)
    assert cr.differences(RESULT, other) == ["loglik", "rates.a.1"]


def test_integers_texts_and_types_must_match_exactly():
    assert cr.differences(RESULT, _copy(counts={"n": 121})) == ["counts.n"]
    assert cr.differences(RESULT, _copy(experiment="noise_sources")) == ["experiment"]
    assert cr.differences({"k": 1}, {"k": 1.0}) == ["k"]
    assert cr.differences({"k": True}, {"k": 1}) == ["k"]
    assert cr.differences(RESULT, _copy(rates={"a": [0.1], "b": {"p_fa": 0.05}})) == [
        "rates.a (lengths)"
    ]


def test_a_missing_key_is_found_on_either_side():
    extra = _copy(new=1)
    assert cr.differences(RESULT, extra) == ["new"]
    assert cr.differences(extra, RESULT) == ["new"]
    ((_path, produced, published),) = cr.compare(extra, RESULT)[1]
    assert produced == 1 and published is cr.MISSING


def test_ignore_takes_wildcards_per_part():
    other = _copy(sources={"x": {"file": "y_1.json", "git": "def"}})
    assert cr.differences(RESULT, other) == ["sources.x.file"]
    assert cr.differences(RESULT, other, ["sources.*.file"]) == []
    assert cr.differences(RESULT, other, ["sources.*"]) == []  # a whole subtree
    assert cr.differences(RESULT, other, ["*.file"]) == ["sources.x.file"]


def test_main_exit_status_and_messages(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(RESULT))
    b.write_text(json.dumps(_copy(seconds=3)))
    assert cr.main([str(a), str(b)]) == 0
    assert "same as" in capsys.readouterr().out
    b.write_text(json.dumps(_copy(loglik=-1234567.95)))
    assert cr.main([str(a), str(b)]) == 0
    assert "expected on another machine" in capsys.readouterr().out
    assert cr.main([str(a), str(b), "--exact"]) == 1
    capsys.readouterr()
    b.write_text(json.dumps(_copy(config={"seed": 1})))
    assert cr.main([str(a), str(b)]) == 1
    out = capsys.readouterr().out
    assert "config.seed: produced 0, published 1 (difference -1)" in out
    assert "check them" in out
