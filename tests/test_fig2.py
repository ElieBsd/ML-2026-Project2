import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from experiments import fig2

SCORES = ("hamming", "masked_hamming")


def _pair(group, fixed, draws, per_template=False):
    """Transfer-like pair: fixed P_miss at 5 % and recalibration draws {K: [p_miss, ...]}."""
    p = {
        "group": group,
        "ref": f"{group}_ref",
        "target": f"{group}_target",
        "n_target": 400,
        "fixed": {s: {"0.05": fixed} for s in SCORES},
        "recal": {s: {"0.05": {str(K): {"p_miss": d} for K, d in draws.items()}} for s in SCORES},
    }
    if per_template:
        p["n_templates"] = 50
    return p


def _result(experiment="threshold_transfer"):
    image = {100: [0.03, 0.05, 0.07]}
    changes = {
        "none": [_pair("HPI55", 0.05, image), _pair("HPI76", 0.04, image)],
        "session": [_pair("HPI55", 0.30, image)],
        "scantrust_same": [_pair("unique", 0.06, image)],
        "scantrust_sheets": [_pair("batch", 0.08, {100: [0.0, 0.2]}, per_template=True)],
        "scantrust_session": [
            _pair("unique_to_batch", 0.10, {100: [0.0, 0.1]}, per_template=True),
            _pair("batch_to_unique", 0.04, image),
        ],
    }
    return {
        "experiment": experiment,
        "git": "abc",
        "config": {
            "sizes": {"S": 400},
            "band_level": 0.9,
            "figure": {"alpha": 0.05, "K": 100, "scores": list(SCORES)},
        },
        "changes": {c: {"pairs": ps} for c, ps in changes.items()},
    }


def test_columns_follow_the_figure_order_and_split_mixed_changes():
    cols = fig2.columns(_result())
    assert [c["label"] for c in cols] == [
        "none",
        "session",
        "none",
        "sheets",
        "session, to batch",
        "session, to unique",
    ]
    assert [c["scantrust"] for c in cols] == [False, False, True, True, True, True]
    assert [c["per_template"] for c in cols] == [False, False, False, True, True, False]
    assert [len(c["pairs"]) for c in cols] == [2, 1, 1, 1, 1, 1]


def test_changes_absent_from_the_result_have_no_column():
    result = _result()
    del result["changes"]["session"]
    assert "session" not in [c["label"] for c in fig2.columns(result)[:2]]


def test_fixed_values_one_per_pair():
    pairs = _result()["changes"]["none"]["pairs"]
    assert fig2.fixed_values(pairs, "hamming", 0.05).tolist() == [0.05, 0.04]


def test_band_columns():
    cols = fig2.columns(_result())
    assert fig2.band_columns(cols) == [0, 1]  # Indigo only: S differs on Scantrust


def test_load_refuses_another_experiment(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps(_result("threshold_transfer_fakes")))
    with pytest.raises(SystemExit):
        fig2.load(path)


def test_main_writes_the_figure(tmp_path):
    src, out = tmp_path / "threshold_transfer.json", tmp_path / "fig2.pdf"
    src.write_text(json.dumps(_result()))
    assert fig2.main(["--transfer", str(src), "--out", str(out)]) == 0
    assert out.read_bytes().startswith(b"%PDF")


def test_result_path_is_the_one_of_the_current_config():
    path = fig2.result_path()
    assert path.parent.name == "results"
    assert path.name.startswith("threshold_transfer_") and path.suffix == ".json"
