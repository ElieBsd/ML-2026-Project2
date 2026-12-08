import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from experiments import fig2
from experiments import report_numbers as rn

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


def test_recal_spread_pools_all_draws_of_all_pairs():
    pairs = [_pair("a", 0.0, {100: [0.01, 0.02]}), _pair("b", 0.0, {100: [0.03, 0.10]})]
    r = fig2.recal_spread(pairs, "hamming", 0.05, 100)
    v = np.array([0.01, 0.02, 0.03, 0.10])
    assert r["n_pairs"] == 2 and r["n_draws"] == 4
    assert r["mean"] == pytest.approx(v.mean())
    assert r["q10"] == pytest.approx(np.quantile(v, 0.1))
    assert r["q90"] == pytest.approx(np.quantile(v, 0.9))


def test_recal_spread_skips_pairs_without_draws_at_K():
    pairs = [_pair("a", 0.0, {100: [0.02, 0.04]}), _pair("b", 0.0, {50: [0.5, 0.5]})]
    r = fig2.recal_spread(pairs, "hamming", 0.05, 100)
    assert r["n_pairs"] == 1 and r["mean"] == pytest.approx(0.03)
    assert fig2.recal_spread(pairs[1:], "hamming", 0.05, 100) is None


def test_recal_spread_gives_the_numbers_of_the_report():
    rng = np.random.default_rng(3)
    pairs = [_pair(g, 0.0, {100: rng.uniform(0, 0.2, 50).tolist()}) for g in "abc"]
    mine = fig2.recal_spread(pairs, "masked_hamming", 0.05, 100)
    theirs = rn.recal_summary(pairs, "masked_hamming", "100", "0.05")
    for key in ("n_pairs", "n_draws", "mean", "q10", "q90"):
        assert mine[key] == pytest.approx(theirs[key])


def test_band_columns():
    cols = fig2.columns(_result())
    assert fig2.band_columns(cols, "fixed") == [0, 1]  # Indigo only: S differs on Scantrust
    assert fig2.band_columns(cols, "recal") == [0, 1, 2, 5]  # counted in images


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
