import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from cdpbpc.calibrate import p_miss_band
from cdpbpc.metrics import clopper_pearson
from experiments import report_numbers as rn


def _pair(group, k, n, recal=None, per_template=False):
    """c2a-like pair: k of n originals rejected by both scores at 5 %."""
    rate = round(k / n, 5)
    p = {
        "group": group,
        "ref": f"{group}_ref",
        "target": f"{group}_target",
        "n_target": n,
        "fixed": {s: {"0.05": rate} for s in rn.TRANSFER_SCORES},
        "recal": {s: {"0.05": {}} for s in rn.TRANSFER_SCORES},
    }
    if per_template:
        p["n_templates"] = 10
    if recal is not None:
        for s in rn.TRANSFER_SCORES:
            entry = {"p_miss": list(recal)}
            if per_template:
                entry["templates_per_draw"] = 2
            p["recal"][s]["0.05"]["100"] = entry
    return p


def _c2a():
    return {
        "experiment": "c2a_transfer",
        "git": "abcdef0123",
        "config": {"seed": 0},
        "changes": {
            "session": {
                "pairs": [_pair("A_1_to_0", 280, 829, [0.04, 0.06]), _pair("A_1_to_0", 3, 754)]
            },
            "scantrust_sheets": {"pairs": [_pair("batch", 88, 500, [0.1], per_template=True)]},
        },
    }


def _target(change, k, n):
    share = round(k / n, 5)
    ci = [round(x, 5) for x in clopper_pearson(k, n)]
    return {
        "change": change,
        "target": f"t_{change}",
        "n_judged": n,
        "rejected": {s: {"0.05": {"share": share, "ci": ci}} for s in rn.SESSION_SCORES},
    }


def _c2b():
    ref = {
        "reference": "base",
        "targets": [_target("session_1", 777, 829), _target("session_2", 835, 835)],
    }
    return {
        "experiment": "c2b_session",
        "git": "1234567",
        "config": {"seed": 0},
        "indigo": {"HPI76_session0": ref},
        "scantrust": {"reference": "batch_cdp", "targets": [_target("session", 2, 3500)]},
        "prediction": {"rule": "some rule.", "holds": True},
    }


def _fakes():
    r = {
        "fixed": {
            "p_miss": 0.0676,
            "p_miss_ci": [0.04574, 0.09564],
            "p_fa": 0.0,
            "p_fa_ci": [0.0, 0.00856],
        },
        "recal": {
            "100": {
                "p_miss": {"mean": 0.05, "q10": 0.04, "q90": 0.07},
                "p_fa": {"mean": 0.001, "q10": 0.0, "q90": 0.002},
            }
        },
    }
    scores = {s: {"auc": 0.99, "alpha_0.05": r} for s in rn.FAKES_SCORES}
    return {
        "experiment": "c2a_fakes",
        "stage": "test",
        "git": "d9b576a",
        "config": {"seed": 0},
        "session": {"HPI55": {"n_originals": 429, "fakes": {"f55/55": scores}}},
        "phone": {},
    }


# ----------------------------------------------------------------------------- helpers


def test_count_recovers_whole_numbers():
    assert rn.count(round(280 / 829, 5), 829) == 280
    assert rn.count(1.0, 835) == 835
    assert rn.count(0.0, 10) == 0
    with pytest.raises(ValueError):
        rn.count(0.5, 3)  # 1.5 images


def test_pct():
    assert rn.pct(0.945) == "94.5"
    assert rn.pct(0.0003) == "0.03"
    assert rn.pct(0.0) == "0.0"
    assert rn.pct(1.0) == "100.0"
    assert rn.pct_ci(0.5, (0.4, 0.6)) == "50.0 [40.0, 60.0]"
    assert rn.pct_ci(0.5, None) == "50.0"


def test_pair_row_clopper_pearson_and_batch():
    p = _pair("A", 280, 829)
    r = rn.pair_row(p, "hamming")
    assert r["n"] == 829
    assert r["ci"] == pytest.approx(clopper_pearson(280, 829))
    assert r["ci"][0] < r["rate"] < r["ci"][1]
    b = rn.pair_row(_pair("batch", 88, 500, per_template=True), "hamming")
    assert b["ci"] is None


def test_recal_summary_pools_draws():
    pairs = [_pair("A", 1, 10, [0.01, 0.03, 0.05]), _pair("A", 1, 10, [0.07, 0.20])]
    r = rn.recal_summary(pairs, "hamming", "100")
    v = np.array([0.01, 0.03, 0.05, 0.07, 0.20])
    lo, hi = p_miss_band(100, 0.05, 0.90)
    assert r["n_pairs"] == 2 and r["n_draws"] == 5
    assert r["mean"] == pytest.approx(v.mean())
    assert r["q10"] == pytest.approx(np.quantile(v, 0.1))
    assert r["q90"] == pytest.approx(np.quantile(v, 0.9))
    assert r["band"] == pytest.approx((lo, hi))
    assert r["share_in_band"] == pytest.approx(np.mean((v >= lo) & (v <= hi)))
    assert r["templates_per_draw"] is None
    assert rn.recal_summary([_pair("A", 1, 10)], "hamming", "100") is None


def test_recal_table_flags_batch_band():
    lines = rn.recal_table(_c2a())
    batch = [l for l in lines if "group of sheets" in l]
    assert batch and all("not valid (2 templates)" in l for l in batch)


def test_recal_table_splits_mixed_change():
    c2a = {
        "changes": {
            "scantrust_session": {
                "pairs": [
                    _pair("to_batch", 88, 500, [0.1], per_template=True),
                    _pair("to_unique", 2, 3500, [0.05]),
                ]
            }
        }
    }
    lines = rn.recal_table(c2a)
    to_batch = [line for line in lines if "to_batch" in line]
    to_unique = [line for line in lines if "to_unique" in line]
    assert len(to_batch) == len(to_unique) == len(rn.TRANSFER_SCORES)
    assert all("not valid" in line for line in to_batch)
    assert not any("not valid" in line for line in to_unique)


def test_group_summary_range_and_bounds():
    lines = rn.group_summary(_c2a())
    row = next(l for l in lines if "A_1_to_0" in l)
    lo = clopper_pearson(3, 754)[0]
    hi = clopper_pearson(280, 829)[1]
    assert f"{rn.pct(round(3 / 754, 5))} to {rn.pct(round(280 / 829, 5))}" in row
    assert f"CI from {rn.pct(lo)} to {rn.pct(hi)}" in row
    assert rn.NO_CI in next(l for l in lines if "| batch |" in l)


def test_session_cell_checks_interval():
    t = _target("session_1", 777, 829)
    assert rn.session_cell(t, "logistic") == rn.pct_ci(
        round(777 / 829, 5), t["rejected"]["logistic"]["0.05"]["ci"]
    )
    t["rejected"]["logistic"]["0.05"]["ci"] = [0.5, 0.6]
    with pytest.raises(ValueError):
        rn.session_cell(t, "logistic")


def test_session_tables_cover_every_reference():
    text = "\n".join(rn.session_tables(_c2b()))
    assert "HPI76_session0" in text and "scantrust" in text
    assert "t_session_2" in text and "100.0 [" in text
    assert "Holds: True" in text


def test_fakes_tables():
    text = "\n".join(rn.fakes_tables(_fakes()))
    assert "session: HPI55 (429 originals judged)" in text
    assert "6.8 [4.6, 9.6]" in text  # fixed P_miss with its interval
    assert "0.0 [0.0, 0.86]" in text  # fixed P_fa
    assert "5.0 (4.0 to 7.0) / 0.10 (0.0 to 0.20)" in text


# ----------------------------------------------------------------------------- files


def _write_result(cfg_dir, res_dir, name, result, test=False):
    text = f"name: {name}\n"
    (cfg_dir / f"{name}.yaml").write_text(text)
    h = hashlib.sha1(text.encode()).hexdigest()[:8]
    path = res_dir / (f"{name}_{h}_test.json" if test else f"{name}_{h}.json")
    path.write_text(json.dumps(result))
    return path


def test_result_file_by_config_hash(tmp_path, monkeypatch):
    cfg, res = tmp_path / "configs", tmp_path / "results"
    cfg.mkdir(), res.mkdir()
    monkeypatch.setattr(rn, "CONFIGS", cfg)
    p = _write_result(cfg, res, "c2b", _c2b())
    assert rn.result_file("c2b", [tmp_path, res]) == p
    assert rn.result_file("c2b", [res], test=True) is None
    with pytest.raises(SystemExit):
        rn.load(p, "c2a_transfer")
    with pytest.raises(SystemExit):
        rn.load(p, "c2b_session", stage="test")


def test_seed_rows_flag_missing(tmp_path):
    (tmp_path / "a.json").write_text(
        json.dumps({"experiment": "x", "git": "abcdef0123", "config": {"seed": 3}})
    )
    (tmp_path / "b.json").write_text(json.dumps({"experiment": "y", "stage": "test", "config": {}}))
    rows = rn.seed_rows([tmp_path])
    assert rows[0] == ["a.json", "x", "-", "abcdef0", "3"]
    assert rows[1] == ["b.json", "y", "test", "-", "MISSING"]


def test_main_writes_every_section(tmp_path, monkeypatch, capsys):
    cfg, res = tmp_path / "configs", tmp_path / "results"
    cfg.mkdir(), res.mkdir()
    monkeypatch.setattr(rn, "CONFIGS", cfg)
    _write_result(cfg, res, "c2a", _c2a())
    _write_result(cfg, res, "c2b", _c2b())
    _write_result(cfg, res, "c2a_fakes", _fakes(), test=True)
    out = tmp_path / "numbers.md"
    assert rn.main(["--results", str(res), "--out", str(out)]) == 0
    text = out.read_text()
    for title in (
        "## Inputs",
        "another condition",
        "## Every pair",
        "another session",
        "Transfer with fakes",
        "## Seeds",
    ):
        assert title in text
    assert "NOT FOUND" not in text and "| MISSING |" not in text
    first = text
    rn.main(["--results", str(res), "--out", str(out)])
    assert out.read_text() == first  # same inputs, same file


def test_main_skips_missing_results(tmp_path, monkeypatch, capsys):
    cfg, res = tmp_path / "configs", tmp_path / "results"
    cfg.mkdir(), res.mkdir()
    monkeypatch.setattr(rn, "CONFIGS", cfg)
    _write_result(cfg, res, "c2b", _c2b())
    (cfg / "c2a.yaml").write_text("x: 1\n")
    (cfg / "c2a_fakes.yaml").write_text("x: 2\n")
    out = tmp_path / "numbers.md"
    rn.main(["--results", str(res), "--out", str(out)])
    text = out.read_text()
    assert text.count("NOT FOUND") == 2
    assert "another session" in text and "## Every pair" not in text
    assert "not found" in capsys.readouterr().out
