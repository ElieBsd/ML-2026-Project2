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
    """Transfer-like pair: k of n originals rejected by both scores at 5 %."""
    rate = round(k / n, 5)
    p = {
        "group": group,
        "ref": f"{group}_ref",
        "target": f"{group}_target",
        "n_target": n,
        "fixed": {s: {"0.05": rate} for s in rn.TRANSFER_SCORES},
        "analytic_centered_z": {"0.05": round(2 * rate, 5)},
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


def _transfer():
    return {
        "experiment": "threshold_transfer",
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


def _session_change():
    ref = {
        "reference": "base",
        "targets": [_target("session_1", 777, 829), _target("session_2", 835, 835)],
    }
    return {
        "experiment": "session_change",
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
        "experiment": "threshold_transfer_fakes",
        "stage": "test",
        "git": "d9b576a",
        "config": {"seed": 0},
        "session": {"HPI55": {"n_originals": 429, "fakes": {"f55/55": scores}}},
        "phone": {},
    }


def _rho(value, lo, hi, q025=-0.0001, q975=0.0003):
    return {"value": value, "ci": [lo, hi], "null": {"q025": q025, "q975": q975, "draws": 200}}


def _within(rho, n_templates, n_reads, by_class=None):
    by_class = by_class or [0.04, 0.08, 0.19, 0.26, 0.31, 0.31, 0.28, None]
    return {
        "n_templates": n_templates,
        "n_reads": n_reads,
        "rho": rho,
        "rho_ci": [rho - 0.001, rho + 0.001],
        "null_rho": {"mean": 0.0, "q025": -0.00016, "q975": 0.00018, "draws": 200},
        "share_by_class": [0.125] * 8,
        "rho_by_class": by_class,
        "rho_by_class_ci": [None if v is None else [v - 0.01, v + 0.01] for v in by_class],
    }


def _file(ratio):
    return {"sd_image_over_binomial": ratio, "sd_image_over_binomial_ci": [ratio - 1, ratio + 1]}


def _noise_sources():
    split = {
        part: {"value": v, "ci": [v - 0.002, v + 0.002]}
        for part, v in (("template", 0.24847), ("print", 0.3056), ("capture", 0.44594))
    }
    return {
        "experiment": "noise_sources",
        "git": "689db01aaaa",
        "config": {"seed": 0},
        "indigo": {
            "within": {
                "prints_HPI55_s1": _within(
                    0.24847, 1355, 10, [0.04, 0.08, 0.19, 0.26, 0.31, 0.31, 0.28, 0.16]
                ),
                "prints_HPI76_s1": _within(0.19025, 1429, 3),
                "scans_HPI55_s1": {
                    **_within(0.55406, 1289, 4),
                    # wider than the null of the prints: must not enter their largest bound
                    "null_rho": {"mean": 0.0, "q025": -0.0009, "q975": 0.0009, "draws": 200},
                },
            },
            "decomposition": {"HPI55": {**split, "prints": "p", "reads": "r"}},
            "files": {
                "variability_HPI55_session1_print1_scan1": _file(11.2),
                "variability_HPI55_session0_print1_scan1": _file(15.43014),
                "variability_HPI76_session2_print1_scan1": _file(7.88991),
                "mobile_original_iPhone12Pro_run5": _file(6.3677),
                "mobile_original_SamsungGN20U_run1": _file(13.10269),
            },
        },
        "scantrust": {
            "batch": {
                "n_templates": 50,
                "n_reads": 50,
                "rho": _rho(0.23218, 0.22374, 0.23759, q975=0.0003),
                "rho_within_sheet": _rho(0.23677, 0.22848, 0.2425),
                "rho_between_sheets": _rho(0.23115, 0.22282, 0.23662),
                "rho_by_class": [-0.06, 0.09, 0.17, 0.23, 0.27, 0.27, 0.24, 0.12],
                "share_by_class": [0.125] * 8,
                "rho_by_class_ci": [[-0.25, -0.04]] + [[0.0, 0.3]] * 7,
                "image_sd_image_over_binomial": _rho(0.90211, 0.74984, 1.05382, 0.0, 0.24021),
                "image_sd_total_over_binomial": _rho(1.34677, 1.24991, 1.45277, 0.969, 1.028),
            },
            "unique_pool": {
                "image_sd_image_over_binomial": _rho(0.67624, 0.62354, 0.72189, 0.0, 0.21642),
                "image_sd_total_over_binomial": _rho(1.20719, 1.17848, 1.23334, 0.976, 1.023),
            },
        },
    }


def _noframe():
    return {
        "experiment": "noise_sources_no_frame",
        "git": "abcdef0aaaa",
        "config": {"seed": 0},
        "scantrust": {
            "batch": {
                "image_sd_image_over_binomial": _rho(0.75949, 0.6, 0.9, 0.0, 0.23),
                "image_sd_total_over_binomial": _rho(1.25571, 1.15, 1.35, 0.97, 1.03),
            },
            "unique_pool": {
                "image_sd_image_over_binomial": _rho(0.65764, 0.61, 0.70, 0.0, 0.21),
                "image_sd_total_over_binomial": _rho(1.19686, 1.17, 1.22, 0.976, 1.023),
            },
        },
    }


def _model(logloss, gain, rho_left=None):
    m = {
        "logloss": logloss,
        "logloss_ci": [logloss - 0.001, logloss + 0.001],
        "gain_vs_3x3": gain,
        "gain_vs_3x3_ci": [gain - 0.001, gain + 0.001],
    }
    if rho_left is not None:
        m["rho_left"] = rho_left
        m["rho_left_ci"] = [rho_left - 0.005, rho_left + 0.005]
    return m


def _flip_models():
    indigo_test = {
        "n_templates": 275,
        "n_reads": 10,
        "table_9bits": _model(0.24144, 0.0, 0.24639),
        "table_25bits": _model(0.21309, 0.11742, 0.13802),
        "trees_7x7": _model(0.21072, 0.12721, 0.14064),
        "ceiling": {"logloss": 0.19803, "logloss_ci": [0.19675, 0.19937], "gain_vs_3x3": 0.17978},
    }
    return {
        "experiment": "flip_models",
        "git": "444a17abbbb",
        "config": {"seed": 0},
        "indigo": {
            "tests": {
                "test": indigo_test,
                "HPI76_session1": {
                    "n_templates": 275,
                    "n_reads": 3,
                    "table_9bits": _model(0.42018, 0.0),
                    "table_25bits": _model(0.40899, 0.02664),
                },
            }
        },
        "scantrust": {
            "tests": {
                "test_batch": {
                    "n_templates": 50,
                    "n_reads": 50,
                    "table_9bits": _model(0.381, 0.0, 0.16926),
                    "table_25bits": _model(0.35315, 0.0731, 0.07521),
                    "new_model": _model(0.3, 0.2),
                }
            }
        },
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
    lines = rn.recal_table(_transfer())
    batch = [l for l in lines if "group of sheets" in l]
    assert batch and all("not valid (2 templates)" in l for l in batch)


def test_recal_table_splits_mixed_change():
    threshold_transfer = {
        "changes": {
            "scantrust_session": {
                "pairs": [
                    _pair("to_batch", 88, 500, [0.1], per_template=True),
                    _pair("to_unique", 2, 3500, [0.05]),
                ]
            }
        }
    }
    lines = rn.recal_table(threshold_transfer)
    to_batch = [line for line in lines if "to_batch" in line]
    to_unique = [line for line in lines if "to_unique" in line]
    assert len(to_batch) == len(to_unique) == len(rn.TRANSFER_SCORES)
    assert all("not valid" in line for line in to_batch)
    assert not any("not valid" in line for line in to_unique)


def test_group_summary_range_and_bounds():
    lines = rn.group_summary(_transfer())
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
    text = "\n".join(rn.session_tables(_session_change()))
    assert "HPI76_session0" in text and "scantrust" in text
    assert "t_session_2" in text and "100.0 [" in text
    assert "Holds: True" in text


def test_fakes_tables():
    text = "\n".join(rn.fakes_tables(_fakes()))
    assert "session: HPI55 (429 originals judged)" in text
    assert "6.8 [4.6, 9.6]" in text  # fixed P_miss with its interval
    assert "0.0 [0.0, 0.86]" in text  # fixed P_fa
    assert "5.0 (4.0 to 7.0) / 0.10 (0.0 to 0.20)" in text


# ----------------------------------------------------------------------------- noise and flip models


def test_rho_tables_give_value_interval_and_null():
    text = "\n".join(rn.rho_tables(_noise_sources()))
    assert "| Indigo, prints_HPI55_s1 | 1355 x 10 | 0.248 [0.247, 0.249] |" in text
    assert "| Scantrust batch_cdp, between prints | 50 x 50 | 0.232 [0.224, 0.238] |" in text
    assert "-0.0001 to 0.0003" in text
    # largest bound of the null over the sets of prints: HPI55, HPI76, Scantrust
    assert "largest absolute bound of the null range: 0.00030" in text


def test_noise_split_in_percent():
    text = "\n".join(rn.split_table(_noise_sources()))
    assert "| HPI55 | 24.8 [24.6, 25.0] | 30.6 [30.4, 30.8] | 44.6 [44.4, 44.8] |" in text


def test_rho_by_class_uses_the_reliability_classes():
    lines = rn.class_table(_noise_sources())
    assert lines[0].startswith("| P_b class |")
    assert "| 0.30 to 0.50 |" in lines[6]
    assert "0.310 [0.300, 0.320]" in lines[6]
    assert lines[-1].count("| - |") == 1  # HPI76 has no symbol in the last class


def test_image_effect_ranges_over_files():
    text = "\n".join(rn.image_table(_noise_sources()))
    assert "| Indigo scans | 3 | 7.9 [6.9, 8.9] to 15.4 [14.4, 16.4] |" in text
    assert "| Indigo phone captures | 2 | 6.4 [5.4, 7.4] to 13.1 [12.1, 14.1] |" in text
    assert "| Scantrust batch_cdp | 0.90 [0.75, 1.05] | 0.00 to 0.24 | 1.35 [1.25, 1.45] |" in text
    assert "no frame" not in text


def test_image_effect_without_the_frame_follows_each_scantrust_row():
    lines = rn.image_table(_noise_sources(), _noframe())
    i = lines.index(
        "| Scantrust batch_cdp | 0.90 [0.75, 1.05] | 0.00 to 0.24 | 1.35 [1.25, 1.45] |"
    )
    assert lines[i + 1] == (
        "| Scantrust batch_cdp, pattern only (no frame) | 0.76 [0.60, 0.90] | 0.00 to 0.23 "
        "| 1.26 [1.15, 1.35] |"
    )
    assert lines[i + 3].startswith("| Scantrust unique_cdp (templates of the pool), pattern only")
    assert "0.66 [0.61, 0.70]" in lines[i + 3]


def test_flip_model_tables():
    text = "\n".join(rn.flip_model_tables(_flip_models()))
    assert "### Indigo HPI55 session 1, held-out templates (275 x 10)" in text
    assert "| 5x5 table with back-off | 0.2131 [0.2121, 0.2141] | 11.7 [11.6, 11.8] |" in text
    assert "0.138 [0.133, 0.143]" in text
    assert "| per-position ceiling | 0.1980 [0.1968, 0.1994] | 18.0 | - |" in text
    assert "### Indigo HPI76 session 1, models of HPI55" in text
    assert "| 5x5 table with back-off | 0.4090 [0.4080, 0.4100] | 2.7 [2.6, 2.8] | - |" in text
    assert "| new_model |" in text  # a model without a label keeps its key


def _write_config_and_result(cfg_dir, res_dir, name, config_text, result, stem_hash):
    (cfg_dir / f"{name}.yaml").write_text(config_text)
    path = res_dir / f"{name}_{stem_hash}.json"
    path.write_text(json.dumps(result))
    return path


def test_result_file_by_config_content_when_only_comments_changed(tmp_path, monkeypatch):
    cfg, res = tmp_path / "configs", tmp_path / "results"
    cfg.mkdir(), res.mkdir()
    monkeypatch.setattr(rn, "CONFIGS", cfg)
    result = {**_noise_sources(), "config": {"seed": 0, "data_dir": "dataset"}}
    old = _write_config_and_result(
        cfg, res, "noise_sources", "# new comment\nseed: 0\ndata_dir: dataset\n", result, "0123abcd"
    )
    assert rn.result_file("noise_sources", [res]) == old
    # another content, or another experiment with the same prefix, is never taken
    (cfg / "noise_sources.yaml").write_text("seed: 1\ndata_dir: dataset\n")
    assert rn.result_file("noise_sources", [res]) is None
    (cfg / "threshold_transfer.yaml").write_text("seed: 0\n")
    (res / "threshold_transfer_fakes_0123abcd.json").write_text(json.dumps({"config": {"seed": 0}}))
    assert rn.result_file("threshold_transfer", [res]) is None


def test_result_file_without_config_is_not_found(tmp_path, monkeypatch):
    monkeypatch.setattr(rn, "CONFIGS", tmp_path)
    assert rn.result_file("flip_models", [tmp_path]) is None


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
    p = _write_result(cfg, res, "session_change", _session_change())
    assert rn.result_file("session_change", [tmp_path, res]) == p
    assert rn.result_file("session_change", [res], test=True) is None
    with pytest.raises(SystemExit):
        rn.load(p, "threshold_transfer")
    with pytest.raises(SystemExit):
        rn.load(p, "session_change", stage="test")


def test_seed_rows_flag_missing(tmp_path):
    (tmp_path / "a.json").write_text(
        json.dumps({"experiment": "x", "git": "abcdef0123", "config": {"seed": 3}})
    )
    (tmp_path / "b.json").write_text(json.dumps({"experiment": "y", "stage": "test", "config": {}}))
    rows = rn.seed_rows([tmp_path])
    assert rows[0] == ["a.json", "x", "-", "abcdef0", "3"]
    assert rows[1] == ["b.json", "y", "test", "-", "MISSING"]


def _announced():
    mcnemar = {
        "test": "mcnemar_exact",
        "p_fa_first": 0.0035,
        "p_fa_second": 0.58,
        "n_fakes": 1149,
        "only_first_rejects": 662,
        "only_second_rejects": 0,
    }
    wilcoxon = {"test": "wilcoxon_paired", "n_templates": 40, "mean_p_fa_first": 0.45}
    return {
        "experiment": "announced_tests",
        "stage": "test",
        "git": "abcdef0",
        "config": {"seed": 0, "alpha": 0.05},
        "comparisons": {
            "1_a_vs_b_phone": {**mcnemar, "p_value": 1e-199},
            "2_a_vs_b_batch": {**wilcoxon, "mean_p_fa_second": 0.6, "p_value": 0.031},
            "3_min3_vs_single_phone": {**mcnemar, "target_p_miss": 0.01, "p_value": 0.0},
        },
        "predictions": {
            "vote": {"rule": "lrt_vote below half of hamming", "holds": True},
            "context_mask": {"rule": "5x5 mask not lower on batch_cdp", "holds": False},
        },
    }


def _detection():
    fakes = {s: {"p_err_min_oracle": 0.01 * (i + 1)} for i, s in enumerate(rn.FREE_SCORES)}
    return {
        "experiment": "fake_free_detection",
        "stage": "test",
        "git": "abcdef0",
        "config": {"seed": 0},
        "indigo": {f"mobile_{ph}": {"fakes": {"EHPI55": fakes}} for ph in rn.PHONES},
        "predictions": {"replication": {"rule": "masked below 2 %", "holds": True}},
    }


def _oracle():
    fail = {"judged": "batch", "row": "all", "fakes": "otsu", "logistic": 0.006}
    return {
        "experiment": "supervised_oracle",
        "stage": "test",
        "git": "abcdef0",
        "config": {"seed": 0},
        "prediction": {
            "same_condition": {
                "holds": False,
                "cells": 38,
                "failing": [{**fail, "best_fake_free": 0.0}],
            },
            "other_condition": {
                "holds": True,
                "cases": {"other_phone": {"cells": 2, "worse_cells": 1}},
            },
        },
    }


def _two_pass():
    pp = {
        "P_obs": {"corr": 0.729, "corr_ci": [0.71, 0.744]},
        "P_b": {"corr": 0.629, "corr_ci": [0.616, 0.641]},
    }
    lowest = {
        "class": [0.0, 0.01],
        "P_b": 0.0072,
        "P_obs": 0.0015,
        "gap_pred": 0.0115,
        "gap_pred_ci": [0.0109, 0.0119],
        "gap_obs": 0.0047,
        "gap_obs_ci": [0.004, 0.0051],
    }
    phone = {"per_pattern": pp, "by_class": [lowest]}
    return {
        "experiment": "two_pass_prediction",
        "stage": "test",
        "git": "abcdef0",
        "config": {
            "seed": 0,
            "prediction": {
                "phone": {"min_corr": 0.5},
                "averaging": {"attacks": ["otsu+unsharp"], "p_min": 0.5},
            },
        },
        "indigo": {"mobile": {ph: phone for ph in rn.PHONES}},
        "scantrust": {"batch": {"otsu+unsharp": {"per_pattern": pp}}},
        "prediction": {
            "phone": {
                "device": "iPhone12Pro",
                "corr": {"P_obs": 0.729, "P_b": 0.629},
                "holds": True,
            },
            "batch_otsu+unsharp": {"holds": True},
        },
    }


def _three_captures():
    def r(p_fa):
        return {"p_fa": p_fa, "p_fa_ci": [0.0, 0.01], "p_miss": 0.05, "p_miss_ci": [0.04, 0.06]}

    mh = {"pooled": {"alpha_0.05": r(0.576)}, "single": {"alpha_0.05": r(0.62)}}
    mh["min3"] = {"alpha_0.05": r(0.0035)}
    return {
        "experiment": "best_of_three",
        "stage": "test",
        "git": "abcdef0",
        "config": {"seed": 0},
        "indigo_mobile": {ph: {"results": {"masked_hamming": mh}} for ph in rn.PHONES},
    }


def test_paired_tests_give_every_p_value_and_a_bonferroni_column():
    text = "\n".join(rn.paired_tests(_announced()))
    assert "p < 0.05 / 3" in text
    assert "| 1e-199 | yes |" in text
    assert "| 0.031 | no |" in text  # above 0.05 / 3
    assert "| < 1e-300 | yes |" in text  # a p-value written as 0
    assert "| 1.0 |" in text  # its own target P_miss; the others take the config alpha
    assert "662 / 0 rejected by one score only" in text and "40 templates" in text


def test_every_judged_prediction_is_listed_with_its_outcome():
    res = {
        "announced_tests": _announced(),
        "fake_free_detection": _detection(),
        "supervised_oracle": _oracle(),
        "two_pass_prediction": _two_pass(),
    }
    rows = rn.prediction_rows(res)
    names = [(r[0], r[1], r[3]) for r in rows]
    assert ("announced_tests", "context_mask", "False") in names
    assert ("fake_free_detection", "replication", "True") in names
    assert ("supervised_oracle", "same_condition", "False") in names
    assert ("two_pass_prediction", "batch_otsu+unsharp", "True") in names
    same = next(r for r in rows if r[1] == "same_condition")
    assert "38 cells; fails in 1" in same[2]
    assert "| batch | all | otsu | 0.60 | 0.0 |" in "\n".join(rn.failing_cells(_oracle()))


def test_two_pass_correlations_and_lowest_class():
    text = "\n".join(rn.two_pass_table(_two_pass()))
    assert "| iPhone12Pro | 0.73 [0.71, 0.74] | 0.63 [0.62, 0.64] |" in text
    assert "| batch otsu+unsharp |" in text
    line = rn.lowest_class(_two_pass())
    assert "P_b of the codebook 0.72" in line and "test originals 0.15" in line


def test_p_err_min_is_given_per_phone_and_score():
    text = "\n".join(rn.p_err_min_table(_detection()))
    assert "| iPhone12Pro | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 |" in text


def test_three_captures_give_the_thesis_rule_next_to_the_best_of_three():
    text = "\n".join(rn.three_captures_table(_three_captures()))
    assert "| SamsungGN20U | three captures, flips counted together (thesis) | 0.05 | 57.6" in text
    assert "| SamsungGN20U | best of three (minimum score) | 0.05 | 0.35 [0.0, 1.0]" in text


def test_threshold_from_the_model_alone():
    text = "\n".join(rn.analytic_table(_transfer()))
    # session pairs: 280 / 829 and 3 / 754 rejected by the fixed threshold, doubled here
    assert "| other session | 2 | 0.80 | 34.2 | 67.6 |" in text


def test_main_writes_every_section(tmp_path, monkeypatch, capsys):
    cfg, res = tmp_path / "configs", tmp_path / "results"
    cfg.mkdir(), res.mkdir()
    monkeypatch.setattr(rn, "CONFIGS", cfg)
    _write_result(cfg, res, "threshold_transfer", _transfer())
    _write_result(cfg, res, "session_change", _session_change())
    _write_result(cfg, res, "threshold_transfer_fakes", _fakes(), test=True)
    _write_result(cfg, res, "noise_sources", _noise_sources())
    _write_result(cfg, res, "noise_sources_no_frame", _noframe())
    _write_result(cfg, res, "flip_models", _flip_models())
    _write_result(cfg, res, "announced_tests", _announced())
    _write_result(cfg, res, "fake_free_detection", _detection(), test=True)
    _write_result(cfg, res, "supervised_oracle", _oracle(), test=True)
    _write_result(cfg, res, "two_pass_prediction", _two_pass(), test=True)
    _write_result(cfg, res, "best_of_three", _three_captures(), test=True)
    out = tmp_path / "numbers.md"
    assert rn.main(["--results", str(res), "--out", str(out)]) == 0
    text = out.read_text()
    for title in (
        "## Inputs",
        "another condition",
        "## Every pair",
        "another session",
        "Transfer with fakes",
        "Noise of originals that the 3x3 model misses",
        "Flip models with a larger context",
        "## Seeds",
        "pattern only (no frame)",
        "A threshold from the model alone",
        "Paired tests announced before the test stage",
        "Predictions judged on the test templates",
        "where a fake gives itself away",
        "error at the best threshold",
        "three captures of each image",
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
    _write_result(cfg, res, "session_change", _session_change())
    (cfg / "threshold_transfer.yaml").write_text("x: 1\n")
    (cfg / "threshold_transfer_fakes.yaml").write_text("x: 2\n")
    out = tmp_path / "numbers.md"
    rn.main(["--results", str(res), "--out", str(out)])
    text = out.read_text()
    # not found: threshold_transfer, threshold_transfer_fakes; no config for noise_sources,
    # noise_sources_no_frame, flip_models and the five test-stage results
    assert text.count("NOT FOUND") == 10
    assert "another session" in text and "## Every pair" not in text
    assert "Flip models with a larger context" not in text
    assert "not found" in capsys.readouterr().out
