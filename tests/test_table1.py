import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from experiments import table1

A = table1.ALPHA


def _img(p_fa, p_miss=0.05):
    return {"p_fa": p_fa, "p_miss": p_miss, "p_fa_ci": [max(p_fa - 0.01, 0), p_fa + 0.01]}


def _tpl(p_fa, p_miss=0.06):
    return {"p_fa": p_fa, "p_miss": p_miss, "p_fa_ci_template_bootstrap": [p_fa - 0.1, p_fa + 0.1]}


SHORT = ("f55/55", "f55/76", "f76/55", "f76/76")
LONG = ("HPI55_EHPI55", "HPI55_EHPI76", "HPI76_EHPI55", "HPI76_EHPI76")


def _indigo(keys, value):
    """Detection-like indigo block: P_fa of a fake type = its index / 100 + value."""
    out = {}
    for ph in table1.PHONES:
        out[f"mobile_{ph}"] = {"fakes": {"EHPI55": {k: {A: _img(value)} for k in keys}}}
    for p in table1.PRINTERS:
        fakes = {fk: {k: {A: _img(value + i / 100)} for k in keys} for i, fk in enumerate(SHORT)}
        out[f"scanner_{p}"] = {"fakes": fakes}
    return out


def _results():
    scores = [k for k, _ in table1.SCORES]
    masks = [k for k, _ in table1.MASKS + table1.MASK_CONTROLS]
    batch_attacks = (*table1.ATTACKS, table1.NOT_SHOWN_ATTACK)
    detection = {
        "experiment": "fake_free_detection",
        "stage": "test",
        "git": "abc",
        "indigo": _indigo(scores, 0.2),
        "scantrust_batch": {
            "attacks": {
                a: {k: {A: {"conformal": _tpl(0.5)}} for k in scores} for a in table1.ATTACKS
            }
            | {table1.NOT_SHOWN_ATTACK: {k: {A: {"conformal": _tpl(0.0)}} for k in scores}}
        },
        "scantrust_unique": {
            "n_seeds": 20,
            "attacks": {
                a: {k: {A: {"p_fa_mean": 0.01 * i}} for i, k in enumerate(scores)}
                for a in ("otsu", "deep")
            },
        },
    }
    context_mask = {
        "experiment": "context_mask",
        "stage": "test",
        "git": "abc",
        "indigo": _indigo(masks, 0.1),
        "scantrust_batch": {a: {k: {A: _tpl(0.7)} for k in masks} for a in table1.ATTACKS},
    }
    likelihood_ratio = {
        "experiment": "averaging_likelihood_ratio",
        "stage": "test",
        "git": "abc",
        "scantrust_batch": {
            "attacks": {a: {"lrt_vote": {A: {"conformal": _tpl(0.04)}}} for a in batch_attacks}
        },
    }
    mh = {"single": {A: _img(0.6)}, "pooled": {A: _img(0.5)}, "min3": {A: _img(0.003)}}
    best_of_three = {
        "experiment": "best_of_three",
        "stage": "test",
        "git": "abc",
        "config": {"captures": [1, 2, 3]},
        "indigo_mobile": {ph: {"results": {"masked_hamming": mh}} for ph in table1.PHONES},
    }

    def logistic(judged, value):
        return {fk: {A: {"conformal": _img(value)}} for fk in judged}

    conditions = {}
    for ph, other in zip(table1.PHONES, table1.PHONES[::-1]):
        conditions[f"mobile {ph}"] = {
            "oracle": {
                f"trained on {ph}": {"logistic": logistic(["EHPI55"], 0.01)},
                f"trained on {other}": {"logistic": logistic(["EHPI55"], 0.3)},
            }
        }
    for p in table1.PRINTERS:
        # trained on the printer of the originals: 0.0 on its own fakes, 0.4 on the others;
        # trained on the other printer: 0.0 on its own fakes, 0.8 on those of the originals;
        # 0.1 more when the template estimate differs; trained on all types: 0.01 to 0.04
        oracle = {}
        for row in LONG:
            own = row.startswith(p)

            def value(fk, row=row, own=own):
                if fk == row:
                    return 0.0
                return (0.4 if own else 0.8) + (0.1 if fk[-5:] != row[-5:] else 0.0)

            oracle[row] = {"logistic": {fk: {A: {"conformal": _img(value(fk))}} for fk in LONG}}
        oracle["all"] = {
            "logistic": {fk: {A: {"conformal": _img((i + 1) / 100)}} for i, fk in enumerate(LONG)}
        }
        conditions[f"scanner {p}"] = {"oracle": oracle}
    by_c = {
        c: {a: {A: {"conformal": {"p_fa": v}}} for a in table1.ATTACKS}
        for c, v in (("0.1", 0.9), ("10.0", 0.7))
    }
    batch = {a: {"logistic": logistic(table1.ATTACKS, 0.05)} for a in table1.ATTACKS}
    batch["all"] = {"logistic": logistic(table1.ATTACKS, 0.02)}
    batch["unique V_U (all attacks)"] = {
        "logistic": logistic(table1.ATTACKS, 0.7),
        "logistic_by_C": by_c,
        "models": [{"C": 10.0}, {"C": 10.0}],  # one entry per judged part, one model
    }
    conditions["batch"] = {"oracle": batch}
    for p in table1.PRINTERS:  # C = 100 for every scanner model but one
        for row, trained in conditions[f"scanner {p}"]["oracle"].items():
            trained["models"] = [{"C": 1.0 if (p, row) == ("HPI76", "all") else 100.0}] * 2
    oracle = {
        "experiment": "supervised_oracle",
        "stage": "test",
        "git": "abc",
        "config": {"Cs": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "n_splits": 5},
        "conditions": conditions,
    }
    return {
        "detection": detection,
        "oracle": oracle,
        "likelihood_ratio": likelihood_ratio,
        "best_of_three": best_of_three,
        "context_mask": context_mask,
    }


def test_scanner_fakes_split_by_the_printer_of_the_fake():
    assert table1.scanner_fakes("HPI55", True, "short") == ["f55/55", "f55/76"]
    assert table1.scanner_fakes("HPI55", False, "short") == ["f76/55", "f76/76"]
    assert table1.scanner_fakes("HPI76", True, "long") == ["HPI76_EHPI55", "HPI76_EHPI76"]


def test_scanner_columns_are_ranges_without_interval():
    rows = dict(table1.detection_rows(_results()["detection"]))
    same = rows["Hamming distance"]["scanner_same"]
    # originals HPI55: f55/* are fakes 0 and 1; originals HPI76: f76/* are fakes 2 and 3
    assert same.p_fa == pytest.approx((0.2, 0.23))
    assert same.ci is None


def test_other_printer_keeps_the_estimate():
    assert table1.other_printer("HPI55_EHPI76") == "HPI76_EHPI76"
    assert table1.other_printer("HPI76_EHPI55") == "HPI55_EHPI55"


def test_oracle_same_condition_is_the_model_trained_on_all_fakes():
    same, _ = (cells for _, cells in table1.oracle_rows(_results()["oracle"]))
    # model "all": fakes HPI55_* are 0.01 and 0.02, HPI76_* are 0.03 and 0.04
    assert same["scanner_same"].p_fa == pytest.approx((0.01, 0.04))
    assert same["scanner_other"].p_fa == pytest.approx((0.01, 0.04))
    assert same["otsu+unsharp"].p_fa == (0.02,)  # not the model trained on otsu+unsharp
    assert same["iPhone"].p_fa == (0.01,)


def test_oracle_scanner_other_condition_keeps_the_estimate():
    _, other = (cells for _, cells in table1.oracle_rows(_results()["oracle"]))
    # same-printer fakes judged by the model trained on the same estimate, other printer
    assert other["scanner_same"].p_fa == (0.8, 0.8)
    # other-printer fakes judged by the model trained on the same estimate, same printer
    assert other["scanner_other"].p_fa == (0.4, 0.4)
    assert other["iPhone"].p_fa == (0.3,)
    assert other["deep+unsharp"].p_fa == (0.7,)


def test_extension_rows_fill_only_their_columns():
    rows = dict(
        table1.extension_rows(
            *(_results()[k] for k in ("likelihood_ratio", "best_of_three", "context_mask"))
        )
    )
    best, pooled = (label for _, label in table1.THREE_CAPTURES[::-1])
    assert set(rows["likelihood ratio, averaging attacker"]) == set(table1.ATTACKS)
    assert set(rows[best]) == {"iPhone", "Samsung"}
    assert rows[best]["Samsung"].p_fa == (0.003,)
    assert rows[pooled]["Samsung"].p_fa == (0.5,)  # the rule of the thesis, not one capture
    assert "thesis rule" in pooled


def test_twelve_rows_and_the_two_mask_controls_in_the_note():
    blocks, facts = table1.build(_results())
    labels = [label for _, rows in blocks for label, _ in rows]
    assert len(labels) == 11  # 12 with the CNN row
    assert not any("one capture" in label or "same positions" in label for label in labels)
    tex = table1.render(blocks, facts, {})
    # context-mask results: 0.1, plus the fake index / 100 on the scanner (0 to 3)
    assert r"$3\times3$ context (10.0, 10.0, 10.0--13.0, 10.0--13.0, 70.0, 70.0)" in tex
    assert "plain Hamming distance (10.0, 10.0" in tex


def test_note_gives_what_the_columns_leave_out():
    blocks, facts = table1.build(_results())
    tex = table1.render(blocks, facts, {})
    assert "plain otsu attack of Scantrust batch, rejected by the Hamming distance (0.0)" in tex
    assert "accepted by the likelihood ratio (4.0 [-6.0, 14.0])" in tex
    # unique: scores are 0.00, 0.01, ..., 0.04 for the five scores of the table
    assert "no score without fakes accepts more than 4.0" in tex and "over 20 draws" in tex
    assert "2 attacks" in tex


def test_note_gives_the_c_of_every_logistic_model():
    c = table1.logistic_c(_results()["oracle"])
    assert c["scanner_at_edge"] == (9, 10)  # each model once, not once per judged part
    assert c["range"] == (1.0, 100.0) and c["n_splits"] == 5
    tex = table1.render(*table1.build(_results()), {})
    assert "5-fold cross-validation grouped by template" in tex
    assert "for 9 of the 10 scanner models" in tex


def test_note_gives_the_widest_scanner_interval():
    blocks, facts = table1.build(_results())
    # every image cell has an interval of p_fa +- 0.01; at p_fa = 0 it is [0, 0.01]
    assert facts["scanner_width"] == pytest.approx(0.02)
    assert "the widest 2.0 points wide" in table1.render(blocks, facts, {})


def test_bold_marks_the_lowest_rate_without_fakes_never_the_oracle():
    blocks, by_c = table1.build(_results())
    best = table1.best_fake_free(blocks[:2])
    assert best["otsu+unsharp"] == pytest.approx(0.04)
    assert best["Samsung"] == pytest.approx(0.003)
    tex = table1.render(blocks, by_c, {"x.json": "abc"})
    assert r"\textbf{4.0}" in tex and r"\textbf{0.3}" in tex
    assert r"\textbf{1.0}" not in tex  # oracle iPhone, 0.01, lower than the best without fakes


def test_other_session_range_over_c():
    by_c = table1.other_session_by_c(_results()["oracle"])
    assert by_c["chosen"] == [10.0]
    assert by_c["range"]["otsu+unsharp"] == (0.7, 0.9)


def test_formatting():
    assert table1.pct(0.5804) == "58.0"
    assert table1.span((0.0, 0.00004)) == "0.0"
    assert table1.span((0.346, 1.0)) == "34.6--100.0"
    assert table1.shade(0.0) == 0 and table1.shade(1.0) == table1.SHADE_MAX
    assert table1.cell_tex(None, False) == "--"


def test_main_writes_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(table1, "ROOT", tmp_path)
    argv = []
    for name, res in _results().items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(res))
        argv += [f"--{name}", str(path)]
    assert table1.main(argv) == 0
    tex = (tmp_path / "report" / "table1.tex").read_text()
    assert tex.count(r"\\") >= 14 and r"\label{tab:detection}" in tex


def test_a_development_result_is_refused(tmp_path):
    path = tmp_path / "detection.json"
    path.write_text(json.dumps({**_results()["detection"], "stage": "dev"}))
    with pytest.raises(SystemExit, match="not a test-stage result"):
        table1.load(path, "fake_free_detection")


def test_default_inputs_follow_the_frozen_configs():
    for name, experiment in table1.SOURCES.items():
        path = table1.result_path(name)
        assert path.name.startswith(f"{experiment}_") and path.name.endswith("_test.json")


def test_short_note_under_the_table_and_complete_notes_for_the_appendix():
    blocks, facts = table1.build(_results())
    tex = table1.render(blocks, facts, {})
    assert tex.startswith(r"\newcommand{\tableonenotes}{Second line: 95")
    notes_end = tex.index("\n")
    complete, table = tex[:notes_end], tex[notes_end:]
    assert "5-fold cross-validation grouped by template" in complete
    assert r"\newline $^\dagger$" in complete and r"\newline Not shown:" in complete
    assert r"\newline" not in table
    assert "cross-validation" not in table
    under = table[table.index(r"\parbox") :]
    assert "Complete notes in the appendix." in under
    assert "accepted by the likelihood ratio (4.0)" in under
    assert "training seeds" not in under and "No seed left" not in under  # no CNN rows here
