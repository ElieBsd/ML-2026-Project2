"""Tests of the session-or-fake experiment on simulated counts: no data is read."""

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from cdpbpc.metrics import clopper_pearson
from cdpbpc.scores import CLASS_EDGES_8, reliability_class
from cdpbpc.simulate import simulate_counts
from experiments import session_change

ROOT = Path(__file__).resolve().parents[1]
CFG = {
    "seed": 0,
    "mu": 0.01,
    "alphas": [0.05],
    "sizes": {"E": 50, "M": 150},
    "S_share": 0.5,
    "Cs": [0.1, 1.0],
    "n_splits": 3,
    "session_classifier_C": 1.0,
}


def _codebook(rng):
    """64 patterns in each of the 8 reliability classes."""
    cb = np.concatenate([rng.uniform(lo, hi, 64) for lo, hi in itertools.pairwise(CLASS_EDGES_8)])
    rng.shuffle(cb)
    return np.clip(cb, 0.001, 0.999)


def _images(rng, codebook, ids, per=1):
    ids = np.repeat(np.asarray(ids), per)
    L = rng.multinomial(22 * 22, np.full(512, 1 / 512), size=len(ids))
    return session_change.Images(ids, simulate_counts(L, codebook, rng), L)


def _fake_codebook(cb):
    """Fakes: more flips on reliable patterns, fewer on unreliable ones."""
    return np.clip(np.where(cb < 0.3, cb + 0.08, cb - 0.15), 0.001, 0.999)


def _reference(rng, n=900):
    cb = _codebook(rng)
    orig = _images(rng, cb, np.arange(1, n + 1))
    fakes = [_images(rng, _fake_codebook(cb), np.arange(1, 289))]
    blocks = session_change.reference_blocks(orig.ids, CFG["sizes"], CFG["S_share"], CFG["seed"])
    return cb, orig, fakes, blocks


# ----------------------------------------------------------------------------- profiles


def test_class_rates_match_a_direct_computation():
    cb = np.full(512, 0.02)  # class 1
    cb[:10] = 0.6  # class 5
    D = np.zeros((2, 512), int)
    L = np.zeros((2, 512), int)
    L[0, 0], D[0, 0] = 4, 3  # class 5: 3 / 4
    L[0, 20], D[0, 20] = 10, 1  # class 1: 1 / 10
    L[1, 21], D[1, 21] = 5, 0  # class 1 only: 0 / 5, class 5 empty
    r = session_change.class_rates(D, L, cb)
    assert r.shape == (2, 8)
    assert r[0, 5] == pytest.approx(0.75) and r[0, 1] == pytest.approx(0.1)
    assert r[1, 1] == 0.0
    assert np.isnan(r[1, 5]) and np.isnan(r[0, 0])  # empty class: NaN, not 0
    prof = session_change.profile(D, L, cb)
    assert prof[5] == pytest.approx(0.75)  # the image without class 5 is left out
    assert prof[1] == pytest.approx(0.05)
    assert np.isnan(prof[0])


def test_class_rates_use_the_reliability_classes_of_the_codebook():
    rng = np.random.default_rng(0)
    cb = _codebook(rng)
    img = _images(rng, cb, np.arange(1, 4))
    cls = reliability_class(cb, CLASS_EDGES_8)
    r = session_change.class_rates(img.D, img.L, cb)
    for b in range(8):
        m = cls == b
        assert r[:, b] == pytest.approx(img.D[:, m].sum(1) / img.L[:, m].sum(1))


# ----------------------------------------------------------------------------- blocks


def test_reference_blocks_are_disjoint_and_train_on_development_templates_only():
    ids = np.setdiff1d(np.arange(1, 721), [5, 300, 700])  # a few missing templates
    b = session_change.reference_blocks(ids, {"E": 50, "M": 150}, 0.5, seed=0)
    assert np.array_equal(b["train"], np.setdiff1d(np.arange(1, 289), [5]))
    assert len(b["E"]) == 50 and len(b["M"]) == 150
    rest = len(ids) - len(b["train"]) - 200
    assert len(b["S"]) == round(rest * 0.5) and len(b["S"]) + len(b["held"]) == rest
    allb = np.concatenate([b[k] for k in ("train", "E", "M", "S", "held")])
    assert len(np.unique(allb)) == len(allb) == len(ids)
    assert (np.concatenate([b[k] for k in ("E", "M", "S", "held")]) > 288).all()
    assert np.array_equal(np.sort(allb), np.sort(ids))
    again = session_change.reference_blocks(ids, {"E": 50, "M": 150}, 0.5, seed=0)
    assert all(np.array_equal(b[k], again[k]) for k in b)


def test_reference_blocks_refuse_too_few_templates():
    with pytest.raises(ValueError):
        session_change.reference_blocks(np.arange(1, 400), {"E": 50, "M": 150}, 0.5, seed=0)


# ----------------------------------------------------------------------------- detector


def test_same_condition_rejects_about_alpha_and_used_templates_are_never_judged():
    rng = np.random.default_rng(1)
    cb, orig, fakes, blocks = _reference(rng, n=1440)
    ref = session_change.enrol(orig, fakes, blocks, CFG)
    used = np.concatenate([blocks[k] for k in ("train", "E", "M", "S")])
    assert np.array_equal(np.sort(ref.used), np.sort(used))
    tgt = _images(rng, cb, np.arange(1, 1441))  # another read, same condition
    res = session_change.judge(ref, tgt, CFG)
    assert res["n_judged"] == int((~np.isin(tgt.ids, used)).sum()) == len(blocks["held"])
    for k in (*session_change.SCORES, "logistic"):
        r = res["rejected"][k]["0.05"]
        lo, hi = clopper_pearson(round(0.05 * res["n_judged"]), res["n_judged"], 0.999)
        assert lo <= r["share"] <= hi, k
        assert r["ci"][0] <= r["share"] <= r["ci"][1]
    assert 0.35 < res["session_auc"] < 0.65


def test_a_target_shifted_like_the_fakes_is_rejected_by_the_oracle():
    rng = np.random.default_rng(2)
    cb, orig, fakes, blocks = _reference(rng)
    ref = session_change.enrol(orig, fakes, blocks, CFG)
    assert ref.C in CFG["Cs"]
    # originals of another "session" whose profile moves the way fakes do
    shifted = _images(rng, _fake_codebook(cb), np.arange(1, 901))
    res = session_change.judge(ref, shifted, CFG)
    assert res["rejected"]["logistic"]["0.05"]["share"] > 0.9
    assert res["session_auc"] > 0.95
    # the per-class shift of the target has the sign of the fake - original shift
    sig = ~np.isnan(res["profile_shift"])
    fake_shift = np.asarray(ref.fake_shift["pooled"])
    assert (np.sign(np.asarray(res["profile_shift"])[sig]) == np.sign(fake_shift[sig])).all()
    assert set(res["logistic_by_C"]) == {str(c) for c in CFG["Cs"]}


def test_the_oracle_is_trained_on_training_templates_only(monkeypatch):
    rng = np.random.default_rng(3)
    _cb, orig, fakes, blocks = _reference(rng)
    seen = []
    real = session_change.fit_logistic

    def spy(Z, y, groups, *a, **k):
        seen.append(np.asarray(groups))
        return real(Z, y, groups, *a, **k)

    monkeypatch.setattr(session_change, "fit_logistic", spy)
    session_change.enrol(orig, fakes, blocks, CFG)
    assert seen and all(np.isin(g, blocks["train"]).all() for g in seen)


def test_fakes_of_test_templates_are_refused():
    rng = np.random.default_rng(4)
    cb, _orig, _, _blocks = _reference(rng)
    bad = [_images(rng, cb, np.arange(280, 300))]
    with pytest.raises(RuntimeError):
        session_change.check_dev_fakes(bad)
    session_change.check_dev_fakes([_images(rng, cb, np.arange(1, 289))])  # development: fine


def test_session_auc_on_separated_and_mixed_sets():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, (300, 8))
    b = rng.normal(0, 1, (300, 8))
    ia, ib = np.arange(300), np.arange(1000, 1300)
    assert 0.4 < session_change.session_auc(a, ia, b, ib, 1.0, 3, 0) < 0.6
    assert session_change.session_auc(a, ia, b + 3, ib, 1.0, 3, 0) > 0.99


def test_session_auc_keeps_the_images_of_a_template_in_one_fold():
    rng = np.random.default_rng(6)
    # 20 templates of 50 images each, a template effect only: a classifier allowed to
    # see a template in training and in validation would separate them
    ia = np.repeat(np.arange(20), 50)
    za = rng.normal(0, 1, (20, 8))[ia] + rng.normal(0, 0.05, (1000, 8))
    ib = np.repeat(np.arange(100, 120), 50)
    zb = rng.normal(0, 1, (20, 8))[ib - 100] + rng.normal(0, 0.05, (1000, 8))
    assert session_change.session_auc(za, ia, zb, ib, 1.0, 5, 0) < 0.85


# ----------------------------------------------------------------------------- Scantrust


def _scantrust_rows(rng):
    """Toy manifest rows: batch groups 0..4 (10 templates, 5 sheets, 2 copies per sheet
    instead of 10), and unique originals 1..400."""
    rows = []
    for g in range(5):
        for r in range(10):
            tid = 3501 + 10 * g + r
            for s in range(5 * g, 5 * g + 5):
                for c in range(2):
                    pid = 100 * s + 10 * r + c + 1  # numbering of the real files
                    rows.append(("batch", tid, "original", "", "True", pid, g))
                    if g == 0:
                        for a in ("otsu", "otsu+unsharp", "deep+unsharp"):
                            rows.append(("batch", tid, "fake", a, "True", pid, g))
    for t in range(1, 401):
        rows.append(("unique", t, "original", "", "True", np.nan, np.nan))
    cols = ["dataset", "template_id", "class", "attack", "use", "print_id", "group"]
    return pd.DataFrame(rows, columns=cols)


def test_scantrust_reference_uses_fixed_blocks_and_judges_unique_originals():
    rng = np.random.default_rng(7)
    rows = _scantrust_rows(rng)
    cb = _codebook(rng)
    L = rng.multinomial(22 * 22, np.full(512, 1 / 512), size=len(rows))
    fake = (rows["class"] == "fake").to_numpy()
    D = simulate_counts(L, cb, rng)
    D[fake] = simulate_counts(L[fake], _fake_codebook(cb), rng)
    st = session_change.scantrust_sets(rows, D, L, ["otsu", "otsu+unsharp", "deep+unsharp"])
    assert set(np.unique(st.train_orig.ids)) == set(range(3501, 3511))
    assert set(np.unique(st.fakes[0].ids)) <= set(range(3501, 3511))
    assert set(np.unique(st.M.ids)) == set(range(3521, 3531))
    assert set(np.unique(st.S.ids)) == set(range(3531, 3551))
    assert set(np.unique(st.E.ids)) == set(range(3511, 3521))
    assert set(np.unique(st.target.ids)) == set(range(1, 401))
    ref = session_change.enrol_blocks(st.E, st.M, st.S, st.train_orig, st.fakes, CFG)
    res = session_change.judge(ref, st.target, CFG)
    assert res["n_judged"] == 400


def test_scantrust_sets_refuse_a_test_fake():
    rng = np.random.default_rng(8)
    rows = _scantrust_rows(rng)
    rows.loc[len(rows)] = ("batch", 3515, "fake", "otsu", "True", 1, 1)
    L = np.ones((len(rows), 512), int)
    with pytest.raises(RuntimeError):
        session_change.scantrust_sets(rows, np.zeros_like(L), L, ["otsu"])


# ----------------------------------------------------------------------------- prediction


def test_prediction_is_judged_on_every_target_of_the_named_changes():
    pred = {"reference": "R", "changes": ["s1", "s2"], "alpha": 0.05, "min_rejected": 0.5}

    def row(change, share):
        return {
            "change": change,
            "target": f"t_{change}_{share}",
            "rejected": {"logistic": {"0.05": {"share": share}}},
        }

    res = {"R": {"targets": [row("same_file", 0.05), row("s1", 0.9), row("s2", 0.6)]}}
    out = session_change.judge_prediction(res, pred)
    assert out["holds"] is True and len(out["per_target"]) == 2
    res["R"]["targets"].append(row("s1", 0.4))
    assert session_change.judge_prediction(res, pred)["holds"] is False


# ----------------------------------------------------------------------------- config, main


def test_config_reads_originals_as_targets_and_development_fakes_only():
    cfg = yaml.safe_load((ROOT / "configs" / "session_change.yaml").read_text())
    for ref in cfg["indigo"]:
        assert "original" in ref["reference"]
        assert all("fake" in f for f in ref["fakes"])
        for files in ref["targets"].values():
            assert all("fake" not in f for f in files)
        assert ref["targets"]["same_file"] == [ref["reference"]]
    names = [r["name"] for r in cfg["indigo"]]
    assert cfg["prediction"]["reference"] in names
    assert "freeze_commit" not in cfg  # no test stage: no test fake is ever read


def test_no_private_names_in_the_public_files():
    pattern = re.compile(r"\bC[123][abc]?\b|\bH\d[a-e]\b|\bD-0\d\d\b|\w+\.md\b|\baudit\b")
    for p in ("experiments/session_change.py", "configs/session_change.yaml"):
        hits = pattern.findall((ROOT / p).read_text())
        assert not hits, (p, hits)


def test_main_writes_the_result_with_config_and_commit(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"data_dir": "nowhere", "prediction": None}))

    def run_fn(data_dir, c, log):
        return {"indigo": {}, "scantrust": None}

    assert session_change.main(["--config", str(cfg)], run_fn=run_fn, results=tmp_path) == 0
    out = list(tmp_path.glob("session_change_*.json"))
    assert len(out) == 1
    res = json.loads(out[0].read_text())
    assert res["experiment"] == "session_change" and "git" in res and res["config"]["data_dir"]
