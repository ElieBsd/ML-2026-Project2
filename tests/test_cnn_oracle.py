import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package
sys.path.insert(0, str(Path(__file__).resolve().parent))  # synthetic data of the logistic tests

from test_supervised_oracle import IndigoPack, ScantrustWorld, _codebook, _fake_q

import experiments.supervised_oracle as supervised
from cdpbpc.baselines.cnn import CNN, VARIANTS, cnn_scores, n_params, train_cnn
from cdpbpc.counts import image_counts
from cdpbpc.io import scantrust_stage_rows
from cdpbpc.patterns import interior, pattern_index
from experiments import cnn_oracle
from experiments.cnn_oracle import ImagesWithBits, Templates
from experiments.sanity_checks import _round
from experiments.supervised_oracle import Cell, Condition, Images, evaluate

ROOT = Path(__file__).resolve().parents[1]
SIDE = 28  # synthetic images: 26 x 26 interior symbols


def _prints(t, q, rng):
    """Binarized prints of templates t (N, s, s): each interior symbol flipped with q[pattern]."""
    x = t.copy()
    flip = rng.random(interior(t).shape) < q[pattern_index(t)]
    x[:, 1:-1, 1:-1] ^= flip.astype(np.uint8)
    return x


class IndigoPackWithBits(IndigoPack):
    """The synthetic pack of the logistic tests, with templates and binarized images.

    Counts are those of the images (flips drawn symbol by symbol). load_compact cuts fakes
    at 288 in dev unless the pack is broken (counts and images) or leaks images only.
    """

    def __init__(self, seed=0, broken=False, leak_images=False):
        r = np.random.default_rng(seed + 100)
        self.templates = r.integers(0, 2, (1440, SIDE, SIDE), dtype=np.uint8)
        self.bits, self.leak_images = {}, leak_images
        super().__init__(seed, broken)

    def _add(self, name, cls, ids, q, rng):
        t = self.templates[ids - 1]
        x = _prints(t, q, rng)
        D, L = image_counts(t, x)
        self.files[name] = (cls, ids, D, L)
        self.bits[name] = x

    def load_compact(self, path, *, stage):
        name = Path(path).stem
        self.calls.append(("load_compact", name, stage))
        if name == "templates_original":
            ids = np.arange(1, 1441)
            return SimpleNamespace(ids=ids, bits=self.templates, meta={"class": "template"})
        cls, ids, _, _ = self.files[name]
        k = np.ones(len(ids), bool)
        if stage == "dev" and cls == "fake" and not (self.broken or self.leak_images):
            k = ids <= 288
        return SimpleNamespace(ids=ids[k], bits=self.bits[name][k], meta={"class": cls})


class ScantrustWorldWithBits(ScantrustWorld):
    """The synthetic Scantrust world of the logistic tests, with templates and images."""

    def __init__(
        self, seed=0, unique_attacks=("otsu", "deep"), batch_attacks=("otsu", "otsu+unsharp")
    ):
        super().__init__(seed, unique_attacks, batch_attacks)
        rng = np.random.default_rng(seed + 200)
        P = {"unique": _codebook(seed + 20), "batch": _codebook(seed + 21)}
        kinds = {("unique", a): k for a, k in zip(unique_attacks, ("low", "mid"))}
        kinds |= {("batch", a): k for a, k in zip(batch_attacks, ("low", "high"))}
        rows = self.rows
        tids = rows["template_id"].to_numpy(int)
        self.templates = {i: rng.integers(0, 2, (SIDE, SIDE), dtype=np.uint8) for i in set(tids)}
        self.t = np.stack([self.templates[i] for i in tids])
        self.x = np.empty_like(self.t)
        key = list(zip(rows["dataset"], rows["class"], rows["attack"].fillna("")))
        for k in set(key):
            m = np.array([v == k for v in key])
            q = P[k[0]] if k[1] == "original" else _fake_q(P[k[0]], kinds[(k[0], k[2])])
            self.x[m] = _prints(self.t[m], q, rng)
        self.D, self.L = image_counts(self.t, self.x)
        self.position = {p: i for i, p in enumerate(rows["path"])}
        self.image_calls = []

    def load_scantrust(self, data_dir, rows, *, stage):
        self.image_calls.append(stage)
        rows = scantrust_stage_rows(rows, stage=stage)
        idx = [self.position[p] for p in rows["path"]]
        return SimpleNamespace(rows=rows, t=self.t[idx], bits=self.x[idx])


TRAIN = {
    "lr": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 32,
    "max_epochs": 2,
    "patience": 6,
    "val_folds": 5,
    "device": "cpu",
    "threads": 1,
    "seeds": [0, 1, 2],
}


def _cfg(tmp_path, **extra):
    return {
        "data_dir": str(tmp_path / "no_data_here"),
        "seed": 0,
        "n_boot": 20,
        "mu": 0.01,
        "indigo": {
            "mobile": {
                "devices": ["iPhone12Pro", "SamsungGN20U"],
                "capture": 1,
                "estimate": "EHPI55",
                "alphas": [0.01, 0.05],
            },
            "scanner": {
                "printers": ["HPI55", "HPI76"],
                "fakes": [["HPI55", "EHPI55"], ["HPI55", "EHPI76"], ["HPI76", "EHPI55"]],
                "alphas": [0.05],
            },
        },
        "scantrust": {
            "batch_attacks": ["otsu", "otsu+unsharp"],
            "unique_attacks": ["otsu", "deep"],
            "alphas": [0.05, 0.1],
        },
        "rows": {
            "mobile": ["own", "other"],
            "scanner": ["per_type", "all"],
            "batch": ["otsu+unsharp", "all"],
            "other_session": True,
        },
        "model": {
            "input": ["template", "flips", "codebook"],
            "variants": {"S8": [8, 16, 32]},
            "chosen": None,
        },
        "train": dict(TRAIN),
        "selection": {"criterion": "balanced_log_loss", "relation": "same", "tie": 0.0001},
        "supervised_reference": {
            "dev": str(tmp_path / "ref" / "supervised_oracle_dev.json"),
            "test": str(tmp_path / "ref" / "supervised_oracle_test.json"),
        },
        "freeze_commit": None,
        **extra,
    }


def _patch(monkeypatch, pack=None, world=None):
    """Every loader of both scripts fails, except the synthetic ones given."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the real data")

    for name in ("load_compact", "load_scantrust", "scantrust_counts"):
        monkeypatch.setattr(cnn_oracle, name, refuse)
    for name in ("indigo_counts", "scantrust_counts"):
        monkeypatch.setattr(supervised, name, refuse)
    if pack is not None:
        monkeypatch.setattr(supervised, "indigo_counts", pack.indigo_counts)
        monkeypatch.setattr(cnn_oracle, "load_compact", pack.load_compact)
    if world is not None:
        monkeypatch.setattr(supervised, "scantrust_counts", world.scantrust_counts)
        monkeypatch.setattr(cnn_oracle, "scantrust_counts", world.scantrust_counts)
        monkeypatch.setattr(cnn_oracle, "load_scantrust", world.load_scantrust)


def _no_training(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a network was trained")

    monkeypatch.setattr(cnn_oracle, "train_cnn", refuse)


def _reference(tmp_path, cfg, stage):
    """Result of the logistic run on the same synthetic data (patched loaders), as JSON."""
    conds, cells = supervised.indigo_conditions(Path("nowhere"), cfg, stage)
    sconds, scells = supervised.scantrust_conditions(Path("nowhere"), cfg, stage)
    res = supervised.run_cells(
        conds | sconds,
        cells + scells,
        {**cfg, "Cs": [1.0], "n_splits": 3},
        np.random.default_rng(1),
        lambda msg: None,
    )
    path = Path(cfg["supervised_reference"][stage])
    path.parent.mkdir(parents=True, exist_ok=True)
    ref = {"experiment": "supervised_oracle", "stage": stage, "conditions": res}
    path.write_text(json.dumps(_round(ref, 5)))
    return path


# ----------------------------------------------------------------------------- config


def test_config_copies_the_conditions_of_the_logistic_run():
    mine = yaml.safe_load((ROOT / "configs" / "cnn_oracle.yaml").read_text())
    theirs = yaml.safe_load((ROOT / "configs" / "supervised_oracle.yaml").read_text())
    for key in ("indigo", "scantrust", "seed", "n_boot", "mu", "data_dir"):
        assert mine[key] == theirs[key], key
    assert mine["model"]["chosen"] is None or mine["model"]["chosen"] in mine["model"]["variants"]
    assert set(mine["model"]["variants"]) <= {"S8", "S16", "S32"}
    assert mine["train"]["device"] == "cpu"


# ----------------------------------------------------------------------------- images


def _encoded(ids, side=8):
    """Images whose bits spell their template id, to follow them through masks."""
    bits = (np.asarray(ids)[:, None] >> np.arange(side * side)) & 1
    return bits.reshape(len(ids), side, side).astype(np.uint8)


def _decode(x):
    return (x.reshape(len(x), -1).astype(np.int64) << np.arange(x[0].size)).sum(1)


def test_images_with_bits_keep_x_aligned_and_reach_the_score_function():
    ids = np.array([5, 3, 9, 1, 7, 2, 8, 4, 6, 10])
    D = np.zeros((10, 512), int)
    imgs = ImagesWithBits(ids, D, D + 1, _encoded(ids))
    sub = imgs.of([3, 7, 10])
    assert isinstance(sub, ImagesWithBits) and isinstance(sub, Images)
    np.testing.assert_array_equal(_decode(sub.x), sub.ids)
    np.testing.assert_array_equal(_decode(imgs.take(ids > 4).x), ids[ids > 4])
    cond = Condition(
        "A",
        "image",
        np.full(512, 0.1),
        imgs,
        {"f": ImagesWithBits(ids, D, D + 1, _encoded(ids))},
        [{"judged": [1, 2, 3, 4], "threshold": [5, 6, 7, 8, 9, 10], "train": []}],
        [0.05],
        np.zeros(10, bool),
    )
    seen = []

    def score(k, x):
        assert isinstance(x, ImagesWithBits)
        np.testing.assert_array_equal(_decode(x.x), x.ids)
        seen.append(len(x))
        return {"s": x.ids.astype(float)}

    evaluate(cond, score, np.random.default_rng(0), 10)
    assert sorted(seen) == [4, 4, 6]


def test_templates_by_id():
    tm = Templates(np.array([3, 1, 2]), _encoded(np.array([3, 1, 2])))
    np.testing.assert_array_equal(_decode(tm.of(np.array([2, 2, 3]))), [2, 2, 3])
    with pytest.raises(KeyError):
        tm.of(np.array([4]))


def test_indigo_images_must_match_the_counts(monkeypatch):
    pack = IndigoPackWithBits(0)
    _patch(monkeypatch, pack=pack)
    cfg = _cfg(Path("x"))
    conds, cells = supervised.indigo_conditions(Path("nowhere"), cfg, "dev")
    good = pack.load_compact

    def shifted(path, *, stage):
        f = good(path, stage=stage)
        if "original" in Path(path).stem:
            return SimpleNamespace(ids=f.ids + 1, bits=f.bits, meta=f.meta)
        return f

    monkeypatch.setattr(cnn_oracle, "load_compact", shifted)
    with pytest.raises(ValueError, match="do not match"):
        cnn_oracle.attach_indigo_bits(conds, cells, Path("nowhere"), "dev")
    # images that differ from the counts are refused too
    flipped = {}

    def other_images(path, *, stage):
        f = good(path, stage=stage)
        if Path(path).stem == "base_original_HPI55":
            flipped["x"] = 1 - f.bits
            return SimpleNamespace(ids=f.ids, bits=flipped["x"], meta=f.meta)
        return f

    monkeypatch.setattr(cnn_oracle, "load_compact", other_images)
    with pytest.raises(ValueError, match="do not match"):
        cnn_oracle.attach_indigo_bits(conds, cells, Path("nowhere"), "dev")


@pytest.mark.parametrize("stage", ["dev", "test"])
def test_indigo_images_are_read_at_the_stage_and_attached(monkeypatch, stage):
    pack = IndigoPackWithBits(1)
    _patch(monkeypatch, pack=pack)
    cfg = _cfg(Path("x"))
    conds, cells = supervised.indigo_conditions(Path("nowhere"), cfg, stage)
    new, cells2, tm = cnn_oracle.attach_indigo_bits(conds, cells, Path("nowhere"), stage)
    assert {s for _, _, s in pack.calls} == {stage}
    assert len(cells2) == len(cells)
    for old, cell in zip(cells, cells2):
        assert cell.judged is new[old.judged.name] and cell.train is new[old.train.name]
        assert (cell.row, cell.types, cell.relation) == (old.row, old.types, old.relation)
    for name, c in new.items():
        for imgs in [c.originals, *c.fakes.values()]:
            assert isinstance(imgs, ImagesWithBits)
            D, L = image_counts(tm.of(imgs.ids), imgs.x)
            np.testing.assert_array_equal(D, imgs.D)
            np.testing.assert_array_equal(L, imgs.L)
        np.testing.assert_array_equal(c.no_train, conds[name].no_train)
        assert c.parts is conds[name].parts and c.P is conds[name].P
        if stage == "dev":
            assert all(f.ids.max() <= 288 for f in c.fakes.values())


# -------------------------------------------------------------------------- Scantrust


@pytest.mark.parametrize("stage", ["dev", "test"])
def test_scantrust_conditions_are_those_of_the_logistic_run(monkeypatch, stage):
    world = ScantrustWorldWithBits(2)
    _patch(monkeypatch, world=world)
    cfg = _cfg(Path("x"))
    mine, cells, tm = cnn_oracle.scantrust_conditions_with_bits(Path("nowhere"), cfg, stage)
    theirs, tcells = supervised.scantrust_conditions(Path("nowhere"), cfg, stage)
    assert world.image_calls == [stage]
    assert set(mine) == set(theirs)
    for name, a in mine.items():
        b = theirs[name]
        assert (a.name, a.unit, a.alphas, a.info) == (b.name, b.unit, b.alphas, b.info)
        np.testing.assert_array_equal(a.P, b.P)
        np.testing.assert_array_equal(a.no_train, b.no_train)
        assert len(a.parts) == len(b.parts)
        for p, q in zip(a.parts, b.parts):
            assert p.keys() == q.keys()
            for k in p:
                np.testing.assert_array_equal(p[k], q[k])
        if b.fixed_train is None:
            assert a.fixed_train is None
        else:
            np.testing.assert_array_equal(a.fixed_train, b.fixed_train)
        assert list(a.fakes) == list(b.fakes)
        for x, y in [(a.originals, b.originals)] + [(a.fakes[t], b.fakes[t]) for t in b.fakes]:
            assert isinstance(x, ImagesWithBits)
            for f in ("ids", "D", "L"):
                np.testing.assert_array_equal(getattr(x, f), getattr(y, f))
            D, L = image_counts(tm.of(x.ids), x.x)
            np.testing.assert_array_equal(D, x.D)
            np.testing.assert_array_equal(L, x.L)
    assert [(c.judged.name, c.train.name, c.row, c.types, c.relation) for c in cells] == [
        (c.judged.name, c.train.name, c.row, c.types, c.relation) for c in tcells
    ]


def test_scantrust_images_must_match_the_counts(monkeypatch):
    world = ScantrustWorldWithBits(3)
    _patch(monkeypatch, world=world)
    good = world.load_scantrust

    def reordered(data_dir, rows, *, stage):
        r = good(data_dir, rows, stage=stage)
        return SimpleNamespace(rows=r.rows.iloc[::-1], t=r.t[::-1], bits=r.bits[::-1])

    monkeypatch.setattr(cnn_oracle, "load_scantrust", reordered)
    with pytest.raises(ValueError, match="do not match"):
        cnn_oracle.scantrust_conditions_with_bits(Path("nowhere"), _cfg(Path("x")), "dev")


def test_development_refuses_loaders_that_leak_test_fakes(monkeypatch):
    _patch(monkeypatch, pack=IndigoPackWithBits(4, broken=True))
    with pytest.raises(RuntimeError, match="development stage"):
        cnn_oracle.build(_cfg(Path("x")), "dev")
    # counts that respect the stage, images that do not
    _patch(monkeypatch, pack=IndigoPackWithBits(4, leak_images=True))
    cfg = _cfg(Path("x"))
    conds, cells = supervised.indigo_conditions(Path("nowhere"), cfg, "dev")
    with pytest.raises(RuntimeError, match="development stage"):
        cnn_oracle.attach_indigo_bits(conds, cells, Path("nowhere"), "dev")
    # Scantrust counts that ignore the stage
    world = ScantrustWorldWithBits(5)
    _patch(monkeypatch, world=world)
    leaky = world.scantrust_counts
    monkeypatch.setattr(cnn_oracle, "scantrust_counts", lambda d, *, stage: leaky(d, stage="test"))
    with pytest.raises(RuntimeError, match="development stage"):
        cnn_oracle.scantrust_conditions_with_bits(Path("nowhere"), _cfg(Path("x")), "dev")


# ------------------------------------------------------------------------------ cells


def _built(monkeypatch, stage, seed=0, cfg=None):
    pack, world = IndigoPackWithBits(seed), ScantrustWorldWithBits(seed + 1)
    _patch(monkeypatch, pack=pack, world=world)
    return cnn_oracle.build(cfg or _cfg(Path("x")), stage)


def test_only_the_rows_of_table_2_are_computed(monkeypatch):
    conds, cells, skipped, tables = _built(monkeypatch, "dev")
    rows = {}
    for c in cells:
        rows.setdefault(c.judged.name, []).append(c.row)
    types = ["HPI55_EHPI55", "HPI55_EHPI76", "HPI76_EHPI55"]
    assert rows == {
        "mobile iPhone12Pro": ["trained on iPhone12Pro", "trained on SamsungGN20U"],
        "mobile SamsungGN20U": ["trained on iPhone12Pro", "trained on SamsungGN20U"],
        "scanner HPI55": types + ["all"],
        "scanner HPI76": types + ["all"],
        "batch": ["otsu+unsharp", "all", "unique V_U (all attacks)"],
    }
    assert skipped["batch"] == ["otsu"]
    assert skipped["scanner HPI55"] == [] and skipped["mobile iPhone12Pro"] == []
    # only own phone and all types
    few = _cfg(Path("x"))
    few["rows"] = {"mobile": ["own"], "scanner": ["all"], "batch": [], "other_session": False}
    kept, skipped = cnn_oracle.select_cells(cells, few["rows"])
    assert [(c.judged.name, c.row) for c in kept] == [
        ("mobile iPhone12Pro", "trained on iPhone12Pro"),
        ("mobile SamsungGN20U", "trained on SamsungGN20U"),
        ("scanner HPI55", "all"),
        ("scanner HPI76", "all"),
    ]
    assert skipped["batch"] == ["otsu+unsharp", "all", "unique V_U (all attacks)"]
    assert set(tables) == set(conds)


@pytest.mark.parametrize("stage", ["dev", "test"])
def test_training_images_are_those_of_the_logistic(monkeypatch, stage):
    cfg = _cfg(Path("x"))
    conds, cells, _, _ = _built(monkeypatch, stage, seed=2, cfg=cfg)
    lcfg = {**cfg, "Cs": [1.0], "n_splits": 3}
    for cell in cells:
        T = cell.train
        for k in range(len(cell.judged.parts)):
            tr = np.sort(np.asarray(T.train_ids(k)))
            imgs, y, summary = cnn_oracle.training_set(T, cell.types, tr)
            fit = supervised.fit_oracle(T, cell.types, tr, lcfg)
            for key in ("train_templates", "n_templates", "n_originals", "n_fakes"):
                assert summary[key] == fit[key], (cell.row, key)
            # the same images, originals first, as fit_oracle
            o = np.isin(T.originals.ids, tr) & ~T.no_train
            want = [T.originals.take(o)] + [T.fakes[t].of(tr) for t in cell.types]
            np.testing.assert_array_equal(imgs.ids, np.concatenate([w.ids for w in want]))
            np.testing.assert_array_equal(imgs.D, np.concatenate([w.D for w in want]))
            np.testing.assert_array_equal(imgs.x, np.concatenate([w.x for w in want]))
            np.testing.assert_array_equal(y, np.r_[np.zeros(o.sum()), np.ones(len(y) - o.sum())])
    # block E of batch shares the templates of group 0 at the test stage: never trained on
    if stage == "test":
        b = conds["batch"]
        tr = np.sort(b.train_ids(0))
        _, y, summary = cnn_oracle.training_set(b, ["otsu+unsharp"], tr)
        assert b.no_train.sum() == 50 and summary["n_originals"] == 100 - 50


class _Constant:
    """Stands for a trained network in the tests: the score is a fixed function of the input."""


def _fake_train(log):
    def train(t, x, P, y, groups, widths, seed, cfg, stop=None):
        log.append({"P": P, "n": len(t), "seed": seed, "groups": np.asarray(groups)})
        return _Constant(), {
            "seed": seed,
            "epochs_run": 1,
            "best_epoch": 1,
            "val_loss": 0.5,
            "n_params": 1,
            "seconds": 0.0,
        }

    return train


def _fake_scores(log):
    def scores(model, t, x, P, batch_size=64):
        log.append({"P": P, "n": len(t)})
        return (interior(t != x).sum((1, 2)) + np.asarray(P).mean()).astype(float)

    return scores


def test_cells_judge_and_threshold_like_the_logistic(monkeypatch):
    cfg = _cfg(Path("x"))
    _conds, cells, _, tables = _built(monkeypatch, "test", seed=3, cfg=cfg)
    monkeypatch.setattr(cnn_oracle, "train_cnn", _fake_train([]))
    monkeypatch.setattr(cnn_oracle, "cnn_scores", _fake_scores([]))
    lcfg = {**cfg, "Cs": [1.0], "n_splits": 3}
    for cell in [cells[0], cells[5], cells[-1]]:  # a phone, a scanner row, the other session
        mine, _ = cnn_oracle.run_cell_cnn(
            cell, cfg, {}, np.random.default_rng(0), "S8", [8, 16, 32], tables
        )
        theirs = supervised.run_cell(cell, lcfg, {}, np.random.default_rng(0))
        assert mine["parts"] == theirs["parts"]
        for key in ("trained_on", "training_types", "relation"):
            assert mine[key] == theirs[key]
        for t, m in mine["cnn"].items():
            assert m["n_originals"] == theirs["logistic"][t]["n_originals"]
            assert m["n_fakes"] == theirs["logistic"][t]["n_fakes"]
            for a in cell.judged.alphas:
                c = m[f"alpha_{a}"]["conformal"]
                assert len(c["tau"]) == len(cell.judged.parts)


def test_a_part_that_shares_templates_is_refused_before_training(monkeypatch):
    _conds, cells, _, tables = _built(monkeypatch, "dev", seed=4)
    _no_training(monkeypatch)
    cell = cells[0]
    J = cell.judged
    bad = Condition(**{**J.__dict__, "parts": [dict(J.parts[0], train=J.parts[0]["judged"])]})
    with pytest.raises(ValueError, match="trained on and judged"):
        cnn_oracle.run_cell_cnn(
            Cell(bad, bad, cell.row, cell.types, cell.relation),
            _cfg(Path("x")),
            {},
            np.random.default_rng(0),
            "S8",
            [8, 16, 32],
            tables,
        )


def test_codebooks_judged_with_their_condition_trained_with_theirs(monkeypatch):
    _conds, cells, _, tables = _built(monkeypatch, "dev", seed=5)
    trained, scored = [], []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _fake_train(trained))
    monkeypatch.setattr(cnn_oracle, "cnn_scores", _fake_scores(scored))
    cell = next(c for c in cells if c.relation == {"EHPI55": "other_phone"})
    assert cell.judged is not cell.train
    assert not np.array_equal(cell.judged.P, cell.train.P)
    cnn_oracle.run_cell_cnn(
        cell, _cfg(Path("x")), {}, np.random.default_rng(0), "S8", [8, 16, 32], tables
    )
    assert len(trained) == 2 and all(r["P"] is cell.train.P for r in trained)
    assert scored and all(r["P"] is cell.judged.P for r in scored)


def test_models_are_shared_through_the_memo_and_seeded_by_what_they_learn(monkeypatch):
    _conds, cells, _, tables = _built(monkeypatch, "test", seed=6)
    trained = []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _fake_train(trained))
    monkeypatch.setattr(cnn_oracle, "cnn_scores", _fake_scores([]))
    cfg = _cfg(Path("x"))
    batch = [c for c in cells if c.judged.name == "batch"]
    memo = {}
    for cell in batch:
        r, _ = cnn_oracle.run_cell_cnn(
            cell, cfg, memo, np.random.default_rng(0), "S8", [8, 16, 32], tables
        )
        assert len(r["models"]) == 4 and len({m["seed"] for m in r["models"]}) == 1
    assert len(trained) == len(batch)  # one model per row at the test stage
    assert len({r["seed"] for r in trained}) == len(batch)
    # the seed does not depend on what was run before
    again = []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _fake_train(again))
    cnn_oracle.run_cell_cnn(batch[-1], cfg, {}, np.random.default_rng(0), "S8", [8, 16, 32], tables)
    assert again[0]["seed"] == trained[-1]["seed"]


# ------------------------------------------------------------------- reference checks


def test_consistency_with_the_logistic_run_and_stop_before_training(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    pack, world = IndigoPackWithBits(7), ScantrustWorldWithBits(8)
    _patch(monkeypatch, pack=pack, world=world)
    path = _reference(tmp_path, cfg, "test")
    ref = cnn_oracle.load_reference(cfg, "test")
    _no_training(monkeypatch)
    _conds, cells, _skipped, _tables = cnn_oracle.build(cfg, "test")
    ff = cnn_oracle.fake_free(cells, cfg)
    out = cnn_oracle.check_consistency(ff, cells, ref, cfg)
    # training sets, one per row and part: phones 4 rows x 2 halves, scanner 8 x 2, batch 3 x 4
    assert out["checked"] and out["n_values"] > 100 and out["n_models"] == 8 + 16 + 12
    # one value changed in the reference: stop, before any network is trained
    bad = json.loads(path.read_text())
    m = bad["conditions"]["scanner HPI76"]["fake_free"]["masked_hamming"]["HPI76_EHPI55"]
    m["alpha_0.05"]["conformal"]["p_fa"] += 0.001
    with pytest.raises(SystemExit, match="differ"):
        cnn_oracle.check_consistency(ff, cells, bad, cfg)
    # one training set of another size
    bad = json.loads(path.read_text())
    bad["conditions"]["batch"]["oracle"]["all"]["models"][2]["n_originals"] += 1
    with pytest.raises(SystemExit, match="training"):
        cnn_oracle.check_consistency(ff, cells, bad, cfg)
    # a value missing from the reference is a difference too
    bad = json.loads(path.read_text())
    del bad["conditions"]["mobile iPhone12Pro"]["fake_free"]["hamming"]["EHPI55"]["alpha_0.01"]
    with pytest.raises(SystemExit, match="differ"):
        cnn_oracle.check_consistency(ff, cells, bad, cfg)


def test_the_reference_is_required_at_the_test_stage(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(SystemExit, match="reference"):
        cnn_oracle.load_reference(cfg, "test")
    assert cnn_oracle.load_reference(cfg, "dev") is None  # development: a warning only
    p = Path(cfg["supervised_reference"]["test"])
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"experiment": "supervised_oracle", "stage": "dev", "conditions": {}}))
    with pytest.raises(SystemExit, match="reference"):
        cnn_oracle.load_reference(cfg, "test")
    p.write_text(
        json.dumps({"experiment": "averaging_likelihood_ratio", "stage": "test", "conditions": {}})
    )
    with pytest.raises(SystemExit, match="reference"):
        cnn_oracle.load_reference(cfg, "test")


def test_main_stops_on_a_wrong_reference_before_training(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _patch(monkeypatch, pack=IndigoPackWithBits(9), world=ScantrustWorldWithBits(10))
    path = _reference(tmp_path, cfg, "dev")
    bad = json.loads(path.read_text())
    bad["conditions"]["batch"]["fake_free"]["hamming"]["otsu"]["n_fakes"] += 1
    path.write_text(json.dumps(bad))
    _no_training(monkeypatch)
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    config = _config(tmp_path, cfg)
    with pytest.raises(SystemExit, match="differ"):
        cnn_oracle.main(["--config", str(config), "--stage", "dev"])
    assert not (tmp_path / "results").exists()


# ------------------------------------------------------------------------- selection


def _couple(judged, row, fakes, relation, loss):
    return {"judged": judged, "row": row, "fakes": fakes, "relation": relation, "loss": loss}


def _seeds(*by_seed):
    """{replicate: couples}: the same-condition cells A and B and one other-condition cell."""
    return {
        str(r): [
            _couple("A", "r", "t", "same", a),
            _couple("B", "r", "t", "same", b),
            _couple("A", "o", "t", "other_phone", o),
        ]
        for r, (a, b, o) in enumerate(by_seed)
    }


def test_variant_selection_by_hand_on_the_mean_of_the_seeds():
    # seed 0 alone would choose S8 (0.30 < 0.35); the mean of the 3 seeds chooses S16
    couples = {
        "S8": _seeds((0.20, 0.40, 0.0), (0.60, 0.60, 0.0), (0.60, 0.60, 0.0)),
        "S16": _seeds((0.30, 0.40, 9.0), (0.30, 0.40, 9.0), (0.30, 0.40, 9.0)),
    }
    out = cnn_oracle.select_variant(couples, "same", 0.0001)
    assert out["winner"] == "S16"
    s8 = out["variants"]["S8"]
    assert s8["mean"] == pytest.approx(0.50)
    assert s8["mean_by_seed"] == pytest.approx({"0": 0.30, "1": 0.60, "2": 0.60})
    assert s8["loss_by_cell"] == pytest.approx({"A | r | t": 1.4 / 3, "B | r | t": 1.6 / 3})
    assert s8["loss_by_seed"]["1"] == {"A | r | t": 0.60, "B | r | t": 0.60}
    assert out["variants"]["S16"]["mean"] == pytest.approx(0.35)
    # the other-condition cells do not count, even when they would change the winner
    couples["S16"] = _seeds((0.30, 0.40, 99.0), (0.30, 0.40, 99.0), (0.30, 0.40, 99.0))
    assert cnn_oracle.select_variant(couples, "same", 0.0001)["winner"] == "S16"
    # within the tie, the smallest variant wins
    couples["S16"] = _seeds(*[(0.4999, 0.5, 0.0)] * 3)
    assert cnn_oracle.select_variant(couples, "same", 0.0001)["winner"] == "S8"
    couples["S16"] = _seeds(*[(0.4997, 0.5, 0.0)] * 3)
    assert cnn_oracle.select_variant(couples, "same", 0.0001)["winner"] == "S16"
    with pytest.raises(ValueError):
        cnn_oracle.select_variant({"S8": {"0": [_couple("A", "o", "t", "x", 1.0)]}}, "same", 0.1)
    # every seed must judge the same cells
    bad = _seeds((0.2, 0.4, 0.0), (0.2, 0.4, 0.0), (0.2, 0.4, 0.0))
    bad["2"] = bad["2"][1:]
    with pytest.raises(ValueError, match="cells"):
        cnn_oracle.select_variant({"S8": bad}, "same", 0.0001)


def test_selection_losses_are_those_of_the_judged_images(monkeypatch):
    _conds, cells, _, tables = _built(monkeypatch, "dev", seed=11)
    monkeypatch.setattr(cnn_oracle, "train_cnn", _fake_train([]))
    monkeypatch.setattr(cnn_oracle, "cnn_scores", _fake_scores([]))
    cell = next(c for c in cells if c.judged.name == "scanner HPI55" and c.row == "HPI55_EHPI55")
    _, couples = cnn_oracle.run_cell_cnn(
        cell, _cfg(Path("x")), {}, np.random.default_rng(0), "S8", [8, 16, 32], tables
    )
    J = cell.judged
    assert [(c["fakes"], c["relation"]) for c in couples] == list(cell.relation.items())
    t = "HPI55_EHPI76"
    losses = []
    for part in J.parts:
        O, F = J.originals.of(part["judged"]), J.fakes[t].of(part["judged"])
        s = [_fake_scores([])(None, tables[J.name].of(x.ids), x.x, J.P) for x in (O, F)]
        y = np.r_[np.zeros(len(O)), np.ones(len(F))]
        losses.append(cnn_oracle.balanced_log_loss(y, np.r_[s[0], s[1]]))
    got = next(c["loss"] for c in couples if c["fakes"] == t)
    assert got == pytest.approx(np.mean(losses))


# ------------------------------------------------------------------------------ main


def _config(tmp_path, cfg=None, **extra):
    path = tmp_path / "cnn_oracle.yaml"
    path.write_text(yaml.safe_dump({**(cfg or _cfg(tmp_path)), **extra}))
    return path


def _no_data(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a main() test reached the data")

    for name in ("load_compact", "load_scantrust", "scantrust_counts", "build", "run_all"):
        monkeypatch.setattr(cnn_oracle, name, refuse)
    for name in ("indigo_counts", "scantrust_counts"):
        monkeypatch.setattr(supervised, name, refuse)
    _no_training(monkeypatch)


def test_main_refuses_the_test_stage_without_a_freeze_commit(tmp_path, monkeypatch):
    _no_data(monkeypatch)
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    model = {"input": ["template"], "variants": {"S8": [8, 16, 32]}, "chosen": "S8"}
    with pytest.raises(SystemExit, match="needs freeze_commit"):
        cnn_oracle.main(["--config", str(_config(tmp_path, model=model)), "--stage", "test"])
    path = _config(tmp_path, freeze_commit="abc", model=model)
    with pytest.raises(SystemExit, match="not a commit"):
        cnn_oracle.main(["--config", str(path), "--stage", "test"])
    assert not (tmp_path / "results").exists()


def test_main_refuses_the_test_stage_without_a_chosen_variant(tmp_path, monkeypatch):
    _no_data(monkeypatch)
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    with pytest.raises(SystemExit, match="model.chosen"):
        cnn_oracle.main(["--config", str(_config(tmp_path, freeze_commit=head)), "--stage", "test"])
    model = {"input": ["template"], "variants": {"S8": [8, 16, 32]}, "chosen": "S16"}
    path = _config(tmp_path, freeze_commit=head, model=model)
    with pytest.raises(SystemExit, match="model.chosen"):
        cnn_oracle.main(["--config", str(path), "--stage", "test"])
    assert not (tmp_path / "results").exists()


def test_the_test_result_is_never_overwritten(tmp_path, monkeypatch):
    _no_data(monkeypatch)
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    model = {"input": ["template"], "variants": {"S8": [8, 16, 32]}, "chosen": "S8"}
    path = _config(tmp_path, freeze_commit="abc", model=model)
    text = path.read_text()
    dev, test = cnn_oracle.result_path(text, "dev"), cnn_oracle.result_path(text, "test")
    assert dev != test and dev.name.startswith("cnn_oracle_") and dev.parent == test.parent
    assert test.name == dev.name.replace(".json", "_test.json")
    test.parent.mkdir()
    test.write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        cnn_oracle.main(["--config", str(path), "--stage", "test"])
    assert test.read_text() == "{}"


def test_the_test_json_is_opened_for_creation_only(tmp_path, monkeypatch):
    """A test result written during the run (another process) is not overwritten."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    model = {"input": ["template"], "variants": {"S8": [8, 16, 32]}, "chosen": "S8"}
    path = _config(tmp_path, freeze_commit=head, model=model)
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    out = cnn_oracle.result_path(path.read_text(), "test")
    monkeypatch.setattr(cnn_oracle, "load_reference", lambda cfg, stage: {})

    def run_all(cfg, stage, variants, log, reference, **kwargs):
        out.parent.mkdir(exist_ok=True)
        out.write_text("{}")
        return {"conditions": {}, "consistency": {"checked": False}}

    monkeypatch.setattr(cnn_oracle, "run_all", run_all)
    with pytest.raises(FileExistsError):
        cnn_oracle.main(["--config", str(path), "--stage", "test"])
    assert out.read_text() == "{}"


def test_main_runs_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _patch(monkeypatch, pack=IndigoPackWithBits(12), world=ScantrustWorldWithBits(13))
    _reference(tmp_path, cfg, "dev")
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    path = _config(tmp_path, cfg)
    assert cnn_oracle.main(["--config", str(path), "--stage", "dev"]) == 0
    res = json.loads(cnn_oracle.result_path(path.read_text(), "dev").read_text())
    assert res["experiment"] == "cnn_oracle" and res["stage"] == "dev"
    assert set(res) >= {"git", "config", "software", "consistency", "selection", "conditions"}
    assert set(res["software"]) >= {"torch", "numpy", "python", "device", "threads"}
    assert res["consistency"]["checked"] is True
    assert res["selection"]["winner"] == "S8"
    assert set(res["conditions"]) == {
        "mobile iPhone12Pro",
        "mobile SamsungGN20U",
        "scanner HPI55",
        "scanner HPI76",
        "batch",
    }
    batch = res["conditions"]["batch"]
    assert batch["info"]["skipped_rows"] == ["otsu"]
    assert set(batch["fake_free"]) == {"hamming", "masked_hamming"}
    row = batch["oracle"]["otsu+unsharp"]
    assert "cnn" in row and "logistic" not in row and "lrt_plugin" not in row
    assert set(row["cnn"]) == {"otsu", "otsu+unsharp"}
    m = row["models"][0]
    assert set(m) >= {
        "variant",
        "seed",
        "epochs_run",
        "best_epoch",
        "val_loss",
        "train_templates",
        "n_templates",
        "n_originals",
        "n_fakes",
        "n_params",
        "seconds",
    }
    assert m["variant"] == "S8" and m["n_params"] == 8969
    assert len(row["models"]) == 3 * 2 and [m["replicate"] for m in row["models"]] == [
        0,
        0,
        1,
        1,
        2,
        2,
    ]
    assert set(row["cnn_by_seed"]) == {"0", "1", "2"}
    for t, s in row["cnn"].items():
        by_seed = [row["cnn_by_seed"][r][t] for r in ("0", "1", "2")]
        assert s["auc"] == sorted(b["auc"] for b in by_seed)[1]
        c = s["alpha_0.05"]["conformal"]
        assert c["p_fa"] == sorted(b["alpha_0.05"]["conformal"]["p_fa"] for b in by_seed)[1]
        assert set(c) >= {"p_fa_range", "p_miss_range", "median_replicate", "p_fa_ci", "p_miss"}
    sel = res["selection"]["variants"]["S8"]
    assert set(sel["loss_by_seed"]) == {"0", "1", "2"} and set(sel["mean_by_seed"]) == {
        "0",
        "1",
        "2",
    }
    saved = sorted((tmp_path / "results" / "cnn_models" / "dev").glob("*.pt"))
    seeds = {
        m["seed"]
        for c in res["conditions"].values()
        for r in c["oracle"].values()
        for m in r["models"]
    }
    assert len(saved) == len(seeds) and all(p.name.startswith("S8_") for p in saved)
    iph = res["conditions"]["mobile iPhone12Pro"]["oracle"]
    assert iph["trained on SamsungGN20U"]["relation"] == {"EHPI55": "other_phone"}
    c = iph["trained on iPhone12Pro"]["cnn"]["EHPI55"]
    assert {"auc", "alpha_0.01", "alpha_0.05"} <= set(c)


def test_the_test_log_shows_no_number(tmp_path, monkeypatch, capsys):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    cfg = _cfg(tmp_path, freeze_commit=head)
    cfg["model"]["chosen"] = "S8"
    _patch(monkeypatch, pack=IndigoPackWithBits(14), world=ScantrustWorldWithBits(15))
    _reference(tmp_path, cfg, "test")
    capsys.readouterr()
    monkeypatch.setattr(cnn_oracle, "RESULTS", tmp_path / "results")
    path = _config(tmp_path, cfg)
    assert cnn_oracle.main(["--config", str(path), "--stage", "test"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) > 10
    for line in lines:
        assert not re.search(r"\d\.\d", line), line
    res = json.loads(cnn_oracle.result_path(path.read_text(), "test").read_text())
    assert res["stage"] == "test" and "selection" not in res
    models = {
        m["seed"]
        for c in res["conditions"].values()
        for r in c["oracle"].values()
        for m in r["models"]
    }
    # phones, scanner (3 types + all, two printers), batch; three seeds each
    assert len(models) == 3 * (2 + 2 * 4 + 3)


# --------------------------------------------------------------- seeds, pause and resume


def _init_only(log, fail_after=None, clock=None, step=timedelta(0)):
    """Stands for train_cnn: an untrained network of the given seed (fast and deterministic).

    fail_after: a crash (RuntimeError) instead of the network that follows the first
    fail_after ones. clock: advanced by step after each network.
    """

    def train(t, x, P, y, groups, widths, seed, cfg, stop=None):
        if fail_after is not None and len(log) >= fail_after:
            raise RuntimeError("simulated crash")
        log.append(seed)
        if clock is not None:
            clock.t += step
        torch.manual_seed(seed)
        model = CNN(widths).eval()
        info = {"epochs_run": 1, "best_epoch": 1, "val_loss": 0.5, "seconds": 0.0}
        return model, {**info, "seed": seed, "n_params": n_params(model)}

    return train


def _main(tmp_path, monkeypatch, cfg, results, stage="dev", extra=(), seeds=(20, 21)):
    """main() on synthetic data, the results in `results`; returns (exit status, config)."""
    _patch(monkeypatch, pack=IndigoPackWithBits(seeds[0]), world=ScantrustWorldWithBits(seeds[1]))
    monkeypatch.setattr(cnn_oracle, "RESULTS", results)
    path = _config(tmp_path, cfg)
    return cnn_oracle.main(["--config", str(path), "--stage", stage, *extra]), path


def _saved(results, stage="dev"):
    d = results / "cnn_models" / stage
    return {p.name: p.read_bytes() for p in d.glob("*")} if d.exists() else {}


def _no_seconds(d):
    """Durations differ from one run to the next; everything else must not."""
    if isinstance(d, dict):
        return {k: _no_seconds(v) for k, v in d.items() if k != "seconds"}
    if isinstance(d, list):
        return [_no_seconds(v) for v in d]
    return d


def _two_variants(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["model"]["variants"] = {"S8": [8, 16, 32], "S16": [16, 32, 64]}
    return cfg


def test_a_resumed_run_writes_the_same_json_as_a_run_in_one_go(tmp_path, monkeypatch):
    cfg = _two_variants(tmp_path)
    once, crash = [], []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(once))
    code, path = _main(tmp_path, monkeypatch, cfg, tmp_path / "one")
    assert code == 0
    text = path.read_text()
    one = json.loads((tmp_path / "one" / cnn_oracle.result_path(text, "dev").name).read_text())
    n = len(once)
    assert n == len(set(once)) and n > 30
    # the same run, crashed in the middle of a variant
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(crash, fail_after=n // 2 + 3))
    with pytest.raises(RuntimeError, match="simulated crash"):
        _main(tmp_path, monkeypatch, cfg, tmp_path / "two")
    assert len(_saved(tmp_path / "two")) == n // 2 + 3
    assert sorted(p.name for p in (tmp_path / "two").iterdir()) == ["cnn_models"]  # no JSON
    # then resumed by the same command: only the missing networks are trained
    again = []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(again))
    code, _ = _main(tmp_path, monkeypatch, cfg, tmp_path / "two")
    assert code == 0
    assert len(again) == n - (n // 2 + 3) and not set(again) & set(crash)
    two = json.loads((tmp_path / "two" / cnn_oracle.result_path(text, "dev").name).read_text())
    assert _no_seconds(two) == _no_seconds(one)


def test_a_reloaded_network_gives_the_same_scores_bit_for_bit(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _conds, cells, _, tables = _built(monkeypatch, "dev", seed=22, cfg=cfg)
    cell = cells[0]
    T, tr = cell.train, np.sort(cell.train.train_ids(0))
    store = cnn_oracle.ModelStore(tmp_path / "models", "dev", cfg)
    first = cnn_oracle.fit_cnn(T, cell.types, tr, "S8", [8, 16, 32], cfg, tables, 1, store)
    assert not first["loaded"]
    assert len(list((tmp_path / "models" / "dev").glob("*.pt"))) == 1

    def refuse(*args, **kwargs):
        raise AssertionError("trained again")

    monkeypatch.setattr(cnn_oracle, "train_cnn", refuse)
    second = cnn_oracle.fit_cnn(T, cell.types, tr, "S8", [8, 16, 32], cfg, tables, 1, store)
    assert second["loaded"]
    for k in ("seed", "replicate", "epochs_run", "best_epoch", "val_loss", "n_params"):
        assert second[k] == first[k], k
    J = cell.judged
    imgs = J.originals
    t = tables[J.name].of(imgs.ids)
    a = cnn_scores(first["model"], t, imgs.x, J.P)
    b = cnn_scores(second["model"], t, imgs.x, J.P)
    np.testing.assert_array_equal(a, b)
    # replicate 2 of the same network is another network, trained with another seed
    monkeypatch.setattr(cnn_oracle, "train_cnn", train_cnn)
    third = cnn_oracle.fit_cnn(T, cell.types, tr, "S8", [8, 16, 32], cfg, tables, 2, store)
    assert not third["loaded"] and third["seed"] != first["seed"]


def test_the_store_refuses_a_network_trained_otherwise(tmp_path):
    cfg = _cfg(tmp_path)
    store = cnn_oracle.ModelStore(tmp_path, "dev", cfg)
    torch.manual_seed(0)
    model = CNN(VARIANTS["S8"])
    key = {"condition": "A", "types": ["t"], "train_templates": [1, 2], "variant": "S8"}
    check = {"key": {**key, "replicate": 0, "seed": 5}, "widths": [8, 16, 32], "images": "ab"}
    info = {"epochs_run": 3, "best_epoch": 2, "val_loss": 0.25, "n_params": 8969, "seconds": 1.0}
    assert store.load("S8", 5, check) is None
    store.save("S8", 5, check, model, info)
    assert (tmp_path / "dev" / "S8_5.pt").exists() and not list(tmp_path.glob("dev/*.tmp"))
    state, got = store.load("S8", 5, check)
    assert got == info
    for k, w in model.state_dict().items():
        assert torch.equal(state[k], w)
    changes = {
        "widths": [16, 32, 64],
        "images": "ac",
        "key": {**key, "replicate": 1, "seed": 5},
    }
    for field, value in changes.items():
        with pytest.raises(SystemExit, match=field):
            store.load("S8", 5, {**check, field: value})
    for field, value in [("lr", 0.002), ("max_epochs", 3), ("threads", 2)]:
        other = {**cfg, "train": {**cfg["train"], field: value}}
        with pytest.raises(SystemExit, match="train"):
            cnn_oracle.ModelStore(tmp_path, "dev", other).load("S8", 5, check)
    other = {**cfg, "model": {**cfg["model"], "input": ["template", "flips"]}}
    with pytest.raises(SystemExit, match="input"):
        cnn_oracle.ModelStore(tmp_path, "dev", other).load("S8", 5, check)
    # the list of seeds is not a training setting of one network
    other = {**cfg, "train": {**cfg["train"], "seeds": [0]}}
    assert cnn_oracle.ModelStore(tmp_path, "dev", other).load("S8", 5, check) is not None
    # development and test networks never mix
    assert cnn_oracle.ModelStore(tmp_path, "test", cfg).load("S8", 5, check) is None
    (tmp_path / "dev" / "S8_6.pt").write_bytes(b"not a network")
    with pytest.raises(SystemExit, match="cannot be read"):
        store.load("S8", 6, check)


@pytest.mark.parametrize("change", ["train", "code", "images"])
def test_a_resume_is_refused_when_something_changed(tmp_path, monkeypatch, change):
    cfg = _cfg(tmp_path)
    code_files = []
    for f in cnn_oracle.CODE_FILES:
        copy = tmp_path / "code" / Path(f).name
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(Path(f).read_bytes())
        code_files.append(copy)
    monkeypatch.setattr(cnn_oracle, "CODE_FILES", tuple(code_files))
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only([], fail_after=5))
    with pytest.raises(RuntimeError):
        _main(tmp_path, monkeypatch, cfg, tmp_path / "results")
    before = _saved(tmp_path / "results")
    assert len(before) == 5
    seeds = (20, 21)
    if change == "train":
        cfg["train"]["lr"] = 0.002
    elif change == "code":
        with code_files[0].open("a") as f:
            f.write("# changed\n")
    else:
        seeds = (30, 21)  # the same templates, other prints
    trained = []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(trained))
    field = {"train": "train", "code": "code", "images": "images"}[change]
    with pytest.raises(SystemExit, match=f"another .*{field}"):
        _main(tmp_path, monkeypatch, cfg, tmp_path / "results", seeds=seeds)
    assert trained == [] and _saved(tmp_path / "results") == before


def test_networks_of_another_run_are_refused(tmp_path, monkeypatch):
    stray = tmp_path / "results" / "cnn_models" / "dev" / "S8_1.pt"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"x")
    trained = []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(trained))
    with pytest.raises(SystemExit, match="does not use"):
        _main(tmp_path, monkeypatch, _cfg(tmp_path), tmp_path / "results")
    assert trained == []


def _test_stage_cfg(tmp_path):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    cfg = _cfg(tmp_path, freeze_commit=head)
    cfg["model"]["chosen"] = "S8"
    return cfg


def test_development_and_test_networks_do_not_mix(tmp_path, monkeypatch):
    cfg = _test_stage_cfg(tmp_path)
    dev, test = [], []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(dev))
    assert _main(tmp_path, monkeypatch, cfg, tmp_path / "results")[0] == 0
    assert len(_saved(tmp_path / "results", "dev")) == len(dev)
    _patch(monkeypatch, pack=IndigoPackWithBits(20), world=ScantrustWorldWithBits(21))
    _reference(tmp_path, cfg, "test")
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(test))
    assert _main(tmp_path, monkeypatch, cfg, tmp_path / "results", stage="test")[0] == 0
    # every test network is trained at the test stage, none is taken from development; only
    # the other-session network (fixed training set, the same at both stages) shares its
    # seed, and it is trained again
    assert len(test) == len(set(test)) == 3 * (2 + 2 * 4 + 3)
    assert len(set(test) & set(dev)) == 3
    assert len(_saved(tmp_path / "results", "test")) == len(test)
    assert len(_saved(tmp_path / "results", "dev")) == len(dev)


def test_three_replicates_with_distinct_seeds_whatever_their_order(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only([]))
    _, path = _main(tmp_path, monkeypatch, cfg, tmp_path / "a")
    a = json.loads(
        (tmp_path / "a" / cnn_oracle.result_path(path.read_text(), "dev").name).read_text()
    )
    cfg["train"]["seeds"] = [2, 0, 1]
    _, path = _main(tmp_path, monkeypatch, cfg, tmp_path / "b")
    b = json.loads(
        (tmp_path / "b" / cnn_oracle.result_path(path.read_text(), "dev").name).read_text()
    )
    for name, c in a["conditions"].items():
        for row, r in c["oracle"].items():
            ms = r["models"]
            assert [m["replicate"] for m in ms] == sorted(m["replicate"] for m in ms)
            n_parts = len(r["parts"])
            assert len(ms) == 3 * n_parts
            for k in range(n_parts):
                seeds = [m["seed"] for m in ms[k::n_parts]]
                assert len(set(seeds)) == 3, (name, row, k)
            other = b["conditions"][name]["oracle"][row]
            assert _no_seconds(other["models"]) == _no_seconds(ms)
            assert other["cnn_by_seed"] == r["cnn_by_seed"] and other["cnn"] == r["cnn"]
    assert b["selection"] == a["selection"]
    for bad in ([0, 1], [0, 0, 1], [], [0, -1, 2], "012"):
        cfg["train"]["seeds"] = bad
        with pytest.raises(SystemExit, match="seeds"):
            _main(tmp_path, monkeypatch, cfg, tmp_path / "c")


def _measure(auc, p_fa, p_miss, tag):
    m = {"tau": [tag], "p_fa": p_fa, "p_fa_ci": [tag, tag + 1], "p_miss": p_miss}
    m["p_miss_ci"] = [tag + 2, tag + 3]
    return {
        "auc": auc,
        "n_originals": 10,
        "n_fakes": 20,
        "alpha_0.05": {"conformal": m, "equal_p_miss_test_originals": {**m, "p_fa": 1 - p_fa}},
    }


def test_median_of_the_seeds_by_hand():
    by_seed = {
        "0": {"f": _measure(0.90, 0.30, 0.04, 100)},
        "1": {"f": _measure(0.50, 0.10, 0.08, 200)},
        "2": {"f": _measure(0.80, 0.12, 0.02, 300)},
    }
    s = cnn_oracle.median_summary(by_seed)["f"]
    assert s["auc"] == 0.80 and s["auc_range"] == [0.50, 0.90]  # mean would be 0.733
    assert (s["n_originals"], s["n_fakes"]) == (10, 20)
    c = s["alpha_0.05"]["conformal"]
    assert c["p_fa"] == 0.12 and c["median_replicate"] == 2  # mean would be 0.173
    assert c["p_fa_ci"] == [300, 301] and c["p_miss"] == 0.02 and c["p_miss_ci"] == [302, 303]
    assert c["tau"] == [300]
    assert c["p_fa_range"] == [0.10, 0.30] and c["p_miss_range"] == [0.02, 0.08]
    e = s["alpha_0.05"]["equal_p_miss_test_originals"]  # p_fa 0.70, 0.90, 0.88
    assert e["p_fa"] == 0.88 and e["median_replicate"] == 2 and e["p_fa_range"] == [0.70, 0.90]
    # ties: the smallest replicate whose P_fa is the median
    tie = {r: {"f": _measure(0.5, p, 0.05, 100 * int(r))} for r, p in zip("012", (0.1, 0.2, 0.1))}
    assert cnn_oracle.median_summary(tie)["f"]["alpha_0.05"]["conformal"]["median_replicate"] == 0
    tie = {r: {"f": _measure(0.5, p, 0.05, 100 * int(r))} for r, p in zip("012", (0.2, 0.1, 0.1))}
    c = cnn_oracle.median_summary(tie)["f"]["alpha_0.05"]["conformal"]
    assert c["median_replicate"] == 1 and c["p_fa_ci"] == [100, 101]
    # replicates are found by their number, not by their position
    shuffled = {r: by_seed[r] for r in ("2", "0", "1")}
    assert cnn_oracle.median_summary(shuffled) == cnn_oracle.median_summary(by_seed)
    with pytest.raises(ValueError, match="odd"):
        cnn_oracle.median_summary({"0": by_seed["0"], "1": by_seed["1"]})
    bad = {**by_seed, "2": {"f": {**_measure(0.8, 0.12, 0.02, 300), "n_fakes": 19}}}
    with pytest.raises(ValueError, match="same images"):
        cnn_oracle.median_summary(bad)


class _Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def test_deadline_is_the_next_time_of_day():
    start = datetime(2026, 12, 1, 21, 0)
    assert cnn_oracle.deadline(start, "07:00") == datetime(2026, 12, 2, 7, 0)
    assert cnn_oracle.deadline(datetime(2026, 12, 2, 6, 30), "07:00") == datetime(2026, 12, 2, 7)
    assert cnn_oracle.deadline(start, "23:15") == datetime(2026, 12, 1, 23, 15)
    for bad in ("7:00", "24:00", "07:60", "0700", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            cnn_oracle.clock_time(bad)


@pytest.mark.parametrize("stage", ["dev", "test"])
def test_until_stops_before_the_next_network_and_writes_nothing(
    tmp_path, monkeypatch, capsys, stage
):
    cfg = _test_stage_cfg(tmp_path)
    if stage == "test":
        _patch(monkeypatch, pack=IndigoPackWithBits(20), world=ScantrustWorldWithBits(21))
        _reference(tmp_path, cfg, "test")
    clock = _Clock(datetime(2026, 12, 1, 21, 0))
    monkeypatch.setattr(cnn_oracle, "_now", clock)
    first = []
    monkeypatch.setattr(
        cnn_oracle, "train_cnn", _init_only(first, clock=clock, step=timedelta(hours=4))
    )
    capsys.readouterr()
    code, path = _main(
        tmp_path, monkeypatch, cfg, tmp_path / "results", stage, ["--until", "07:00"]
    )
    out = capsys.readouterr().out.splitlines()
    assert code == cnn_oracle.PAUSED and code != 0
    assert len(first) == 3  # started at 21:00, 01:00 and 05:00; the next one would start at 09:00
    assert len(_saved(tmp_path / "results", stage)) == 3
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["cnn_models"]  # no JSON
    assert out[-1] == "paused, run the same command to resume"
    if stage == "test":
        assert not re.search(r"\d", out[-1])
        for line in out:
            assert not re.search(r"\d\.\d", line), line
    # the next evening, the same command goes on from the saved networks and ends
    clock.t = datetime(2026, 12, 2, 21, 0)
    second = []
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only(second))
    code, _ = _main(tmp_path, monkeypatch, cfg, tmp_path / "results", stage, ["--until", "07:00"])
    assert code == 0 and not set(second) & set(first)
    assert cnn_oracle.result_path(path.read_text(), stage).name in {
        p.name for p in (tmp_path / "results").iterdir()
    }


def test_check_only_trains_nothing_and_writes_nothing(tmp_path, monkeypatch, capsys):
    cfg = _cfg(tmp_path)
    _patch(monkeypatch, pack=IndigoPackWithBits(20), world=ScantrustWorldWithBits(21))
    _reference(tmp_path, cfg, "dev")
    _no_training(monkeypatch)
    capsys.readouterr()
    code, _ = _main(tmp_path, monkeypatch, cfg, tmp_path / "results", extra=["--check-only"])
    out = capsys.readouterr().out
    assert code == 0 and not (tmp_path / "results").exists()
    assert "same fake-free measures and training sets as the logistic run" in out
    assert "0 of" in out and "nothing written" in out
    # after a session that saved 4 networks, it counts them, still without writing
    monkeypatch.setattr(cnn_oracle, "train_cnn", _init_only([], fail_after=4))
    with pytest.raises(RuntimeError):
        _main(tmp_path, monkeypatch, cfg, tmp_path / "results")
    before = _saved(tmp_path / "results")
    _no_training(monkeypatch)
    capsys.readouterr()
    code, _ = _main(tmp_path, monkeypatch, cfg, tmp_path / "results", extra=["--check-only"])
    assert code == 0 and "4 of" in capsys.readouterr().out
    assert _saved(tmp_path / "results") == before
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["cnn_models"]
    # never at the test stage: the single test run makes the same check at its start
    test_cfg = _test_stage_cfg(tmp_path)
    with pytest.raises(SystemExit, match="check-only"):
        _main(tmp_path, monkeypatch, test_cfg, tmp_path / "results", "test", ["--check-only"])


def test_a_read_only_store_reads_finished_networks_whatever_the_code(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    torch.manual_seed(0)
    model = CNN(VARIANTS["S8"])
    key = {"condition": "A", "types": ["t"], "train_templates": [1, 2], "variant": "S8"}
    check = {"key": {**key, "replicate": 0, "seed": 5}, "widths": [8, 16, 32], "images": "ab"}
    info = {"epochs_run": 3, "best_epoch": 2, "val_loss": 0.25, "n_params": 8969, "seconds": 1.0}
    cnn_oracle.ModelStore(tmp_path, "test", cfg).save("S8", 5, check, model, info)
    folder = tmp_path / "test"
    # the same networks, read after the code changed
    monkeypatch.setattr(cnn_oracle, "code_hashes", lambda: {"cnn_oracle.py": "other"})
    with pytest.raises(SystemExit, match="code"):
        cnn_oracle.ModelStore(tmp_path, "test", cfg).load("S8", 5, check)
    published = cnn_oracle.ModelStore(folder, "test", cfg, read_only=True)
    state, got = published.load("S8", 5, check)
    assert got == info
    for k, w in model.state_dict().items():
        assert torch.equal(state[k], w)
    # every other check still applies
    for field, value in {"widths": [16, 32, 64], "images": "ac"}.items():
        with pytest.raises(SystemExit, match=field):
            published.load("S8", 5, {**check, field: value})
    with pytest.raises(SystemExit, match="stage"):
        cnn_oracle.ModelStore(folder, "dev", cfg, read_only=True).load("S8", 5, check)
    # a missing network stops the script; nothing is ever written there
    with pytest.raises(SystemExit, match="missing"):
        published.load("S8", 6, check)
    with pytest.raises(RuntimeError):
        published.save("S8", 6, check, model, info)


def test_networks_is_for_the_test_stage_only(tmp_path):
    with pytest.raises(SystemExit, match="--stage test"):
        cnn_oracle.main(["--stage", "dev", "--networks", str(tmp_path)])
