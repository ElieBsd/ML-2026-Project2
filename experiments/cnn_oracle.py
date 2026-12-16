"""Small convolutional network trained on real fakes. ORACLE reference, never a fake-free method.

The same question as supervised_oracle.py, with a richer model: does a network that sees the
whole image do better than the logistic regression on 8 per-class deviations when the
fakes met later look like the training fakes, and does it lose as much when they do not?

Everything but the model is taken from supervised_oracle.py, by import:
- the conditions, the cells, the blocks of each stage, the thresholds and the measures;
- the training images of a model (fit_oracle: templates of train_ids, without the
  originals of block E);
- the codebook of the input: the condition the image comes from (training images: their
  own condition; judged images and threshold originals: the judged condition).
Only the images are added: the binarized prints, read with the same loaders and checked
against the counts (same ids, same flips), and the digital templates.

The network and its training are in cdpbpc.baselines.cnn. Rows computed: those of the
logistic run that Table 1 reads (the others are listed in info.skipped_rows).

Checks before any network is trained: the fake-free scores (hamming, masked_hamming) of
every judged condition and the size of every training set must equal those of the
logistic result on the same data (config supervised_reference; required at the test stage).

Seeds: every network is trained several times (train.seeds, replicates 0, 1, 2), with
seeds that depend on what it learns and on the replicate, not on the order of the runs.
Each cell is measured with the networks of each replicate (cnn_by_seed) and summarized
under "cnn": median P_fa over the replicates; interval, threshold and realized P_miss of
the median replicate (on ties, the smallest replicate); min-max range of P_fa and P_miss;
median AUC and its range.

Development (--stage dev): every variant of the grid is run; the one with the smallest
balanced log-loss of the judged images, averaged over the same-condition cells and over
the replicates, is the selection (the cells of another condition are not used). It is
copied by hand into model.chosen. Test (--stage test, once, needs freeze_commit and
model.chosen): the chosen variant only. The log then shows progress only, never a measure.

Pause and resume: all networks are trained first, then measured. Each network is saved
as soon as it is trained (results/cnn_models/<stage>/<variant>_<seed>.pt), with what it
was trained with; --until HH:MM stops cleanly before the next network or between two
epochs once that time has passed, and writes no result. The same command resumes: saved
networks are loaded (bit for bit the same scores), after checking that the training
settings, the widths, the input, the versions of torch and numpy, the code and the
training images are the same; any difference stops the script, nothing is retrained in
its place. A resumed run is the same run: its result is the one of a run in one go.

--check-only (development only): build everything and check it against the logistic
result, count the networks already saved, then stop: no network trained, nothing written.

--networks DIR (test only): read the networks from DIR instead of training them, for
example the published ones (published_results/cnn_models/). The same checks apply, but
the content of the code: these networks were trained before the scripts were renamed. A
network missing from DIR stops the script; nothing is trained or written there.

Usage:
    python -m experiments.cnn_oracle --config configs/cnn_oracle.yaml --stage dev --until 07:00
Writes results/cnn_oracle_<config hash>.json at the development stage and
results/cnn_oracle_<config hash>_test.json at the test stage, which refuses to
overwrite it.
Exit status 0 when the result is written, 3 when paused.
"""

import argparse
import hashlib
import json
import os
import pickle
import platform
import re
import resource
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import yaml

import cdpbpc.baselines.cnn as cnn_module
import experiments.supervised_oracle as supervised
from cdpbpc.baselines.cnn import (
    CNN,
    VARIANTS,
    Paused,
    balanced_log_loss,
    cnn_scores,
    model_seed,
    train_cnn,
)
from cdpbpc.counts import image_counts, scantrust_counts
from cdpbpc.io import STAGES, load_compact, load_scantrust
from cdpbpc.splits import batch_fold, batch_group_ids, unique_blocks
from experiments.sanity_checks import _round, codebook_of, git_state
from experiments.supervised_oracle import (
    FAKE_FREE,
    Cell,
    Condition,
    Images,
    _span,
    check_part,
    evaluate,
    fake_free_scores,
)
from experiments.two_pass_prediction import (
    _ints,
    _is,
    _used,
    check_freeze_commit,
    check_indigo_ids,
    check_scantrust_fakes,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TEMPLATES_FILE = "templates_original.npz"
MEASURED = ("tau", "p_fa", "p_miss")  # compared with the logistic result, per threshold
FIELDS = ("ids", "D", "L", "x")  # of ImagesWithBits, in order
CODE_FILES = (Path(cnn_module.__file__).resolve(), Path(__file__).resolve())
INFO = ("epochs_run", "best_epoch", "val_loss", "n_params", "seconds")  # saved with a network
PAUSED = 3  # exit status of a run paused by --until
PAUSE_MESSAGE = "paused, run the same command to resume"


# ------------------------------------------------------------------------ structures


@dataclass
class ImagesWithBits(Images):
    """Counts and binarized prints of images. x: (N, side, side) uint8, 1 = white."""

    x: np.ndarray

    def take(self, mask) -> "ImagesWithBits":
        return ImagesWithBits(self.ids[mask], self.D[mask], self.L[mask], self.x[mask])


class Templates:
    """Digital templates of one data set, found by template id. bits: (n, side, side) uint8."""

    def __init__(self, ids, bits):
        ids = np.asarray(ids, dtype=np.int64)
        self.bits = np.asarray(bits)
        self.position = np.full(int(ids.max(initial=0)) + 1, -1)
        self.position[ids] = np.arange(len(ids))

    def of(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size and (ids.max() >= len(self.position) or (self.position[ids] < 0).any()):
            raise KeyError("a template id is missing from the templates")
        return self.bits[self.position[ids]]


def _check_counts(t, x, D, L, what: str) -> None:
    d, l_ = image_counts(t, x)
    if not (np.array_equal(d, D) and np.array_equal(l_, L)):
        raise ValueError(f"{what}: the images do not match the counts")


def code_hashes() -> dict:
    """sha1 of the content of the code that trains and uses the networks."""
    return {p.name: hashlib.sha1(Path(p).read_bytes()).hexdigest() for p in CODE_FILES}


def images_hash(*arrays) -> str:
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


class ModelStore:
    """Networks trained by this script, one file each, so that a paused run can resume.

    <root>/<stage>/<variant>_<seed>.pt holds the weights and what the network was trained
    with: the stage, the training settings (but the list of replicates), the input, the
    versions of torch and numpy, the content of the code, and, per network, its key
    (condition, fake types, templates, variant, replicate, seed), its widths and a hash of
    its training images. A saved network that differs in any of them stops the script:
    it is never retrained in its place.
    """

    def __init__(self, root: Path, stage: str, cfg: dict, read_only: bool = False):
        # read_only: root is a folder of finished networks (no <stage> subfolder), read as
        # they are, whatever the content of the code; a missing network stops the script
        self.read_only = read_only
        self.dir = Path(root) if read_only else Path(root) / stage
        self.context = {
            "stage": stage,
            "train": {k: v for k, v in cfg["train"].items() if k != "seeds"},
            "input": list(cfg["model"]["input"]),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "code": code_hashes(),
        }

    def path(self, variant: str, seed: int) -> Path:
        return self.dir / f"{variant}_{int(seed)}.pt"

    def saved(self) -> set:
        return {p.name for p in self.dir.glob("*.pt")} if self.dir.exists() else set()

    def load(self, variant: str, seed: int, check: dict):
        """(weights, info) of a saved network, or None when it was never saved."""
        path = self.path(variant, seed)
        if not path.exists():
            if self.read_only:
                raise SystemExit(f"{path} is missing: --networks reads networks, never trains")
            return None
        try:
            saved = torch.load(path, weights_only=True)
            stored = saved["check"]
        except (OSError, EOFError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as e:
            raise SystemExit(
                f"{path} cannot be read ({type(e).__name__}): move it away to train it again"
            ) from None
        want = {**self.context, **check}
        diffs = sorted(k for k in set(want) | set(stored) if stored.get(k) != want.get(k))
        if self.read_only:
            diffs = [k for k in diffs if k != "code"]
        if diffs:
            raise SystemExit(
                f"{path.name} was trained with another {', '.join(diffs)}: this run cannot "
                f"resume from {self.dir}; move the folder away to start again"
            )
        return saved["state"], saved["info"]

    def save(self, variant: str, seed: int, check: dict, model, info: dict) -> None:
        """Write the network; a crash during the write leaves no partial file."""
        if self.read_only:
            raise RuntimeError("a read-only store never saves a network")
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(variant, seed)
        tmp = path.with_suffix(".tmp")
        state = {"check": {**self.context, **check}, "state": model.state_dict(), "info": info}
        torch.save(state, tmp)
        os.replace(tmp, path)


# --------------------------------------------------------------------------- Indigo


def attach_indigo_bits(conds: dict, cells: list, pack: Path, stage: str):
    """The conditions and cells of supervised_oracle.indigo_conditions, with the images attached.

    Each file is read with load_compact at the same stage as its counts; its ids and its
    flips must be those of the counts. Returns (conditions, cells, templates).
    """
    tf = load_compact(pack / TEMPLATES_FILE, stage=stage)
    templates = Templates(tf.ids, tf.bits)
    loaded = {}

    def with_bits(file: str, imgs: Images) -> ImagesWithBits:
        if file not in loaded:
            f = load_compact(pack / f"{file}.npz", stage=stage)
            if f.meta["class"] == "fake":
                check_indigo_ids(f.ids, stage, "fake")
            loaded[file] = f
        f = loaded[file]
        if not np.array_equal(np.asarray(f.ids), np.asarray(imgs.ids)):
            raise ValueError(f"{file}: the images do not match the counts (template ids)")
        _check_counts(templates.of(f.ids), f.bits, imgs.D, imgs.L, file)
        return ImagesWithBits(imgs.ids, imgs.D, imgs.L, f.bits)

    new = {}
    for name, c in conds.items():
        new[name] = replace(
            c,
            originals=with_bits(c.info["originals"], c.originals),
            fakes={t: with_bits(c.info["fakes"][t], f) for t, f in c.fakes.items()},
        )
    cells = [Cell(new[c.judged.name], new[c.train.name], c.row, c.types, c.relation) for c in cells]
    return new, cells, templates


# ------------------------------------------------------------------------- Scantrust


def scantrust_conditions_with_bits(data_dir: Path, cfg: dict, stage: str):
    """supervised_oracle.scantrust_conditions, with the images of every judged or trained image.

    Same logic and same order as the logistic run (a test checks the conditions are
    equal); the images are read with load_scantrust on the same manifest rows and must
    give the same counts. Returns (conditions, cells, templates).
    """
    c = scantrust_counts(data_dir, stage=stage)
    rows = c.rows.reset_index(drop=True)
    check_scantrust_fakes(rows, stage)
    st = cfg["scantrust"]
    tids = _ints(rows, "template_id")
    used = _used(rows)
    is_orig = _is(rows, "class", "original") & used
    is_fake = _is(rows, "class", "fake") & used

    # batch_cdp, the judged condition
    bat = _is(rows, "dataset", "batch")
    prints = _ints(rows, "print_id")
    groups = [0] if stage == "dev" else [1, 2, 3, 4]
    folds = {g: batch_fold(g) for g in groups}
    e_ids = folds[groups[0]]["e_print_ids"]
    if any(not np.array_equal(f["e_print_ids"], e_ids) for f in folds.values()):
        raise ValueError("the batch folds do not share block E")
    e_group = folds[groups[0]]["groups"]["E"]
    O = bat & is_orig
    E = O & np.isin(prints, e_ids)
    if stage == "dev":
        f0 = folds[0]["blocks"]
        h = (f0["T"][:5], f0["T"][5:])
        parts = [{"judged": h[k], "threshold": f0["S"], "train": h[1 - k]} for k in (0, 1)]
    else:
        train = batch_group_ids(0)
        parts = [
            {
                "judged": folds[g]["blocks"]["T"],
                "threshold": folds[g]["blocks"]["S"],
                "train": train,
            }
            for g in groups
        ]
    fake_masks = {a: bat & is_fake & _is(rows, "attack", a) for a in st["batch_attacks"]}
    # unique_cdp templates 3551..4000 (V_U), the other session: training only
    uni = _is(rows, "dataset", "unique")
    ub = unique_blocks(cfg["seed"])
    Eu = uni & is_orig & np.isin(tids, ub["E"])
    Ou = uni & is_orig & np.isin(tids, ub["V"])
    fu_masks = {
        a: uni & is_fake & _is(rows, "attack", a) & np.isin(tids, ub["V"])
        for a in st["unique_attacks"]
    }

    # images of every row that is judged, used for a threshold or trained on
    need = O | Ou
    for m in [*fake_masks.values(), *fu_masks.values()]:
        need = need | m
    sub = rows[need]
    imgs = load_scantrust(data_dir, sub, stage=stage)
    check_scantrust_fakes(imgs.rows, stage)
    if imgs.rows["path"].tolist() != sub["path"].tolist():
        raise ValueError("Scantrust: the images do not match the counts (manifest rows)")
    templates = Templates(*_unique_templates(tids[need], imgs.t))
    if not np.array_equal(templates.of(tids[need]), imgs.t):
        raise ValueError("Scantrust: two images of one template carry different templates")
    _check_counts(imgs.t, imgs.bits, c.D[need], c.L[need], "Scantrust")
    position = np.full(len(rows), -1)
    position[need] = np.arange(int(need.sum()))

    def images(mask):
        if (mask & ~need).any():
            raise ValueError("an image was not read")
        return ImagesWithBits(tids[mask], c.D[mask], c.L[mask], imgs.bits[position[mask]])

    fakes = {a: images(m) for a, m in fake_masks.items()}
    batch = Condition(
        "batch",
        "template",
        codebook_of(c.D[E], c.L[E]),
        images(O),
        fakes,
        parts,
        list(st["alphas"]),
        E[O],
        {"E_originals": int(E.sum()), "E_print_groups": e_group, "groups_judged": groups},
    )
    fu = {a: images(m) for a, m in fu_masks.items()}
    vu = Condition(
        "unique V_U",
        "image",
        codebook_of(c.D[Eu], c.L[Eu]),
        images(Ou),
        fu,
        [],
        [],
        np.zeros(int(Ou.sum()), bool),
        {"E_originals": int(Eu.sum())},
        fixed_train=ub["V"],
    )
    cells = [Cell(batch, batch, a, [a], {t: "same" for t in fakes}) for a in fakes]
    cells.append(Cell(batch, batch, "all", list(fakes), {t: "same" for t in fakes}))
    cells.append(
        Cell(batch, vu, "unique V_U (all attacks)", list(fu), {t: "other_session" for t in fakes})
    )
    return {"batch": batch, "unique V_U": vu}, cells, templates


def _unique_templates(tids, t):
    ids, first = np.unique(tids, return_index=True)
    return ids, t[first]


# ------------------------------------------------------------------------------ cells


def _row_kind(cell: Cell) -> tuple[str, object]:
    J = cell.judged.name
    if J.startswith("mobile "):
        return "mobile", "own" if cell.train.name == J else "other"
    if J.startswith("scanner "):
        return "scanner", "all" if cell.row == "all" else "per_type"
    if J == "batch":
        return ("batch", cell.row) if cell.train.name == "batch" else ("other_session", True)
    raise ValueError(f"unknown judged condition {J!r}")


def select_cells(cells: list, rows: dict) -> tuple[list, dict]:
    """The cells of the rows listed in the config; the others by judged condition."""
    kept, skipped = [], {}
    for cell in cells:
        skipped.setdefault(cell.judged.name, [])
        kind, value = _row_kind(cell)
        keep = bool(rows[kind]) if kind == "other_session" else value in rows[kind]
        if keep:
            kept.append(cell)
        else:
            skipped[cell.judged.name].append(cell.row)
    return kept, skipped


def build(cfg: dict, stage: str):
    """Conditions with images, kept cells, skipped rows and the templates of each condition."""
    data_dir = ROOT / cfg["data_dir"]
    pack = data_dir / "indigo_compact"
    conds, cells = supervised.indigo_conditions(pack, cfg, stage)
    conds, cells, itm = attach_indigo_bits(conds, cells, pack, stage)
    sconds, scells, stm = scantrust_conditions_with_bits(data_dir, cfg, stage)
    tables = {n: itm for n in conds} | {n: stm for n in sconds}
    kept, skipped = select_cells(cells + scells, cfg["rows"])
    return conds | sconds, kept, skipped, tables


def _training_masks(T: Condition, types, train_ids):
    """Images trained on, as in supervised_oracle.fit_oracle: templates train_ids, no block E."""
    o = np.isin(T.originals.ids, train_ids) & ~T.no_train
    return o, {t: np.isin(T.fakes[t].ids, train_ids) for t in types}


def _summary(train_ids, groups, n_originals: int) -> dict:
    return {
        "train_templates": _span(train_ids),
        "n_templates": len(np.unique(groups)),
        "n_originals": int(n_originals),
        "n_fakes": int(len(groups) - n_originals),
    }


def training_summary(T: Condition, types, train_ids) -> dict:
    o, f = _training_masks(T, types, train_ids)
    groups = np.concatenate([T.originals.ids[o]] + [T.fakes[t].ids[f[t]] for t in types])
    return _summary(train_ids, groups, o.sum())


def training_set(T: Condition, types, train_ids):
    """(images, y, summary): originals first (y = 0), then the fakes of each type (y = 1)."""
    o, f = _training_masks(T, types, train_ids)
    parts = [T.originals.take(o)] + [T.fakes[t].take(f[t]) for t in types]
    imgs = ImagesWithBits(*(np.concatenate([getattr(p, k) for p in parts]) for k in FIELDS))
    y = np.r_[np.zeros(int(o.sum())), np.ones(len(imgs) - int(o.sum()))]
    return imgs, y, _summary(train_ids, imgs.ids, o.sum())


def fit_cnn(
    T: Condition,
    types,
    train_ids,
    variant: str,
    widths,
    cfg: dict,
    tables,
    replicate: int = 0,
    store: ModelStore | None = None,
    stop=None,
) -> dict:
    """ORACLE. The network of one row, part and replicate, trained on images of condition T.

    With a store, a network saved by an earlier session of the same run is loaded instead,
    once checked; a new one is saved as soon as it is trained. stop() is checked before
    training and between epochs: when it is True, the network is abandoned (Paused).
    """
    imgs, y, summary = training_set(T, types, train_ids)
    seed = model_seed(cfg["seed"], T.name, list(types), train_ids, variant, replicate)
    t = tables[T.name].of(imgs.ids)
    key = {
        "condition": T.name,
        "types": list(types),
        "train_templates": [int(i) for i in np.sort(np.asarray(train_ids))],
        "variant": variant,
        "replicate": int(replicate),
        "seed": int(seed),
    }
    check = {
        "key": key,
        "widths": [int(w) for w in widths],
        "images": images_hash(imgs.ids, t, imgs.x, y, T.P),
    }
    saved = store.load(variant, seed, check) if store is not None else None
    if saved is not None:
        model = CNN(widths)
        model.load_state_dict(saved[0])
        model.eval()
        info = saved[1]
    else:
        if stop is not None and stop():
            raise Paused
        model, full = train_cnn(t, imgs.x, T.P, y, imgs.ids, widths, seed, cfg["train"], stop=stop)
        info = {k: full[k] for k in INFO}
        if store is not None:
            store.save(variant, seed, check, model, info)
    return {
        "model": model,
        "loaded": saved is not None,
        "variant": variant,
        "replicate": int(replicate),
        "seed": seed,
        "epochs_run": info["epochs_run"],
        "best_epoch": info["best_epoch"],
        "val_loss": info["val_loss"],
        **summary,
        "n_params": info["n_params"],
        "seconds": info["seconds"],
    }


def _model_line(T: Condition, types, fit: dict, stage: str) -> str:
    what = "loaded" if fit["loaded"] else "trained"
    line = (
        f"  {what} {fit['variant']} replicate {fit['replicate']}, on {T.name} "
        f"({', '.join(types)}): {fit['n_originals']} originals, "
        f"{fit['n_fakes']} fakes, {fit['epochs_run']} epochs (best {fit['best_epoch']}), "
        f"{round(fit['seconds'])} s"
    )
    if stage == "dev":
        line += f", validation loss {fit['val_loss']:.4f}"
    return line


def _network_key(cell: Cell, k: int, variant: str, replicate: int) -> tuple:
    tr = np.sort(np.asarray(cell.train.train_ids(k)))
    return (cell.train.name, tuple(cell.types), tuple(tr.tolist()), variant, int(replicate))


def run_cell_cnn(
    cell: Cell,
    cfg,
    memo,
    rng,
    variant,
    widths,
    tables,
    losses=True,
    log=None,
    stage="dev",
    replicate=0,
    store=None,
    stop=None,
):
    """One row and replicate: its networks (shared through memo), measures and losses.

    Returns (result, couples): result has the shape of a row of supervised_oracle with "cnn" in
    place of "logistic"; couples, when losses is True, gives for each judged fake type the
    balanced log-loss of the judged originals and fakes, averaged over the parts.
    """
    J, T = cell.judged, cell.train
    fits, parts = [], []
    for k, part in enumerate(J.parts):
        tr = np.sort(np.asarray(T.train_ids(k)))
        check_part(tr, part["judged"], part["threshold"])
        key = _network_key(cell, k, variant, replicate)
        if key not in memo:
            memo[key] = fit_cnn(
                T, cell.types, tr, variant, widths, cfg, tables, replicate, store, stop
            )
            if log is not None:
                log(_model_line(T, cell.types, memo[key], stage))
        fits.append(memo[key])
        parts.append(
            {
                "train_templates": _span(tr),
                "judged_templates": _span(part["judged"]),
                "n_judged": len(part["judged"]),
                "threshold_templates": _span(part["threshold"]),
                "n_threshold": len(part["threshold"]),
            }
        )
    table, cache = tables[J.name], {}

    def score(k, imgs):
        h = (k, hashlib.sha1(np.asarray(imgs.ids).tobytes() + imgs.x.tobytes()).hexdigest())
        if h not in cache:
            cache[h] = cnn_scores(fits[k]["model"], table.of(imgs.ids), imgs.x, J.P)
        return {"cnn": cache[h]}

    res = evaluate(J, score, rng, cfg["n_boot"])
    couples = []
    if losses:
        for t, rel in cell.relation.items():
            per_part = []
            for k, part in enumerate(J.parts):
                O, F = J.originals.of(part["judged"]), J.fakes[t].of(part["judged"])
                s = np.r_[score(k, O)["cnn"], score(k, F)["cnn"]]
                per_part.append(balanced_log_loss(np.r_[np.zeros(len(O)), np.ones(len(F))], s))
            couples.append(
                {
                    "judged": J.name,
                    "row": cell.row,
                    "fakes": t,
                    "relation": rel,
                    "loss": float(np.mean(per_part)),
                }
            )
    models = [{k: v for k, v in f.items() if k not in ("model", "loaded")} for f in fits]
    result = {
        "trained_on": T.name,
        "training_types": list(cell.types),
        "relation": dict(cell.relation),
        "parts": parts,
        "models": models,
        "cnn": res["cnn"],
    }
    return result, couples


# -------------------------------------------------------------------- reference checks


def load_reference(cfg: dict, stage: str) -> dict | None:
    """The logistic result of this stage; required at the test stage."""
    path = ROOT / cfg["supervised_reference"][stage]
    if not path.exists():
        if stage == "test":
            raise SystemExit(f"--stage test needs the reference result of the logistic run: {path}")
        print(f"warning: no reference result of the logistic run ({path}); not checked")
        return None
    ref = json.loads(path.read_text())
    if ref.get("experiment") != "supervised_oracle" or ref.get("stage") != stage:
        raise SystemExit(f"{path.name} is not a {stage} result of the logistic run (reference)")
    return ref


def fake_free(cells: list, cfg: dict) -> dict:
    """hamming and masked_hamming of every judged condition, as in the logistic run."""
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    for cell in cells:
        J = cell.judged
        if J.name not in out:
            out[J.name] = evaluate(
                J, lambda k, imgs, J=J: fake_free_scores(J, imgs, cfg["mu"]), rng, cfg["n_boot"]
            )
    return out


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def check_consistency(ff: dict, cells: list, ref: dict, cfg: dict) -> dict:
    """Stop unless the fake-free measures and every training set equal the logistic result.

    Compared: n_originals, n_fakes and, at each level and for each threshold, tau, p_fa and
    p_miss, rounded to 5 digits (not the bootstrap intervals); for each row and part,
    the templates and numbers of images trained on. Only places are reported, no value.
    """
    diffs, n_values = [], 0
    for name, by_score in ff.items():
        for s in FAKE_FREE:
            for t, m in by_score[s].items():
                mine = _round(m, 5)
                theirs = _get(ref, "conditions", name, "fake_free", s, t)
                where = f"{name} / {s} / {t}"
                checks = [((k,), mine[k]) for k in ("n_originals", "n_fakes")]
                for a in (k for k in mine if k.startswith("alpha_")):
                    for kind, v in mine[a].items():
                        checks += [((a, kind, key), v[key]) for key in MEASURED]
                for path, value in checks:
                    n_values += 1
                    if _get(theirs, *path) != value:
                        diffs.append(f"{where} / {' / '.join(path)}")
    if diffs:
        raise SystemExit(
            f"the fake-free scores differ from the logistic result in {len(diffs)} values, "
            f"first: {diffs[:5]}"
        )
    mdiffs, n_models = [], 0
    for cell in cells:
        J, T = cell.judged, cell.train
        models = _get(ref, "conditions", J.name, "oracle", cell.row, "models") or []
        for k in range(len(J.parts)):
            tr = np.sort(np.asarray(T.train_ids(k)))
            mine = training_summary(T, cell.types, tr)
            theirs = models[k] if k < len(models) else {}
            n_models += 1
            for key, value in mine.items():
                if theirs.get(key) != value:
                    mdiffs.append(f"{J.name} / {cell.row} / part {k} / {key}")
    if mdiffs:
        raise SystemExit(
            f"the training sets differ from those of the logistic result in {len(mdiffs)} "
            f"values, first: {mdiffs[:5]}"
        )
    return {"checked": True, "n_values": n_values, "n_models": n_models}


# ------------------------------------------------------------------------- selection


def select_variant(couples: dict, relation: str, tie: float) -> dict:
    """The variant with the smallest mean loss over the cells of `relation` and the replicates.

    couples: {variant: {replicate: [{"judged", "row", "fakes", "relation", "loss"}]}}; each
    cell and each replicate weighs the same. Within `tie` of the smallest mean, the
    smallest variant wins.
    """
    out = {}
    for v, by_seed in couples.items():
        loss_by_seed = {}
        for r, cs in by_seed.items():
            used = {
                f"{c['judged']} | {c['row']} | {c['fakes']}": c["loss"]
                for c in cs
                if c["relation"] == relation
            }
            if not used:
                raise ValueError(f"variant {v}, replicate {r}: no cell of relation {relation!r}")
            loss_by_seed[r] = used
        names = list(next(iter(loss_by_seed.values())))
        if any(set(u) != set(names) for u in loss_by_seed.values()):
            raise ValueError(f"variant {v}: the replicates do not judge the same cells")
        by_cell = {n: float(np.mean([u[n] for u in loss_by_seed.values()])) for n in names}
        out[v] = {
            "loss_by_cell": by_cell,
            "loss_by_seed": loss_by_seed,
            "mean_by_seed": {r: float(np.mean(list(u.values()))) for r, u in loss_by_seed.items()},
            "mean": float(np.mean(list(by_cell.values()))),
        }
    best = min(o["mean"] for o in out.values())
    near = [v for v in out if out[v]["mean"] <= best + tie]
    return {"variants": out, "winner": min(near, key=list(VARIANTS).index)}


def median_summary(by_seed: dict) -> dict:
    """{fake type: measures} over the replicates, from {replicate: {fake type: measures}}.

    For each level and threshold: the median P_fa; the interval, threshold and realized
    P_miss of the median replicate (on ties, the smallest replicate); the min-max range of
    P_fa and of P_miss. The median AUC and its range. Needs an odd number of replicates.
    """
    reps = sorted(by_seed, key=int)
    if len(reps) % 2 == 0:
        raise ValueError(f"the median needs an odd number of replicates, got {len(reps)}")
    out = {}
    for t in by_seed[reps[0]]:
        ms = [by_seed[r][t] for r in reps]
        for k in ("n_originals", "n_fakes"):
            if len({m[k] for m in ms}) != 1:
                raise ValueError(f"{t}: the replicates are not measured on the same images")
        aucs = [m["auc"] for m in ms]
        s = {
            "auc": float(np.median(aucs)),
            "auc_range": [min(aucs), max(aucs)],
            "n_originals": ms[0]["n_originals"],
            "n_fakes": ms[0]["n_fakes"],
        }
        for a in (k for k in ms[0] if k.startswith("alpha_")):
            s[a] = {}
            for kind in ms[0][a]:
                rows = [m[a][kind] for m in ms]
                p_fa = [row["p_fa"] for row in rows]
                p_miss = [row["p_miss"] for row in rows]
                med = float(np.median(p_fa))
                i = next(i for i, v in enumerate(p_fa) if v == med)
                s[a][kind] = {
                    **rows[i],
                    "p_fa": med,
                    "median_replicate": int(reps[i]),
                    "p_fa_range": [min(p_fa), max(p_fa)],
                    "p_miss_range": [min(p_miss), max(p_miss)],
                }
        out[t] = s
    return out


# ------------------------------------------------------------------------------ main


def network_keys(cells: list, variants: list, replicates: list) -> list:
    """Every network of the run once, in training order: variant, replicate, row, part."""
    keys, seen = [], set()
    for v in variants:
        for r in replicates:
            for cell in cells:
                for k in range(len(cell.judged.parts)):
                    key = _network_key(cell, k, v, r)
                    if key not in seen:
                        seen.add(key)
                        keys.append((key, cell))
    return keys


def _file_names(keys: list, cfg: dict, store: ModelStore) -> set:
    names = set()
    for (T, types, tr, v, r), _cell in keys:
        names.add(store.path(v, model_seed(cfg["seed"], T, list(types), tr, v, r)).name)
    return names


def prepare_networks(cells, cfg, variants, replicates, tables, store, stop, log, stage) -> dict:
    """Train, or load when saved, every network of the run. Returns the memo of the cells."""
    keys = network_keys(cells, variants, replicates)
    if store is not None:
        names = _file_names(keys, cfg, store)
        foreign = store.saved() - names
        if foreign:
            raise SystemExit(
                f"{store.dir} holds {len(foreign)} networks that this config does not use: "
                "move the folder away"
            )
        log(f"{len(keys)} networks, {len(store.saved() & names)} saved by an earlier session")
    memo = {}
    for key, cell in keys:
        _T, types, tr, variant, r = key
        widths = cfg["model"]["variants"][variant]
        memo[key] = fit_cnn(
            cell.train, list(types), np.asarray(tr), variant, widths, cfg, tables, r, store, stop
        )
        log(_model_line(cell.train, types, memo[key], stage))
    return memo


def _combine(cells: list, per_rep: dict, ff: dict, skipped: dict) -> dict:
    """The rows of every replicate in one result: models of all, per-replicate measures
    under cnn_by_seed, their median summary under cnn."""
    reps = sorted(per_rep, key=int)
    out = {}
    for cell in cells:
        J = cell.judged
        if J.name not in out:
            info = {**(J.info or {}), "skipped_rows": skipped[J.name]}
            out[J.name] = {"unit": J.unit, "info": info, "fake_free": ff[J.name], "oracle": {}}
        rs = [per_rep[r][(J.name, cell.row)] for r in reps]
        by_seed = {r: x["cnn"] for r, x in zip(reps, rs)}
        out[J.name]["oracle"][cell.row] = {
            **{k: rs[0][k] for k in ("trained_on", "training_types", "relation", "parts")},
            "models": [m for x in rs for m in x["models"]],
            "cnn": median_summary(by_seed),
            "cnn_by_seed": by_seed,
        }
    return out


def run_all(
    cfg: dict,
    stage: str,
    variants: list,
    log,
    reference: dict | None,
    replicates=(0,),
    store: ModelStore | None = None,
    stop=None,
    check_only: bool = False,
) -> dict:
    torch.set_num_threads(cfg["train"]["threads"])
    torch.use_deterministic_algorithms(True)
    replicates = sorted(replicates)
    _conds, cells, skipped, tables = build(cfg, stage)
    ff = fake_free(cells, cfg)
    if reference is None:
        consistency = {"checked": False}
    else:
        consistency = check_consistency(ff, cells, reference, cfg)
        log(
            f"same fake-free measures and training sets as the logistic run "
            f"({consistency['n_values']} values, {consistency['n_models']} training sets)"
        )
    if check_only:
        keys = network_keys(cells, variants, replicates)
        names = _file_names(keys, cfg, store) if store is not None else set()
        saved = len(store.saved() & names) if store is not None else 0
        return {"check_only": {"networks": len(keys), "saved": saved}}
    memo = prepare_networks(cells, cfg, variants, replicates, tables, store, stop, log, stage)
    runs, couples = {}, {}
    for variant in variants:
        widths = cfg["model"]["variants"][variant]
        per_rep, couples[variant] = {}, {}
        for r in replicates:
            log(f"variant {variant}, replicate {r}: measures")
            rng = np.random.default_rng(cfg["seed"])
            per_rep[str(r)], couples[variant][str(r)] = {}, []
            for cell in cells:
                J = cell.judged
                res, cp = run_cell_cnn(
                    cell, cfg, memo, rng, variant, widths, tables, stage == "dev", None, stage, r
                )
                per_rep[str(r)][(J.name, cell.row)] = res
                couples[variant][str(r)] += cp
                if stage == "dev":
                    aucs = ", ".join(f"{t} {m['auc']:.3f}" for t, m in res["cnn"].items())
                    log(f"{J.name} | row {cell.row}: AUC {aucs}")
        runs[variant] = _combine(cells, per_rep, ff, skipped)
        log(f"variant {variant}: done")
    result = {"consistency": consistency}
    if stage == "dev":
        sel = cfg["selection"]
        if sel["criterion"] != "balanced_log_loss":
            raise ValueError(f"unknown selection criterion {sel['criterion']!r}")
        result["selection"] = select_variant(couples, sel["relation"], sel["tie"])
        winner = result["selection"]["winner"]
        log(f"selection: {winner}")
    else:
        winner = variants[0]
    result["conditions"] = runs[winner]
    return result


def variants_of(cfg: dict, stage: str) -> list:
    """Development: every variant of the grid; test: the chosen one."""
    grid = cfg["model"]["variants"]
    for name, widths in grid.items():
        if name not in VARIANTS or tuple(widths) != VARIANTS[name]:
            raise SystemExit(f"variant {name}: widths {widths} are not those of the network")
    if stage == "test":
        chosen = cfg["model"].get("chosen")
        if not chosen or chosen not in grid:
            raise SystemExit("--stage test needs model.chosen, a variant chosen on development")
        return [chosen]
    return list(grid)


def replicates_of(cfg: dict) -> list:
    """train.seeds: distinct replicate indices (0, 1, 2, ...), an odd number of them."""
    seeds = cfg["train"].get("seeds")
    ok = (
        isinstance(seeds, list)
        and len(seeds) % 2 == 1
        and all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in seeds)
        and len(set(seeds)) == len(seeds)
    )
    if not ok:
        raise SystemExit(
            f"train.seeds must list distinct replicate indices, an odd number of them: {seeds}"
        )
    return sorted(seeds)


def clock_time(text: str) -> str:
    """HH:MM, 00:00 to 23:59 (argument of --until)."""
    if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", text):
        raise argparse.ArgumentTypeError(f"expected HH:MM, got {text!r}")
    return text


def deadline(start: datetime, hhmm: str) -> datetime:
    """The first time hhmm after start: the same day, or the next one."""
    h, m = (int(v) for v in clock_time(hhmm).split(":"))
    d = start.replace(hour=h, minute=m, second=0, microsecond=0)
    return d if d > start else d + timedelta(days=1)


def _now() -> datetime:
    return datetime.now()


def peak_memory_mb() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return round(r / 2**20) if sys.platform == "darwin" else round(r / 2**10)


def result_path(text: str, stage: str) -> Path:
    """cnn_oracle_<hash>.json, or cnn_oracle_<hash>_test.json at the test stage.

    The test result has its own name so that a later development run with the same
    config can never overwrite it.
    """
    h = hashlib.sha1(text.encode()).hexdigest()[:8]
    return RESULTS / f"cnn_oracle_{h}{'_test' if stage == 'test' else ''}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Small CNN trained on fakes (oracle)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "cnn_oracle.yaml")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument(
        "--until",
        type=clock_time,
        help="HH:MM: once this time has passed, stop cleanly before the next network or "
        "between two epochs, without writing a result; the same command resumes",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="build everything, check it against the logistic result and stop: "
        "no network trained, nothing written (development only)",
    )
    parser.add_argument(
        "--networks",
        type=Path,
        help="folder of trained test networks to read instead of training them, "
        "e.g. published_results/cnn_models (test only)",
    )
    args = parser.parse_args(argv)
    if args.networks is not None and args.stage != "test":
        raise SystemExit("--networks reads test networks: use it with --stage test")
    if args.networks is not None and not args.networks.is_dir():
        raise SystemExit(f"--networks: {args.networks} is not a folder")
    if args.check_only and args.stage == "test":
        raise SystemExit("--check-only is for the development stage: the test run checks the same")
    text = args.config.read_text()
    cfg = yaml.safe_load(text)
    if args.stage == "test" and not cfg.get("freeze_commit"):
        raise SystemExit("--stage test needs freeze_commit in the config (methods freeze)")
    variants = variants_of(cfg, args.stage)
    replicates = replicates_of(cfg)
    out = result_path(text, args.stage)
    if args.stage == "test" and out.exists():
        raise SystemExit(f"{out.name} exists: the test stage runs once")
    if args.stage == "test":
        check_freeze_commit(cfg["freeze_commit"])
    reference = load_reference(cfg, args.stage)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:6.0f} s] {msg}", flush=True)

    result = {
        "experiment": "cnn_oracle",
        "stage": args.stage,
        "git": None,
        "config": cfg,
        "software": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "device": cfg["train"]["device"],
            "threads": cfg["train"]["threads"],
        },
    }
    limit = None if args.until is None else deadline(_now(), args.until)
    if args.networks is None:
        store = ModelStore(RESULTS / "cnn_models", args.stage, cfg)
    else:
        store = ModelStore(args.networks, args.stage, cfg, read_only=True)
    try:
        run = run_all(
            cfg,
            args.stage,
            variants,
            log,
            reference,
            replicates=replicates,
            store=store,
            stop=None if limit is None else (lambda: _now() >= limit),
            check_only=args.check_only,
        )
    except Paused:
        print(PAUSE_MESSAGE, flush=True)
        return PAUSED
    if args.check_only:
        c = run["check_only"]
        log(
            f"check only: {c['saved']} of {c['networks']} networks saved; "
            "no network trained, nothing written"
        )
        log(f"peak memory {peak_memory_mb()} MB")
        return 0
    result.update(run)
    result["consistency"]["reference"] = cfg["supervised_reference"][args.stage]
    result["seconds"] = round(time.time() - start)
    result["git"] = git_state()
    out.parent.mkdir(exist_ok=True)
    with out.open("x" if args.stage == "test" else "w") as f:
        f.write(json.dumps(_round(result, 5), indent=1))
    print(f"written to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
