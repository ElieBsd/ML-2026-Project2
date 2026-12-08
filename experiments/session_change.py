"""Session or fake? A detector fixed in one session, applied to originals of another.

Fakes were printed at another time than the originals. What separates them can be the
counterfeit, or only the change of print session. Here a detector is fixed in a
reference condition and applied to ORIGINALS of other conditions; every rejection is a
genuine print taken for a fake.

The detector, all from the reference condition:
- codebook P_b on block E, mean and covariance of binned_mahalanobis on block M;
- conformal threshold at each target P_miss alpha on the originals of block S, for the
  five fake-free scores (hamming, centered_z, pll, masked_hamming, binned_mahalanobis);
- ORACLE: logistic regression on the 8 per-class deviations binned_z, trained on the
  development originals and fakes of the reference (Indigo templates 1..288, batch_cdp
  group 0), C chosen by cross-validation grouped by template; its threshold is the
  conformal threshold of its scores on block S, like the others. Next to the chosen C,
  the rejection with every C of the grid (sensitivity only, nothing is chosen on it).

Blocks.
- Indigo: training = reference templates 1..288; among the others, E and M drawn with
  the seed, then S = a share of the rest and the remainder held out. A target image is
  judged only if its template is in no block used by the detector (training, E, M, S).
  The reference file itself is one target: the held-out templates, the same-condition
  control.
- Scantrust: reference = batch_cdp, training = group 0 (originals and its three attacks),
  E = the first copy of each template of group 1 on each of its 5 sheets, M = group 2,
  S = groups 3 and 4; target = the unique_cdp originals of templates 1..3500 (another
  session; none of them is a batch_cdp template).

Measures for each target: share of originals rejected (Clopper-Pearson interval, one
image per template in every target); AUC of a "reference session against target
session" logistic regression on the same 8 features, cross-validated with folds grouped
by template (reference: the originals of S; target: the judged originals); per-class
flip rate of the target minus that of the reference (S), next to the per-class shift
"fakes minus originals" of the reference training templates.

Only originals are judged. The only fakes read are development fakes (Indigo templates
1..288, batch_cdp group 0), checked after loading. There is no test stage.

Usage:
    python -m experiments.session_change --config configs/session_change.yaml
Writes results/session_change_<config hash>.json.
"""

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cdpbpc.baselines.supervised import fit_logistic, grouped_folds, logistic_score
from cdpbpc.calibrate import conformal_threshold
from cdpbpc.codebook import estimate
from cdpbpc.counts import indigo_counts, scantrust_counts
from cdpbpc.io import INDIGO_DEV_MAX_ID, SCANTRUST_DEV_GROUP
from cdpbpc.metrics import auc, clopper_pearson
from cdpbpc.scores import CLASS_EDGES_8, binned_z, fit_binned_mahalanobis, reliability_class
from cdpbpc.splits import UNIQUE_POOL, batch_e_print_ids, batch_group_ids, check_disjoint
from experiments.sanity_checks import _round, git_state
from experiments.threshold_transfer import SCORES, all_scores
from experiments.two_pass_prediction import _ints, _is, _used, check_scantrust_fakes

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STAGE = "dev"  # originals may be read at any stage; the loaders cut every fake of a test template


# ----------------------------------------------------------------------------- data


@dataclass
class Images:
    """Counts of images. ids: (N,) template of each image; D, L: (N, 512)."""

    ids: np.ndarray
    D: np.ndarray
    L: np.ndarray

    def __post_init__(self):
        self.ids, self.D, self.L = np.asarray(self.ids), np.asarray(self.D), np.asarray(self.L)

    def take(self, mask) -> "Images":
        return Images(self.ids[mask], self.D[mask], self.L[mask])

    def of(self, template_ids) -> "Images":
        return self.take(np.isin(self.ids, template_ids))

    def __len__(self) -> int:
        return len(self.ids)


def check_dev_fakes(fakes: list) -> None:
    """Refuse any Indigo fake of a test template (> 288)."""
    if any((f.ids > INDIGO_DEV_MAX_ID).any() for f in fakes):
        raise RuntimeError("a fake of a test template was read")


def load_indigo(pack: Path, name: str, cls: str) -> Images:
    c = indigo_counts(pack / f"{name}.npz", stage=STAGE)
    if c.meta["class"] != cls:
        raise ValueError(f"{name}: expected {cls}, found {c.meta['class']}")
    return Images(c.ids, c.D, c.L)


# ----------------------------------------------------------------------------- profiles


def class_rates(D, L, codebook, edges=CLASS_EDGES_8) -> np.ndarray:
    """Flip rate of each image in each reliability class of the codebook: (N, n classes).

    Sum of D over the patterns of the class divided by the sum of L; NaN when the image
    has no symbol of that class.
    """
    onehot = reliability_class(np.asarray(codebook), edges)[:, None] == np.arange(len(edges) - 1)
    d = np.asarray(D, dtype=np.float64) @ onehot
    n = np.asarray(L, dtype=np.float64) @ onehot
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, d / n, np.nan)


def profile(D, L, codebook) -> np.ndarray:
    """Mean over images of class_rates, images without a symbol of a class left out."""
    r = class_rates(D, L, codebook)
    out = np.full(r.shape[1], np.nan)
    has = ~np.isnan(r).all(axis=0)
    out[has] = np.nanmean(r[:, has], axis=0)
    return out


# ----------------------------------------------------------------------------- detector


def reference_blocks(ids, sizes: dict, s_share: float, seed: int) -> dict:
    """Indigo blocks of a reference file: training (templates <= 288), E, M, S, held out.

    E and M are drawn with the seed among the other templates of the file, then S takes
    round(s_share x the rest) and the remainder is held out (judged in the same file).
    """
    ids = np.unique(np.asarray(ids))
    train = ids[ids <= INDIGO_DEV_MAX_ID]
    pool = np.random.default_rng(seed).permutation(ids[ids > INDIGO_DEV_MAX_ID])
    nE, nM = sizes["E"], sizes["M"]
    nS = round((len(pool) - nE - nM) * s_share)
    if nS < 1 or len(pool) - nE - nM - nS < 1:
        raise ValueError(f"{len(pool)} templates > {INDIGO_DEV_MAX_ID} cannot hold E, M, S")
    blocks = {
        "train": train,
        "E": np.sort(pool[:nE]),
        "M": np.sort(pool[nE : nE + nM]),
        "S": np.sort(pool[nE + nM : nE + nM + nS]),
        "held": np.sort(pool[nE + nM + nS :]),
    }
    check_disjoint(blocks)
    return blocks


@dataclass
class Reference:
    """A detector fixed in the reference condition."""

    used: np.ndarray  # templates of training, E, M, S: never judged in a target
    codebook: np.ndarray
    fit: object  # binned_mahalanobis mean and covariance
    mu: float
    thresholds: dict  # score -> {alpha: threshold}, logistic included
    models: dict  # C -> fitted logistic regression
    C: float  # chosen by grouped cross-validation
    cv: dict  # C -> validation log-loss
    by_C_thresholds: dict  # C -> {alpha: threshold}
    z_S: np.ndarray  # (n_S, 8) features of the originals of S
    ids_S: np.ndarray
    profile_S: np.ndarray  # (8,)
    fake_shift: dict  # fake set -> (8,) profile of fakes minus training originals
    sizes: dict


def enrol_blocks(E: Images, M: Images, S: Images, train: Images, fakes: list, cfg: dict):
    """Detector from fixed blocks of reference originals and training fakes."""
    check_disjoint(
        {
            "E": np.unique(E.ids),
            "M": np.unique(M.ids),
            "S": np.unique(S.ids),
            "train": np.unique(train.ids),
        }
    )
    if any(not np.isin(f.ids, train.ids).all() for f in fakes):
        raise ValueError("every training fake must have its template in the training block")
    alphas, mu = cfg["alphas"], cfg["mu"]
    codebook = estimate(E.L.sum(axis=0), E.D.sum(axis=0))
    fit = fit_binned_mahalanobis(M.D, M.L, codebook)
    cal = all_scores(S.D, S.L, codebook, fit, mu)
    feats = binned_z(
        np.r_[train.D, *[f.D for f in fakes]], np.r_[train.L, *[f.L for f in fakes]], codebook
    )
    y = np.r_[np.zeros(len(train)), np.ones(sum(len(f) for f in fakes))]
    groups = np.r_[train.ids, *[f.ids for f in fakes]]
    model, C, cv = fit_logistic(feats, y, groups, cfg["Cs"], cfg["n_splits"], cfg["seed"])
    z_S = binned_z(S.D, S.L, codebook)
    models = {C: model}
    for c in cfg["Cs"]:
        if c not in models:
            models[c], _, _ = fit_logistic(feats, y, groups, [c], cfg["n_splits"], cfg["seed"])
    by_C = {
        c: {a: conformal_threshold(logistic_score(m, z_S), a) for a in alphas}
        for c, m in models.items()
    }
    thresholds = {k: {a: conformal_threshold(cal[k], a) for a in alphas} for k in SCORES}
    thresholds["logistic"] = by_C[C]
    p_train = profile(train.D, train.L, codebook)
    shift = {
        f"fakes_{i}": (profile(f.D, f.L, codebook) - p_train).tolist() for i, f in enumerate(fakes)
    }
    allf = Images(
        np.r_[*[f.ids for f in fakes]], np.r_[*[f.D for f in fakes]], np.r_[*[f.L for f in fakes]]
    )
    shift["pooled"] = (profile(allf.D, allf.L, codebook) - p_train).tolist()
    used = np.unique(np.r_[E.ids, M.ids, S.ids, train.ids])
    sizes = {
        "E": len(E),
        "M": len(M),
        "S": len(S),
        "train_originals": len(train),
        "train_fakes": [len(f) for f in fakes],
    }
    return Reference(
        used,
        codebook,
        fit,
        mu,
        thresholds,
        models,
        C,
        cv,
        by_C,
        z_S,
        S.ids,
        profile(S.D, S.L, codebook),
        shift,
        sizes,
    )


def enrol(orig: Images, fakes: list, blocks: dict, cfg: dict) -> Reference:
    """Indigo detector: blocks from reference_blocks, fakes restricted to training templates."""
    check_dev_fakes(fakes)
    fk = [f.of(blocks["train"]) for f in fakes]
    return enrol_blocks(
        orig.of(blocks["E"]),
        orig.of(blocks["M"]),
        orig.of(blocks["S"]),
        orig.of(blocks["train"]),
        fk,
        cfg,
    )


def session_auc(z_a, ids_a, z_b, ids_b, C: float, n_splits: int, seed: int) -> float:
    """Cross-validated AUC of a logistic regression telling set b from set a.

    Folds are grouped by template (ids), so the images of a template are never both in
    training and in validation. The two sets must not share a template.
    """
    if np.isin(ids_a, ids_b).any():
        raise ValueError("the two sets share templates")
    Z = np.r_[np.asarray(z_a, float), np.asarray(z_b, float)]
    y = np.r_[np.zeros(len(z_a)), np.ones(len(z_b))].astype(int)
    groups = np.r_[ids_a, ids_b]
    s = np.empty(len(y))
    for tr, va in grouped_folds(y, groups, n_splits, seed):
        m = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed),
        )
        s[va] = m.fit(Z[tr], y[tr]).decision_function(Z[va])
    return auc(s[y == 0], s[y == 1])


def _share(reject: np.ndarray) -> dict:
    k, n = int(reject.sum()), len(reject)
    return {"share": k / n, "ci": list(clopper_pearson(k, n))}


def judge(ref: Reference, tgt: Images, cfg: dict) -> dict:
    """Rejected originals of a target, session classifier and per-class shift."""
    t = tgt.take(~np.isin(tgt.ids, ref.used))
    if len(np.unique(t.ids)) != len(t):
        raise ValueError("expected one image per template in a target")
    s = all_scores(t.D, t.L, ref.codebook, ref.fit, ref.mu)
    z = binned_z(t.D, t.L, ref.codebook)
    s["logistic"] = logistic_score(ref.models[ref.C], z)
    rej = {k: {a: _share(s[k] > ref.thresholds[k][a]) for a in cfg["alphas"]} for k in s}
    by_C = {
        c: {a: (logistic_score(m, z) > ref.by_C_thresholds[c][a]).mean() for a in cfg["alphas"]}
        for c, m in ref.models.items()
    }
    return {
        "n_judged": len(t),
        "rejected": json.loads(json.dumps(_round(rej, 6))),
        "logistic_by_C": {
            str(c): {str(a): float(v) for a, v in d.items()} for c, d in by_C.items()
        },
        "session_auc": session_auc(
            ref.z_S, ref.ids_S, z, t.ids, cfg["session_classifier_C"], cfg["n_splits"], cfg["seed"]
        ),
        "profile_shift": (profile(t.D, t.L, ref.codebook) - ref.profile_S).tolist(),
    }


def describe(ref: Reference) -> dict:
    return {
        "sizes": ref.sizes,
        "C": ref.C,
        "cv_log_loss": {str(c): v for c, v in ref.cv.items()},
        "reliable_patterns": int((ref.codebook <= ref.mu).sum()),
        "profile_S": ref.profile_S.tolist(),
        "fake_shift": ref.fake_shift,
    }


# ----------------------------------------------------------------------------- Scantrust


@dataclass
class ScantrustSets:
    E: Images
    M: Images
    S: Images
    train_orig: Images
    fakes: list
    target: Images


def scantrust_sets(rows: pd.DataFrame, D, L, attacks) -> ScantrustSets:
    """Fixed blocks of the batch_cdp reference and the unique_cdp target (see the top)."""
    rows = rows.reset_index(drop=True)
    check_scantrust_fakes(rows, STAGE)
    tids, prints = _ints(rows, "template_id"), _ints(rows, "print_id")
    used = _used(rows)
    batch = _is(rows, "dataset", "batch") & used
    orig = _is(rows, "class", "original") & used
    fake = _is(rows, "class", "fake") & used

    def images(mask):
        return Images(tids[mask], D[mask], L[mask])

    def group(g):
        return np.isin(tids, batch_group_ids(g))

    dev = group(SCANTRUST_DEV_GROUP)
    if (batch & fake & ~dev).any():
        raise RuntimeError("a batch_cdp fake outside the development group was read")
    lo, hi = UNIQUE_POOL
    return ScantrustSets(
        E=images(batch & orig & group(1) & np.isin(prints, batch_e_print_ids(1))),
        M=images(batch & orig & group(2)),
        S=images(batch & orig & (group(3) | group(4))),
        train_orig=images(batch & orig & dev),
        fakes=[images(batch & fake & dev & _is(rows, "attack", a)) for a in attacks],
        target=images(_is(rows, "dataset", "unique") & orig & (tids >= lo) & (tids <= hi)),
    )


# ----------------------------------------------------------------------------- run


def judge_prediction(result: dict, pred: dict) -> dict:
    """Every target of the named changes: logistic rejects more than min_rejected."""
    a = str(pred["alpha"])
    rows = [r for r in result[pred["reference"]]["targets"] if r["change"] in pred["changes"]]
    per = {r["target"]: r["rejected"]["logistic"][a]["share"] for r in rows}
    return {
        "rule": f"{pred['reference']}, changes {pred['changes']}: the logistic regression "
        f"rejects more than {pred['min_rejected']:.0%} of the originals at alpha = {a}, every target",
        "per_target": per,
        "holds": bool(per) and all(v > pred["min_rejected"] for v in per.values()),
    }


def run(data_dir: Path, cfg: dict, log) -> dict:
    pack = data_dir / "indigo_compact"
    out = {"indigo": {}}
    for spec in cfg["indigo"]:
        orig = load_indigo(pack, spec["reference"], "original")
        fakes = [load_indigo(pack, f, "fake") for f in spec["fakes"]]
        blocks = reference_blocks(orig.ids, cfg["sizes"], cfg["S_share"], cfg["seed"])
        ref = enrol(orig, fakes, blocks, cfg)
        rows = []
        for change, files in spec["targets"].items():
            for f in files:
                res = judge(ref, load_indigo(pack, f, "original"), cfg)
                rows.append({"change": change, "target": f, **res})
                _log(log, spec["name"], change, f, res, cfg)
        out["indigo"][spec["name"]] = {
            "reference": spec["reference"],
            **describe(ref),
            "targets": rows,
        }
    if cfg.get("scantrust"):
        sc = scantrust_counts(data_dir, stage=STAGE)
        st = scantrust_sets(sc.rows, sc.D, sc.L, cfg["scantrust"]["attacks"])
        ref = enrol_blocks(st.E, st.M, st.S, st.train_orig, st.fakes, cfg)
        res = judge(ref, st.target, cfg)
        _log(log, "batch_cdp", "session", "unique_cdp 1..3500", res, cfg)
        out["scantrust"] = {
            "reference": "batch_cdp",
            **describe(ref),
            "attacks": cfg["scantrust"]["attacks"],
            "targets": [{"change": "session", "target": "unique_1_3500", **res}],
        }
    if cfg.get("prediction"):
        out["prediction"] = judge_prediction(out["indigo"], cfg["prediction"])
    return out


def _log(log, ref, change, target, res, cfg):
    a = str(cfg["alphas"][0])
    r = res["rejected"]
    log(
        f"{ref:17s} {change:13s} {target[-28:]:28s} n={res['n_judged']:4d}  rejected at {a}: "
        + " ".join(f"{k[:8]} {r[k][a]['share']:.3f}" for k in (*SCORES, "logistic"))
        + f"  session AUC {res['session_auc']:.3f}"
    )


def result_path(text: str, results: Path) -> Path:
    return results / f"session_change_{hashlib.sha1(text.encode()).hexdigest()[:8]}.json"


def main(argv: list[str] | None = None, run_fn=run, results: Path = RESULTS) -> int:
    parser = argparse.ArgumentParser(description="Originals of another session: taken for fakes?")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "session_change.yaml")
    args = parser.parse_args(argv)
    text = args.config.read_text()
    cfg = yaml.safe_load(text)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:6.0f} s] {msg}", flush=True)

    result = {"experiment": "session_change", "git": git_state(), "config": cfg}
    result.update(run_fn(ROOT / cfg["data_dir"], cfg, log))
    result["seconds"] = round(time.time() - start)
    out = result_path(text, results)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(_round(result, 5), indent=1))
    if "prediction" in result:
        print(json.dumps(result["prediction"], indent=1))
    print(f"written to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
