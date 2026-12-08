"""Every number of the report text, with its 95 % interval, in one file.

No data is read: only the result files of the experiments, found by the hash of their
frozen config (like the table and figure scripts). If only the comments of a config
changed since its run, the result file whose stored config has the same content is used.
- Noise of originals that the 3x3 model misses (noise_sources): share rho of the predicted
  flip noise that is reproducible between reads, with its bootstrap interval over
  templates and the range of 200 draws from the 3x3 model; split of the noise into
  template, print and capture; rho by reliability class; image effect (sd of the flip rate
  of an image beyond the binomial noise, over the binomial sd); on Scantrust also without
  the black frame of the templates, from the pattern only (noise_sources_no_frame).
- Flip models with a larger context (flip_models): held-out log-loss of each model, its
  gain over the 3x3 table and the reproducible part left, with bootstrap intervals over
  templates, on each test set.
- Transfer of a threshold set on originals (threshold_transfer): realized P_miss of the fixed
  threshold for each (reference, target) pair, with its Clopper-Pearson interval; then,
  per change, the realized P_miss after recalibration on K target originals over all
  draws of all pairs (mean, 10 % and 90 % quantiles, share inside the Beta band).
- Originals of another session judged by a detector of session 0 (session_change): share
  of target originals rejected, with its Clopper-Pearson interval.
- Transfer with fakes (threshold_transfer_fakes, test stage): P_miss and P_fa of the fixed threshold
  with their intervals, AUC, and the recalibrated rates.
- Seeds: experiment, stage, commit and seed of every result file found.

Clopper-Pearson intervals need one image per template. They are not computed for
batch_cdp targets, where a rate is a mean over templates of 50 images each and the result
file keeps no rate per template: those rows say so.

Usage:
    python -m experiments.report_numbers
    python -m experiments.report_numbers --results results other/results/dir
Writes report/numbers.md. Run again after any result changes: the file is never edited
by hand.
"""

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
import yaml

from cdpbpc.calibrate import p_miss_band
from cdpbpc.metrics import clopper_pearson
from cdpbpc.scores import CLASS_EDGES_8

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
ALPHA = "0.05"
TRANSFER_SCORES = ("hamming", "masked_hamming")
SESSION_SCORES = ("logistic", "masked_hamming", "hamming")
FAKES_SCORES = ("hamming", "centered_z", "pll", "masked_hamming", "binned_mahalanobis")
RECAL_K = "100"
BAND_LEVEL = 0.90
CHANGES = {
    "none": "none (same file, other templates)",
    "pages": "other pages",
    "scan": "other scan",
    "capture": "other capture",
    "print_run": "other print run",
    "session": "other session",
    "printer": "other printer",
    "phone": "other phone",
    "scantrust_same": "Scantrust, same session (unique_cdp)",
    "scantrust_sheets": "Scantrust, other group of sheets (batch_cdp)",
    "scantrust_session": "Scantrust, other session",
}
NO_CI = "no CI (rate per template)"
FLIP_MODELS = {
    "constant": "constant rate",
    "table_9bits": "3x3 table (BPC codebook)",
    "table_13bits": "13-cell table with back-off",
    "table_21bits": "21-cell table with back-off",
    "table_25bits": "5x5 table with back-off",
    "logistic_ring": "logistic regression on the ring",
    "trees_5x5": "boosted trees, 5x5 window",
    "trees_7x7": "boosted trees, 7x7 window",
    "ceiling": "per-position ceiling",
}
FLIP_TESTS = (
    ("indigo", "test", "Indigo HPI55 session 1, held-out templates"),
    ("indigo", "HPI55_session0", "Indigo HPI55 session 0, models of session 1"),
    ("indigo", "HPI55_session2", "Indigo HPI55 session 2, models of session 1"),
    ("indigo", "HPI76_session1", "Indigo HPI76 session 1, models of HPI55"),
    ("scantrust", "test_unique", "Scantrust, same session (unique_cdp), held-out templates"),
    ("scantrust", "test_batch", "Scantrust, other session (batch_cdp)"),
)


# ----------------------------------------------------------------------------- inputs


def config_hash(name: str) -> str | None:
    """First 8 characters of the hash of a config file, as in the result file names."""
    path = CONFIGS / f"{name}.yaml"
    if not path.is_file():
        return None
    return hashlib.sha1(path.read_text().encode()).hexdigest()[:8]


def result_file(name: str, dirs: list[Path], test: bool = False) -> Path | None:
    """Result file of the frozen config of an experiment, first found in dirs, or None.

    First by the hash of the config text. Failing that, a result file of the same
    experiment whose stored config has the same content: only comments changed.
    """
    h = config_hash(name)
    if h is None:
        return None
    suffix = "_test.json" if test else ".json"
    for d in dirs:
        if (d / f"{name}_{h}{suffix}").is_file():
            return d / f"{name}_{h}{suffix}"
    config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    pattern = re.compile(rf"{re.escape(name)}_[0-9a-f]{{8}}{re.escape(suffix)}")
    for d in dirs:
        for f in sorted(d.glob(f"{name}_*{suffix}")):
            if pattern.fullmatch(f.name) and json.loads(f.read_text()).get("config") == config:
                return f
    return None


def load(path: Path, experiment: str, stage: str | None = None) -> dict:
    """Read a result file and check which experiment (and stage) wrote it."""
    res = json.loads(path.read_text())
    if res.get("experiment") != experiment:
        raise SystemExit(f"{path} is not a result of {experiment}")
    if stage is not None and res.get("stage") != stage:
        raise SystemExit(f"{path} is not a {stage}-stage result")
    return res


def count(rate: float, n: int) -> int:
    """Number of images behind a rate written with 5 decimals; fails if it is not whole."""
    k = round(rate * n)
    if abs(rate * n - k) > 0.05:
        raise ValueError(f"rate {rate} of {n} images is not a whole number of images")
    return k


# ----------------------------------------------------------------------------- formatting


def pct(x: float) -> str:
    """A rate in percent: one decimal, two below 1 %."""
    v = 100 * x
    return f"{v:.2f}" if 0 < v < 1 else f"{v:.1f}"


def pct_ci(x: float, ci) -> str:
    """'94.5 [93.0, 95.8]' in percent, or the rate alone when there is no interval."""
    return pct(x) if ci is None else f"{pct(x)} [{pct(ci[0])}, {pct(ci[1])}]"


def num_ci(x: float | None, ci, digits: int = 3) -> str:
    """'0.248 [0.247, 0.250]', the value alone without an interval, '-' without a value."""
    if x is None:
        return "-"
    if ci is None:
        return f"{x:.{digits}f}"
    return f"{x:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows]


# ----------------------------------------------------------------------------- noise of originals


def rho_tables(noise_sources: dict) -> list[str]:
    """rho between reads of each set, its interval and the range of draws from the BPC."""
    rows, bounds = [], []
    for name, w in noise_sources["indigo"]["within"].items():
        null = w["null_rho"]
        rows.append(
            [
                f"Indigo, {name}",
                f"{w['n_templates']} x {w['n_reads']}",
                num_ci(w["rho"], w["rho_ci"]),
                f"{null['q025']:.4f} to {null['q975']:.4f}",
            ]
        )
        if name.startswith("prints_"):
            bounds += [null["q025"], null["q975"]]
    batch = noise_sources["scantrust"]["batch"]
    size = f"{batch['n_templates']} x {batch['n_reads']}"
    for key, label in (
        ("rho", "between prints"),
        ("rho_within_sheet", "same sheet"),
        ("rho_between_sheets", "other sheets"),
    ):
        r = batch[key]
        rows.append(
            [
                f"Scantrust batch_cdp, {label}",
                size,
                num_ci(r["value"], r["ci"]),
                f"{r['null']['q025']:.4f} to {r['null']['q975']:.4f}",
            ]
        )
    bounds += [batch["rho"]["null"]["q025"], batch["rho"]["null"]["q975"]]
    header = ["set", "templates x reads", "rho [95 % CI]", "null: 2.5 to 97.5 % of 200 draws"]
    return md_table(header, rows) + [
        "",
        (
            "Sets of prints (Indigo prints_*, Scantrust batch_cdp between prints): "
            f"largest absolute bound of the null range: {max(abs(b) for b in bounds):.5f}."
        ),
    ]


def split_table(noise_sources: dict) -> list[str]:
    """Split of the predicted flip noise into template, print and capture, in %."""
    rows = []
    for name, d in noise_sources["indigo"]["decomposition"].items():
        rows.append(
            [name] + [pct_ci(d[p]["value"], d[p]["ci"]) for p in ("template", "print", "capture")]
        )
    return md_table(["split", "template", "print", "capture"], rows)


def class_table(noise_sources: dict) -> list[str]:
    """rho between prints by reliability class of the 3x3 pattern (P_b of the codebook)."""
    sets = {k: w for k, w in noise_sources["indigo"]["within"].items() if k.startswith("prints_")}
    sets["Scantrust batch_cdp"] = noise_sources["scantrust"]["batch"]
    rows = []
    for i, (lo, hi) in enumerate(itertools.pairwise(CLASS_EDGES_8)):
        cells = [f"{lo:.2f} to {hi:.2f}"]
        for w in sets.values():
            v, ci = w["rho_by_class"][i], w["rho_by_class_ci"][i]
            cells.append(num_ci(v, ci))
        rows.append(cells)
    return md_table(["P_b class"] + list(sets), rows)


def _ratio(f: dict) -> str:
    return num_ci(f["sd_image_over_binomial"], f["sd_image_over_binomial_ci"], 1)


def image_table(noise_sources: dict, noframe: dict | None = None) -> list[str]:
    """Image effect: sd of the flip rate of an image beyond the binomial, over the binomial.

    noframe: result of noise_sources_no_frame; its Scantrust rows (pattern only) follow each
    row with the frame.
    """
    rows = []
    files = noise_sources["indigo"]["files"]
    for label, prefix in (("Indigo scans", "variability_"), ("Indigo phone captures", "mobile_")):
        group = [f for k, f in files.items() if k.startswith(prefix)]
        if not group:
            continue
        lo = min(group, key=lambda f: f["sd_image_over_binomial"])
        hi = max(group, key=lambda f: f["sd_image_over_binomial"])
        rows.append([label, str(len(group)), f"{_ratio(lo)} to {_ratio(hi)}"])
    out = md_table(["files", "n files", "lowest [95 % CI] to highest [95 % CI]"], rows) + [""]
    rows = []
    for label, key in (
        ("Scantrust batch_cdp", "batch"),
        ("Scantrust unique_cdp (templates of the pool)", "unique_pool"),
    ):
        readings = [(label, noise_sources["scantrust"][key])]
        if noframe is not None:
            readings.append((f"{label}, pattern only (no frame)", noframe["scantrust"][key]))
        for name, d in readings:
            r, t = d["image_sd_image_over_binomial"], d["image_sd_total_over_binomial"]
            rows.append(
                [
                    name,
                    num_ci(r["value"], r["ci"], 2),
                    f"{r['null']['q025']:.2f} to {r['null']['q975']:.2f}",
                    num_ci(t["value"], t["ci"], 2),
                ]
            )
    header = ["set", "image / binomial [95 % CI]", "null: 2.5 to 97.5 %", "total / binomial"]
    return out + md_table(header, rows)


# ----------------------------------------------------------------------------- flip models


def flip_model_tables(flip_models: dict) -> list[str]:
    """Per test set: held-out log-loss, gain over the 3x3 table, reproducible part left."""
    out = []
    known = {(ds, key) for ds, key, _ in FLIP_TESTS}
    tests = list(FLIP_TESTS)
    for ds in ("indigo", "scantrust"):
        for key in flip_models.get(ds, {}).get("tests", {}):
            if (ds, key) not in known:
                tests.append((ds, key, f"{ds}, {key}"))
    for ds, key, title in tests:
        t = flip_models.get(ds, {}).get("tests", {}).get(key)
        if t is None:
            continue
        out += [f"### {title} ({t['n_templates']} x {t['n_reads']})", ""]
        models = [m for m in FLIP_MODELS if m in t]
        models += [m for m, v in t.items() if m not in FLIP_MODELS and isinstance(v, dict)]
        rows = []
        for m in models:
            r = t[m]
            gain = r["gain_vs_3x3"]
            rows.append(
                [
                    FLIP_MODELS.get(m, m),
                    num_ci(r["logloss"], r.get("logloss_ci"), 4),
                    pct_ci(gain, r.get("gain_vs_3x3_ci")),
                    num_ci(r.get("rho_left"), r.get("rho_left_ci")),
                ]
            )
        header = [
            "model",
            "log-loss (nats) [95 % CI]",
            "gain over the 3x3 table, % [95 % CI]",
            "reproducible part left, rho [95 % CI]",
        ]
        out += md_table(header, rows) + [""]
    return out


# ----------------------------------------------------------------------------- transfer


def pair_row(pair: dict, score: str, alpha: str = ALPHA) -> dict:
    """Realized P_miss of one pair and its Clopper-Pearson interval (None on batch_cdp)."""
    rate = pair["fixed"][score][alpha]
    n = pair["n_target"]
    if "n_templates" in pair:  # batch_cdp target: rate per template
        return {"rate": rate, "n": n, "ci": None}
    return {"rate": rate, "n": n, "ci": clopper_pearson(count(rate, n), n)}


def transfer_pairs(threshold_transfer: dict) -> list[str]:
    """One table per change: every pair, P_miss of the fixed threshold with its interval."""
    out = []
    for change, title in CHANGES.items():
        if change not in threshold_transfer["changes"]:
            continue
        out += [f"### {title}", ""]
        rows = []
        for p in threshold_transfer["changes"][change]["pairs"]:
            cells = [p["group"], p["ref"], p["target"], str(p["n_target"])]
            for s in TRANSFER_SCORES:
                r = pair_row(p, s)
                cells.append(
                    pct_ci(r["rate"], r["ci"]) if r["ci"] else f"{pct(r['rate'])}, {NO_CI}"
                )
            rows.append(cells)
        header = ["group", "reference", "target", "n judged"] + [f"`{s}`" for s in TRANSFER_SCORES]
        out += md_table(header, rows) + [""]
    return out


def group_summary(threshold_transfer: dict) -> list[str]:
    """Per change and group: range of P_miss over pairs and the widest interval bounds."""
    rows = []
    for change, title in CHANGES.items():
        if change not in threshold_transfer["changes"]:
            continue
        groups: dict[str, list] = {}
        for p in threshold_transfer["changes"][change]["pairs"]:
            groups.setdefault(p["group"], []).append(p)
        for g, pairs in groups.items():
            cells = [title, g, str(len(pairs))]
            for s in TRANSFER_SCORES:
                r = [pair_row(p, s) for p in pairs]
                rates = [x["rate"] for x in r]
                span = f"{pct(min(rates))} to {pct(max(rates))}"
                if r[0]["ci"] is None:
                    cells.append(f"{span}, {NO_CI}")
                else:
                    lo, hi = min(x["ci"][0] for x in r), max(x["ci"][1] for x in r)
                    cells.append(f"{span} (CI from {pct(lo)} to {pct(hi)})")
            rows.append(cells)
    header = ["change", "group", "pairs"] + [f"`{s}`" for s in TRANSFER_SCORES]
    return md_table(header, rows)


def recal_summary(pairs: list[dict], score: str, K: str, alpha: str = ALPHA) -> dict | None:
    """Realized P_miss after recalibration on K originals, over all draws of all pairs."""
    entries = [p["recal"][score][alpha][K] for p in pairs if K in p["recal"][score][alpha]]
    if not entries:  # no pair has more than K target originals
        return None
    draws = [e["p_miss"] for e in entries]
    v = np.concatenate([np.asarray(d, dtype=np.float64) for d in draws])
    lo, hi = p_miss_band(int(K), float(alpha), BAND_LEVEL)
    per = {e.get("templates_per_draw") for e in entries}
    return {
        "n_pairs": len(draws),
        "n_draws": len(v),
        "mean": float(v.mean()),
        "q10": float(np.quantile(v, 0.1)),
        "q90": float(np.quantile(v, 0.9)),
        "band": (lo, hi),
        "share_in_band": float(np.mean((v >= lo) & (v <= hi))),
        "templates_per_draw": per.pop() if len(per) == 1 else None,
    }


def recal_table(threshold_transfer: dict, K: str = RECAL_K) -> list[str]:
    rows = []
    for change, title in CHANGES.items():
        if change not in threshold_transfer["changes"]:
            continue
        pairs = threshold_transfer["changes"][change]["pairs"]
        # a change that mixes batch_cdp and image targets is split by group
        subsets = {title: pairs}
        if len({"n_templates" in p for p in pairs}) > 1:
            subsets = {}
            for p in pairs:
                subsets.setdefault(f"{title}, {p['group']}", []).append(p)
        for label, subset in subsets.items():
            rows += _recal_rows(label, subset, K)
    header = [
        "change",
        "score",
        "pairs",
        "draws",
        "mean",
        "q10 to q90",
        "Beta band 90 %",
        "% of draws in band",
    ]
    return md_table(header, rows)


def _recal_rows(label: str, pairs: list[dict], K: str) -> list[list[str]]:
    rows = []
    for s in TRANSFER_SCORES:
        r = recal_summary(pairs, s, K)
        if r is None:
            continue
        band = f"[{pct(r['band'][0])}, {pct(r['band'][1])}]"
        if r["templates_per_draw"] is not None:  # batch_cdp: K images = few templates
            band += f", not valid ({r['templates_per_draw']} templates)"
        rows.append(
            [
                label,
                f"`{s}`",
                str(r["n_pairs"]),
                str(r["n_draws"]),
                pct(r["mean"]),
                f"{pct(r['q10'])} to {pct(r['q90'])}",
                band,
                pct(r["share_in_band"]),
            ]
        )
    return rows


# ----------------------------------------------------------------------------- session


def session_cell(target: dict, score: str, alpha: str = ALPHA) -> str:
    """Share rejected with its interval, checked against Clopper-Pearson on n judged."""
    r = target["rejected"][score][alpha]
    n = target["n_judged"]
    ci = clopper_pearson(count(r["share"], n), n)
    if not np.allclose(ci, r["ci"], atol=1e-4):
        raise ValueError(f"{target['target']}, {score}: interval {r['ci']} is not {ci}")
    return pct_ci(r["share"], r["ci"])


def session_tables(session_change: dict) -> list[str]:
    out = []
    refs = dict(session_change["indigo"])
    refs["scantrust"] = session_change["scantrust"]
    for name, ref in refs.items():
        out += [f"### {name} (reference `{ref['reference']}`)", ""]
        rows = [
            [t["change"], t["target"], str(t["n_judged"])]
            + [session_cell(t, s) for s in SESSION_SCORES]
            for t in ref["targets"]
        ]
        header = ["change", "target", "n judged"] + [f"`{s}`" for s in SESSION_SCORES]
        out += md_table(header, rows) + [""]
    pred = session_change.get("prediction")
    if pred:
        out += [f"Prediction: {pred['rule']} Holds: {pred['holds']}.", ""]
    return out


# ----------------------------------------------------------------------------- with fakes


def fakes_tables(fk: dict) -> list[str]:
    out = []
    for part in ("session", "phone"):
        for cond, res in fk.get(part, {}).items():
            out += [f"### {part}: {cond} ({res['n_originals']} originals judged)", ""]
            rows = []
            for fake, scores in res["fakes"].items():
                for s in FAKES_SCORES:
                    for a in sorted(k for k in scores[s] if k.startswith("alpha_")):
                        r = scores[s][a]
                        fx = r["fixed"]
                        rc = r["recal"].get(RECAL_K)
                        recal = (
                            f"{pct(rc['p_miss']['mean'])} ({pct(rc['p_miss']['q10'])} to "
                            f"{pct(rc['p_miss']['q90'])}) / {pct(rc['p_fa']['mean'])} "
                            f"({pct(rc['p_fa']['q10'])} to {pct(rc['p_fa']['q90'])})"
                            if rc
                            else "-"
                        )
                        rows.append(
                            [
                                fake,
                                f"`{s}`",
                                a.removeprefix("alpha_"),
                                pct_ci(fx["p_miss"], fx["p_miss_ci"]),
                                pct_ci(fx["p_fa"], fx["p_fa_ci"]),
                                f"{scores[s]['auc']:.3f}",
                                recal,
                            ]
                        )
            header = [
                "fakes",
                "score",
                "target P_miss",
                "P_miss fixed",
                "P_fa fixed",
                "AUC",
                f"K = {RECAL_K}: P_miss / P_fa, mean (q10 to q90)",
            ]
            out += md_table(header, rows) + [""]
    return out


# ----------------------------------------------------------------------------- seeds


def seed_rows(dirs: list[Path]) -> list[list[str]]:
    """Experiment, stage, commit and seed of every result file in dirs."""
    rows = []
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            res = json.loads(f.read_text())
            seed = res.get("config", {}).get("seed")
            rows.append(
                [
                    f.name,
                    str(res.get("experiment", "-")),
                    str(res.get("stage", "-")),
                    str(res.get("git", "-"))[:7],
                    "MISSING" if seed is None else str(seed),
                ]
            )
    return rows


# ----------------------------------------------------------------------------- report


def build(dirs: list[Path]) -> str:
    lines = [
        "# Numbers of the report with their 95 % intervals",
        "",
        (
            "Written by `python -m experiments.report_numbers` from the result files below; do "
            "not edit by hand. Rates in %. Intervals 95 %: bootstrap over templates for the noise "
            "and flip-model numbers, Clopper-Pearson for rates of images. Target P_miss 5 % "
            "unless stated."
        ),
        "",
    ]
    sources = {
        "noise_sources": ("noise_sources", None, False),
        "noise_sources_no_frame": ("noise_sources_no_frame", None, False),
        "flip_models": ("flip_models", None, False),
        "threshold_transfer": ("threshold_transfer", None, False),
        "session_change": ("session_change", None, False),
        "threshold_transfer_fakes": ("threshold_transfer_fakes", "test", True),
    }
    res, used = {}, []
    for name, (experiment, stage, test) in sources.items():
        path = result_file(name, dirs, test)
        if path is None:
            used.append([name, "NOT FOUND, section skipped", "-"])
            continue
        res[name] = load(path, experiment, stage)
        note = "" if f"_{config_hash(name)}" in path.name else " (same config, comments changed)"
        used.append([name, path.name + note, str(res[name].get("git", "-"))[:7]])
    lines += ["## Inputs", ""] + md_table(["experiment", "file", "commit"], used) + [""]

    if "noise_sources" in res:
        lines += [
            "## Noise of originals that the 3x3 model misses",
            "",
            (
                "rho: share of the flip noise predicted by the 3x3 model (BPC) that is "
                "reproducible between two reads of the same template (prints, scans or "
                "captures). Null: 200 draws from the 3x3 model on the same templates."
            ),
            "",
        ]
        lines += rho_tables(res["noise_sources"]) + [""]
        lines += ["### Split of the noise (%)", ""] + split_table(res["noise_sources"]) + [""]
        lines += ["### rho between prints by reliability class", ""]
        lines += class_table(res["noise_sources"]) + [""]
        lines += [
            "### Image effect",
            "",
            (
                "Standard deviation of the flip rate of an image beyond the binomial noise, "
                "over the binomial standard deviation, per file. Scantrust templates have a "
                'black frame two symbols wide: "pattern only" leaves out the 196 frame '
                "symbols of the 2500 counted."
            ),
            "",
        ]
        lines += image_table(res["noise_sources"], res.get("noise_sources_no_frame")) + [""]
    if "flip_models" in res:
        lines += [
            "## Flip models with a larger context",
            "",
            (
                "Log-loss per symbol read on templates never used for fitting; gain and "
                "reproducible part left are relative to the 3x3 table of the same test set."
            ),
            "",
        ]
        lines += flip_model_tables(res["flip_models"])

    if "threshold_transfer" in res:
        lines += [
            "## A threshold set on originals, applied to another condition",
            "",
            (
                "Realized P_miss of the fixed threshold. Per group, the range over pairs and the "
                "lowest and highest bounds of their intervals."
            ),
            "",
        ]
        lines += group_summary(res["threshold_transfer"]) + [""]
        lines += [
            f"### After recalibration on K = {RECAL_K} originals of the target",
            "",
            (
                "Over all draws of all pairs of a change. On batch_cdp the threshold is redone on "
                "whole templates, so the Beta band of K images does not apply."
            ),
            "",
        ]
        lines += recal_table(res["threshold_transfer"]) + [""]
        lines += ["## Every pair", ""] + transfer_pairs(res["threshold_transfer"])
    if "session_change" in res:
        lines += [
            "## Originals of another session judged by a detector of session 0",
            "",
            "Share of target originals rejected (threshold on session-0 originals).",
            "",
        ]
        lines += session_tables(res["session_change"])
    if "threshold_transfer_fakes" in res:
        lines += [
            "## Transfer with fakes (test stage)",
            "",
            (
                "Fixed threshold: realized P_miss and P_fa with their intervals. Recalibrated: "
                "mean and 10 % to 90 % quantiles over the draws."
            ),
            "",
        ]
        lines += fakes_tables(res["threshold_transfer_fakes"])
    lines += [
        "## Seeds of every result file",
        "",
        (
            "MISSING means the config has no seed: fine only for a script that draws nothing "
            "at random."
        ),
        "",
    ]
    lines += md_table(["file", "experiment", "stage", "commit", "seed"], seed_rows(dirs)) + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, nargs="+", default=[ROOT / "results"])
    ap.add_argument("--out", type=Path, default=ROOT / "report" / "numbers.md")
    args = ap.parse_args(argv)
    text = build(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}")
    if "NOT FOUND" in text:
        print("some result files were not found: see the Inputs section")
    if "| MISSING |" in text:
        print("some result files have no seed: see the Seeds section")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
