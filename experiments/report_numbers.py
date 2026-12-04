"""Every number of the threshold-transfer results, with its 95 % interval, in one file.

No data is read: only the result files of the transfer experiments, found by the hash of
their frozen config (like the table and figure scripts).
- Transfer of a threshold set on originals (c2a_transfer): realized P_miss of the fixed
  threshold for each (reference, target) pair, with its Clopper-Pearson interval; then,
  per change, the realized P_miss after recalibration on K target originals over all
  draws of all pairs (mean, 10 % and 90 % quantiles, share inside the Beta band).
- Originals of another session judged by a detector of session 0 (c2b_session): share
  of target originals rejected, with its Clopper-Pearson interval.
- Transfer with fakes (c2a_fakes, test stage): P_miss and P_fa of the fixed threshold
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
import json
from pathlib import Path

import numpy as np

from cdpbpc.calibrate import p_miss_band
from cdpbpc.metrics import clopper_pearson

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


# ----------------------------------------------------------------------------- inputs


def result_file(name: str, dirs: list[Path], test: bool = False) -> Path | None:
    """Result file of the frozen config of an experiment, first found in dirs, or None."""
    text = (CONFIGS / f"{name}.yaml").read_text()
    stem = f"{name}_{hashlib.sha1(text.encode()).hexdigest()[:8]}"
    fname = f"{stem}_test.json" if test else f"{stem}.json"
    for d in dirs:
        if (d / fname).is_file():
            return d / fname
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


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows]


# ----------------------------------------------------------------------------- transfer


def pair_row(pair: dict, score: str, alpha: str = ALPHA) -> dict:
    """Realized P_miss of one pair and its Clopper-Pearson interval (None on batch_cdp)."""
    rate = pair["fixed"][score][alpha]
    n = pair["n_target"]
    if "n_templates" in pair:  # batch_cdp target: rate per template
        return {"rate": rate, "n": n, "ci": None}
    return {"rate": rate, "n": n, "ci": clopper_pearson(count(rate, n), n)}


def transfer_pairs(c2a: dict) -> list[str]:
    """One table per change: every pair, P_miss of the fixed threshold with its interval."""
    out = []
    for change, title in CHANGES.items():
        if change not in c2a["changes"]:
            continue
        out += [f"### {title}", ""]
        rows = []
        for p in c2a["changes"][change]["pairs"]:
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


def group_summary(c2a: dict) -> list[str]:
    """Per change and group: range of P_miss over pairs and the widest interval bounds."""
    rows = []
    for change, title in CHANGES.items():
        if change not in c2a["changes"]:
            continue
        groups: dict[str, list] = {}
        for p in c2a["changes"][change]["pairs"]:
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


def recal_table(c2a: dict, K: str = RECAL_K) -> list[str]:
    rows = []
    for change, title in CHANGES.items():
        if change not in c2a["changes"]:
            continue
        pairs = c2a["changes"][change]["pairs"]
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


def session_tables(c2b: dict) -> list[str]:
    out = []
    refs = dict(c2b["indigo"])
    refs["scantrust"] = c2b["scantrust"]
    for name, ref in refs.items():
        out += [f"### {name} (reference `{ref['reference']}`)", ""]
        rows = [
            [t["change"], t["target"], str(t["n_judged"])]
            + [session_cell(t, s) for s in SESSION_SCORES]
            for t in ref["targets"]
        ]
        header = ["change", "target", "n judged"] + [f"`{s}`" for s in SESSION_SCORES]
        out += md_table(header, rows) + [""]
    pred = c2b.get("prediction")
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
            "not edit by hand. Rates in %. Intervals: Clopper-Pearson, 95 %. Target P_miss 5 % "
            "unless stated."
        ),
        "",
    ]
    sources = {
        "c2a": ("c2a_transfer", None, False),
        "c2b": ("c2b_session", None, False),
        "c2a_fakes": ("c2a_fakes", "test", True),
    }
    res, used = {}, []
    for name, (experiment, stage, test) in sources.items():
        path = result_file(name, dirs, test)
        if path is None:
            used.append([name, "NOT FOUND, section skipped", "-"])
            continue
        res[name] = load(path, experiment, stage)
        used.append([name, str(path.name), str(res[name].get("git", "-"))[:7]])
    lines += ["## Inputs", ""] + md_table(["experiment", "file", "commit"], used) + [""]

    if "c2a" in res:
        lines += [
            "## A threshold set on originals, applied to another condition",
            "",
            (
                "Realized P_miss of the fixed threshold. Per group, the range over pairs and the "
                "lowest and highest bounds of their intervals."
            ),
            "",
        ]
        lines += group_summary(res["c2a"]) + [""]
        lines += [
            f"### After recalibration on K = {RECAL_K} originals of the target",
            "",
            (
                "Over all draws of all pairs of a change. On batch_cdp the threshold is redone on "
                "whole templates, so the Beta band of K images does not apply."
            ),
            "",
        ]
        lines += recal_table(res["c2a"]) + [""]
        lines += ["## Every pair", ""] + transfer_pairs(res["c2a"])
    if "c2b" in res:
        lines += [
            "## Originals of another session judged by a detector of session 0",
            "",
            "Share of target originals rejected (threshold on session-0 originals).",
            "",
        ]
        lines += session_tables(res["c2b"])
    if "c2a_fakes" in res:
        lines += [
            "## Transfer with fakes (test stage)",
            "",
            (
                "Fixed threshold: realized P_miss and P_fa with their intervals. Recalibrated: "
                "mean and 10 % to 90 % quantiles over the draws."
            ),
            "",
        ]
        lines += fakes_tables(res["c2a_fakes"])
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
