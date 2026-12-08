"""Fig. 2 of the report: does a threshold set on originals hold when the condition changes?

Left: realized P_miss of the threshold set in the reference condition, one point per
pair of conditions, two scores. Right: the threshold redone on K originals of the target,
summarized over all the draws of all the pairs of a change: mean (marker) and 10 % to 90 %
quantiles (bar). These are the numbers of the recalibration table of the report numbers.

The grey band is the Beta band of a conformal threshold on n exchangeable images: the
range of the realized P_miss of a single draw. On the left n = S, and the band is drawn
over the Indigo columns only (Scantrust has another S). On the right n = K, and the band
is drawn over every column where the rate is counted in images. On batch_cdp the
threshold is redone on whole templates and the rate is per template (K = 100 images is
2 templates), so a band counted in images does not apply and is not drawn.

Scantrust "other session" holds two directions (unique_cdp detectors judged on batch_cdp
originals, and the other way round), one counted per template and one per image: they
get one column each.

No data is read: only the result file of the transfer experiment (threshold_transfer), which
uses originals only. By default it is the one of the current config.

Usage:
    python -m experiments.fig2
    python -m experiments.fig2 --transfer results/threshold_transfer_<hash>.json
Writes report/figures/fig2.pdf.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cdpbpc.calibrate import p_miss_band
from cdpbpc.plotting import TRANSFER_SCORE_COLORS, setup
from experiments.threshold_transfer import FIG_CHANGES, FIG_LABELS

ROOT = Path(__file__).resolve().parents[1]
SPLIT_LABELS = {"unique_to_batch": "to batch", "batch_to_unique": "to unique"}
Y_TICKS = [0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]


def result_path(name: str = "threshold_transfer") -> Path:
    """Result file written by the transfer experiment for its current config."""
    text = (ROOT / "configs" / f"{name}.yaml").read_text()
    return ROOT / "results" / f"{name}_{hashlib.sha1(text.encode()).hexdigest()[:8]}.json"


def load(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result.get("experiment") != "threshold_transfer":
        raise SystemExit(f"{path} is not a result of threshold_transfer")
    return result


def per_template(pairs: list[dict]) -> bool:
    """True when every pair has a batch_cdp target (rates per template)."""
    return all("n_templates" in p for p in pairs)


def columns(result: dict) -> list[dict]:
    """Columns of the figure, in the order of FIG_CHANGES.

    A change whose pairs mix targets counted per template and per image is split by
    group, one column per group.
    """
    cols = []
    for c in FIG_CHANGES:
        if c not in result["changes"]:
            continue
        pairs = result["changes"][c]["pairs"]
        subsets = {FIG_LABELS[c]: pairs}
        if len({"n_templates" in p for p in pairs}) > 1:
            subsets = {}
            for p in pairs:
                label = f"{FIG_LABELS[c]}, {SPLIT_LABELS.get(p['group'], p['group'])}"
                subsets.setdefault(label, []).append(p)
        for label, subset in subsets.items():
            cols.append(
                {
                    "label": label,
                    "pairs": subset,
                    "scantrust": c.startswith("scantrust"),
                    "per_template": per_template(subset),
                }
            )
    return cols


def fixed_values(pairs: list[dict], score: str, alpha: float) -> np.ndarray:
    """Realized P_miss of the reference threshold, one value per pair."""
    return np.array([p["fixed"][score][str(alpha)] for p in pairs])


def recal_spread(pairs: list[dict], score: str, alpha: float, K: int) -> dict | None:
    """Realized P_miss after recalibration on K originals, over all draws of all pairs.

    Pairs whose target has too few originals for K have no draw and are left out; None
    when no pair has a draw.
    """
    a, k = str(alpha), str(K)
    draws = [p["recal"][score][a][k]["p_miss"] for p in pairs if k in p["recal"][score][a]]
    if not draws:
        return None
    v = np.concatenate([np.asarray(d, dtype=np.float64) for d in draws])
    return {
        "n_pairs": len(draws),
        "n_draws": len(v),
        "mean": float(v.mean()),
        "q10": float(np.quantile(v, 0.1)),
        "q90": float(np.quantile(v, 0.9)),
    }


def band_columns(cols: list[dict], panel: str) -> list[int]:
    """Columns where the Beta band of the panel applies ("fixed" or "recal")."""
    if panel == "fixed":
        return [i for i, c in enumerate(cols) if not c["scantrust"]]
    return [i for i, c in enumerate(cols) if not c["per_template"]]


def _axes_style(ax, cols: list[dict], title: str) -> None:
    ax.set_xticks(
        range(len(cols)),
        [c["label"] for c in cols],
        fontsize=6,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    n_ind = sum(not c["scantrust"] for c in cols)
    if n_ind < len(cols):  # Indigo on the left, Scantrust on the right
        ax.axvline(n_ind - 0.5, color="0.6", lw=0.5)
        for x, txt in (((n_ind - 1) / 2, "Indigo"), ((n_ind + len(cols) - 1) / 2, "Scantrust")):
            ax.text(
                x,
                0.97,
                txt,
                ha="center",
                va="top",
                fontsize=6,
                color="0.35",
                transform=ax.get_xaxis_transform(),
            )
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_title(title)
    ax.set_xlabel("what changes between reference and target")
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ax.set_ylim(0, 1)
    ax.set_yticks(Y_TICKS, ["0", "1", "5", "10", "20", "50", "100"])


def _band(ax, idx: list[int], lo: float, hi: float) -> None:
    for i in idx:
        ax.fill_between([i - 0.5, i + 0.5], lo, hi, color="0.88", lw=0, zorder=0)


def plot_fig2(result: dict, path: Path) -> None:
    """Both panels side by side, at the width of a two-column page."""
    import matplotlib.pyplot as plt

    setup()
    cfg = result["config"]
    a, K = cfg["figure"]["alpha"], cfg["figure"]["K"]
    scores = cfg["figure"]["scores"]
    cols = columns(result)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    rng = np.random.default_rng(0)  # jitter only

    _band(left, band_columns(cols, "fixed"), *p_miss_band(cfg["sizes"]["S"], a, cfg["band_level"]))
    _band(right, band_columns(cols, "recal"), *p_miss_band(K, a, cfg["band_level"]))
    for ax in (left, right):
        ax.axhline(a, color="0.4", lw=0.6, ls="--", zorder=1)

    for j, k in enumerate(scores):
        off = (j - (len(scores) - 1) / 2) * 0.28
        marker = "o" if j == 0 else "s"
        for i, c in enumerate(cols):
            v = fixed_values(c["pairs"], k, a)
            left.scatter(
                i + off + rng.uniform(-0.08, 0.08, len(v)),
                v,
                s=6,
                color=TRANSFER_SCORE_COLORS[k],
                alpha=0.7,
                lw=0,
                marker=marker,
                label=k.replace("_", " ") if i == 0 else None,
                zorder=2,
            )
            r = recal_spread(c["pairs"], k, a, K)
            if r is None:
                continue
            right.errorbar(
                i + off,
                r["mean"],
                yerr=[[r["mean"] - r["q10"]], [r["q90"] - r["mean"]]],
                fmt=marker,
                color=TRANSFER_SCORE_COLORS[k],
                ms=3,
                lw=1,
                capsize=0,
                zorder=2,
            )

    _axes_style(left, cols, "threshold set in the reference condition")
    _axes_style(right, cols, f"redone on K = {K} target originals (all draws)")
    left.set_ylabel(f"realized P_miss (%), target {a:.0%}")
    left.legend(loc="upper left", bbox_to_anchor=(0, 0.92), frameon=False, markerscale=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fig. 2 from the transfer result file")
    parser.add_argument("--transfer", type=Path, help="threshold_transfer result")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "figures" / "fig2.pdf")
    args = parser.parse_args(argv)
    path = args.transfer or result_path()
    result = load(path)
    print(f"{path.name}: git {result['git']}")
    plot_fig2(result, args.out)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
