"""Table 1 of the report: which test against which attacker, at the operating point.

P_fa at a target P_miss of 5 %, with the threshold set on originals only (conformal
threshold) and the test blocks judged once. Each cell gives P_fa in %, then on a second
line its 95 % interval and the realized P_miss in %. Columns: Indigo phones (iPhone,
Samsung, capture 1), Indigo scanner with fakes reprinted on the printer of the originals
or on the other one (range over the two printers of the originals and the two
estimates), Scantrust batch_cdp averaging attacks (rates per template, bootstrap over
templates).

Rows:
- scores without fakes: Hamming distance, Pearson correlation, posterior
  log-likelihood, masked Hamming distance of the thesis (mu = 0.01), binned Mahalanobis;
- extensions without fakes: masks learned with a 5x5 or 3x3 context and the plain
  Hamming distance on the same positions; likelihood ratio against the averaging
  attacker (vote); minimum of the masked Hamming distance over three phone captures,
  next to one capture of the same experiment;
- oracle (trained with fakes): logistic regression, and the small CNN when its result
  exists, each trained on fakes of the same condition and on fakes of another condition.
  Same condition: the model trained on all fake types of the session (phones: on the
  phone judged). Other condition: the model trained on the other phone; on the scanner,
  the model trained on the fakes of the same template estimate reprinted on the other
  printer; on Scantrust, the model trained on another session (unique_cdp).

No data is read: only the test-stage results of the detection, oracle, vote, three-capture
and context-mask experiments, and of the CNN oracle if it was run. By default they are the
results of the frozen configs.

The CNN was trained with three seeds: its cells give the median P_fa over the seeds, the
interval and the realized P_miss of the median seed, and the range over the seeds in
brackets.

Usage:
    python -m experiments.table1
Writes report/table1.tex (a full-width table, input by report/report.tex).
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = "alpha_0.05"
PHONES = ("iPhone12Pro", "SamsungGN20U")
PRINTERS = ("HPI55", "HPI76")
ATTACKS = ("otsu+unsharp", "deep+unsharp")
COLUMNS = ("iPhone", "Samsung", "scanner_same", "scanner_other", *ATTACKS)
SOURCES = {
    "detection": "fake_free_detection",
    "oracle": "supervised_oracle",
    "likelihood_ratio": "averaging_likelihood_ratio",
    "best_of_three": "best_of_three",
    "context_mask": "context_mask",
    "cnn": "cnn_oracle",
}
OPTIONAL = ("cnn",)  # no rows for these if their result does not exist
ALL_FAKES = "all"  # row of the oracle result trained on all fake types of the session
OTHER_SESSION = "unique V_U (all attacks)"
SCORES = (
    ("hamming", "Hamming distance"),
    ("pcor", "Pearson correlation"),
    ("pll", "posterior log-likelihood"),
    ("masked_hamming", r"masked Hamming ($\mu=0.01$, thesis)"),
    ("binned_mahalanobis", "binned Mahalanobis"),
)
MASKS = (
    ("mask_5x5", r"mask, $5\times5$ context$^\dagger$"),
    ("mask_3x3", r"mask, $3\times3$ context$^\dagger$"),
    ("hamming_same_positions", r"Hamming, same positions$^\dagger$"),
)
SHADE_MAX = 55  # percent of the shading colour at P_fa = 1


@dataclass(frozen=True)
class Cell:
    """P_fa and P_miss of one cell, each a value or a (low, high) range, and the CI.

    seeds, for a model trained with several seeds: the (low, high) range of P_fa and of
    P_miss over the seeds.
    """

    p_fa: tuple
    p_miss: tuple
    ci: tuple | None = None
    seeds: tuple | None = None

    @property
    def worst(self) -> float:
        return max(self.p_fa)


def point(res: dict, ci_key: str = "p_fa_ci") -> Cell:
    seeds = None
    if "p_fa_range" in res:
        seeds = (tuple(res["p_fa_range"]), tuple(res["p_miss_range"]))
    return Cell((res["p_fa"],), (res["p_miss"],), tuple(res[ci_key]), seeds)


def spread(cells: list) -> Cell:
    """Range over several cells (no interval: they are different conditions).

    For a model trained with several seeds, the range is over the medians of the cells.
    """
    fa = [v for c in cells for v in c.p_fa]
    miss = [v for c in cells for v in c.p_miss]
    return Cell((min(fa), max(fa)), (min(miss), max(miss)))


def result_path(name: str) -> Path:
    """Test-stage result file written by an experiment for its frozen config.

    name is a key of SOURCES; the config, the result file and the experiment share its value.
    """
    config = SOURCES[name]
    text = (ROOT / "configs" / f"{config}.yaml").read_text()
    digest = hashlib.sha1(text.encode()).hexdigest()[:8]
    return ROOT / "results" / f"{config}_{digest}_test.json"


def load(path: Path, experiment: str) -> dict:
    result = json.loads(path.read_text())
    if result.get("experiment") != experiment:
        raise SystemExit(f"{path} is not a result of {experiment}")
    if result.get("stage") != "test":
        raise SystemExit(f"{path} is not a test-stage result")
    return result


def scanner_fakes(printer: str, same: bool, style: str) -> list[str]:
    """Keys of the fakes reprinted on the printer of the originals (same) or the other.

    style "short" is f<printer>/<estimate> (detection and mask results), "long" is
    HPI<printer>_EHPI<estimate> (oracle result).
    """
    out = []
    for fp in PRINTERS:
        if (fp == printer) != same:
            continue
        for est in PRINTERS:
            out.append(f"f{fp[3:]}/{est[3:]}" if style == "short" else f"{fp}_E{est}")
    return out


def image_row(cond: dict, key, short=True) -> dict:
    """Phone and scanner cells of a score in a detection-like result (indigo block)."""
    phones = {
        "iPhone": point(cond[f"mobile_{PHONES[0]}"]["fakes"]["EHPI55"][key][ALPHA]),
        "Samsung": point(cond[f"mobile_{PHONES[1]}"]["fakes"]["EHPI55"][key][ALPHA]),
    }
    for col, same in (("scanner_same", True), ("scanner_other", False)):
        phones[col] = spread(
            [
                point(cond[f"scanner_{p}"]["fakes"][fk][key][ALPHA])
                for p in PRINTERS
                for fk in scanner_fakes(p, same, "short")
            ]
        )
    return phones


def detection_rows(detection: dict) -> list:
    rows = []
    for key, label in SCORES:
        cells = image_row(detection["indigo"], key)
        for attack in ATTACKS:
            res = detection["scantrust_batch"]["attacks"][attack][key][ALPHA]["conformal"]
            cells[attack] = point(res, "p_fa_ci_template_bootstrap")
        rows.append((label, cells))
    return rows


def extension_rows(likelihood_ratio: dict, best_of_three: dict, context_mask: dict) -> list:
    rows = []
    for key, label in MASKS:
        cells = image_row(context_mask["indigo"], key)
        for attack in ATTACKS:
            res = context_mask["scantrust_batch"][attack][key][ALPHA]
            cells[attack] = point(res, "p_fa_ci_template_bootstrap")
        rows.append((label, cells))
    vote = {
        a: point(
            likelihood_ratio["scantrust_batch"]["attacks"][a]["lrt_vote"][ALPHA]["conformal"],
            "p_fa_ci_template_bootstrap",
        )
        for a in ATTACKS
    }
    rows.append(("likelihood ratio, averaging attacker", vote))
    for key, label in (
        ("single", r"masked Hamming, one capture$^\ddagger$"),
        ("min3", "masked Hamming, best of three captures"),
    ):
        res = best_of_three["indigo_mobile"]
        cells = {
            col: point(res[ph]["results"]["masked_hamming"][key][ALPHA])
            for col, ph in zip(("iPhone", "Samsung"), PHONES)
        }
        rows.append((label, cells))
    return rows


def _logistic(result: dict, cond: str, row: str, fakes: str, model: str = "logistic") -> Cell:
    """One oracle cell: model trained as in row, judging the fakes of type fakes.

    For the CNN, the key "cnn" holds the summary over seeds (median P_fa; interval and
    P_miss of the median seed; ranges over seeds), never the per-seed results.
    """
    res = result["conditions"][cond]["oracle"][row][model][fakes][ALPHA]["conformal"]
    return point(res)


def other_printer(fake: str) -> str:
    """Fakes of the same template estimate reprinted on the other printer."""
    printer, estimate = fake.split("_")
    (other,) = (p for p in PRINTERS if p != printer)
    return f"{other}_{estimate}"


def oracle_rows(result: dict, model: str = "logistic", label: str = "logistic") -> list:
    same, other = {}, {}
    for col, ph, other_ph in (
        ("iPhone", PHONES[0], PHONES[1]),
        ("Samsung", PHONES[1], PHONES[0]),
    ):
        same[col] = _logistic(result, f"mobile {ph}", f"trained on {ph}", "EHPI55", model)
        other[col] = _logistic(result, f"mobile {ph}", f"trained on {other_ph}", "EHPI55", model)
    for col, judged_same in (("scanner_same", True), ("scanner_other", False)):
        all_fakes, cross = [], []
        for p in PRINTERS:
            for fk in scanner_fakes(p, judged_same, "long"):
                all_fakes.append(_logistic(result, f"scanner {p}", ALL_FAKES, fk, model))
                cross.append(_logistic(result, f"scanner {p}", other_printer(fk), fk, model))
        same[col], other[col] = spread(all_fakes), spread(cross)
    for attack in ATTACKS:
        same[attack] = _logistic(result, "batch", ALL_FAKES, attack, model)
        other[attack] = _logistic(result, "batch", OTHER_SESSION, attack, model)
    return [
        (f"{label}, same condition", same),
        (rf"{label}, other condition$^\S$", other),
    ]


def other_session_by_c(oracle: dict) -> dict:
    """Range of P_fa over the grid of C, for the other-session oracle cells."""
    grid = oracle["conditions"]["batch"]["oracle"][OTHER_SESSION]["logistic_by_C"]
    out = {}
    for attack in ATTACKS:
        values = [grid[c][attack][ALPHA]["conformal"]["p_fa"] for c in grid]
        out[attack] = (min(values), max(values))
    chosen = {m["C"] for m in oracle["conditions"]["batch"]["oracle"][OTHER_SESSION]["models"]}
    return {"range": out, "chosen": sorted(chosen)}


def best_fake_free(blocks: list) -> dict:
    """Per column, the lowest P_fa (worst end of a range) among rows without fakes."""
    best = {}
    for _, rows in blocks:
        for _, cells in rows:
            for col, cell in cells.items():
                best[col] = min(best.get(col, 1.0), cell.worst)
    return best


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def span(values: tuple) -> str:
    lo, hi = min(values), max(values)
    return pct(lo) if pct(lo) == pct(hi) else f"{pct(lo)}--{pct(hi)}"


def shade(p_fa: float) -> int:
    """Strength of the cell shading, from 0 (no fake accepted) to SHADE_MAX."""
    return round(SHADE_MAX * min(max(p_fa, 0.0), 1.0))


def cell_tex(cell: Cell | None, bold: bool) -> str:
    if cell is None:
        return "--"
    top = span(cell.p_fa)
    if bold:
        top = rf"\textbf{{{top}}}"
    ci = f"[{pct(cell.ci[0])}, {pct(cell.ci[1])}]" if cell.ci else "range"
    miss = span(cell.p_miss)
    if cell.seeds:
        fa_seeds, miss_seeds = cell.seeds
        top += rf"\,{{\tiny[{span(fa_seeds)}]}}"
        miss += f" [{span(miss_seeds)}]"
    return rf"\tcell{{{shade(cell.worst)}}}{{{top}}}{{{ci}}}{{{miss}}}"


def has_seeds(blocks: list) -> bool:
    return any(cell.seeds for _, rows in blocks for _, cells in rows for cell in cells.values())


def render(blocks: list, by_c: dict, sources: dict) -> str:
    """The whole table* environment, with its caption and its notes."""
    best = best_fake_free(blocks[:2])
    lines = [
        "% Written by experiments/table1.py from the test-stage results:",
        *(f"%   {name}: git {git}" for name, git in sources.items()),
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \definecolor{pfa}{HTML}{D6604D}",
        (
            r"  \providecommand{\tcell}[4]{\begin{tabular}[t]{@{}c@{}}"
            r"\sbox0{\strut #2}\ifdim\wd0<4.6em\sbox0{\makebox[4.6em]{\strut #2}}\fi"
            r"{\setlength{\fboxsep}{1.2pt}\colorbox{pfa!#1}{\usebox0}}\\[-2.5pt]"
            r"{\fontsize{5.5}{6}\selectfont #3\enspace\textit{#4}}\end{tabular}}"
        ),
        (
            r"  \caption{False-acceptance rate $\Pfa$ (\%) of fakes at a target $\Pmiss$ of 5\,\%."
            r" Threshold always set on originals only; test templates never used for a choice"
            r" (Indigo 289--1440 by phone, 289--720 by scanner; Scantrust batch 11--50),"
            r" judged once. Oracle rows are trained with fakes: references, not deployable tests}"
        ),
        r"  \label{tab:detection}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \renewcommand{\arraystretch}{1.05}",
        r"  \begin{tabular}{@{}l cc cc cc@{}}",
        r"    \toprule",
        (
            r"    & \multicolumn{2}{c}{Indigo, phone} & \multicolumn{2}{c}{Indigo, scanner: fakes on}"
            r" & \multicolumn{2}{c}{Scantrust batch (averaging)} \\"
        ),
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"    & iPhone & Samsung & same printer & other printer & otsu+unsharp & deep+unsharp \\",
    ]
    for b, (title, rows) in enumerate(blocks):
        lines.append(r"    \midrule")
        lines.append(rf"    \multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\[1pt]")
        for label, cells in rows:
            tex = []
            for col in COLUMNS:
                cell = cells.get(col)
                bold = b < 2 and cell is not None and abs(cell.worst - best[col]) < 5e-4
                tex.append(cell_tex(cell, bold))
            lines.append(f"    {label} & " + " & ".join(tex) + r" \\")
    notes = (
        r"Second line: 95\,\% CI (Clopper-Pearson on Indigo, bootstrap over templates on"
        r" Scantrust), then the realized $\Pmiss$ (\%) in italics. Scanner columns: range over"
        r" the two printers of the originals and the two template estimates. Shading grows with"
        r" $\Pfa$; bold: lowest $\Pfa$ without fakes in the column."
        r" $^\dagger$Positions where the context masks can be learned; on Scantrust they leave"
        r" out the frame, so these rows do not compare with the masked Hamming row."
        r" $^\ddagger$Codebook block of the three-capture experiment, not that of the rows above."
        r" Oracle, same condition: trained on all fake types of the session (phone: its own)."
        r" $^\S$Other phone, same estimate reprinted on the other printer, another Scantrust"
        r" session; logistic $C="
        + ", ".join(f"{c:g}" for c in by_c["chosen"])
        + r"$ chosen by cross-validation, and over the grid $C\in\{10^{-3},\dots,10^{2}\}$: "
        + ", ".join(f"{span(by_c['range'][a])} ({a})" for a in ATTACKS)
        + "."
    )
    if has_seeds(blocks):
        notes += (
            r" CNN: median of 3 training seeds; interval and realized $\Pmiss$ of the median"
            r" seed; range over seeds in brackets (scanner columns: range of the medians)."
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \par\vspace{3pt}",
        rf"  \parbox{{\textwidth}}{{\scriptsize {notes}}}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def build(results: dict) -> tuple[list, dict]:
    blocks = [
        ("Scores without fakes", detection_rows(results["detection"])),
        (
            "Extensions without fakes",
            extension_rows(
                results["likelihood_ratio"], results["best_of_three"], results["context_mask"]
            ),
        ),
    ]
    oracle = oracle_rows(results["oracle"])
    if "cnn" in results:
        oracle += oracle_rows(results["cnn"], model="cnn", label="CNN")
    blocks.append(("Oracle: trained with fakes", oracle))
    return blocks, other_session_by_c(results["oracle"])


def default_path(name: str) -> Path | None:
    """Result of the frozen config; None for an optional source that was not run."""
    try:
        path = result_path(name)
    except FileNotFoundError:
        if name in OPTIONAL:
            return None
        raise
    if name in OPTIONAL and not path.exists():
        return None
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Table 1 from the test-stage results")
    for name, experiment in SOURCES.items():
        parser.add_argument(f"--{name}", type=Path, help=f"{experiment} test-stage result")
    args = parser.parse_args(argv)
    results, sources = {}, {}
    for name, experiment in SOURCES.items():
        path = getattr(args, name) or default_path(name)
        if path is None:
            print(f"no {experiment} test-stage result: no {name} rows")
            continue
        results[name] = load(path, experiment)
        sources[path.name] = results[name]["git"]
        print(f"{path.name}: git {results[name]['git']}")
    blocks, by_c = build(results)
    out = ROOT / "report" / "table1.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(blocks, by_c, sources))
    print(f"written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
