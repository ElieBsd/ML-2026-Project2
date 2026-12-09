"""Table 2 of the report: which test against which attacker, at the operating point.

P_fa at a target P_miss of 5 %, with the threshold set on originals only (conformal
threshold) and the test blocks judged once. Each cell gives P_fa in %, then on a second
line its 95 % interval and the realized P_miss in %. Columns: Indigo phones (iPhone,
Samsung, capture 1), Indigo scanner with fakes reprinted on the printer of the originals
or on the other one (range over the two printers of the originals and the two
estimates), Scantrust batch_cdp averaging attacks (rates per template, bootstrap over
templates).

Rows (12):
- scores without fakes: Hamming distance, Pearson correlation, posterior
  log-likelihood, masked Hamming distance of the thesis (mu = 0.01), binned Mahalanobis;
- extensions without fakes: mask learned with a 5x5 context (its two controls, the mask
  learned with a 3x3 context and the plain Hamming distance on the same positions, are
  given in the note); likelihood ratio against the averaging attacker, whose estimate is
  simulated by a majority vote over prints; masked Hamming distance over three phone
  captures, with the rule of the thesis (flips of the three captures counted together)
  and with the best of the three (minimum score);
- oracle (trained with fakes): logistic regression trained on fakes of the same
  condition and on fakes of another condition, and the small CNN, same condition, when
  its result exists. Same condition: the model trained on all fake types of the session
  (phones: on the phone judged). Other condition: the model trained on the other phone;
  on the scanner, the model trained on the fakes of the same template estimate
  reprinted on the other printer; on Scantrust, the model trained on another session
  (unique_cdp).

The note under the table says how to read it. The complete notes, defined in the same
file as \tabletwonotes for the appendix of the report, also give, read from the same
results: the plain otsu attack of Scantrust batch and Scantrust unique (not in the
columns), the widest interval of the scanner columns, the values of C chosen for the
logistic regression, and the CNN cells where no seed left chance level.

No data is read: only the test-stage results of the detection, oracle, vote, three-capture
and context-mask experiments, and of the CNN oracle if it was run. By default they are the
results of the frozen configs.

The CNN was trained with three seeds: its cells give the median P_fa over the seeds, the
interval and the realized P_miss of the median seed, and the range over the seeds in
brackets. A CNN cell is marked when every network behind it ended with a validation loss
above CHANCE_LOSS (ln 2 = 0.693 is the loss of a network that answers 1/2 to every image).

Usage:
    python -m experiments.table2
Writes report/table2.tex (a full-width table, input by report/report.tex).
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
NOT_SHOWN_ATTACK = "otsu"  # third averaging attack of Scantrust batch, given in the note
# Where the complete notes start a new line in the appendix: each footnote mark, the
# results not shown, the oracle rows and the CNN row.
NOTE_BREAKS = (
    r"$^\dagger$",
    r"$^\ddagger$",
    "Not shown:",
    "Oracle, same condition:",
    r"$^\S$",
    "CNN: median",
    r"$^{*}$",
)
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
MASKS = (("mask_5x5", r"mask, $5\times5$ context$^\dagger$"),)
MASK_CONTROLS = (
    ("mask_3x3", r"the mask learned with a $3\times3$ context"),
    ("hamming_same_positions", "the plain Hamming distance"),
)
THREE_CAPTURES = (
    ("pooled", r"masked Hamming, 3 captures pooled (thesis rule)$^\ddagger$"),
    ("min3", r"masked Hamming, best of 3 captures$^\ddagger$"),
)
CHANCE_LOSS = 0.69  # validation loss of a network left at chance level (ln 2 = 0.693)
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
    parts: tuple = ()  # for a range: the cells it is taken over
    failed: bool = False  # every network behind the cell stayed at chance level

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
    failed = bool(cells) and all(c.failed for c in cells)
    return Cell((min(fa), max(fa)), (min(miss), max(miss)), parts=tuple(cells), failed=failed)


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


def mask_row(context_mask: dict, key: str) -> dict:
    cells = image_row(context_mask["indigo"], key)
    for attack in ATTACKS:
        res = context_mask["scantrust_batch"][attack][key][ALPHA]
        cells[attack] = point(res, "p_fa_ci_template_bootstrap")
    return cells


def extension_rows(likelihood_ratio: dict, best_of_three: dict, context_mask: dict) -> list:
    rows = [(label, mask_row(context_mask, key)) for key, label in MASKS]
    vote = {
        a: point(
            likelihood_ratio["scantrust_batch"]["attacks"][a]["lrt_vote"][ALPHA]["conformal"],
            "p_fa_ci_template_bootstrap",
        )
        for a in ATTACKS
    }
    rows.append(("likelihood ratio, averaging attacker", vote))
    for key, label in THREE_CAPTURES:
        res = best_of_three["indigo_mobile"]
        cells = {
            col: point(res[ph]["results"]["masked_hamming"][key][ALPHA])
            for col, ph in zip(("iPhone", "Samsung"), PHONES)
        }
        rows.append((label, cells))
    return rows


def _oracle_cell(result: dict, cond: str, row: str, fakes: str, model: str = "logistic") -> Cell:
    """One oracle cell: model trained as in row, judging the fakes of type fakes.

    For the CNN, the key "cnn" holds the summary over seeds (median P_fa; interval and
    P_miss of the median seed; ranges over seeds), never the per-seed results. The cell
    is marked failed when every network of the row has a validation loss above
    CHANCE_LOSS (the logistic regression has none).
    """
    trained = result["conditions"][cond]["oracle"][row]
    cell = point(trained[model][fakes][ALPHA]["conformal"])
    losses = [m["val_loss"] for m in trained.get("models", []) if "val_loss" in m]
    failed = bool(losses) and all(v > CHANCE_LOSS for v in losses)
    return Cell(cell.p_fa, cell.p_miss, cell.ci, cell.seeds, failed=failed)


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
        same[col] = _oracle_cell(result, f"mobile {ph}", f"trained on {ph}", "EHPI55", model)
        other[col] = _oracle_cell(result, f"mobile {ph}", f"trained on {other_ph}", "EHPI55", model)
    for col, judged_same in (("scanner_same", True), ("scanner_other", False)):
        all_fakes, cross = [], []
        for p in PRINTERS:
            for fk in scanner_fakes(p, judged_same, "long"):
                all_fakes.append(_oracle_cell(result, f"scanner {p}", ALL_FAKES, fk, model))
                cross.append(_oracle_cell(result, f"scanner {p}", other_printer(fk), fk, model))
        same[col], other[col] = spread(all_fakes), spread(cross)
    for attack in ATTACKS:
        same[attack] = _oracle_cell(result, "batch", ALL_FAKES, attack, model)
        other[attack] = _oracle_cell(result, "batch", OTHER_SESSION, attack, model)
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


def logistic_c(oracle: dict) -> dict:
    """Values of C chosen by cross-validation, one per trained model (row of the result).

    A row lists its model once per part of the judged templates; it is the same model.
    """
    chosen, scanner = [], []
    for cond, trained in oracle["conditions"].items():
        for row in trained["oracle"].values():
            cs = {m["C"] for m in row.get("models", []) if "C" in m}
            if len(cs) > 1:
                raise ValueError(f"{cond}: expected one value of C per trained model")
            chosen += cs
            if cond.startswith("scanner"):
                scanner += cs
    grid = oracle["config"]["Cs"]
    return {
        "n_splits": oracle["config"]["n_splits"],
        "range": (min(chosen), max(chosen)),
        "scanner_at_edge": (sum(c == max(grid) for c in scanner), len(scanner)),
    }


def not_shown(detection: dict, likelihood_ratio: dict) -> dict:
    """The otsu attack of Scantrust batch and Scantrust unique, absent from the columns."""
    batch = detection["scantrust_batch"]["attacks"][NOT_SHOWN_ATTACK]
    lrt = likelihood_ratio["scantrust_batch"]["attacks"][NOT_SHOWN_ATTACK]["lrt_vote"]
    unique = detection["scantrust_unique"]
    return {
        "hamming": batch["hamming"][ALPHA]["conformal"]["p_fa"],
        "masked_hamming": batch["masked_hamming"][ALPHA]["conformal"]["p_fa"],
        "lrt": point(lrt[ALPHA]["conformal"], "p_fa_ci_template_bootstrap"),
        "unique_max": max(
            unique["attacks"][a][key][ALPHA]["p_fa_mean"]
            for a in unique["attacks"]
            for key, _ in SCORES
        ),
        "unique_attacks": len(unique["attacks"]),
        "unique_draws": unique["n_seeds"],
    }


def cnn_networks(cnn: dict) -> tuple[int, int]:
    """Networks of the CNN run left at chance level, and all networks (one per seed)."""
    loss = {}
    for trained in cnn["conditions"].values():
        for row in trained["oracle"].values():
            for m in row.get("models", []):
                loss[m["seed"]] = m["val_loss"]
    return sum(v > CHANCE_LOSS for v in loss.values()), len(loss)


def widest_scanner_interval(blocks: list) -> float:
    """Width of the widest interval behind the ranges of the scanner columns."""
    widths = [
        part.ci[1] - part.ci[0]
        for _, rows in blocks
        for _, cells in rows
        for col in ("scanner_same", "scanner_other")
        if col in cells
        for part in cells[col].parts
        if part.ci
    ]
    return max(widths)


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
    if cell.failed:
        top += "$^{*}$"
    ci = f"[{pct(cell.ci[0])}, {pct(cell.ci[1])}]" if cell.ci else "range"
    miss = span(cell.p_miss)
    if cell.seeds:
        fa_seeds, miss_seeds = cell.seeds
        top += rf"\,{{\tiny[{span(fa_seeds)}]}}"
        miss += f" [{span(miss_seeds)}]"
    return rf"\tcell{{{shade(cell.worst)}}}{{{top}}}{{{ci}}}{{{miss}}}"


def has_seeds(blocks: list) -> bool:
    return any(cell.seeds for _, rows in blocks for _, cells in rows for cell in cells.values())


def render(blocks: list, facts: dict, sources: dict) -> str:
    """The whole table* environment, with its caption and its notes.

    facts holds what the notes give besides the rows (see build).
    """
    best = best_fake_free(blocks[:2])
    lines = [
        "% Written by experiments/table2.py from the test-stage results:",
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
            r" Threshold always set on originals only; test templates never used for a choice,"
            r" judged once. Oracle rows are trained with fakes: references, not deployable tests}"
        ),
        r"  \label{tab:detection}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3.2pt}",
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
    by_c, other = facts["by_c"], facts["not_shown"]
    controls = " and ".join(
        f"{label} ({', '.join(span(cells[col].p_fa) for col in COLUMNS)})"
        for label, cells in facts["controls"]
    )
    c = facts["logistic_c"]
    at_edge, n_scanner = c["scanner_at_edge"]
    one_capture, above = facts["one_capture_samsung"]
    lrt = other["lrt"]
    notes = (
        r"Second line: 95\,\% CI (Clopper-Pearson on Indigo, bootstrap over templates on"
        r" Scantrust; both hold the codebook and the threshold fixed), then the realized"
        r" $\Pmiss$ (\%) in italics. Scanner columns: range over"
        r" the two printers of the originals and the two template estimates; each of these"
        r" values has its own Clopper-Pearson interval in the result files, the widest"
        rf" {pct(facts['scanner_width'])} points wide. Shading grows with $\Pfa$; bold: lowest"
        r" $\Pfa$ without fakes in the column."
        r" $^\dagger$Positions where the context masks can be learned; on Scantrust they leave"
        r" out the frame, so this row does not compare with the masked Hamming row. Two"
        rf" controls on the same positions, by column: {controls}."
        r" $^\ddagger$Three-capture experiment (captures "
        + ", ".join(str(k) for k in facts["captures"])
        + r"): its own draw of the 50 codebook originals, and test templates with a missing"
        rf" capture left out (Samsung, one capture: {pct(one_capture)} there, {pct(above)}"
        r" above)."
        rf" Not shown: the plain {NOT_SHOWN_ATTACK} attack of Scantrust batch, rejected by the"
        rf" Hamming distance ({pct(other['hamming'])}) but accepted by the likelihood ratio"
        rf" ({pct(lrt.p_fa[0])} [{pct(lrt.ci[0])}, {pct(lrt.ci[1])}]) and in part by the masked"
        rf" Hamming distance ({pct(other['masked_hamming'])}); and Scantrust unique (one print"
        rf" per template, {other['unique_attacks']} attacks), where no score without fakes"
        rf" accepts more than {pct(other['unique_max'])}\,\% of the fakes (mean over"
        rf" {other['unique_draws']} draws of the blocks)."
        r" Oracle, same condition: trained on all fake types of the session (phone: its own);"
        r" on Scantrust batch, on development templates that also give the codebook."
        rf" Logistic: $C$ chosen for each model by {c['n_splits']}-fold cross-validation grouped"
        rf" by template, on its training templates ({c['range'][0]:g} to {c['range'][1]:g};"
        rf" {c['range'][1]:g}, the edge of the grid, for {at_edge} of the {n_scanner} scanner"
        r" models). $^\S$Other phone, same estimate reprinted on the other printer, another"
        r" Scantrust session (logistic $C="
        + ", ".join(f"{v:g}" for v in by_c["chosen"])
        + r"$; over the grid $C\in\{10^{-3},\dots,10^{2}\}$: "
        + ", ".join(f"{span(by_c['range'][a])} ({a})" for a in ATTACKS)
        + ")."
    )
    if has_seeds(blocks):
        notes += (
            r" CNN: median of 3 training seeds; interval and realized $\Pmiss$ of the median"
            r" seed; range over seeds in brackets (scanner columns: range of the medians)."
        )
    if facts.get("cnn_networks"):
        failed, total = facts["cnn_networks"]
        notes += (
            rf" $^{{*}}$No seed left chance level (validation loss above {CHANCE_LOSS:g};"
            r" $\ln 2 = 0.693$): an optimisation failure, not what a CNN trained with fakes"
            rf" can reach; {failed} of the {total} networks of the run ended there, none was"
            r" retrained."
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \par\vspace{3pt}",
        rf"  \parbox{{\textwidth}}{{\scriptsize {short_note(blocks, facts)}}}",
        r"\end{table*}",
        "",
    ]
    # The complete notes go to the appendix: report.tex places \tabletwonotes there, with a
    # line break before each group of notes, since space is not counted there.
    for start in NOTE_BREAKS:
        notes = notes.replace(f" {start}", rf"\newline {start}", 1)
    return "\n".join([rf"\newcommand{{\tabletwonotes}}{{{notes}}}", *lines])


def short_note(blocks: list, facts: dict) -> str:
    """The note printed under the table: how to read it. The rest is in the appendix."""
    lrt = facts["not_shown"]["lrt"]
    note = (
        r"Second line: 95\,\% CI (Clopper-Pearson on Indigo, bootstrap over templates on"
        r" Scantrust), then the realized $\Pmiss$ (\%) in italics. Scanner columns: range over"
        r" the two printers of the originals and the two template estimates. Shading grows"
        r" with $\Pfa$; bold: lowest $\Pfa$ without fakes in the column. $^\dagger$Positions"
        r" where the context masks can be learned (without the frame on Scantrust): not"
        r" comparable with the masked Hamming row. $^\ddagger$Three-capture experiment, with"
        r" its own draw of the codebook originals. $^\S$Other phone, same estimate reprinted"
        r" on the other printer, another Scantrust session."
    )
    if has_seeds(blocks):
        note += r" CNN: median of 3 seeds, range over seeds in brackets."
    if facts.get("cnn_networks"):
        note += r" $^{*}$No seed left chance level: an optimisation failure."
    note += (
        rf" Not shown: the plain {NOT_SHOWN_ATTACK} attack of Scantrust batch, accepted by the"
        rf" likelihood ratio ({pct(lrt.p_fa[0])}). Complete notes in the appendix."
    )
    return note


def build(results: dict) -> tuple[list, dict]:
    """Rows of the table, by block, and the facts its notes give."""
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
        oracle += oracle_rows(results["cnn"], model="cnn", label="CNN")[:1]  # same condition
    blocks.append(("Oracle: trained with fakes", oracle))
    three = results["best_of_three"]
    samsung = three["indigo_mobile"][PHONES[1]]["results"]["masked_hamming"]["single"][ALPHA]
    above = results["detection"]["indigo"][f"mobile_{PHONES[1]}"]["fakes"]["EHPI55"]
    facts = {
        "by_c": other_session_by_c(results["oracle"]),
        "logistic_c": logistic_c(results["oracle"]),
        "controls": [
            (label, mask_row(results["context_mask"], key)) for key, label in MASK_CONTROLS
        ],
        "captures": three["config"]["captures"],
        "one_capture_samsung": (samsung["p_fa"], above["masked_hamming"][ALPHA]["p_fa"]),
        "not_shown": not_shown(results["detection"], results["likelihood_ratio"]),
        "scanner_width": widest_scanner_interval(blocks),
        "cnn_networks": cnn_networks(results["cnn"]) if "cnn" in results else None,
    }
    return blocks, facts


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
    parser = argparse.ArgumentParser(description="Table 2 from the test-stage results")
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
    blocks, facts = build(results)
    out = ROOT / "report" / "table2.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(blocks, facts, sources))
    print(f"written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
