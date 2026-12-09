"""Check that the report stays within its page limit and its word budgets.

The body of the report (title to discussion) may take at most 4 pages. Each block of
body text sits between two comment lines that give its budget in words:

    % budget: results-a 240
    ...text...
    % end budget: results-a

Text not written yet is held by \\reserved{<words>}{<what goes there>}, which draws a
grey area as tall as that many words would be, so the page count already includes it.

For each block the script counts the written words and adds the words declared by
its \\reserved slots. Counting rules: comments, figures and tables are left out; a
formula counts as one word, a citation as none, a \\ref as one; LaTeX commands are
dropped and the text of their arguments is kept. The page on which the body ends is
read from report.aux (label "body-end"), so compile the report first. The text of the
appendix (label "appendix-end") must end by page 6, the last page, which ends with
the canvas table; the check is skipped when the label is absent.

Usage:
    python scripts/check_report_budget.py            # report/report.tex
    python scripts/check_report_budget.py --final    # also fails on any slot or TODO left
Exit status 0 when every block is within its budget and the body ends by the page
limit (and, with --final, nothing is left to write), 1 otherwise.
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_PAGE = 4  # the body may end on page 4 at the latest
MAX_APPENDIX_PAGE = 6  # the text of the appendix may end on page 6 at the latest
FLOATS = ("figure", "figure*", "table", "table*")
DISPLAY_MATH = ("equation", "equation*", "align", "align*")
DROPPED = ("label", "cite", "input", "include", "IfFileExists", "vspace", "hspace")
BEGIN = re.compile(r"^\s*%\s*budget:\s*(\S+)\s+(\d+)\s*$")
END = re.compile(r"^\s*%\s*end budget:\s*(\S+)\s*$")


@dataclass
class Block:
    key: str
    budget: int
    written: int
    reserved: int

    @property
    def total(self) -> int:
        return self.written + self.reserved

    @property
    def margin(self) -> int:
        return self.budget - self.total


def strip_comments(text: str) -> str:
    """Remove every comment: from an unescaped % to the end of its line."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def _closing_brace(text: str, start: int) -> int:
    """Index of the brace that closes the one opened at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced braces in the report")


def pop_command(text: str, name: str, nargs: int) -> tuple[str, list[list[str]]]:
    """Remove every \\name[opt]{arg}... from text; return the text and the arguments."""
    pattern = re.compile(r"\\" + re.escape(name) + r"(?![A-Za-z])\*?(\[[^\]]*\])?\s*")
    found = []
    while (m := pattern.search(text)) is not None:
        args, end = [], m.end()
        for _ in range(nargs):
            while end < len(text) and text[end].isspace():
                end += 1
            if end >= len(text) or text[end] != "{":
                break
            close = _closing_brace(text, end)
            args.append(text[end + 1 : close])
            end = close + 1
        found.append(args)
        text = text[: m.start()] + " " + text[end:]
    return text, found


def remove_environments(text: str, names: tuple[str, ...], replacement: str) -> str:
    for name in names:
        n = re.escape(name)
        text = re.sub(
            r"\\begin\{" + n + r"\}.*?\\end\{" + n + r"\}", replacement, text, flags=re.DOTALL
        )
    return text


def count_words(text: str) -> tuple[int, int]:
    """Words written and words reserved in a piece of LaTeX (comments already removed)."""
    text = remove_environments(text, FLOATS, " ")
    text, slots = pop_command(text, "reserved", 2)
    reserved = sum(int(args[0]) for args in slots if args)
    text, _ = pop_command(text, "reservedlines", 2)  # sized in lines, only used for floats
    text = remove_environments(text, DISPLAY_MATH, " MATH ")
    text = re.sub(r"\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)|\\\[.*?\\\]", " MATH ", text, flags=re.DOTALL)
    for name in DROPPED:
        text, _ = pop_command(text, name, 2 if name == "IfFileExists" else 1)
    text = re.sub(r"\\(?:eq|page)?ref\{[^}]*\}", "1", text)
    text = re.sub(r"\\[A-Za-z@]+\*?", " ", text)  # other commands; their arguments stay
    text = re.sub(r"\\.", "", text)  # \% \, \& ...
    text = re.sub(r"[{}~]", " ", text)
    words = [w for w in text.split() if re.search(r"[A-Za-z0-9]", w)]
    return len(words), reserved


def body_of(tex: str) -> str:
    """The document between \\begin{document} and \\end{document}."""
    start = tex.find("\\begin{document}")
    end = tex.find("\\end{document}")
    return tex[max(start, 0) : end if end >= 0 else len(tex)]


def budget_blocks(tex: str) -> list[Block]:
    blocks, open_key, lines = [], None, []
    for number, line in enumerate(tex.splitlines(), 1):
        begin, end = BEGIN.match(line), END.match(line)
        if begin:
            if open_key is not None:
                raise ValueError(f"line {number}: budget {begin[1]} opens inside {open_key[0]}")
            open_key, lines = (begin[1], int(begin[2])), []
        elif end:
            if open_key is None or end[1] != open_key[0]:
                raise ValueError(f"line {number}: 'end budget: {end[1]}' without its opening")
            written, reserved = count_words(strip_comments("\n".join(lines)))
            blocks.append(Block(open_key[0], open_key[1], written, reserved))
            open_key = None
        elif open_key is not None:
            lines.append(line)
    if open_key is not None:
        raise ValueError(f"budget {open_key[0]} is never closed")
    return blocks


def label_page(aux: Path, label: str) -> int | None:
    """Page of a \\label in the .aux file, None if the file or the label is missing."""
    if not aux.exists():
        return None
    pattern = r"\\newlabel\{" + re.escape(label) + r"\}\{\{[^}]*\}\{(\d+)\}"
    m = re.search(pattern, aux.read_text(errors="replace"))
    return int(m[1]) if m else None


def body_end_page(aux: Path) -> int | None:
    return label_page(aux, "body-end")


def left_to_write(tex: str) -> dict[str, int]:
    body = strip_comments(body_of(tex))
    return {
        name: len(re.findall(r"\\" + name + r"(?![A-Za-z])", body))
        for name in ("reserved", "reservedlines", "todo")
    }


def check(
    tex_path: Path,
    aux_path: Path,
    final: bool,
    max_page: int = MAX_PAGE,
    max_appendix_page: int = MAX_APPENDIX_PAGE,
) -> int:
    tex = tex_path.read_text()
    blocks = budget_blocks(tex)
    print(f"{'block':<12}{'budget':>8}{'written':>9}{'reserved':>10}{'total':>7}{'margin':>8}")
    for b in blocks:
        print(f"{b.key:<12}{b.budget:>8}{b.written:>9}{b.reserved:>10}{b.total:>7}{b.margin:>8}")
    # The total is that of the body (blocks before the end-of-body label); the ethics and
    # AI use sections, outside the page limit, have their own blocks after it.
    end = tex.find("\\label{body-end}")
    body_keys = {b.key for b in budget_blocks(tex[:end])} if end >= 0 else {b.key for b in blocks}
    body_blocks = [b for b in blocks if b.key in body_keys]
    total = Block(
        "body",
        *(sum(getattr(b, k) for b in body_blocks) for k in ("budget", "written", "reserved")),
    )
    print(
        f"{total.key:<12}{total.budget:>8}{total.written:>9}{total.reserved:>10}"
        f"{total.total:>7}{total.margin:>8}"
    )

    errors = [
        f"{b.key}: {b.total} words for a budget of {b.budget}" for b in blocks if b.margin < 0
    ]
    page = body_end_page(aux_path)
    if page is None:
        errors.append(f"no page for the end of the body in {aux_path}: compile the report first")
    else:
        print(f"\nbody ends on page {page} (limit: page {max_page})")
        if page > max_page:
            errors.append(f"the body ends on page {page}, after page {max_page}")
    appendix = label_page(aux_path, "appendix-end")
    if appendix is not None:
        print(f"text of the appendix ends on page {appendix} (limit: page {max_appendix_page})")
        if appendix > max_appendix_page:
            errors.append(
                f"the text of the appendix ends on page {appendix}, after page"
                f" {max_appendix_page}: shorten the AI use section"
            )
    if final:
        left = {k: v for k, v in left_to_write(tex).items() if v}
        errors += [f"{v} \\{k} left in the document" for k, v in left.items()]
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1 if errors else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tex", nargs="?", type=Path, default=ROOT / "report" / "report.tex")
    parser.add_argument("--aux", type=Path, help="default: the .aux next to the .tex")
    parser.add_argument("--final", action="store_true", help="fail on any slot or TODO left")
    parser.add_argument("--max-page", type=int, default=MAX_PAGE)
    parser.add_argument("--max-appendix-page", type=int, default=MAX_APPENDIX_PAGE)
    args = parser.parse_args(argv)
    aux = args.aux or args.tex.with_suffix(".aux")
    return check(args.tex, aux, args.final, args.max_page, args.max_appendix_page)


if __name__ == "__main__":
    sys.exit(main())
