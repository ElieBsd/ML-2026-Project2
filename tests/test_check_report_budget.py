import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_report_budget",
    Path(__file__).resolve().parents[1] / "scripts" / "check_report_budget.py",
)
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

TEX = r"""\documentclass{article}
\newcommand{\todo}[1]{[TODO: #1]}
\begin{document}
\section{Intro}
% budget: intro 20
One two three, see~\cite{a,b} and Fig.~\ref{fig:x}. % a comment with words
We find $\rho = 0.25$ (95\,\% CI).
\begin{figure}[t]
  \caption{Many words in a caption that do not count at all here.}
\end{figure}
\reserved{8}{What will go here, in many words that do not count.}
% end budget: intro
\section{Results}
% budget: results 5
\textbf{Six} words written in this block.
% end budget: results
\FloatBarrier
\label{body-end}
\section*{Ethical risks}
\todo{later}
\end{document}
"""


def _aux(tmp_path, page):
    aux = tmp_path / "r.aux"
    line = "\\newlabel{body-end}{{IV}{PAGE}{Results}{section*.3}{}}"
    aux.write_text("\\relax\n" + line.replace("PAGE", str(page)) + "\n")
    return aux


def test_counting_rules():
    written, reserved = cb.count_words(
        cb.strip_comments(
            r"One two, see~\cite{a} and Fig.~\ref{f}. % three four"
            "\n"
            r"$x+y$ is \emph{5\,\%} \reserved{12}{not counted}"
        )
    )
    # One two, see and Fig. 1 MATH is 5 -> 9 words; the slot declares 12
    assert (written, reserved) == (9, 12)


def test_floats_and_display_math_are_left_out():
    text = r"a \begin{table*}x y z\end{table*} b \begin{equation}x=1\end{equation} c"
    assert cb.count_words(text) == (4, 0)


def test_blocks_add_reserved_words():
    blocks = {b.key: b for b in cb.budget_blocks(TEX)}
    intro = blocks["intro"]
    # One two three, see and Fig. 1. We find MATH (95 CI). -> 12 words, plus 8 reserved
    assert (intro.written, intro.reserved, intro.total, intro.margin) == (12, 8, 20, 0)
    assert blocks["results"].margin == -1


def test_unclosed_or_mismatched_block_is_an_error():
    with pytest.raises(ValueError):
        cb.budget_blocks("% budget: a 10\ntext\n")
    with pytest.raises(ValueError):
        cb.budget_blocks("% budget: a 10\ntext\n% end budget: b\n")


def test_check_fails_on_a_block_over_budget(tmp_path, capsys):
    tex = tmp_path / "r.tex"
    tex.write_text(TEX)
    assert cb.check(tex, _aux(tmp_path, 3), final=False) == 1
    assert "results: 6 words for a budget of 5" in capsys.readouterr().err


def test_check_passes_within_budget_and_page_limit(tmp_path, capsys):
    tex = tmp_path / "r.tex"
    tex.write_text(TEX.replace("results 5", "results 6"))
    assert cb.check(tex, _aux(tmp_path, 4), final=False) == 0
    assert "body ends on page 4" in capsys.readouterr().out


def test_check_fails_after_the_page_limit_or_without_aux(tmp_path, capsys):
    tex = tmp_path / "r.tex"
    tex.write_text(TEX.replace("results 5", "results 6"))
    assert cb.check(tex, _aux(tmp_path, 5), final=False) == 1
    assert "ends on page 5, after page 4" in capsys.readouterr().err
    assert cb.check(tex, tmp_path / "missing.aux", final=False) == 1


def test_final_fails_while_slots_or_todos_are_left(tmp_path, capsys):
    tex = tmp_path / "r.tex"
    tex.write_text(TEX.replace("results 5", "results 6"))
    assert cb.check(tex, _aux(tmp_path, 4), final=True) == 1
    err = capsys.readouterr().err
    assert "1 \\reserved left" in err and "1 \\todo left" in err
    done = TEX.replace("results 5", "results 6").replace("\\todo{later}", "Done.")
    done = done.replace(r"\reserved{8}{What will go here, in many words that do not count.}", "")
    tex.write_text(done)
    assert cb.check(tex, _aux(tmp_path, 4), final=True) == 0


def test_the_report_has_a_budget_for_every_section():
    report = Path(__file__).resolve().parents[1] / "report" / "report.tex"
    keys = [b.key for b in cb.budget_blocks(report.read_text())]
    assert keys == [
        "abstract",
        "intro",
        "methods",
        "data",
        "results-a",
        "results-b",
        "results-c",
        "discussion",
        "ethics",
        "ai-use",
    ]


def test_check_fails_when_the_appendix_text_runs_past_page_6(tmp_path, capsys):
    tex = tmp_path / "r.tex"
    tex.write_text(TEX.replace("results 5", "results 6"))
    aux = _aux(tmp_path, 4)
    line = "\\newlabel{appendix-end}{{}{PAGE}{}{section*.9}{}}\n"
    with aux.open("a") as f:
        f.write(line.replace("PAGE", "6"))
    assert cb.check(tex, aux, final=False) == 0
    aux.write_text(aux.read_text().replace("{{}{6}", "{{}{7}"))
    assert cb.check(tex, aux, final=False) == 1
    assert "shorten the AI use section" in capsys.readouterr().err


def test_total_counts_the_body_only(tmp_path, capsys):
    tex = tmp_path / "r.tex"
    after = "\\section*{Ethical risks}\n% budget: ethics 400\nSome words.\n% end budget: ethics\n"
    tex.write_text(
        TEX.replace("results 5", "results 6").replace("\\section*{Ethical risks}\n", after)
    )
    assert cb.check(tex, _aux(tmp_path, 4), final=False) == 0
    out = capsys.readouterr().out
    assert "ethics" in out
    body = next(line for line in out.splitlines() if line.startswith("body "))
    assert body.split()[1] == "26"  # 20 + 6: the ethics budget is left out
