"""CNN rows of Table 2, on simulated results (never the real ones)."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package
sys.path.insert(0, str(Path(__file__).resolve().parent))  # the simulated results

from test_table2 import _results

from experiments import table2

A = table2.ALPHA
SEED_POISON = 0.999  # every per-seed value: the table must never show it


def _cnn(oracle: dict, chance: tuple = ()) -> dict:
    """CNN result shaped like the oracle result: same cells, key "cnn", 0.002 above.

    "cnn" holds the summary over seeds; "cnn_by_seed" holds per-seed values set to
    SEED_POISON. Each row has 3 networks, listed twice (once per judged part); those of
    the conditions in chance end at a validation loss of ln 2, the others at 0.01.
    """
    cnn = copy.deepcopy(oracle)
    cnn["experiment"] = "cnn_oracle"
    seed = 0
    for name, cond in cnn["conditions"].items():
        for row in cond["oracle"].values():
            row.pop("logistic_by_C", None)
            loss = 0.6931 if name in chance else 0.01
            row["models"] = [{"seed": seed + k, "val_loss": loss} for k in range(3)] * 2
            seed += 3
            by_fake = row.pop("logistic")
            by_seed = copy.deepcopy(by_fake)
            for fk, res in by_fake.items():
                c = res[A]["conformal"]
                c["p_fa"] = round(c["p_fa"] + 0.002, 6)
                c["p_fa_range"] = [c["p_fa"] - 0.001, c["p_fa"] + 0.01]
                c["p_miss_range"] = [c["p_miss"], c["p_miss"] + 0.003]
                by_seed[fk][A]["conformal"]["p_fa"] = SEED_POISON
            row["cnn"] = by_fake
            row["cnn_by_seed"] = {str(s): by_seed for s in range(3)}
    return cnn


def _with_cnn(chance: tuple = ()) -> dict:
    results = _results()
    results["cnn"] = _cnn(results["oracle"], chance)
    return results


def test_cnn_rows_read_the_summary_over_seeds():
    same, other = (cells for _, cells in table2.oracle_rows(_with_cnn()["cnn"], "cnn", "CNN"))
    cell = same["iPhone"]
    assert cell.p_fa == (pytest.approx(0.012),)
    assert cell.p_miss == (0.05,)
    assert cell.ci == (0.0, 0.02)  # interval of the median seed, as written in the result
    assert cell.seeds == (pytest.approx((0.011, 0.022)), pytest.approx((0.05, 0.053)))
    assert other["otsu+unsharp"].p_fa == (pytest.approx(0.702),)


def test_per_seed_results_are_never_read():
    blocks, _ = table2.build(_with_cnn())
    values = [v for _, rows in blocks for _, cells in rows for c in cells.values() for v in c.p_fa]
    assert SEED_POISON not in values


def test_cnn_cells_follow_the_same_reading_as_the_logistic():
    results = _with_cnn()
    logistic = table2.oracle_rows(results["oracle"])
    cnn = table2.oracle_rows(results["cnn"], model="cnn", label="CNN")
    for (_, log_cells), (_, cnn_cells) in zip(logistic, cnn):
        for col in table2.COLUMNS:
            expected = tuple(pytest.approx(v + 0.002) for v in log_cells[col].p_fa)
            assert cnn_cells[col].p_fa == expected


def test_scanner_columns_give_the_range_of_the_medians():
    same, _ = (cells for _, cells in table2.oracle_rows(_with_cnn()["cnn"], "cnn", "CNN"))
    assert same["scanner_same"].p_fa == pytest.approx((0.012, 0.042))
    assert same["scanner_same"].seeds is None and same["scanner_same"].ci is None


def test_build_adds_the_cnn_same_condition_row_only_when_the_result_exists():
    blocks, _ = table2.build(_results())
    labels = [label for label, _ in blocks[2][1]]
    assert not any(label.startswith("CNN") for label in labels)
    blocks, _ = table2.build(_with_cnn())
    labels = [label for label, _ in blocks[2][1]]
    assert labels[2:] == ["CNN, same condition"]


def test_cells_where_every_network_stayed_at_chance_are_marked():
    phones = tuple(f"mobile {ph}" for ph in table2.PHONES)
    blocks, facts = table2.build(_with_cnn(chance=(*phones, "scanner HPI55")))
    cells = dict(blocks[2][1])["CNN, same condition"]
    assert cells["iPhone"].failed and cells["Samsung"].failed
    # scanner range over two printers: one of them learned, so the range is not marked
    assert not cells["scanner_same"].failed
    assert not cells["otsu+unsharp"].failed
    logistic = dict(blocks[2][1])["logistic, same condition"]
    assert not any(c.failed for c in logistic.values())
    # networks counted once each: 4 phone rows share 4 x 3 seeds here, 5 scanner rows
    assert facts["cnn_networks"] == (4 * 3 + 5 * 3, 4 * 3 + 10 * 3 + 4 * 3)
    tex = table2.render(blocks, facts, {})
    cnn_line = next(line for line in tex.splitlines() if line.strip().startswith("CNN"))
    assert cnn_line.count("$^{*}$") == 2
    assert "No seed left chance level" in tex and "27 of the 54 networks" in tex


def test_bold_is_unchanged_by_the_cnn_rows():
    without, by_c = table2.build(_results())
    with_cnn, _ = table2.build(_with_cnn())
    assert table2.best_fake_free(with_cnn[:2]) == table2.best_fake_free(without[:2])
    tex = table2.render(with_cnn, by_c, {"x.json": "abc"})
    cnn_lines = [line for line in tex.splitlines() if line.strip().startswith("CNN")]
    assert len(cnn_lines) == 1 and all(r"\textbf" not in line for line in cnn_lines)


def test_cnn_cell_shows_the_seed_ranges_in_brackets():
    cell = table2.Cell((0.042,), (0.05,), (0.031, 0.06), ((0.031, 0.06), (0.048, 0.05)))
    tex = table2.cell_tex(cell, False)
    assert r"{4.2\,{\tiny[3.1--6.0]}}" in tex
    assert "{[3.1, 6.0]}{5.0 [4.8--5.0]}" in tex


def test_seed_note_only_with_cnn_rows():
    blocks, by_c = table2.build(_results())
    assert "training seeds" not in table2.render(blocks, by_c, {})
    blocks, by_c = table2.build(_with_cnn())
    assert "CNN: median of 3 training seeds" in table2.render(blocks, by_c, {})


def _write_inputs(tmp_path, results):
    argv = []
    for name, res in results.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(res))
        argv += [f"--{name}", str(path)]
    return argv


def test_main_without_cnn_result_writes_no_cnn_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(table2, "ROOT", tmp_path)
    assert table2.main(_write_inputs(tmp_path, _results())) == 0
    tex = (tmp_path / "report" / "table2.tex").read_text()
    assert "CNN" not in tex
    assert "no cnn_oracle test-stage result" in capsys.readouterr().out


def test_main_with_cnn_result_writes_the_cnn_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(table2, "ROOT", tmp_path)
    assert table2.main(_write_inputs(tmp_path, _with_cnn())) == 0
    tex = (tmp_path / "report" / "table2.tex").read_text()
    assert "CNN, same condition" in tex and "%   cnn.json: git abc" in tex


def test_default_cnn_input_is_the_result_of_the_frozen_config(tmp_path, monkeypatch):
    monkeypatch.setattr(table2, "ROOT", tmp_path)
    assert table2.default_path("cnn") is None  # no config
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "cnn_oracle.yaml").write_text("seed: 0\n")
    assert table2.default_path("cnn") is None  # config, but not run
    path = table2.result_path("cnn")
    assert path.name.startswith("cnn_oracle_") and path.name.endswith("_test.json")
    path.parent.mkdir()
    path.write_text("{}")
    assert table2.default_path("cnn") == path
    with pytest.raises(FileNotFoundError):
        table2.default_path("detection")  # a source that is not optional


def test_a_development_cnn_result_is_refused(tmp_path):
    path = tmp_path / "cnn.json"
    path.write_text(json.dumps({**_with_cnn()["cnn"], "stage": "dev"}))
    with pytest.raises(SystemExit, match="not a test-stage result"):
        table2.load(path, "cnn_oracle")
