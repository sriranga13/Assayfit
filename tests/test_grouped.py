"""Tests for grouped batch fitting (--group-by, fit_grouped)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from assayfit import FitError, fit_grouped
from assayfit.io import LoadedData, read_grouped_dose_response
from assayfit.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

DOSES = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


def _responses(ec50: float) -> list[float]:
    # Clean 4PL: bottom 0, top 100, hillslope 1.
    return [100.0 * d / (d + ec50) for d in DOSES]


def _write_grouped_csv(tmp_path, rows, header=("compound", "dose", "response")):
    path = tmp_path / "grouped.csv"
    path.write_text("\n".join([",".join(header)] + [",".join(map(str, r)) for r in rows]) + "\n")
    return path


def test_read_grouped_splits_and_orders(tmp_path):
    rows = [("B", d, r) for d, r in zip(DOSES, _responses(100.0))]
    rows += [("A", d, r) for d, r in zip(DOSES, _responses(10.0))]
    path = _write_grouped_csv(tmp_path, rows)
    grouped = read_grouped_dose_response(str(path))
    # First-seen order: B before A, even though A sorts first.
    assert list(grouped.groups) == ["B", "A"]
    assert len(grouped.groups["B"].doses) == 9
    assert grouped.groups["A"].doses == DOSES
    assert grouped.skipped == 0


def test_read_grouped_skips_blank_group_and_bad_rows(tmp_path):
    rows = [("A", d, r) for d, r in zip(DOSES, _responses(10.0))]
    rows.append(("", 1.0, 50.0))  # blank group
    rows.append(("A", "oops", 50.0))  # non-numeric dose
    rows.append(("A", 1.0, "ND"))  # censored response, never coerced to zero
    rows.append(("", "", ""))  # fully blank row, ignored entirely
    path = _write_grouped_csv(tmp_path, rows)
    grouped = read_grouped_dose_response(str(path))
    assert list(grouped.groups) == ["A"]
    assert len(grouped.groups["A"].doses) == 9
    assert grouped.skipped == 3


def test_read_grouped_missing_column(tmp_path):
    path = _write_grouped_csv(tmp_path, [(1.0, 50.0, "A")], header=("dose", "response"))
    with pytest.raises(ValueError, match="missing column"):
        read_grouped_dose_response(str(path))


def test_read_grouped_no_usable_rows(tmp_path):
    path = _write_grouped_csv(tmp_path, [("", 1.0, 50.0)])
    with pytest.raises(ValueError, match="no usable rows"):
        read_grouped_dose_response(str(path))


def test_fit_grouped_recovers_each_ec50():
    groups = {
        "A": LoadedData(DOSES, _responses(10.0), 0),
        "B": LoadedData(DOSES, _responses(100.0), 0),
        "C": LoadedData(DOSES, _responses(1.0), 0),
    }
    results = fit_grouped(groups)
    assert [g.group for g in results] == ["A", "B", "C"]
    assert all(g.ok for g in results)
    assert results[0].result.ec50 == pytest.approx(10.0, rel=1e-4)
    assert results[1].result.ec50 == pytest.approx(100.0, rel=1e-4)
    assert results[2].result.ec50 == pytest.approx(1.0, rel=1e-4)
    assert all(g.result.r_squared == pytest.approx(1.0) for g in results)


def test_fit_grouped_one_failure_does_not_kill_batch():
    groups = {
        "good": LoadedData(DOSES, _responses(10.0), 0),
        "tiny": LoadedData([1.0, 10.0, 100.0], [10.0, 50.0, 90.0], 0),
    }
    results = fit_grouped(groups)
    assert results[0].ok
    assert not results[1].ok
    assert "at least 5 points" in results[1].error
    assert results[1].result is None


def test_fit_grouped_all_fail_raises():
    groups = {"tiny": LoadedData([1.0, 10.0], [10.0, 50.0], 0)}
    with pytest.raises(FitError, match="no group could be fit"):
        fit_grouped(groups)


def test_fit_grouped_empty_raises():
    with pytest.raises(FitError, match="at least one group"):
        fit_grouped({})


def test_fit_grouped_compare_picks_per_group():
    groups = {
        "A": LoadedData(DOSES, _responses(10.0), 0),
        "B": LoadedData(DOSES, _responses(100.0), 0),
    }
    results = fit_grouped(groups, compare=True)
    assert all(g.ok for g in results)
    assert all(g.comparison is not None for g in results)
    assert all(len(g.comparison.results) == 3 for g in results)
    # Clean data with bottom exactly 0: 3PL (bottom fixed at 0) fits
    # exactly with one fewer parameter, so AICc may prefer it over 4PL.
    assert all(g.result.model in ("3pl", "4pl") for g in results)
    assert results[0].result.ec50 == pytest.approx(10.0, rel=1e-4)
    assert results[1].result.ec50 == pytest.approx(100.0, rel=1e-4)


def test_cli_grouped_text(tmp_path, capsys):
    rc = main(["fit", str(EXAMPLES / "grouped_dose_response.csv"),
               "--group-by", "compound"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "3 of 3 group(s) fit" in out
    assert "compound-A: ec50 10" in out
    assert "compound-B: ec50 100" in out
    assert "compound-C: ec50 1" in out


def test_cli_grouped_json(tmp_path, capsys):
    rc = main(["fit", str(EXAMPLES / "grouped_dose_response.csv"),
               "--group-by", "compound", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["group_by"] == "compound"
    assert len(payload["groups"]) == 3
    by_name = {g["group"]: g for g in payload["groups"]}
    assert by_name["compound-A"]["ec50"] == pytest.approx(10.0, rel=1e-4)
    assert by_name["compound-B"]["ec50"] == pytest.approx(100.0, rel=1e-4)
    assert by_name["compound-C"]["ec50"] == pytest.approx(1.0, rel=1e-4)


def test_cli_grouped_reports_failed_group(tmp_path, capsys):
    rows = [("good", d, r) for d, r in zip(DOSES, _responses(10.0))]
    rows += [("tiny", 1.0, 10.0), ("tiny", 10.0, 50.0), ("tiny", 100.0, 90.0)]
    path = _write_grouped_csv(tmp_path, rows)
    rc = main(["fit", str(path), "--group-by", "compound"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1 of 2 group(s) fit" in out
    assert "tiny: FAILED:" in out


def test_cli_grouped_rejects_single_curve_options(tmp_path, capsys):
    csv_path = str(EXAMPLES / "grouped_dose_response.csv")
    for extra in (["--curve-out", str(tmp_path / "c.csv")],
                  ["--bootstrap", "20"],
                  ["--predict", "50"]):
        rc = main(["fit", csv_path, "--group-by", "compound", *extra])
        assert rc == 2
        assert "does not apply with --group-by" in capsys.readouterr().err


def test_cli_grouped_missing_column(tmp_path, capsys):
    rc = main(["fit", str(EXAMPLES / "dose_response.csv"),
               "--group-by", "compound"])
    assert rc == 2
    assert "missing column" in capsys.readouterr().err
