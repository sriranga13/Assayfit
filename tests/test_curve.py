"""Tests for fitted-curve export (FitResult.fitted_curve, --curve-out)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from assayfit import FitError, fit_dose_response
from assayfit.io import write_fitted_curve
from assayfit.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

DOSES = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
# Clean 4PL: bottom 5, top 95, EC50 10, hillslope 1.
RESPONSES = [5.0 + 90.0 / (1.0 + (10.0 / d)) for d in DOSES]


def _fit():
    return fit_dose_response(DOSES, RESPONSES, model="4pl")


def test_curve_endpoints_match_model():
    result = _fit()
    curve = result.fitted_curve(0.1, 3000.0, n_points=50)
    assert len(curve) == 50
    assert curve[0][0] == pytest.approx(0.1)
    assert curve[-1][0] == pytest.approx(3000.0)
    # Each point is the model evaluated at that dose.
    for dose, fitted in curve:
        assert fitted == pytest.approx(result.predict(math.log10(dose)), abs=1e-9)


def test_curve_log_spacing_and_monotonic():
    result = _fit()
    curve = result.fitted_curve(0.1, 1000.0, n_points=10)
    ratios = [curve[i + 1][0] / curve[i][0] for i in range(len(curve) - 1)]
    assert all(r == pytest.approx(ratios[0], rel=1e-9) for r in ratios)
    # Hillslope is +1 and top > bottom, so the curve rises with dose.
    assert all(curve[i + 1][1] > curve[i][1] for i in range(len(curve) - 1))
    # Ends sit near the asymptotes for this clean fit.
    assert curve[0][1] == pytest.approx(5.0, abs=1.0)
    assert curve[-1][1] == pytest.approx(95.0, abs=1.0)


def test_curve_bad_bounds_rejected():
    result = _fit()
    with pytest.raises(FitError):
        result.fitted_curve(0.0, 100.0)
    with pytest.raises(FitError):
        result.fitted_curve(100.0, 10.0)
    with pytest.raises(FitError):
        result.fitted_curve(0.1, 100.0, n_points=1)


def test_write_curve_csv_round_trip(tmp_path):
    result = _fit()
    curve = result.fitted_curve(0.1, 3000.0, n_points=25)
    out = tmp_path / "curve.csv"
    write_fitted_curve(str(out), curve)
    with open(out, newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["dose", "fitted_response"]
    assert len(rows) == 26
    assert float(rows[1][0]) == pytest.approx(0.1)
    assert float(rows[-1][0]) == pytest.approx(3000.0)
    assert all(len(r) == 2 for r in rows[1:])


def test_write_curve_bad_path():
    with pytest.raises(ValueError):
        write_fitted_curve("/nonexistent-dir-xyz/curve.csv", [(1.0, 2.0)])


def test_cli_curve_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "curve.csv"
    rc = main(["fit", str(EXAMPLES / "dose_response_noisy.csv"),
               "--curve-out", str(out), "--curve-points", "25"])
    assert rc == 0
    with open(out, newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["dose", "fitted_response"]
    assert len(rows) == 26


def test_cli_curve_json_reports_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "curve.csv"
    rc = main(["fit", str(EXAMPLES / "dose_response.csv"), "--format", "json",
               "--curve-out", str(out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["curve_file"] == str(out)
    assert payload["curve_points"] == 100
    assert out.exists()


def test_cli_curve_bad_points(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["fit", str(EXAMPLES / "dose_response.csv"),
               "--curve-out", str(tmp_path / "c.csv"), "--curve-points", "5"])
    assert rc == 2
    assert not (tmp_path / "c.csv").exists()


def test_cli_curve_bad_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["fit", str(EXAMPLES / "dose_response.csv"),
               "--curve-out", "/nonexistent-dir-xyz/c.csv"])
    assert rc == 2
