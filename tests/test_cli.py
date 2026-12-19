"""Tests for the CLI and CSV loading."""

import json
import math
import subprocess
import sys

import pytest

from assayfit.cli import main
from assayfit.io import read_dose_response
from assayfit.models import logistic4


@pytest.fixture()
def example_csv(tmp_path):
    path = tmp_path / "dose.csv"
    rows = ["dose,response"]
    for dose in [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]:
        rows.append(f"{dose},{logistic4(math.log10(dose), 5.0, 95.0, 1.0, 1.2):.4f}")
    path.write_text("\n".join(rows) + "\n")
    return str(path)


def test_cli_fit_text(example_csv, capsys):
    assert main(["fit", example_csv]) == 0
    out = capsys.readouterr().out
    assert "ec50:" in out
    assert "r_squared:" in out


def test_cli_fit_json(example_csv, capsys):
    assert main(["fit", example_csv, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "4pl"
    assert payload["ec50"] == pytest.approx(10.0, rel=1e-2)
    assert payload["r_squared"] > 0.999


def test_cli_fit_json_with_bootstrap(example_csv, capsys):
    assert main(["fit", example_csv, "--format", "json", "--bootstrap", "50"]) == 0
    payload = json.loads(capsys.readouterr().out)
    lo, hi = payload["ec50_ci_95"]
    assert 0 < lo < payload["ec50"] < hi
    assert payload["ec50_ci_bootstrap_n"] == 50


def test_cli_fit_text_with_bootstrap(example_csv, capsys):
    assert main(["fit", example_csv, "--bootstrap", "50"]) == 0
    assert "ec50 95% CI:" in capsys.readouterr().out


def test_cli_fit_with_predict(example_csv, capsys):
    assert main(["fit", example_csv, "--predict", "50"]) == 0
    assert "response 50 -> dose" in capsys.readouterr().out


def test_cli_predict_subcommand(example_csv, capsys):
    assert main(["predict", example_csv, "50"]) == 0
    assert float(capsys.readouterr().out.strip()) == pytest.approx(10.0, rel=1e-2)


def test_cli_missing_file_returns_2(capsys):
    assert main(["fit", "no-such-file.csv"]) == 2


def test_cli_constant_response_returns_1(tmp_path, capsys):
    path = tmp_path / "flat.csv"
    path.write_text("dose,response\n" + "".join(f"{d},10.0\n" for d in [1, 2, 3, 4, 5]))
    assert main(["fit", str(path)]) == 1


def test_cli_predict_out_of_range_returns_1(example_csv, capsys):
    assert main(["predict", example_csv, "500"]) == 1


def test_read_skips_non_numeric_rows(tmp_path):
    path = tmp_path / "messy.csv"
    path.write_text("dose,response\n1,10\nBAD,20\n2,30\n\n3,ND\n")
    data = read_dose_response(str(path))
    assert data.doses == [1.0, 2.0]
    assert data.responses == [10.0, 30.0]
    assert data.skipped == 2


def test_read_missing_column(tmp_path):
    path = tmp_path / "nocol.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing column"):
        read_dose_response(str(path))


def test_entry_point_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
