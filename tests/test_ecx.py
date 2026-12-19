"""ECx (EC10/EC50/EC90) and numeric 5PL inversion."""

import json
import math
from pathlib import Path

import pytest

from assayfit import FitError, fit_dose_response
from assayfit.cli import main
from assayfit.models import logistic4, logistic5

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
DOSES = [10.0 ** (i / 2 - 2) for i in range(9)]  # 0.01 .. 100


def _clean(model="4pl", **params):
    fn = {"4pl": logistic4, "5pl": logistic5}[model]
    responses = [fn(math.log10(d), **params) for d in DOSES]
    return fit_dose_response(DOSES, responses, model=model)


def test_ecx50_equals_ec50_for_4pl():
    result = _clean(bottom=5.0, top=95.0, log_ec50=1.0, hillslope=1.2)
    assert result.ecx(50) == pytest.approx(result.ec50, rel=1e-9)
    assert result.ecx(50) == pytest.approx(10.0, rel=1e-6)


def test_ecx_ordering_and_known_value():
    # bottom 0, top 100, hill 1, EC50 10: EC90 = 90, EC10 = 10/9.
    result = _clean(bottom=0.0, top=100.0, log_ec50=1.0, hillslope=1.0)
    assert result.ecx(10) < result.ecx(50) < result.ecx(90)
    assert result.ecx(90) == pytest.approx(90.0, rel=1e-6)
    assert result.ecx(10) == pytest.approx(10.0 / 9.0, rel=1e-6)


def test_ecx_inhibition_curve_still_ordered():
    # Decreasing curve: response falls 95 -> 5 as dose rises.
    result = _clean(bottom=5.0, top=95.0, log_ec50=1.0, hillslope=-1.2)
    assert result.ecx(10) < result.ecx(50) < result.ecx(90)
    assert result.ecx(50) == pytest.approx(10.0, rel=1e-6)
    # EC10 is 10% of the way down: response 95 - 0.1 * 90 = 86.
    assert result.predict(math.log10(result.ecx(10))) == pytest.approx(86.0, abs=1e-6)


def test_ecx_5pl_half_max_is_not_location_parameter():
    result = _clean(
        model="5pl", bottom=0.0, top=100.0, log_ec50=1.0, hillslope=1.0, asym=0.4
    )
    # ec50 is 10 ** log_ec50 = 10; the true half-max dose is lower.
    assert result.ec50 == pytest.approx(10.0, rel=1e-4)
    half_max = result.ecx(50)
    assert half_max < result.ec50
    assert result.predict(math.log10(half_max)) == pytest.approx(50.0, abs=1e-6)
    assert result.ecx(10) < half_max < result.ecx(90)


def test_concentration_at_5pl_inverts_predict():
    result = _clean(
        model="5pl", bottom=5.0, top=95.0, log_ec50=1.0, hillslope=1.2, asym=2.0
    )
    for response in (20.0, 50.0, 80.0):
        dose = result.concentration_at(response)
        assert result.predict(math.log10(dose)) == pytest.approx(response, abs=1e-6)


def test_concentration_at_out_of_range_still_raises():
    result = _clean(
        model="5pl", bottom=5.0, top=95.0, log_ec50=1.0, hillslope=1.2, asym=2.0
    )
    with pytest.raises(FitError):
        result.concentration_at(95.0)
    with pytest.raises(FitError):
        result.concentration_at(1.0)


@pytest.mark.parametrize("percent", [0, 100, -10, 150, float("nan")])
def test_ecx_rejects_bad_percent(percent):
    result = _clean(bottom=5.0, top=95.0, log_ec50=1.0, hillslope=1.2)
    with pytest.raises(FitError):
        result.ecx(percent)


def test_cli_ecx_text(capsys):
    code = main(["fit", str(EXAMPLES / "dose_response.csv"), "--ecx", "10,50,90"])
    out = capsys.readouterr().out
    assert code == 0
    assert "ec10:" in out and "ec50:" in out and "ec90:" in out


def test_cli_ecx_json(capsys):
    code = main(
        ["fit", str(EXAMPLES / "dose_response.csv"), "--format", "json", "--ecx", "10,90"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert set(payload["ecx"]) == {"10", "90"}
    assert payload["ecx"]["10"] < payload["ec50"] < payload["ecx"]["90"]


def test_cli_ecx_grouped(capsys):
    code = main(
        [
            "fit",
            str(EXAMPLES / "grouped_dose_response.csv"),
            "--group-by",
            "compound",
            "--format",
            "json",
            "--ecx",
            "90",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert all(g["ecx"]["90"] > g["ec50"] for g in payload["groups"])


@pytest.mark.parametrize("raw", ["0", "100", "abc", "10,,x"])
def test_cli_ecx_bad_value_exit_2(raw):
    assert main(["fit", str(EXAMPLES / "dose_response.csv"), "--ecx", raw]) == 2
