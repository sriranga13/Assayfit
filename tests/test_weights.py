"""Tests for weighted least-squares fitting (``--weight 1/y`` / ``1/y2``)."""

import json
import math
import random

import pytest

from assayfit.fit import FitError, bootstrap_ec50_ci, fit_dose_response
from assayfit.models import logistic4

TRUTH = dict(bottom=0.0, top=100.0, log_ec50=1.0, hillslope=1.0)


def _heteroscedastic(seed, rel=0.08, n_doses=13):
    """4PL data whose noise sd grows with the signal (relative error).

    This is the plate-reader norm: the top of the curve is noisier in
    absolute terms than the bottom, so an unweighted fit lets the noisy
    top dominate the EC50.
    """
    rng = random.Random(seed)
    doses = [10 ** (-1 + 3 * i / (n_doses - 1)) for i in range(n_doses)]
    ys = []
    for d in doses:
        true = logistic4(math.log10(d), **TRUTH)
        ys.append(true + rng.gauss(0.0, rel * max(true, 1.0)))
    return doses, ys


def _mean_log_error(weighting, seeds=range(10)):
    errs = []
    for seed in seeds:
        doses, ys = _heteroscedastic(seed)
        result = fit_dose_response(doses, ys, model="4pl", weighting=weighting)
        errs.append(abs(math.log10(result.ec50 / 10.0)))
    return sum(errs) / len(errs)


def test_weighted_fit_beats_unweighted_on_heteroscedastic_data():
    # Calibrated 2026-11-16 (10 seeded realizations, 8% relative noise):
    # unweighted mean |log10 error| 0.085, 1/y 0.071, 1/y2 0.050. The
    # thresholds below leave margin on both numbers.
    unweighted = _mean_log_error("none")
    weighted = _mean_log_error("1/y2")
    assert weighted < 0.065
    assert weighted < 0.8 * unweighted
    assert _mean_log_error("1/y") < unweighted


def test_default_weighting_is_none_and_unchanged():
    doses = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    ys = [logistic4(math.log10(d), **TRUTH) for d in doses]
    result = fit_dose_response(doses, ys)
    assert result.weighting == "none"
    assert result.weighted_sse == pytest.approx(result.sse)
    assert result.ec50 == pytest.approx(10.0, rel=1e-6)


def test_weighted_result_reports_weighting_and_weighted_sse():
    doses, ys = _heteroscedastic(seed=3)
    result = fit_dose_response(doses, ys, model="4pl", weighting="1/y2")
    assert result.weighting == "1/y2"
    assert result.weighted_sse is not None
    assert result.weighted_sse != pytest.approx(result.sse)
    # Unweighted goodness-of-fit is still reported, so fits stay comparable.
    assert 0.0 < result.r_squared <= 1.0


def test_weighting_rejects_unknown_values():
    doses, ys = _heteroscedastic(seed=0)
    with pytest.raises(FitError):
        fit_dose_response(doses, ys, weighting="1/y3")


def test_weighting_handles_zero_responses():
    # A response at zero (bottom of the curve) must not blow up 1/y2:
    # the 1%-of-span floor keeps the weight finite.
    doses = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    ys = [0.0, 2.0, 9.0, 25.0, 50.0, 75.0, 91.0, 97.0, 99.0]
    result = fit_dose_response(doses, ys, model="4pl", weighting="1/y2")
    assert math.isfinite(result.ec50) and result.ec50 > 0


def test_bootstrap_works_on_weighted_fit():
    doses, ys = _heteroscedastic(seed=5)
    result = fit_dose_response(doses, ys, model="4pl", weighting="1/y2")
    lo, hi = bootstrap_ec50_ci(result, doses, ys, n_boot=50, seed=0)
    assert 0 < lo < result.ec50 < hi
    assert hi / lo < 3.0


def test_cli_weight_flag(tmp_path, capsys):
    csv = tmp_path / "doses.csv"
    doses, ys = _heteroscedastic(seed=3)
    csv.write_text("dose,response\n" + "\n".join(f"{d},{y}" for d, y in zip(doses, ys)))
    from assayfit.cli import main

    assert main(["fit", str(csv), "--format", "json", "--weight", "1/y2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["weighting"] == "1/y2"
    assert payload["weighted_sse"] is not None
    assert payload["ec50"] == pytest.approx(10.0, rel=0.25)
