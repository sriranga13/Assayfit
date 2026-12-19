"""Tests for fitting, metrics, and error handling."""

import math
import random

import pytest

from assayfit.fit import FitError, fit_dose_response
from assayfit.metrics import aic, r_squared, rmse
from assayfit.models import logistic4, logistic5

TRUTH = dict(bottom=5.0, top=95.0, log_ec50=1.0, hillslope=1.2)
DOSES = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


def _synthetic(noise=0.0, seed=7):
    rng = random.Random(seed)
    ys = []
    for d in DOSES:
        y = logistic4(math.log10(d), **TRUTH)
        if noise:
            y += rng.gauss(0.0, noise)
        ys.append(y)
    return DOSES, ys


def test_fit_recovers_exact_params_on_clean_data():
    doses, ys = _synthetic()
    result = fit_dose_response(doses, ys)
    assert result.r_squared == pytest.approx(1.0, abs=1e-6)
    assert result.ec50 == pytest.approx(10.0, rel=1e-3)
    assert result.params["bottom"] == pytest.approx(5.0, abs=0.5)
    assert result.params["top"] == pytest.approx(95.0, abs=0.5)
    assert result.params["hillslope"] == pytest.approx(1.2, abs=0.05)


def test_fit_recovers_params_on_noisy_data():
    doses, ys = _synthetic(noise=1.5)
    result = fit_dose_response(doses, ys)
    assert result.r_squared > 0.99
    assert result.ec50 == pytest.approx(10.0, rel=0.25)
    assert result.params["hillslope"] == pytest.approx(1.2, abs=0.4)


def test_fit_inhibitory_curve_negative_hillslope():
    truth = dict(bottom=5.0, top=95.0, log_ec50=1.0, hillslope=-1.4)
    ys = [logistic4(math.log10(d), **truth) for d in DOSES]
    result = fit_dose_response(DOSES, ys)
    assert result.params["hillslope"] == pytest.approx(-1.4, abs=0.1)
    assert result.ec50 == pytest.approx(10.0, rel=1e-3)


def test_fit_3pl_and_5pl():
    ys3 = [95.0 / (1.0 + 10.0 ** ((1.0 - math.log10(d)) * 1.0)) for d in DOSES]
    r3 = fit_dose_response(DOSES, ys3, model="3pl")
    assert r3.ec50 == pytest.approx(10.0, rel=1e-2)
    ys5 = [logistic5(math.log10(d), 5.0, 95.0, 1.0, 1.2, 0.6) for d in DOSES]
    r5 = fit_dose_response(DOSES, ys5, model="5pl")
    assert r5.r_squared == pytest.approx(1.0, abs=1e-4)


def test_concentration_at_matches_ec50():
    doses, ys = _synthetic()
    result = fit_dose_response(doses, ys)
    midpoint = (TRUTH["bottom"] + TRUTH["top"]) / 2.0
    assert result.concentration_at(midpoint) == pytest.approx(10.0, rel=1e-2)


def test_fit_rejects_bad_inputs():
    with pytest.raises(FitError):
        fit_dose_response([1.0, 2.0], [3.0, 4.0])  # too few points
    with pytest.raises(FitError):
        fit_dose_response([1.0, 2.0, 3.0, 4.0, 5.0], [10.0] * 5)  # constant
    with pytest.raises(FitError):
        fit_dose_response([0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0])  # dose <= 0
    with pytest.raises(FitError):
        fit_dose_response([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0, 5.0])  # <3 doses
    with pytest.raises(FitError):
        fit_dose_response(DOSES, [1.0] * 9, model="9pl")


def test_metrics():
    assert rmse([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    assert r_squared([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert r_squared([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]) == 0.0
    assert aic(10, 100.0, 4) < aic(10, 100.0, 5)  # same fit, more params -> worse AIC
    with pytest.raises(ValueError):
        rmse([1.0], [1.0, 2.0])
