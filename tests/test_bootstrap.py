"""Tests for the bootstrap EC50 confidence interval."""

import json
import math
import random

import pytest

from assayfit.fit import FitError, bootstrap_ec50_ci, fit_dose_response
from assayfit.models import logistic4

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


def test_ci_contains_fitted_ec50_on_noisy_data():
    doses, ys = _synthetic(noise=1.5)
    result = fit_dose_response(doses, ys)
    lo, hi = bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=0)
    assert 0 < lo < result.ec50 < hi
    assert hi / lo < 2.0  # sane width for this noise level


def test_ci_covers_truth_most_of_the_time():
    # Coverage over independent noise realizations: a 95% interval will
    # miss sometimes, but with the residual rescaling it should cover the
    # true EC50 in most realizations (Monte Carlo: 17/20 at both noise 0.2
    # and 1.5, so 7/10 leaves margin).
    covered = 0
    for seed in range(100, 110):
        doses, ys = _synthetic(noise=1.5, seed=seed)
        result = fit_dose_response(doses, ys)
        lo, hi = bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=0)
        covered += lo <= 10.0 <= hi
    assert covered >= 7


def test_ci_is_narrow_on_clean_data():
    doses, ys = _synthetic(noise=0.2)
    result = fit_dose_response(doses, ys)
    lo, hi = bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=0)
    assert lo <= result.ec50 <= hi
    assert hi / lo < 2.0  # near-clean data -> tight interval


def test_ci_is_deterministic_for_a_seed():
    doses, ys = _synthetic(noise=1.5)
    result = fit_dose_response(doses, ys)
    first = bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=42)
    second = bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=42)
    assert first == second
    other = bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=43)
    assert other != first  # a different seed resamples differently


def test_ci_rejects_bad_inputs():
    doses, ys = _synthetic(noise=1.5)
    result = fit_dose_response(doses, ys)
    with pytest.raises(FitError):
        bootstrap_ec50_ci(result, doses, ys, n_boot=5)
    with pytest.raises(FitError):
        bootstrap_ec50_ci(result, doses, ys, n_boot=100, alpha=0.6)
    with pytest.raises(FitError):
        bootstrap_ec50_ci(result, doses[:-1], ys[:-1])
    with pytest.raises(FitError):
        bootstrap_ec50_ci(result, doses, ys, n_boot=100, alpha=0.0)


def test_ci_refuses_zero_residuals():
    doses, ys = _synthetic(noise=0.0)
    result = fit_dose_response(doses, ys)
    # Clean data fits exactly: residuals are (near-)zero, nothing to resample.
    with pytest.raises(FitError):
        bootstrap_ec50_ci(result, doses, ys, n_boot=100, seed=0)
