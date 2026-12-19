"""Tests for AICc model comparison (compare_models)."""

import math
import random

import pytest

from assayfit import compare_models
from assayfit.fit import FitError
from assayfit.metrics import aic, aicc
from assayfit.models import logistic3, logistic4, logistic5

DOSES = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
XS = [math.log10(d) for d in DOSES]


def _gen(fn, noise, seed):
    rng = random.Random(seed)
    return [fn(x) + rng.gauss(0, noise) for x in XS]


def test_aicc_exceeds_aic_and_grows_with_k():
    # Same SSE: the correction term grows with k and shrinks with n.
    assert aicc(20, 100.0, 4) > aic(20, 100.0, 4)
    assert aicc(20, 100.0, 5) - aic(20, 100.0, 5) > aicc(20, 100.0, 3) - aic(20, 100.0, 3)
    assert aicc(100, 100.0, 4) - aic(100, 100.0, 4) < aicc(10, 100.0, 4) - aic(10, 100.0, 4)


def test_aicc_infinite_when_params_meet_points():
    assert aicc(6, 10.0, 5) == float("inf")  # n - k - 1 == 0
    assert aicc(5, 10.0, 5) == float("inf")
    assert math.isfinite(aicc(7, 10.0, 5))


def test_true_4pl_data_prefers_4pl():
    # Calibration: 10/10 seeds at noise=1. Assert a strong majority.
    wins = 0
    for seed in range(5):
        ys = _gen(lambda x: logistic4(x, 5, 100, 1.0, 1.0), 1.0, seed)
        if compare_models(DOSES, ys).best.model == "4pl":
            wins += 1
    assert wins >= 4


def test_true_3pl_data_prefers_3pl():
    # Calibration: 8/10 seeds at noise=1 and noise=3.
    wins = 0
    for seed in range(5):
        ys = _gen(lambda x: logistic3(x, 100, 1.0, 1.0), 1.0, seed)
        if compare_models(DOSES, ys).best.model == "3pl":
            wins += 1
    assert wins >= 3


def test_clean_5pl_data_prefers_5pl():
    # Noiseless asymmetric data: only 5PL can represent it exactly.
    ys = [logistic5(x, 5, 100, 1.0, 1.0, 0.4) for x in XS]
    comp = compare_models(DOSES, ys)
    assert comp.best.model == "5pl"
    assert comp.weights[0] > 0.9


def test_noisy_5pl_data_still_recovers_ec50():
    # At n=10 with noise, AICc often (correctly) prefers the 4PL
    # approximation. Note the truth here: for a 5PL with asym=0.4 the
    # half-maximal dose is ~2.15, not 10 (log_ec50 is the location
    # parameter, not the half-max point, when asym != 1). The winning
    # fit's EC50 must land near that half-max dose.
    true_half_max = 10 ** (1 - math.log10(2**2.5 - 1))  # ~2.15
    for seed in range(3):
        ys = _gen(lambda x: logistic5(x, 5, 100, 1.0, 1.0, 0.4), 1.0, seed)
        comp = compare_models(DOSES, ys)
        assert 0.6 * true_half_max < comp.best.ec50 < 2.2 * true_half_max


def test_ranking_invariants():
    ys = _gen(lambda x: logistic4(x, 5, 100, 1.0, 1.0), 1.0, 0)
    comp = compare_models(DOSES, ys)
    assert len(comp.results) == 3
    assert comp.delta_aicc[0] == 0.0
    assert comp.delta_aicc == sorted(comp.delta_aicc)
    assert abs(sum(comp.weights) - 1.0) < 1e-9
    assert comp.weights[0] >= comp.weights[-1]
    assert comp.best is comp.results[0]


def test_unfittable_candidate_is_skipped():
    # 5 points: 5PL needs 6, so it is skipped, not fatal.
    doses = DOSES[:5]
    ys = [logistic4(math.log10(d), 5, 100, 1.0, 1.0) for d in doses]
    comp = compare_models(doses, ys)
    assert {r.model for r in comp.results} == {"3pl", "4pl"}


def test_compare_rejects_bad_model_lists():
    ys = _gen(lambda x: logistic4(x, 5, 100, 1.0, 1.0), 1.0, 0)
    with pytest.raises(FitError):
        compare_models(DOSES, ys, models=("4pl",))
    with pytest.raises(FitError):
        compare_models(DOSES, ys, models=("4pl", "4pl"))
    with pytest.raises(FitError):
        compare_models(DOSES, ys, models=("4pl", "9pl"))


def test_compare_subset_and_weighting():
    ys = _gen(lambda x: logistic4(x, 5, 100, 1.0, 1.0), 1.0, 0)
    comp = compare_models(DOSES, ys, models=("3pl", "4pl"), weighting="1/y2")
    assert len(comp.results) == 2
    assert all(r.weighting == "1/y2" for r in comp.results)
