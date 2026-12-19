"""Tests for logistic models and inverses."""

import math

import pytest

from assayfit.models import inverse4, logistic3, logistic4, logistic5


def test_logistic4_midpoint_is_halfway():
    # At x == log_ec50 the curve is exactly midway between bottom and top.
    assert logistic4(1.0, 5.0, 95.0, 1.0, 1.5) == pytest.approx(50.0)


def test_logistic4_saturates_at_extremes():
    assert logistic4(-10.0, 5.0, 95.0, 1.0, 1.0) == pytest.approx(5.0, abs=1e-6)
    assert logistic4(10.0, 5.0, 95.0, 1.0, 1.0) == pytest.approx(95.0, abs=1e-6)


def test_logistic4_negative_hillslope_decreases():
    assert logistic4(-1.0, 0.0, 100.0, 0.0, -1.0) > logistic4(1.0, 0.0, 100.0, 0.0, -1.0)


def test_logistic3_bottom_is_zero():
    assert logistic3(-10.0, 100.0, 0.0, 1.0) == pytest.approx(0.0, abs=1e-6)
    assert logistic3(0.0, 100.0, 0.0, 1.0) == pytest.approx(50.0)


def test_logistic5_asym_one_equals_4pl():
    for x in (-2.0, -0.5, 0.0, 1.0, 2.0):
        assert logistic5(x, 5.0, 95.0, 1.0, 1.2, 1.0) == pytest.approx(
            logistic4(x, 5.0, 95.0, 1.0, 1.2)
        )


def test_logistic5_rejects_nonpositive_asym():
    with pytest.raises(ValueError):
        logistic5(0.0, 0.0, 100.0, 0.0, 1.0, 0.0)


def test_inverse4_roundtrip():
    params = (5.0, 95.0, 1.0, 1.2)
    for x in (-1.5, -0.5, 0.0, 0.7, 1.8):
        y = logistic4(x, *params)
        assert inverse4(y, *params) == pytest.approx(x)


def test_inverse4_rejects_out_of_range():
    with pytest.raises(ValueError):
        inverse4(200.0, 5.0, 95.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        inverse4(5.0, 5.0, 95.0, 1.0, 1.0)


def test_inverse4_rejects_flat_curve():
    with pytest.raises(ValueError):
        inverse4(50.0, 0.0, 100.0, 0.0, 0.0)
