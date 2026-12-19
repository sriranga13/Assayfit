"""Goodness-of-fit metrics for dose-response fits."""

from __future__ import annotations

import math
from collections.abc import Sequence


def rmse(observed: Sequence[float], predicted: Sequence[float]) -> float:
    """Root mean squared error between observed and predicted values."""
    if len(observed) != len(predicted):
        raise ValueError("observed and predicted must have equal length")
    if not observed:
        raise ValueError("need at least one point")
    return math.sqrt(sum((o - p) ** 2 for o, p in zip(observed, predicted)) / len(observed))


def r_squared(observed: Sequence[float], predicted: Sequence[float]) -> float:
    """Coefficient of determination. Returns 0.0 for a constant response."""
    if len(observed) != len(predicted):
        raise ValueError("observed and predicted must have equal length")
    if not observed:
        raise ValueError("need at least one point")
    mean = sum(observed) / len(observed)
    ss_tot = sum((o - mean) ** 2 for o in observed)
    if ss_tot == 0:
        return 0.0
    ss_res = sum((o - p) ** 2 for o, p in zip(observed, predicted))
    return 1.0 - ss_res / ss_tot


def aic(n: int, sse: float, k: int) -> float:
    """Akaike information criterion for comparing models on the same data."""
    if n <= 0 or k < 0:
        raise ValueError("n must be > 0 and k must be >= 0")
    if sse <= 0:
        return float("-inf")
    return n * math.log(sse / n) + 2 * k


def aicc(n: int, sse: float, k: int) -> float:
    """Small-sample corrected AIC (AICc).

    Dose-response curves often have only 8-12 points, where plain AIC
    under-penalizes extra parameters (a 5PL can "win" over a 4PL by
    fitting noise). AICc adds the correction ``2k(k+1)/(n-k-1)``, which
    grows as the parameter count approaches the point count. Returns
    ``+inf`` when ``n - k - 1 <= 0`` (the correction is undefined: the
    model has effectively as many parameters as points, so it cannot
    be ranked).
    """
    if n - k - 1 <= 0:
        return float("inf")
    return aic(n, sse, k) + 2.0 * k * (k + 1) / (n - k - 1)
