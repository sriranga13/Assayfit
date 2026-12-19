"""Logistic dose-response models and their inverses.

Parameterization (all models take log10 dose as ``x``):

- 4PL: ``bottom + (top - bottom) / (1 + 10 ** ((log_ec50 - x) * hillslope))``
- 3PL: 4PL with ``bottom`` fixed at 0.
- 5PL: 4PL with an asymmetry exponent ``s`` on the denominator.

``hillslope > 0`` gives an increasing curve (agonist / activation);
``hillslope < 0`` gives a decreasing curve (inhibition). EC50 is
``10 ** log_ec50`` in the original dose units.
"""

from __future__ import annotations

import math


def logistic4(x: float, bottom: float, top: float, log_ec50: float, hillslope: float) -> float:
    """Four-parameter logistic response at log10 dose ``x``."""
    exponent = (log_ec50 - x) * hillslope
    # Clamp to avoid overflow on extreme inputs; the curve saturates anyway.
    exponent = max(-700.0, min(700.0, exponent))
    return bottom + (top - bottom) / (1.0 + 10.0 ** exponent)


def logistic3(x: float, top: float, log_ec50: float, hillslope: float) -> float:
    """Three-parameter logistic: 4PL with bottom fixed at 0."""
    return logistic4(x, 0.0, top, log_ec50, hillslope)


def logistic5(
    x: float, bottom: float, top: float, log_ec50: float, hillslope: float, asym: float
) -> float:
    """Five-parameter logistic: 4PL with asymmetry exponent ``asym`` (> 0)."""
    if asym <= 0:
        raise ValueError("asym must be > 0")
    exponent = (log_ec50 - x) * hillslope
    exponent = max(-700.0, min(700.0, exponent))
    return bottom + (top - bottom) / (1.0 + 10.0 ** exponent) ** asym


def inverse4(y: float, bottom: float, top: float, log_ec50: float, hillslope: float) -> float:
    """Log10 dose producing response ``y`` under the 4PL model.

    Raises ValueError when ``y`` is outside the (bottom, top) range or the
    curve is flat (hillslope == 0).
    """
    if hillslope == 0:
        raise ValueError("cannot invert a flat curve (hillslope == 0)")
    lo, hi = (bottom, top) if bottom < top else (top, bottom)
    if not (lo < y < hi):
        raise ValueError(f"response {y!r} outside curve range ({lo}, {hi})")
    ratio = (top - bottom) / (y - bottom) - 1.0
    if ratio <= 0:
        raise ValueError(f"response {y!r} cannot be inverted under this curve")
    return log_ec50 - math.log10(ratio) / hillslope
