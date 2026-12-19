"""assayfit: dose-response curve fitting for plate assays.

Stdlib-only. Fits 3-, 4-, and 5-parameter logistic models to dose-response
data, reports EC50/IC50, goodness of fit, and inverts the curve
(response -> concentration).
"""

from assayfit.fit import (
    FitError,
    FitResult,
    GroupFit,
    ModelComparison,
    bootstrap_ec50_ci,
    compare_models,
    fit_dose_response,
    fit_grouped,
)
from assayfit.models import logistic3, logistic4, logistic5

__version__ = "0.6.0"

__all__ = [
    "FitError",
    "FitResult",
    "GroupFit",
    "ModelComparison",
    "bootstrap_ec50_ci",
    "compare_models",
    "fit_dose_response",
    "fit_grouped",
    "logistic3",
    "logistic4",
    "logistic5",
    "__version__",
]
