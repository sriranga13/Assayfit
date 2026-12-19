"""Levenberg-Marquardt fitting for logistic dose-response models.

Stdlib-only: numeric Jacobian, multi-start over a small grid of
(log_ec50, hillslope) initial values, parameter clamping to sane bounds.
Deterministic: no randomness anywhere in the fit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from assayfit import metrics
from assayfit.models import logistic3, logistic4, logistic5

MODELS = ("3pl", "4pl", "5pl")
WEIGHTINGS = ("none", "1/y", "1/y2")
# Minimum points: one more than the parameter count, so residuals exist.
MIN_POINTS = {"3pl": 4, "4pl": 5, "5pl": 6}
PARAM_NAMES = {
    "3pl": ("top", "log_ec50", "hillslope"),
    "4pl": ("bottom", "top", "log_ec50", "hillslope"),
    "5pl": ("bottom", "top", "log_ec50", "hillslope", "asym"),
}


class FitError(ValueError):
    """Raised when a dose-response fit cannot be performed or fails."""


@dataclass
class FitResult:
    model: str
    params: dict[str, float]
    ec50: float
    sse: float
    rmse: float
    r_squared: float
    aic: float
    n: int
    converged: bool
    iterations: int
    residuals: list[float] = field(default_factory=list)
    weighting: str = "none"
    weighted_sse: float | None = None

    def predict(self, log_dose: float) -> float:
        fn = {"3pl": logistic3, "4pl": logistic4, "5pl": logistic5}[self.model]
        return fn(log_dose, **self.params)

    def fitted_curve(
        self, dose_min: float, dose_max: float, n_points: int = 100
    ) -> list[tuple[float, float]]:
        """Log-spaced (dose, fitted response) points for plotting the curve.

        The grid spans ``dose_min`` to ``dose_max`` (both > 0, max > min)
        in log10 space, so the steep part of the curve gets as many points
        as the flat tails. ``n_points`` must be at least 2. Use the
        observed dose range for the grid; the curve outside that range is
        extrapolation, and this method does not hide that: it returns
        exactly the range asked for.
        """
        if not (math.isfinite(dose_min) and math.isfinite(dose_max)):
            raise FitError("fitted_curve needs finite dose bounds")
        if dose_min <= 0 or dose_max <= 0:
            raise FitError("fitted_curve needs dose bounds > 0 (log-dose grid)")
        if dose_max <= dose_min:
            raise FitError("fitted_curve needs dose_max > dose_min")
        if n_points < 2:
            raise FitError(f"fitted_curve needs at least 2 points, got {n_points}")
        lo, hi = math.log10(dose_min), math.log10(dose_max)
        step = (hi - lo) / (n_points - 1)
        return [
            (10.0 ** (lo + i * step), self.predict(lo + i * step))
            for i in range(n_points)
        ]

    def _asymptotes(self) -> tuple[float, float]:
        """(low-dose asymptote, high-dose asymptote).

        ``bottom``/``top`` name the parameter values, not the ends of the
        curve: with a negative hillslope (inhibition) the response starts
        near ``top`` at low dose and falls toward ``bottom``.
        """
        bottom = 0.0 if self.model == "3pl" else self.params["bottom"]
        top = self.params["top"]
        if self.params["hillslope"] >= 0:
            return bottom, top
        return top, bottom

    def concentration_at(self, response: float) -> float:
        """Dose (original units) producing ``response``.

        3PL/4PL use the closed-form inverse. 5PL has no closed form, so
        it is inverted numerically (bisection on log dose; the curve is
        monotonic whenever the hillslope is non-zero). Raises FitError
        when ``response`` is outside the curve's range or the curve is
        flat.
        """
        if self.params["hillslope"] == 0:
            raise FitError("cannot invert a flat curve (hillslope == 0)")
        if not math.isfinite(response):
            raise FitError(f"response {response!r} is not finite")
        bottom = 0.0 if self.model == "3pl" else self.params["bottom"]
        top = self.params["top"]
        lo_resp, hi_resp = (bottom, top) if bottom < top else (top, bottom)
        if not (lo_resp < response < hi_resp):
            raise FitError(
                f"response {response!r} outside curve range ({lo_resp}, {hi_resp})"
            )
        if self.model != "5pl":
            from assayfit.models import inverse4

            try:
                log_dose = inverse4(
                    response,
                    bottom,
                    top,
                    self.params["log_ec50"],
                    self.params["hillslope"],
                )
            except ValueError as exc:
                raise FitError(str(exc)) from exc
            return 10.0 ** log_dose
        center = self.params["log_ec50"]
        width = 1.0
        for _ in range(200):
            lo, hi = center - width, center + width
            if (self.predict(lo) - response) * (self.predict(hi) - response) <= 0:
                break
            width *= 2.0
        else:  # pragma: no cover - response is inside the range, so it crosses
            raise FitError(f"response {response!r} cannot be inverted under this curve")
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if (self.predict(lo) - response) * (self.predict(mid) - response) <= 0:
                hi = mid
            else:
                lo = mid
        return 10.0 ** ((lo + hi) / 2.0)

    def ecx(self, percent: float) -> float:
        """Dose producing ``percent`` of the full effect (EC10, EC90, ...).

        ``percent`` is the fraction of the way from the low-dose
        asymptote to the high-dose asymptote, so EC10 < EC50 < EC90 for
        both activation (hillslope > 0) and inhibition (hillslope < 0,
        where these read as IC10/IC90). ``percent`` must lie strictly
        between 0 and 100: the asymptotes themselves are only reached
        at zero/infinite dose. For 3PL/4PL, ``ecx(50)`` equals ``ec50``;
        for 5PL with ``asym != 1`` it does not, because ``ec50`` is the
        location parameter ``10 ** log_ec50`` while ``ecx(50)`` is the
        true half-maximal dose.
        """
        if not math.isfinite(percent) or not 0.0 < percent < 100.0:
            raise FitError(f"ecx percent must be between 0 and 100, got {percent!r}")
        low, high = self._asymptotes()
        if low == high:
            raise FitError("cannot compute ECx for a flat curve (no response span)")
        return self.concentration_at(low + (percent / 100.0) * (high - low))


def _model_fn(model: str):
    return {"3pl": logistic3, "4pl": logistic4, "5pl": logistic5}[model]


def _sqrt_weights(ys: list[float], weighting: str) -> list[float] | None:
    """Per-point sqrt-weights for weighted least squares.

    ``1/y`` weights by the inverse response, ``1/y2`` by the inverse
    squared response: the standard choices when the measurement error
    grows with the signal (heteroscedastic plate-reader data, where the
    top of the curve is noisier in absolute terms than the bottom).
    Weights use ``|y|`` floored at 1% of the response span, so a response
    at or near zero gets a large but finite weight instead of an infinite
    one. Returns None for ``"none"`` (plain unweighted least squares).
    """
    if weighting == "none":
        return None
    if weighting not in WEIGHTINGS:
        raise FitError(f"unknown weighting {weighting!r}; choose from {WEIGHTINGS}")
    span = max(ys) - min(ys)
    floor = 0.01 * span if span > 0 else 1.0
    if weighting == "1/y":
        return [1.0 / math.sqrt(max(abs(y), floor)) for y in ys]
    return [1.0 / max(abs(y), floor) for y in ys]


def _sse(
    params: list[float],
    model: str,
    xs: list[float],
    ys: list[float],
    sw: list[float] | None = None,
) -> float:
    fn = _model_fn(model)
    total = 0.0
    for i, (x, y) in enumerate(zip(xs, ys)):
        try:
            pred = fn(x, *params)
        except (ValueError, OverflowError):
            return float("inf")
        if not math.isfinite(pred):
            return float("inf")
        resid = y - pred
        if sw is not None:
            resid *= sw[i]
        total += resid**2
    return total


def _clamp(params: list[float], model: str, lo: list[float], hi: list[float]) -> list[float]:
    out = []
    for p, low, high in zip(params, lo, hi):
        if not math.isfinite(p):
            p = low
        out.append(max(low, min(high, p)))
    return out


def _levenberg_marquardt(
    start: list[float],
    model: str,
    xs: list[float],
    ys: list[float],
    lo: list[float],
    hi: list[float],
    max_iter: int = 200,
    sw: list[float] | None = None,
) -> tuple[list[float], float, bool, int]:
    """One LM run from ``start``. Returns (params, sse, converged, iters).

    ``sw`` is the optional per-point sqrt-weight list from
    ``_sqrt_weights``: residuals and Jacobian rows are scaled by it, so the
    run minimizes the weighted sum of squares.
    """
    params = _clamp(list(start), model, lo, hi)
    cost = _sse(params, model, xs, ys, sw)
    lam = 1e-3
    converged = False
    iters = 0
    n_params = len(params)
    for iters in range(1, max_iter + 1):
        # Numeric Jacobian (central differences, per-parameter step).
        jac: list[list[float]] = []
        for j in range(n_params):
            step = max(abs(params[j]) * 1e-6, 1e-8)
            plus = list(params)
            minus = list(params)
            plus[j] += step
            minus[j] -= step
            fn = _model_fn(model)
            row = []
            for i, x in enumerate(xs):
                try:
                    f_plus = fn(x, *plus)
                    f_minus = fn(x, *minus)
                except (ValueError, OverflowError):
                    row.append(0.0)
                    continue
                deriv = (f_plus - f_minus) / (2.0 * step)
                if sw is not None:
                    deriv *= sw[i]
                row.append(deriv)
            jac.append(row)
        residuals = [
            (y - _model_fn(model)(x, *params)) * (sw[i] if sw is not None else 1.0)
            for i, (x, y) in enumerate(zip(xs, ys))
        ]
        # Normal equations: (J^T J + lam * diag(J^T J)) delta = J^T r
        jtj = [[0.0] * n_params for _ in range(n_params)]
        jtr = [0.0] * n_params
        for a in range(n_params):
            for b in range(n_params):
                jtj[a][b] = sum(jac[a][i] * jac[b][i] for i in range(len(xs)))
            jtr[a] = sum(jac[a][i] * residuals[i] for i in range(len(xs)))
        improved = False
        for _ in range(50):
            damped = [row[:] for row in jtj]
            for a in range(n_params):
                damped[a][a] += lam * (jtj[a][a] if jtj[a][a] > 0 else 1.0) + 1e-12
            delta = _solve(damped, jtr)
            if delta is None:
                lam *= 10
                continue
            trial = _clamp([p + d for p, d in zip(params, delta)], model, lo, hi)
            trial_cost = _sse(trial, model, xs, ys, sw)
            if trial_cost < cost:
                step_norm = max(abs(d) for d in delta)
                rel_improve = (cost - trial_cost) / max(abs(cost), 1e-12)
                params, cost = trial, trial_cost
                lam = max(lam * 0.3, 1e-9)
                improved = True
                if step_norm < 1e-10 or rel_improve < 1e-12:
                    converged = True
                break
            lam *= 10
            if lam > 1e12:
                break
        if not improved or converged:
            break
    return params, cost, converged, iters


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting. None if singular."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(col + 1, n):
            factor = aug[r][col] / aug[col][col]
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = aug[i][n] - sum(aug[i][j] * out[j] for j in range(i + 1, n))
        out[i] = total / aug[i][i]
    return out


def _param_bounds(
    model: str, xs: list[float], ys: list[float]
) -> tuple[list[float], list[float]]:
    """Sane parameter bounds for the optimizer, from the data range."""
    y_min, y_max = min(ys), max(ys)
    span = y_max - y_min
    x_min, x_max = min(xs), max(xs)
    if model == "3pl":
        lo = [y_max * 0.1, x_min - 2.0, -10.0]
        hi = [y_max * 10.0 + span, x_max + 2.0, 10.0]
    elif model == "4pl":
        lo = [y_min - span, y_max - span * 0.5, x_min - 2.0, -10.0]
        hi = [y_min + span * 0.5, y_max + span, x_max + 2.0, 10.0]
    else:  # 5pl
        lo = [y_min - span, y_max - span * 0.5, x_min - 2.0, -10.0, 0.05]
        hi = [y_min + span * 0.5, y_max + span, x_max + 2.0, 10.0, 20.0]
    return lo, hi


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile (type 7), matching numpy's default."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = min(lo_idx + 1, n - 1)
    frac = pos - lo_idx
    return sorted_values[lo_idx] * (1.0 - frac) + sorted_values[hi_idx] * frac


def bootstrap_ec50_ci(
    result: FitResult,
    doses: list[float],
    responses: list[float],
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Bootstrap confidence interval for EC50 (residual resampling).

    Fits the original curve, then refits ``n_boot`` datasets formed by
    adding resampled residuals to the fitted curve. Each refit starts from
    the original solution (one LM run, not the full multi-start grid), which
    keeps the bootstrap fast. Returns ``(lo, hi)`` in the original dose
    units, the ``(1 - alpha)`` percentile interval over the bootstrapped
    EC50 values. Deterministic for a given ``seed``.

    When the fit used a weighting (``result.weighting``), the resampled
    residuals are the weighted ones and each refit is weighted the same
    way, so the interval reflects the same error model as the fit.

    Residuals are rescaled by ``sqrt(n / (n - p))`` (``p`` = parameter
    count) before resampling: a fitted curve absorbs part of the noise, so
    raw residuals understate the error variance, and unscaled resampling
    would give intervals that under-cover.

    Raises FitError when the inputs are invalid or too few refits succeed.
    """
    if n_boot < 20:
        raise FitError(f"bootstrap needs at least 20 resamples, got {n_boot}")
    if not 0.0 < alpha < 0.5:
        raise FitError(f"alpha must be between 0 and 0.5, got {alpha!r}")
    if len(doses) != len(responses) or len(doses) != result.n:
        raise FitError("doses/responses must match the fitted data length")
    if any(not math.isfinite(d) or d <= 0 for d in doses):
        raise FitError("all doses must be finite and > 0 (log-dose fit)")
    if any(not math.isfinite(y) for y in responses):
        raise FitError("all responses must be finite")

    xs = [math.log10(d) for d in doses]
    ys = list(responses)
    fn = _model_fn(result.model)
    names = PARAM_NAMES[result.model]
    start = [result.params[name] for name in names]
    predicted = [fn(x, *start) for x in xs]
    residuals = list(result.residuals)
    if len(residuals) != len(ys):
        residuals = [y - p for y, p in zip(ys, predicted)]
    # A weighted fit resamples weighted residuals (residual * sqrt-weight)
    # and divides them back out when rebuilding each bootstrap dataset, so
    # the resampled noise keeps the same heteroscedastic shape as the fit.
    sw = _sqrt_weights(ys, result.weighting)
    if sw is not None:
        residuals = [r * s for r, s in zip(residuals, sw)]
    if len(residuals) < 2 or all(abs(r) < 1e-12 for r in residuals):
        raise FitError("cannot bootstrap: fit residuals are (near-)zero")
    # Rescale: the fit absorbs part of the noise, so raw residuals
    # understate the error variance (mean leverage p/n). Without this the
    # intervals under-cover.
    n_params = len(names)
    if result.n <= n_params:
        raise FitError("cannot bootstrap: not enough points beyond the parameter count")
    scale = math.sqrt(result.n / (result.n - n_params))
    residuals = [r * scale for r in residuals]

    lo_bounds, hi_bounds = _param_bounds(result.model, xs, ys)
    log_ec50_idx = names.index("log_ec50")
    rng = random.Random(seed)
    ec50s: list[float] = []
    for _ in range(n_boot):
        if sw is not None:
            y_star = [p + rng.choice(residuals) / s for p, s in zip(predicted, sw)]
        else:
            y_star = [p + rng.choice(residuals) for p in predicted]
        try:
            params, _, _, _ = _levenberg_marquardt(
                start, result.model, xs, y_star, lo_bounds, hi_bounds, sw=sw
            )
        except (ValueError, OverflowError):
            continue
        ec50 = 10.0 ** params[log_ec50_idx]
        if math.isfinite(ec50) and ec50 > 0:
            ec50s.append(ec50)
    if len(ec50s) < max(10, n_boot // 2):
        raise FitError(
            f"bootstrap failed: only {len(ec50s)} of {n_boot} refits converged"
        )
    ec50s.sort()
    return (
        _quantile(ec50s, alpha / 2.0),
        _quantile(ec50s, 1.0 - alpha / 2.0),
    )


def fit_dose_response(
    doses: list[float],
    responses: list[float],
    model: str = "4pl",
    max_iter: int = 200,
    weighting: str = "none",
) -> FitResult:
    """Fit a logistic model to dose-response data.

    ``doses`` are in original units (must be > 0); fitting happens in
    log10 dose. ``weighting`` selects the least-squares weighting:
    ``"none"`` (plain), ``"1/y"`` (weight 1/|response|), or ``"1/y2"``
    (weight 1/response^2). The 1/y and 1/y2 options are for
    heteroscedastic data where the error grows with the signal; weights
    use |response| floored at 1% of the response span so a zero response
    stays finite. ``sse``/``rmse``/``r_squared``/``aic`` are always the
    unweighted values, so fits stay comparable; the minimized weighted
    objective is reported separately as ``weighted_sse``.
    Raises FitError on bad input or a failed fit.
    """
    if model not in MODELS:
        raise FitError(f"unknown model {model!r}; choose from {MODELS}")
    if weighting not in WEIGHTINGS:
        raise FitError(f"unknown weighting {weighting!r}; choose from {WEIGHTINGS}")
    if len(doses) != len(responses):
        raise FitError("doses and responses must have equal length")
    if len(doses) < MIN_POINTS[model]:
        raise FitError(f"{model} needs at least {MIN_POINTS[model]} points, got {len(doses)}")
    if any(not math.isfinite(d) or d <= 0 for d in doses):
        raise FitError("all doses must be finite and > 0 (log-dose fit)")
    if any(not math.isfinite(y) for y in responses):
        raise FitError("all responses must be finite")
    if len(set(doses)) < 3:
        raise FitError("need at least 3 distinct dose levels")

    xs = [math.log10(d) for d in doses]
    ys = list(responses)
    y_min, y_max = min(ys), max(ys)
    if y_max - y_min < 1e-12:
        raise FitError("responses are constant; no curve to fit")
    span = y_max - y_min
    x_min, x_max = min(xs), max(xs)

    # Bounds keep the optimizer in sane territory.
    lo, hi = _param_bounds(model, xs, ys)

    # Multi-start grid: midpoint EC50 guesses x hillslope signs/magnitudes.
    mid = (x_min + x_max) / 2.0
    starts: list[list[float]] = []
    for ec50_0 in (mid, x_min, x_max):
        for hill_0 in (1.0, -1.0, 0.5, 2.0):
            if model == "3pl":
                starts.append([y_max, ec50_0, hill_0])
            elif model == "4pl":
                starts.append([y_min, y_max, ec50_0, hill_0])
            else:
                starts.append([y_min, y_max, ec50_0, hill_0, 1.0])

    best: tuple[list[float], float, bool, int] | None = None
    sw = _sqrt_weights(ys, weighting)
    for start in starts:
        result = _levenberg_marquardt(
            start, model, xs, ys, lo, hi, max_iter=max_iter, sw=sw
        )
        if best is None or result[1] < best[1]:
            best = result
    assert best is not None
    params, weighted_sse, converged, iters = best
    if not math.isfinite(weighted_sse):
        raise FitError("fit failed to converge to a finite solution")

    fn = _model_fn(model)
    predicted = [fn(x, *params) for x in xs]
    residuals = [y - p for y, p in zip(ys, predicted)]
    sse = sum(r * r for r in residuals)
    names = PARAM_NAMES[model]
    param_map = dict(zip(names, params))
    return FitResult(
        model=model,
        params=param_map,
        ec50=10.0 ** param_map["log_ec50"],
        sse=sse,
        rmse=metrics.rmse(ys, predicted),
        r_squared=metrics.r_squared(ys, predicted),
        aic=metrics.aic(len(ys), sse, len(params)),
        n=len(ys),
        converged=converged,
        iterations=iters,
        residuals=residuals,
        weighting=weighting,
        weighted_sse=weighted_sse,
    )


@dataclass
class ModelComparison:
    """Ranked result of fitting several models to the same data.

    ``results`` is sorted best-first by AICc; ``delta_aicc`` and
    ``weights`` are aligned with it. Akaike weights are the relative
    likelihoods ``exp(-delta/2)`` normalized to sum to 1: a weight of
    0.9 for the best model means it carries 90% of the evidence among
    the candidates. ``best`` is ``results[0]``.
    """

    results: list[FitResult]
    delta_aicc: list[float]
    weights: list[float]

    @property
    def best(self) -> FitResult:
        return self.results[0]


def compare_models(
    doses: list[float],
    responses: list[float],
    models: tuple[str, ...] = MODELS,
    weighting: str = "none",
) -> ModelComparison:
    """Fit several logistic models and rank them by AICc.

    The 3PL/4PL/5PL family is nested (3PL fixes the bottom at 0, 5PL
    adds asymmetry), so a bigger model always fits at least as well;
    the question is whether the extra parameters earn their keep.
    Ranking uses AICc (small-sample corrected AIC), the standard
    choice for the 8-12 point curves typical of plate assays, computed
    from the unweighted SSE so weighted fits stay comparable.

    Raises FitError when a model name is unknown, when fewer than two
    distinct models are given, or when every candidate fit fails. A
    candidate that cannot be fit (e.g. too few points for 5PL) is
    skipped as long as at least one candidate succeeds.
    """
    if len(set(models)) < 2:
        raise FitError(f"compare_models needs at least 2 distinct models, got {models!r}")
    for model in models:
        if model not in MODELS:
            raise FitError(f"unknown model {model!r}; choose from {MODELS}")
    fitted: list[tuple[float, FitResult]] = []
    failures: list[str] = []
    for model in dict.fromkeys(models):
        try:
            result = fit_dose_response(doses, responses, model=model, weighting=weighting)
        except FitError as exc:
            failures.append(f"{model}: {exc}")
            continue
        score = metrics.aicc(result.n, result.sse, len(result.params))
        fitted.append((score, result))
    if not fitted:
        raise FitError("no candidate model could be fit (" + "; ".join(failures) + ")")
    fitted.sort(key=lambda pair: pair[0])
    best_score = fitted[0][0]
    deltas = [score - best_score for score, _ in fitted]
    # Akaike weights: relative likelihoods exp(-delta/2), normalized.
    # An infinite AICc (too many params for the points) gets weight 0.
    raw = [math.exp(-d / 2.0) if math.isfinite(d) else 0.0 for d in deltas]
    total = sum(raw)
    weights = [w / total for w in raw] if total > 0 else [0.0] * len(raw)
    return ModelComparison(
        results=[result for _, result in fitted],
        delta_aicc=deltas,
        weights=weights,
    )


@dataclass
class GroupFit:
    """Outcome of fitting one group in a batch.

    ``result`` is set on success (the best model when ``compare=True``);
    ``comparison`` holds the per-group model ranking when ``compare=True``;
    ``error`` explains a per-group failure. One group's failure never
    kills the batch: it is reported and the other groups still fit.
    """

    group: str
    result: FitResult | None = None
    comparison: ModelComparison | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is not None


def fit_grouped(
    groups: dict,
    model: str = "4pl",
    weighting: str = "none",
    compare: bool = False,
) -> list[GroupFit]:
    """Fit one dose-response curve per group.

    ``groups`` maps a group name to its doses/responses (a ``LoadedData``
    or any object with ``doses``/``responses`` attributes). Each group is
    fit independently with the same model and weighting; with
    ``compare=True`` each group gets its own AICc ranking. A group that
    cannot be fit (too few points, constant response) is reported with
    its error instead of aborting the batch. Raises FitError only when
    every group fails, or when ``groups`` is empty.
    """
    if not groups:
        raise FitError("fit_grouped needs at least one group")
    fitted: list[GroupFit] = []
    for name, data in groups.items():
        try:
            if compare:
                comparison = compare_models(
                    data.doses, data.responses, weighting=weighting
                )
                fitted.append(
                    GroupFit(
                        group=name, result=comparison.best, comparison=comparison
                    )
                )
            else:
                result = fit_dose_response(
                    data.doses, data.responses, model=model, weighting=weighting
                )
                fitted.append(GroupFit(group=name, result=result))
        except FitError as exc:
            fitted.append(GroupFit(group=name, error=str(exc)))
    if not any(g.ok for g in fitted):
        raise FitError(
            "no group could be fit ("
            + "; ".join(f"{g.group}: {g.error}" for g in fitted)
            + ")"
        )
    return fitted
