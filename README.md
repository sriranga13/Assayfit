# assayfit

Dose-response curve fitting for plate assays. Stdlib-only Python: fit 3PL, 4PL,
and 5PL logistic models to dose-response data, get EC50/IC50, goodness of fit,
and invert the curve (response -> concentration).

Built as the natural companion to
[plateqc](https://github.com/sriranga13/plateqc): plateqc answers "is this
plate trustworthy?", assayfit answers "what is the potency?".

## Install

```bash
pip install assayfit
```

Or from source:

```bash
pip install -e .
```

## Quick start

```csv
# dose_response.csv
dose,response
0.1,5.4
1.0,12.1
10.0,50.0
100.0,87.9
1000.0,94.6
```

```bash
assayfit fit dose_response.csv --model 4pl
assayfit fit dose_response.csv --format json --predict 50
assayfit fit dose_response.csv --bootstrap 200   # 95% CI on EC50
assayfit fit dose_response.csv --weight 1/y2     # weighted least squares
assayfit fit dose_response.csv --compare         # rank 3PL/4PL/5PL by AICc
assayfit fit dose_response.csv --ecx 10,50,90    # EC10/EC50/EC90 doses
assayfit predict dose_response.csv 50
```

## Choosing between 3PL, 4PL, and 5PL

The three models are nested (3PL fixes the bottom at 0; 5PL adds an
asymmetry exponent), so a bigger model always fits at least as well.
`--compare` fits all three and ranks them by AICc, the small-sample
corrected AIC: with the 8-12 points typical of a plate assay, plain
AIC under-penalizes the extra parameters and lets a 5PL "win" by
fitting noise. The output reports each model's AICc, its delta from
the best, and its Akaike weight (relative likelihood, summing to 1),
then continues with the winning model for `--predict` / `--bootstrap`.

```bash
assayfit fit dose_response_noisy.csv --compare
# model comparison (ranked by AICc, lower is better):
#   4pl: ec50 10.0963  aicc 8.57  delta 0.00  weight 0.996
#   5pl: ec50 10.3245  aicc 20.56  delta 11.99  weight 0.002
#   3pl: ec50 9.16243  aicc 21.99  delta 13.43  weight 0.001
# best model: 4pl
```

On synthetic data (10 doses, 10 seeded realizations each): true 4PL
data picked 4PL 10/10 at low noise; true 3PL data picked 3PL 8/10;
noisy 5PL data usually still picked 4PL, which is the honest answer
at n=10: asymmetry that small cannot be distinguished from noise, and
the 4PL EC50 still lands near the true half-maximal dose. One caveat
when reading a 5PL result: `ec50` is `10 ** log_ec50`, the curve's
location parameter; with `asym != 1` that is not exactly the
half-maximal dose.

## Weighted fitting

Plate-reader error usually grows with the signal: the top of the curve
is noisier in absolute terms than the bottom, so an unweighted fit lets
the noisy top dominate the EC50. `--weight 1/y` weights each point by
1/|response| and `--weight 1/y2` by 1/response^2. Weights use |response|
floored at 1% of the response span, so a response at zero stays finite.
On synthetic 4PL data with 8% relative noise (10 seeded realizations),
1/y2 weighting cut the mean EC50 error from 0.085 to 0.050 in log10
units versus the unweighted fit. `sse` / `rmse` / `r_squared` / `aic`
stay unweighted so fits remain comparable; the minimized weighted
objective is reported separately as `weighted_sse`, and `--bootstrap`
resamples weighted residuals when a weighting is active.

```bash
assayfit fit dose_response_noisy.csv --weight 1/y2 --bootstrap 100
#   ec50: 9.7392  (unweighted: 10.0963; truth: 10)
#   ec50 95% CI: [9.02184, 10.409]  (bootstrap, n=100)
```

## Confidence intervals

An EC50 without an interval is a point guess. `--bootstrap N` adds a
95% confidence interval for EC50 by residual bootstrap: refit N datasets
formed by adding resampled residuals to the fitted curve, and take the
2.5th/97.5th percentiles of the refitted EC50s. Residuals are rescaled by
`sqrt(n / (n - p))` first, since a fitted curve absorbs part of the noise
and raw residuals would understate the error. Refits start from the
original solution and the resampling is seeded, so the interval is
deterministic for a given dataset. JSON output reports it as
`ec50_ci_95` with `ec50_ci_bootstrap_n`.

```bash
assayfit fit dose_response_noisy.csv --bootstrap 200
#   ec50: 10.0963
#   ec50 95% CI: [9.56075, 10.7319]  (bootstrap, n=200)
```

Example output:

```
model: 4pl  (n=9, converged=True)
  bottom: 5
  top: 95
  log_ec50: 1
  hillslope: 1.2
  ec50: 10
  r_squared: 1.0000  rmse: 0.0001  aic: -123.45
  response 50 -> dose 10
```

## Library use

```python
from assayfit import fit_dose_response

result = fit_dose_response(doses=[0.1, 1.0, 10.0, 100.0, 1000.0],
                            responses=[5.4, 12.1, 50.0, 87.9, 94.6])
print(result.ec50, result.r_squared)
print(result.concentration_at(50.0))  # dose producing response 50
# Log-spaced (dose, fitted response) points for plotting:
curve = result.fitted_curve(min(doses), max(doses), n_points=100)
```

## Plotting the fitted curve

A fit is easier to trust when you can see it against the points:

```bash
assayfit fit dose.csv --curve-out curve.csv
assayfit fit dose.csv --compare --curve-out curve.csv --curve-points 200
```

`curve.csv` holds `dose,fitted_response` on a log-spaced grid spanning the
observed dose range (default 100 points, `--curve-points` 10-1000). Plot it
on a log-dose axis next to the raw points; the grid is log-spaced so the
steep part of the curve gets as many points as the flat tails. With
`--compare`, the curve is the AICc winner's. The grid covers only the
observed range: anything outside it is extrapolation, and the file does
not pretend otherwise. In `--format json` output the file is reported as
`curve_file` / `curve_points`.

## Fitting a whole plate at once

A plate export usually holds many compounds, one curve each. Instead of
splitting the file by hand, fit them all in one pass:

```bash
assayfit fit plate.csv --group-by compound
```

```text
grouped fit by compound: 3 of 3 group(s) fit (model 4pl)
  compound-A: ec50 10  r_squared 1.0000  n=9
  compound-B: ec50 100  r_squared 1.0000  n=9
  compound-C: ec50 1  r_squared 1.0000  n=9
```

Each group is fit independently with the same model and weighting, and
`--compare` gives each group its own AICc ranking. A group that cannot be
fit (too few points, constant response) is reported as `FAILED` with its
reason instead of aborting the batch; the run exits 1 only if no group
fits at all. `--format json` returns a `groups` array with one entry per
group (or an `error` for a failed one). `--predict`, `--bootstrap`, and
`--curve-out` are single-curve options and are rejected with `--group-by`.

In library code:

```python
from assayfit.io import read_grouped_dose_response
from assayfit import fit_grouped

grouped = read_grouped_dose_response("plate.csv", group_col="compound")
for fit in fit_grouped(grouped.groups):
    if fit.ok:
        print(fit.group, fit.result.ec50, fit.result.r_squared)
    else:
        print(fit.group, "failed:", fit.error)
```

## EC10, EC90, and other effect levels

EC50 is one point on the curve. `--ecx` reports the dose at any effect
level, as a percent of the way from the low-dose asymptote to the
high-dose asymptote:

```bash
assayfit fit dose_response.csv --ecx 10,50,90
#   ec50: 10
#   ec10: 1.6025
#   ec50: 10
#   ec90: 62.4024
```

EC10 < EC50 < EC90 holds for inhibition curves too (negative
hillslope), where the same numbers read as IC10/IC50/IC90: the percent
is effect achieved, not height above the bottom parameter. Percents
must lie strictly between 0 and 100. `--ecx` also works with
`--group-by`, adding the requested levels to each compound's line (and
an `ecx` object per group in JSON). One 5PL caveat: `ec50` is the
location parameter `10 ** log_ec50`, so with `asym != 1` the true
half-maximal dose is `ecx(50)`, not `ec50`. In library code:
`result.ecx(90)`.

## Notes

- Fitting happens in log10 dose; all doses must be > 0.
- Non-numeric CSV rows (e.g. `ND`, `BQL`) are skipped and counted, never
  coerced to zero.
- The fitter is deterministic: Levenberg-Marquardt with numeric Jacobian and
  a multi-start grid over EC50 / hillslope. No randomness.
- `concentration_at` uses the closed-form inverse for 3PL/4PL and
  bisection on log dose for 5PL (no closed form exists).
- Compare models on the same data with the reported AIC (lower is better);
  prefer the simpler model unless the 5PL clearly wins.

## License

MIT.
