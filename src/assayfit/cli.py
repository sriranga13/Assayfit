"""Command line interface: ``assayfit fit`` and ``assayfit predict``.

Exit codes: 0 ok, 1 fit failure, 2 usage / file errors.
"""

from __future__ import annotations

import argparse
import json
import sys

from assayfit import (
    __version__,
    bootstrap_ec50_ci,
    compare_models,
    fit_dose_response,
    fit_grouped,
)
from assayfit.fit import FitError
from assayfit.io import (
    read_dose_response,
    read_grouped_dose_response,
    write_fitted_curve,
)
from assayfit.metrics import aicc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assayfit", description="Fit logistic dose-response curves (3PL/4PL/5PL)."
    )
    parser.add_argument("--version", action="version", version=f"assayfit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="Fit a curve to a dose-response CSV.")
    fit.add_argument("csv", help="CSV with dose and response columns.")
    fit.add_argument("--model", choices=["3pl", "4pl", "5pl"], default="4pl")
    fit.add_argument("--dose-col", default="dose")
    fit.add_argument("--response-col", default="response")
    fit.add_argument("--format", choices=["text", "json"], default="text")
    fit.add_argument(
        "--predict",
        default="",
        help="Comma-separated response value(s) to invert to concentrations.",
    )
    fit.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Resamples for a bootstrap 95 percent CI on EC50 (0 = off, min 20).",
    )
    fit.add_argument(
        "--weight",
        choices=["none", "1/y", "1/y2"],
        default="none",
        help="Least-squares weighting: none, 1/y, or 1/y2 (for error that grows with the signal).",
    )
    fit.add_argument(
        "--compare",
        action="store_true",
        help="Fit 3PL, 4PL, and 5PL and rank them by AICc; --predict/--bootstrap use the best model.",
    )
    fit.add_argument(
        "--curve-out",
        default="",
        help="Write the fitted curve (log-spaced dose grid over the observed range) to this CSV.",
    )
    fit.add_argument(
        "--curve-points",
        type=int,
        default=100,
        help="Points in the --curve-out grid (10-1000, default 100).",
    )
    fit.add_argument(
        "--ecx",
        default="",
        metavar="PERCENTS",
        help="Comma-separated effect percents to report doses for (e.g. 10,50,90 "
        "for EC10/EC50/EC90; each strictly between 0 and 100).",
    )
    fit.add_argument(
        "--group-by",
        default="",
        metavar="COLUMN",
        help="Fit one curve per value of this column (e.g. compound); "
        "--predict/--bootstrap/--curve-out do not apply to a batch.",
    )

    pred = sub.add_parser("predict", help="Invert a fitted curve (response -> dose).")
    pred.add_argument("csv", help="CSV with dose and response columns (refit first).")
    pred.add_argument("response", type=float, help="Response value to invert.")
    pred.add_argument("--model", choices=["3pl", "4pl"], default="4pl")
    pred.add_argument("--dose-col", default="dose")
    pred.add_argument("--response-col", default="response")
    pred.add_argument(
        "--weight",
        choices=["none", "1/y", "1/y2"],
        default="none",
        help="Least-squares weighting for the refit (default: none).",
    )
    return parser


def _load(args: argparse.Namespace):
    try:
        data = read_dose_response(args.csv, args.dose_col, args.response_col)
    except ValueError as exc:
        print(f"assayfit: {exc}", file=sys.stderr)
        return None
    if data.skipped:
        print(f"assayfit: skipped {data.skipped} non-numeric row(s)", file=sys.stderr)
    return data


def _parse_ecx(raw: str) -> list[float] | None:
    """Parse --ecx; None (after printing the error) on a bad value."""
    if not raw.strip():
        return []
    try:
        percents = [float(v) for v in raw.split(",") if v.strip()]
    except ValueError:
        print(f"assayfit: --ecx needs comma-separated numbers, got {raw!r}", file=sys.stderr)
        return None
    if not percents or any(not 0.0 < v < 100.0 for v in percents):
        print(
            f"assayfit: --ecx percents must be between 0 and 100, got {raw!r}",
            file=sys.stderr,
        )
        return None
    return percents


def _fit(args: argparse.Namespace):
    if args.group_by:
        return _fit_grouped(args)
    ecx_percents = _parse_ecx(args.ecx)
    if ecx_percents is None:
        return 2
    data = _load(args)
    if data is None:
        return 2
    comparison = None
    try:
        if args.compare:
            comparison = compare_models(data.doses, data.responses, weighting=args.weight)
            result = comparison.best
        else:
            result = fit_dose_response(
                data.doses, data.responses, model=args.model, weighting=args.weight
            )
    except FitError as exc:
        print(f"assayfit: fit failed: {exc}", file=sys.stderr)
        return 1
    ci = None
    if args.bootstrap:
        try:
            ci = bootstrap_ec50_ci(
                result, data.doses, data.responses, n_boot=args.bootstrap
            )
        except FitError as exc:
            print(f"assayfit: bootstrap failed: {exc}", file=sys.stderr)
            return 1
    curve_file = None
    if args.curve_out:
        if not 10 <= args.curve_points <= 1000:
            print(
                f"assayfit: --curve-points must be 10-1000, got {args.curve_points}",
                file=sys.stderr,
            )
            return 2
        try:
            curve = result.fitted_curve(
                min(data.doses), max(data.doses), n_points=args.curve_points
            )
            write_fitted_curve(args.curve_out, curve)
        except (FitError, ValueError) as exc:
            print(f"assayfit: cannot write curve: {exc}", file=sys.stderr)
            return 2
        curve_file = args.curve_out
    if args.format == "json":
        payload = {
            "model": result.model,
            "params": result.params,
            "ec50": result.ec50,
            "sse": result.sse,
            "rmse": result.rmse,
            "r_squared": result.r_squared,
            "aic": result.aic,
            "n": result.n,
            "converged": result.converged,
            "iterations": result.iterations,
            "weighting": result.weighting,
            "weighted_sse": result.weighted_sse,
        }
        if comparison is not None:
            payload["comparison"] = [
                {
                    "model": r.model,
                    "ec50": r.ec50,
                    "sse": r.sse,
                    "r_squared": r.r_squared,
                    "aicc": aicc(r.n, r.sse, len(r.params)),
                    "delta_aicc": d,
                    "weight": w,
                }
                for r, d, w in zip(
                    comparison.results, comparison.delta_aicc, comparison.weights
                )
            ]
        if ci is not None:
            payload["ec50_ci_95"] = [ci[0], ci[1]]
            payload["ec50_ci_bootstrap_n"] = args.bootstrap
        if curve_file is not None:
            payload["curve_file"] = curve_file
            payload["curve_points"] = args.curve_points
        if ecx_percents:
            try:
                payload["ecx"] = {f"{v:g}": result.ecx(v) for v in ecx_percents}
            except FitError as exc:
                print(f"assayfit: cannot compute ECx: {exc}", file=sys.stderr)
                return 1
        if args.predict.strip():
            try:
                targets = [float(v) for v in args.predict.split(",") if v.strip()]
                payload["predicted_concentrations"] = {
                    str(t): result.concentration_at(t) for t in targets
                }
            except (ValueError, FitError) as exc:
                print(f"assayfit: cannot invert: {exc}", file=sys.stderr)
                return 1
        print(json.dumps(payload, indent=2))
        return 0
    if comparison is not None:
        print("model comparison (ranked by AICc, lower is better):")
        for r, d, w in zip(comparison.results, comparison.delta_aicc, comparison.weights):
            print(
                f"  {r.model}: ec50 {r.ec50:.6g}  aicc {aicc(r.n, r.sse, len(r.params)):.2f}"
                f"  delta {d:.2f}  weight {w:.3f}"
            )
        print(f"best model: {result.model}")
    print(f"model: {result.model}  (n={result.n}, converged={result.converged})")
    if result.weighting != "none":
        print(f"  weighting: {result.weighting}  weighted_sse: {result.weighted_sse:.6g}")
    for name, value in result.params.items():
        print(f"  {name}: {value:.6g}")
    print(f"  ec50: {result.ec50:.6g}")
    for percent in ecx_percents:
        try:
            print(f"  ec{percent:g}: {result.ecx(percent):.6g}")
        except FitError as exc:
            print(f"assayfit: cannot compute ECx: {exc}", file=sys.stderr)
            return 1
    if ci is not None:
        print(f"  ec50 95% CI: [{ci[0]:.6g}, {ci[1]:.6g}]  (bootstrap, n={args.bootstrap})")
    print(f"  r_squared: {result.r_squared:.4f}  rmse: {result.rmse:.4g}  aic: {result.aic:.2f}")
    if curve_file is not None:
        print(f"  curve: {args.curve_points} points written to {curve_file}")
    if args.predict.strip():
        try:
            for raw in args.predict.split(","):
                if not raw.strip():
                    continue
                target = float(raw)
                print(f"  response {target:g} -> dose {result.concentration_at(target):.6g}")
        except (ValueError, FitError) as exc:
            print(f"assayfit: cannot invert: {exc}", file=sys.stderr)
            return 1
    return 0


def _fit_grouped(args: argparse.Namespace) -> int:
    ecx_percents = _parse_ecx(args.ecx)
    if ecx_percents is None:
        return 2
    for flag, value in (
        ("--curve-out", args.curve_out),
        ("--bootstrap", args.bootstrap),
        ("--predict", args.predict),
    ):
        if value:
            print(
                f"assayfit: {flag} does not apply with --group-by (one curve per group)",
                file=sys.stderr,
            )
            return 2
    try:
        grouped = read_grouped_dose_response(
            args.csv, args.dose_col, args.response_col, args.group_by
        )
    except ValueError as exc:
        print(f"assayfit: {exc}", file=sys.stderr)
        return 2
    if grouped.skipped:
        print(
            f"assayfit: skipped {grouped.skipped} row(s) (blank group or non-numeric)",
            file=sys.stderr,
        )
    try:
        results = fit_grouped(
            grouped.groups,
            model=args.model,
            weighting=args.weight,
            compare=args.compare,
        )
    except FitError as exc:
        print(f"assayfit: {exc}", file=sys.stderr)
        return 1
    ok = [g for g in results if g.ok]
    if args.format == "json":
        payload = {
            "group_by": args.group_by,
            "model": args.model,
            "weighting": args.weight,
            "groups": [
                {
                    "group": g.group,
                    "model": g.result.model,
                    "ec50": g.result.ec50,
                    "r_squared": g.result.r_squared,
                    "rmse": g.result.rmse,
                    "n": g.result.n,
                    "converged": g.result.converged,
                    **(
                        {"ecx": {f"{v:g}": g.result.ecx(v) for v in ecx_percents}}
                        if ecx_percents
                        else {}
                    ),
                    **(
                        {
                            "comparison": [
                                {
                                    "model": r.model,
                                    "ec50": r.ec50,
                                    "aicc": aicc(r.n, r.sse, len(r.params)),
                                    "delta_aicc": d,
                                    "weight": w,
                                }
                                for r, d, w in zip(
                                    g.comparison.results,
                                    g.comparison.delta_aicc,
                                    g.comparison.weights,
                                )
                            ]
                        }
                        if g.comparison is not None
                        else {}
                    ),
                }
                if g.ok
                else {"group": g.group, "error": g.error}
                for g in results
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(
        f"grouped fit by {args.group_by}: "
        f"{len(ok)} of {len(results)} group(s) fit (model {args.model})"
    )
    for g in results:
        if g.ok:
            line = (
                f"  {g.group}: ec50 {g.result.ec50:.6g}"
                f"  r_squared {g.result.r_squared:.4f}  n={g.result.n}"
            )
            for percent in ecx_percents:
                line += f"  ec{percent:g} {g.result.ecx(percent):.6g}"
            if g.comparison is not None:
                line += f"  best {g.result.model}"
            print(line)
        else:
            print(f"  {g.group}: FAILED: {g.error}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    data = _load(args)
    if data is None:
        return 2
    try:
        result = fit_dose_response(
            data.doses, data.responses, model=args.model, weighting=args.weight
        )
        dose = result.concentration_at(args.response)
    except FitError as exc:
        print(f"assayfit: {exc}", file=sys.stderr)
        return 1
    print(f"{dose:.6g}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "fit":
        return _fit(args)
    return _predict(args)


if __name__ == "__main__":
    raise SystemExit(main())
