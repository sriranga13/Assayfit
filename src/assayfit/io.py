"""CSV loading for dose-response tables.

Expected columns: one dose column and one response column (names given by
the caller; defaults ``dose`` / ``response``). Blank rows are skipped;
rows with non-numeric dose/response are skipped and counted as warnings,
never coerced to zero.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass
class LoadedData:
    doses: list[float]
    responses: list[float]
    skipped: int


@dataclass
class GroupedData:
    """Dose-response data split by a grouping column, in first-seen order."""

    groups: dict[str, LoadedData]
    skipped: int


def write_fitted_curve(path: str, curve: list[tuple[float, float]]) -> None:
    """Write a fitted-curve table as CSV (``dose,fitted_response``).

    Raises ValueError when the file cannot be written.
    """
    try:
        handle = open(path, "w", newline="", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot write {path}: {exc.strerror or exc}") from exc
    with handle:
        writer = csv.writer(handle)
        writer.writerow(["dose", "fitted_response"])
        for dose, response in curve:
            writer.writerow([f"{dose:.10g}", f"{response:.10g}"])


def read_grouped_dose_response(
    path: str,
    dose_col: str = "dose",
    response_col: str = "response",
    group_col: str = "compound",
) -> GroupedData:
    """Read a dose-response CSV grouped by ``group_col``.

    One curve per group: a plate export with a compound column fits every
    compound in one pass. Rows with a blank group, or with non-numeric
    dose/response, are skipped and counted (never coerced to zero).
    Groups keep first-seen order. Raises ValueError on missing
    file/columns, or when no usable rows survive.
    """
    try:
        handle = open(path, newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"cannot open {path}: {exc.strerror or exc}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file, no header row")
        missing = [
            c
            for c in (dose_col, response_col, group_col)
            if c not in reader.fieldnames
        ]
        if missing:
            raise ValueError(
                f"{path}: missing column(s) {missing}; header is {reader.fieldnames}"
            )
        groups: dict[str, LoadedData] = {}
        skipped = 0
        for row in reader:
            dose_raw = (row.get(dose_col) or "").strip()
            resp_raw = (row.get(response_col) or "").strip()
            group_raw = (row.get(group_col) or "").strip()
            if not dose_raw and not resp_raw and not group_raw:
                continue
            if not group_raw:
                skipped += 1
                continue
            try:
                dose_val = float(dose_raw)
                resp_val = float(resp_raw)
            except ValueError:
                skipped += 1
                continue
            bucket = groups.setdefault(
                group_raw, LoadedData(doses=[], responses=[], skipped=0)
            )
            bucket.doses.append(dose_val)
            bucket.responses.append(resp_val)
    if not groups:
        raise ValueError(f"{path}: no usable rows (skipped {skipped})")
    return GroupedData(groups=groups, skipped=skipped)


def read_dose_response(
    path: str, dose_col: str = "dose", response_col: str = "response"
) -> LoadedData:
    """Read a dose-response CSV. Raises ValueError on missing file/columns."""
    try:
        handle = open(path, newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"cannot open {path}: {exc.strerror or exc}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file, no header row")
        missing = [c for c in (dose_col, response_col) if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"{path}: missing column(s) {missing}; header is {reader.fieldnames}"
            )
        doses: list[float] = []
        responses: list[float] = []
        skipped = 0
        for row in reader:
            dose_raw = (row.get(dose_col) or "").strip()
            resp_raw = (row.get(response_col) or "").strip()
            if not dose_raw and not resp_raw:
                continue
            try:
                dose_val = float(dose_raw)
                resp_val = float(resp_raw)
            except ValueError:
                skipped += 1
                continue
            doses.append(dose_val)
            responses.append(resp_val)
    return LoadedData(doses=doses, responses=responses, skipped=skipped)
