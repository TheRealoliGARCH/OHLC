#!/usr/bin/env python3
"""Audit the repository's daily OHLC datasets and summarize date overlap."""

from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"
REGISTRY_PATH = DATA_DIR / "data_registry.json"
REQUIRED = ("Date", "Open", "High", "Low")

DATASETS = [
    "SENSEX", "DAX", "FTSE100", "SP500", "SMI", "RUSSELL2000",
    "NIKKEI225", "KOSPI", "HANGSENG", "ASX200", "CAC40",
    "SHANGHAI_COMPOSITE", "TSX_COMPOSITE", "TAIWAN_WEIGHTED",
    "IBEX35", "JTOPI", "EUROSTOXX50", "FTSEMIB", "BOVESPA", "BMV_IPC",
]

DATE_FORMATS = (
    "%d-%B-%Y",
    "%d-%b-%Y",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
)


def parse_date(value: str) -> date:
    value = value.strip()
    try:
        return date.fromisoformat(value)
    except ValueError:
        for fmt in DATE_FORMATS:
            try:
                return datetime.strptime(value, fmt).date()
            except ValueError:
                pass
    raise ValueError(f"unparseable date: {value!r}")


def parse_number(value: str) -> float:
    value = value.strip().replace(",", "")
    if not value:
        raise ValueError("missing numeric value")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("non-finite numeric value")
    return x


def load_registry() -> dict:
    with REGISTRY_PATH.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)

    datasets = registry.get("datasets", {})
    statuses = registry.get("statuses", {})
    required_dimensions = (
        "provenance_status",
        "representation_status",
        "numerical_integrity_status",
        "temporal_status",
        "model_role",
    )
    missing_datasets = sorted(set(DATASETS) - set(datasets))
    extra_datasets = sorted(set(datasets) - set(DATASETS))
    if missing_datasets or extra_datasets:
        raise ValueError(
            "registry dataset mismatch: "
            f"missing={missing_datasets}, extra={extra_datasets}"
        )

    for dimension in required_dimensions:
        allowed = set(statuses.get(dimension, []))
        if not allowed:
            raise ValueError(f"registry has no allowed statuses for {dimension}")
        for name in DATASETS:
            value = datasets[name].get(dimension)
            if value not in allowed:
                raise ValueError(
                    f"{name}: invalid {dimension}={value!r}; allowed={sorted(allowed)}"
                )
    return registry


def audit_dataset(path: Path) -> tuple[dict, set[date]]:
    errors: list[str] = []
    warnings: list[str] = []
    dates: list[date] = []
    valid_dates: set[date] = set()
    seen: set[date] = set()

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [c for c in REQUIRED if c not in fields]
        if "Close" not in fields and "Price" not in fields:
            missing.append("Close or Price")
        if missing:
            errors.append(f"missing columns: {missing}")
        if errors:
            return {"errors": errors, "warnings": warnings}, set()

        for line_no, row in enumerate(reader, start=2):
            try:
                d = parse_date(row["Date"])
            except ValueError as exc:
                errors.append(f"line {line_no}: {exc}")
                continue

            if d in seen:
                errors.append(f"line {line_no}: duplicate date {d.isoformat()}")
            seen.add(d)
            dates.append(d)

            try:
                o = parse_number(row["Open"])
                h = parse_number(row["High"])
                l = parse_number(row["Low"])
                c = parse_number(row["Close"] if "Close" in fields else row["Price"])
            except ValueError as exc:
                warnings.append(f"line {line_no}, {d.isoformat()}: {exc}")
                continue

            valid = True
            if min(o, h, l, c) <= 0:
                warnings.append(f"line {line_no}, {d.isoformat()}: non-positive OHLC")
                valid = False
            if h < max(o, c, l):
                warnings.append(f"line {line_no}, {d.isoformat()}: High violates OHLC bounds")
                valid = False
            if l > min(o, c, h):
                warnings.append(f"line {line_no}, {d.isoformat()}: Low violates OHLC bounds")
                valid = False
            if valid:
                valid_dates.add(d)

    sorted_dates = sorted(dates)
    if dates != sorted_dates:
        warnings.append("dates are not sorted ascending")

    summary = {
        "file": str(path.relative_to(ROOT)),
        "rows": len(dates),
        "start": min(dates).isoformat() if dates else None,
        "end": max(dates).isoformat() if dates else None,
        "unique_dates": len(seen),
        "valid_ohlc_dates": len(valid_dates),
        "errors": errors,
        "warnings": warnings,
        "model_usable": not errors and not warnings,
    }
    return summary, valid_dates


def main() -> int:
    try:
        registry = load_registry()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: data registry validation failed: {exc}")
        return 1

    summaries: dict[str, dict] = {}
    date_sets: dict[str, set[date]] = {}
    all_errors: list[str] = []

    for name in DATASETS:
        path = DATA_DIR / f"{name}.csv"
        if not path.exists():
            summaries[name] = {"file": str(path.relative_to(ROOT)), "errors": ["file missing"]}
            all_errors.append(f"{name}: file missing")
            continue
        summary, dates = audit_dataset(path)
        summary.update(registry["datasets"][name])
        summaries[name] = summary
        date_sets[name] = dates
        all_errors.extend(f"{name}: {err}" for err in summary["errors"])

    pairwise: dict[str, dict[str, int]] = {}
    for left, right in combinations(DATASETS, 2):
        if left in date_sets and right in date_sets:
            pairwise.setdefault(left, {})[right] = len(date_sets[left] & date_sets[right])

    common_dates = None
    for dates in date_sets.values():
        common_dates = set(dates) if common_dates is None else common_dates & dates
    common_dates = common_dates or set()

    result = {
        "datasets": summaries,
        "registry_schema_version": registry.get("schema_version"),
        "registry_status_counts": {
            dimension: {
                value: sum(
                    s.get(dimension) == value
                    for s in summaries.values()
                )
                for value in registry["statuses"][dimension]
            }
            for dimension in registry["statuses"]
        },
        "dataset_count": len(DATASETS),
        "valid_dataset_count": sum(not s.get("errors") for s in summaries.values()),
        "model_clean_dataset_count": sum(s.get("model_usable", False) for s in summaries.values()),
        "warning_count": sum(len(s.get("warnings", [])) for s in summaries.values()),
        "global_common_dates": {
            "count": len(common_dates),
            "start": min(common_dates).isoformat() if common_dates else None,
            "end": max(common_dates).isoformat() if common_dates else None,
        },
        "pairwise_overlap_counts": pairwise,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / "data_audit.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["global_common_dates"], indent=2))
    print(f"audited {len(DATASETS)} datasets; errors={len(all_errors)}")
    if all_errors:
        for error in all_errors:
            print(f"ERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
