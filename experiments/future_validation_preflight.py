#!/usr/bin/env python3
"""Preflight the pre-declared future-validation temporal design.

This script inspects only temporal/data-availability consequences of the
declared validation design. It does not inspect predictive outcomes and does
not modify the model specification.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from coupled_ambiguity_factor import BLOCKS, CFG, gamma_series, load_market, MARKETS, common_daily_rows

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DESIGN_PATH = DATA_DIR / "future_validation_design.json"
OUT_DIR = ROOT / "results"

LOW_INPUT_DIM = 3
FULL_INPUT_DIM = 12
INFORMATION_STATES = (("low", LOW_INPUT_DIM), ("full", FULL_INPUT_DIM))


def load_design() -> dict:
    with DESIGN_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_design(design: dict) -> None:
    development = design["development_factor_markets"]
    candidates = design["declared_validation_candidates"]

    expected_development = [
        "SENSEX", "DAX", "FTSE100", "SP500", "SMI"
    ]
    assert development == expected_development
    assert len(candidates) == len(set(candidates))
    assert set(candidates).issubset(set(MARKET_FILES))
    assert design["temporal_rule"]["calendar_alignment"] == "exact_date_intersection"
    assert design["temporal_rule"]["forward_fill"] is False
    assert design["temporal_rule"]["backward_fill"] is False
    assert design["temporal_rule"]["global_all_market_intersection"] is False
    assert design["temporal_rule"]["candidate_enters_development_factor"] is False
    assert design["temporal_rule"]["minimum_post_transformation_periods"] == 20
    assert design["temporal_rule"]["required_configuration_cells"] == (
        "all three existing block sizes crossed with both existing information-state specifications"
    )
    assert design["model_specification"]["block_sizes"] == list(BLOCKS)
    assert design["model_specification"]["information_states"] == ["low", "full"]
    assert design["model_specification"]["retuning_allowed"] is False


MARKET_FILES = {
    name: ("local", f"data/{name}.csv")
    for name in [
        "SENSEX", "DAX", "FTSE100", "SP500", "SMI",
        "NIKKEI225", "ASX200", "CAC40", "SHANGHAI_COMPOSITE",
        "TAIWAN_WEIGHTED", "IBEX35", "FTSEMIB", "BOVESPA", "BMV_IPC",
    ]
}


def preflight_candidate(name: str, development_markets: list[str]) -> list[dict]:
    rows0 = {
        market: load_market(market, *MARKET_FILES[market])
        for market in [*development_markets, name]
    }
    _, rows = common_daily_rows(rows0)

    records: list[dict] = []
    for B in BLOCKS:
        W, H, k = CFG[B]
        series = {
            market: gamma_series(rows[market], B, W, H, k, input_dim)
            for market in [*development_markets, name]
            for input_dim in [LOW_INPUT_DIM]
        }

        for state_name, input_dim in INFORMATION_STATES:
            series = {
                market: gamma_series(rows[market], B, W, H, k, input_dim)
                for market in [*development_markets, name]
            }
            dates = series[name][1]
            n = len(dates)
            records.append(
                {
                    "candidate": name,
                    "B": B,
                    "state": state_name,
                    "periods": n,
                    "start": dates[0] if dates else None,
                    "end": dates[-1] if dates else None,
                    "required_minimum": 20,
                    "status": "admissible_cell" if n >= 20 else "insufficient_periods",
                    "candidate_excluded_from_factor": True,
                }
            )

    return records


def main() -> int:
    design = load_design()
    validate_design(design)

    candidates = design["declared_validation_candidates"]
    development = design["development_factor_markets"]
    cell_results: list[dict] = []

    for candidate in candidates:
        cells = preflight_candidate(candidate, development)
        cell_results.extend(cells)

    by_candidate = {}
    for candidate in candidates:
        cells = [r for r in cell_results if r["candidate"] == candidate]
        periods = [r["periods"] for r in cells]
        admissible = all(p >= 20 for p in periods)
        by_candidate[candidate] = {
            "candidate": candidate,
            "status": "temporally_admissible" if admissible else "not_temporally_admissible",
            "cell_count": len(cells),
            "minimum_periods_across_cells": min(periods) if periods else 0,
            "maximum_periods_across_cells": max(periods) if periods else 0,
            "all_cells_meet_minimum": admissible,
        }

    result = {
        "design_schema_version": design["schema_version"],
        "development_factor_markets": development,
        "declared_validation_candidates": candidates,
        "temporal_rule": design["temporal_rule"],
        "configuration": {
            "block_sizes": list(BLOCKS),
            "information_states": ["low", "full"],
            "required_cells_per_candidate": len(BLOCKS) * len(INFORMATION_STATES),
        },
        "candidate_summary": by_candidate,
        "cells": cell_results,
    }

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "future_validation_preflight.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with (OUT_DIR / "future_validation_preflight.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "candidate", "B", "state", "periods", "start", "end",
            "required_minimum", "status", "candidate_excluded_from_factor",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cell_results)

    for summary in by_candidate.values():
        print(json.dumps(summary), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
