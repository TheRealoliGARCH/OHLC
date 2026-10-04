from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


EXPECTED_MARKETS = ("CAC40", "FTSEMIB")
EXPECTED_BLOCKS = (20, 40, 60)
EXPECTED_STATES = ("low", "full")


def summarize(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    expected = len(EXPECTED_MARKETS) * len(EXPECTED_BLOCKS) * len(EXPECTED_STATES)
    if len(ok) != expected:
        raise ValueError(
            f"Expected exactly {expected} successful validation cells; found {len(ok)}."
        )

    keys = {(r["market"], int(r["B"]), r["state"]) for r in ok}
    expected_keys = {
        (m, b, s)
        for m in EXPECTED_MARKETS
        for b in EXPECTED_BLOCKS
        for s in EXPECTED_STATES
    }
    if keys != expected_keys:
        raise ValueError("Validation results do not match the pre-declared 12-cell design.")

    deltas = np.asarray([float(r["delta_rmse"]) for r in ok], dtype=float)
    pvals = np.asarray([float(r["perm_p_improve"]) for r in ok], dtype=float)

    market_summary = {}
    for market in EXPECTED_MARKETS:
        x = np.asarray(
            [float(r["delta_rmse"]) for r in ok if r["market"] == market],
            dtype=float,
        )
        market_summary[market] = {
            "n_cells": int(len(x)),
            "positive_cells": int(np.sum(x > 0)),
            "negative_cells": int(np.sum(x < 0)),
            "mean_delta_rmse": float(x.mean()),
            "median_delta_rmse": float(np.median(x)),
        }

    configuration_summary = {}
    for B in EXPECTED_BLOCKS:
        for state in EXPECTED_STATES:
            x = np.asarray(
                [
                    float(r["delta_rmse"])
                    for r in ok
                    if int(r["B"]) == B and r["state"] == state
                ],
                dtype=float,
            )
            configuration_summary[f"B{B}_{state}"] = {
                "n_markets": int(len(x)),
                "positive_markets": int(np.sum(x > 0)),
                "mean_delta_rmse": float(x.mean()),
            }

    market_means = np.asarray(
        [market_summary[m]["mean_delta_rmse"] for m in EXPECTED_MARKETS],
        dtype=float,
    )
    market_sign = binomtest(
        int(np.sum(market_means > 0)),
        len(market_means),
        0.5,
        alternative="two-sided",
    )

    bonferroni_alpha = 0.05 / len(pvals)

    return {
        "design": {
            "markets": list(EXPECTED_MARKETS),
            "block_sizes": list(EXPECTED_BLOCKS),
            "information_states": list(EXPECTED_STATES),
            "n_cells": int(len(ok)),
            "aggregate_statistic_predeclared": False,
        },
        "cell_level": {
            "positive_cells": int(np.sum(deltas > 0)),
            "negative_cells": int(np.sum(deltas < 0)),
            "zero_cells": int(np.sum(deltas == 0)),
            "mean_delta_rmse": float(deltas.mean()),
            "median_delta_rmse": float(np.median(deltas)),
            "min_delta_rmse": float(deltas.min()),
            "max_delta_rmse": float(deltas.max()),
        },
        "market_level": {
            "summary": market_summary,
            "positive_market_means": int(np.sum(market_means > 0)),
            "two_sided_exact_sign_test_p": float(market_sign.pvalue),
            "interpretation": (
                "Only two held-out markets are available; market-level inference "
                "has extremely limited power and is reported descriptively."
            ),
        },
        "configuration_level": configuration_summary,
        "cell_permutation_summary": {
            "n_cells_with_p_improve_lt_0_05": int(np.sum(pvals < 0.05)),
            "n_cells_with_p_improve_lt_bonferroni_0_05": int(
                np.sum(pvals < bonferroni_alpha)
            ),
            "bonferroni_alpha": float(bonferroni_alpha),
            "minimum_p_improve": float(pvals.min()),
            "median_p_improve": float(np.median(pvals)),
            "maximum_p_improve": float(pvals.max()),
        },
        "interpretation": (
            "This aggregation is exploratory because no single aggregate test "
            "statistic was pre-declared before observing the 12 validation results. "
            "The 12 cells are repeated configurations on only two held-out markets "
            "and must not be treated as 12 independent market replications. "
            "Per-cell permutation inference remains the primary cell-level "
            "inferential result."
        ),
    }


def main():
    path = Path("results/future_market_validation.json")
    rows = json.loads(path.read_text())
    out = summarize(rows)
    Path("results").mkdir(exist_ok=True)
    Path("results/future_validation_inference.json").write_text(
        json.dumps(out, indent=2)
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
