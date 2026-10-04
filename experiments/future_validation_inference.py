from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

RESULTS = Path("results/future_market_validation.json")
OUT = Path("results/future_validation_inference.json")
MC_SEED = 20261004
MC_REPS = 10000


def main():
    rows = json.loads(RESULTS.read_text())
    ok = [r for r in rows if r.get("status") == "ok"]
    if len(ok) != 12:
        raise RuntimeError(f"Expected 12 completed validation cells, found {len(ok)}")

    deltas = np.asarray([r["delta_rmse"] for r in ok], dtype=float)
    positive = int(np.sum(deltas > 0))
    negative = int(np.sum(deltas < 0))
    zero = int(np.sum(deltas == 0))

    # The cell-level sign test is reported only as a descriptive diagnostic:
    # the 12 cells are repeated configurations on two markets, not 12
    # independent replications.
    cell_sign = binomtest(positive, len(deltas), 0.5, alternative="two-sided")

    by_market = {}
    for market in sorted({r["market"] for r in ok}):
        md = np.asarray([r["delta_rmse"] for r in ok if r["market"] == market])
        by_market[market] = {
            "n_cells": int(len(md)),
            "positive_cells": int(np.sum(md > 0)),
            "negative_cells": int(np.sum(md < 0)),
            "mean_delta_rmse": float(md.mean()),
            "median_delta_rmse": float(np.median(md)),
            "min_delta_rmse": float(md.min()),
            "max_delta_rmse": float(md.max()),
            "mean_perm_p_improve": float(np.mean(
                [r["perm_p_improve"] for r in ok if r["market"] == market]
            )),
            "median_perm_p_improve": float(np.median(
                [r["perm_p_improve"] for r in ok if r["market"] == market]
            )),
        }

    # Aggregate permutation diagnostic: independently sample one null delta
    # from each cell's already-generated permutation distribution and form
    # the mean across the 12 cells. This is explicitly exploratory because
    # the aggregate statistic was not pre-registered before observing results.
    distributions = [
        np.asarray(r["perm_delta_distribution"], dtype=float)
        for r in ok
    ]
    rng = np.random.default_rng(MC_SEED)
    null_means = np.empty(MC_REPS, dtype=float)
    for i in range(MC_REPS):
        null_means[i] = np.mean([
            d[rng.integers(0, len(d))]
            for d in distributions
        ])

    observed_mean = float(deltas.mean())
    exploratory_p = float(
        (1 + np.sum(null_means >= observed_mean)) / (MC_REPS + 1)
    )

    out = {
        "schema_version": 1,
        "n_validation_cells": int(len(ok)),
        "n_markets": int(len(by_market)),
        "markets": sorted(by_market),
        "positive_cells": positive,
        "negative_cells": negative,
        "zero_cells": zero,
        "mean_delta_rmse": observed_mean,
        "median_delta_rmse": float(np.median(deltas)),
        "min_delta_rmse": float(deltas.min()),
        "max_delta_rmse": float(deltas.max()),
        "cell_level_sign_test_p_two_sided": float(cell_sign.pvalue),
        "cell_level_sign_test_status": "descriptive_only_non_independent_cells",
        "market_level": by_market,
        "aggregate_permutation": {
            "method": "independent_resampling_from_each_cell_permutation_distribution",
            "seed": MC_SEED,
            "replications": MC_REPS,
            "observed_mean_delta_rmse": observed_mean,
            "null_mean_delta_rmse": float(null_means.mean()),
            "null_sd_delta_rmse": float(null_means.std()),
            "null_q025": float(np.quantile(null_means, 0.025)),
            "null_q975": float(np.quantile(null_means, 0.975)),
            "exploratory_p_improve": exploratory_p,
            "status": "exploratory_not_preregistered",
        },
        "interpretation": (
            "The 12 validation cells are six repeated configurations on each "
            "of two held-out markets, not 12 independent market replications. "
            "The aggregate point estimate is therefore reported descriptively. "
            "Market-level replication is n=2 and cannot support a strong "
            "generalization claim. The aggregate permutation calculation is "
            "exploratory because no single cross-cell aggregate statistic was "
            "pre-registered before the validation results were observed."
        ),
    }

    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
