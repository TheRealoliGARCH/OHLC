from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_1samp


def main():
    rows = json.loads(Path("results/coupled_ambiguity_factor.json").read_text())
    deltas = np.asarray([r["delta_rmse"] for r in rows], float)
    positive = int(np.sum(deltas > 0))
    sign = binomtest(positive, len(deltas), 0.5, alternative="two-sided")

    market_means = {}
    for r in rows:
        market_means.setdefault(r["market"], []).append(r["delta_rmse"])
    market_means = {m: float(np.mean(v)) for m, v in market_means.items()}
    mm = np.asarray(list(market_means.values()), float)

    rng = np.random.default_rng(20260930)
    boot = np.asarray([
        np.mean(rng.choice(mm, size=len(mm), replace=True))
        for _ in range(10000)
    ])

    perm = np.asarray([r["perm_delta_distribution"] for r in rows], float)
    pooled_perm_mean = perm.mean(axis=0)
    pooled_perm_p = float(
        (1 + np.sum(pooled_perm_mean >= deltas.mean()))
        / (len(pooled_perm_mean) + 1)
    )

    out = {
        "n_configurations": int(len(deltas)),
        "positive_configurations": positive,
        "negative_configurations": int(np.sum(deltas < 0)),
        "mean_delta_rmse": float(deltas.mean()),
        "median_delta_rmse": float(np.median(deltas)),
        "sign_test_p_two_sided": float(sign.pvalue),
        "market_mean_delta_rmse": market_means,
        "market_level_one_sample_t_p": float(ttest_1samp(mm, 0).pvalue),
        "market_bootstrap_ci95": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
        "pooled_permutation_mean_delta": float(pooled_perm_mean.mean()),
        "pooled_permutation_sd_delta": float(pooled_perm_mean.std()),
        "pooled_permutation_q025": float(np.quantile(pooled_perm_mean, 0.025)),
        "pooled_permutation_q975": float(np.quantile(pooled_perm_mean, 0.975)),
        "pooled_permutation_p_improve": pooled_perm_p,
        "interpretation": (
            "Configuration-level evidence is summarized separately from "
            "market-level inference; the 24 configurations are not treated "
            "as independent markets."
        ),
    }

    Path("results/inference_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
