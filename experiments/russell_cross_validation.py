from __future__ import annotations

import csv, json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from coupled_ambiguity_factor import (
    CFG,
    LAMBDAS,
    N_PERM,
    PERM_SEED,
    RHO,
    BLOCKS,
    FUNCTIONS,
    ambiguity_state,
    block_states,
    common_daily_rows,
    gamma_series,
    load_market,
    predict_beta,
    ridge_fit,
)

DEV_MARKETS = {
    "SENSEX": ("local", "data/SENSEX.csv"),
    "DAX": ("local", "data/DAX.csv"),
    "FTSE100": ("local", "data/FTSE100.csv"),
    "SP500": ("local", "data/SP500.csv"),
}
VALIDATION_MARKET = ("RUSSELL2000", ("local", "data/RUSSELL2000.csv"))


def normalize_train_external(dev_arrays, validation, nfit):
    mu = {m: a[:nfit].mean(0) for m, a in dev_arrays.items()}
    sd = {m: a[:nfit].std(0) for m, a in dev_arrays.items()}
    for m in sd:
        sd[m][sd[m] < 1e-10] = 1.0
    dev_z = {m: (a - mu[m]) / sd[m] for m, a in dev_arrays.items()}
    vmu, vsd = validation[:nfit].mean(0), validation[:nfit].std(0)
    vsd[vsd < 1e-10] = 1.0
    return dev_z, (validation - vmu) / vsd


def development_factor(dev_z, ntrain):
    G = np.mean(np.stack(list(dev_z.values()), axis=0), axis=0)
    center = G[:ntrain].mean(0)
    _, _, Vt = np.linalg.svd(G[:ntrain] - center, full_matrices=False)
    return (G - center) @ Vt[0]


def evaluate_external(dev_arrays, validation, ntrain, nval):
    dev_z, y = normalize_train_external(dev_arrays, validation, ntrain)
    f = development_factor(dev_z, ntrain)

    best = (np.inf, None)
    for lam in LAMBDAS:
        X = y[:ntrain-1]
        Y = y[1:ntrain]
        a = ridge_fit(np.column_stack([X, f[:ntrain-1]]), Y, lam)
        cur = y[ntrain:ntrain+nval-1]
        yt = y[ntrain+1:ntrain+nval]
        pa = predict_beta(a, np.column_stack([cur, f[ntrain:ntrain+nval-1]]))
        score = float(np.sqrt(np.mean((pa - yt) ** 2)))
        if score < best[0]:
            best = (score, lam)

    lam = best[1]
    X = y[:ntrain+nval-1]
    Y = y[1:ntrain+nval]
    local = ridge_fit(X, Y, lam)
    coupled = ridge_fit(np.column_stack([X, f[:ntrain+nval-1]]), Y, lam)

    cur = y[ntrain+nval-1:-1]
    yt = y[ntrain+nval:]
    pl = predict_beta(local, cur)
    pc = predict_beta(
        coupled, np.column_stack([cur, f[ntrain+nval-1:-1]])
    )
    local_rmse = float(np.sqrt(np.mean((pl - yt) ** 2)))
    coupled_rmse = float(np.sqrt(np.mean((pc - yt) ** 2)))
    observed_delta = local_rmse - coupled_rmse

    rng = np.random.default_rng(PERM_SEED)
    perm_delta = []
    for _ in range(N_PERM):
        fp = rng.permutation(f[ntrain+nval-1:-1])
        pp = predict_beta(coupled, np.column_stack([cur, fp]))
        perm_rmse = float(np.sqrt(np.mean((pp - yt) ** 2)))
        perm_delta.append(local_rmse - perm_rmse)
    perm_delta = np.asarray(perm_delta)

    return {
        "status": "ok",
        "market": "RUSSELL2000",
        "n": len(y),
        "ntrain": ntrain,
        "nval": nval,
        "ntest": len(yt),
        "lambda": float(lam),
        "local_rmse": local_rmse,
        "coupled_rmse": coupled_rmse,
        "delta_rmse": observed_delta,
        "perm_delta_mean": float(perm_delta.mean()),
        "perm_delta_sd": float(perm_delta.std()),
        "perm_delta_q025": float(np.quantile(perm_delta, 0.025)),
        "perm_delta_q975": float(np.quantile(perm_delta, 0.975)),
        "perm_p_improve": float(
            (1 + np.sum(perm_delta >= observed_delta)) / (N_PERM + 1)
        ),
        "factor_rho1": float(np.corrcoef(f[1:ntrain], f[:ntrain-1])[0, 1]),
        "scaling_fit": "train_only",
        "factor_fit": "development_markets_train_only",
        "validation_market_excluded_from_factor": True,
    }


def main():
    dev_rows = {
        m: load_market(m, *spec) for m, spec in DEV_MARKETS.items()
    }
    validation_name, validation_spec = VALIDATION_MARKET
    validation_rows = load_market(validation_name, *validation_spec)

    # The validation market is included only in calendar alignment; its values
    # never enter the development factor.
    rows0 = {**dev_rows, validation_name: validation_rows}
    _, rows = common_daily_rows(rows0)

    results = []
    for B in BLOCKS:
        W, H, k = CFG[B]
        series = {
            m: gamma_series(r, B, W, H, k, 3)
            for m, r in rows.items()
        }
        dev_arrays = {m: series[m][0] for m in DEV_MARKETS}
        validation = series[validation_name][0]
        dates = series[validation_name][1]
        n = len(dates)

        record = {
            "market": validation_name,
            "B": B,
            "state": "low",
            "periods": n,
            "start": dates[0] if dates else None,
            "end": dates[-1] if dates else None,
            "validation_market_excluded_from_factor": True,
        }
        if n < 20:
            record["status"] = "insufficient_periods"
            record["required_minimum"] = 20
            results.append(record)
            print(json.dumps(record), flush=True)
            continue

        ntrain, nval = int(0.60*n), int(0.20*n)
        results.append(
            {
                **record,
                **evaluate_external(dev_arrays, validation, ntrain, nval),
                "B": B,
                "state": "low",
                "periods": n,
                "start": dates[0],
                "end": dates[-1],
                "rho": RHO,
            }
        )
        print(json.dumps(results[-1]), flush=True)

    Path("results").mkdir(exist_ok=True)
    Path("results/russell_cross_validation.json").write_text(
        json.dumps(results, indent=2)
    )
    with open("results/russell_cross_validation.csv", "w", newline="") as f:
        fields = sorted(results[0])
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
