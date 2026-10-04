from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from coupled_ambiguity_factor import BLOCKS, CFG, LAMBDAS, N_PERM, PERM_SEED, RHO, common_daily_rows, gamma_series, load_market, predict_beta, ridge_fit

DEVELOPMENT_MARKETS = {
    "SENSEX": ("local", "data/SENSEX.csv"),
    "DAX": ("local", "data/DAX.csv"),
    "FTSE100": ("local", "data/FTSE100.csv"),
    "SP500": ("local", "data/SP500.csv"),
    "SMI": ("local", "data/SMI.csv"),
}
VALIDATION_MARKETS = {
    "CAC40": ("local", "data/CAC40.csv"),
    "FTSEMIB": ("local", "data/FTSEMIB.csv"),
}
INFORMATION_STATES = (("low", 3), ("full", 12))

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

def evaluate_external(dev_arrays, validation, ntrain, nval, market, B, state):
    dev_z, y = normalize_train_external(dev_arrays, validation, ntrain)
    f = development_factor(dev_z, ntrain)
    best = (np.inf, None)
    for lam in LAMBDAS:
        X, Y = y[:ntrain-1], y[1:ntrain]
        coupled = ridge_fit(np.column_stack([X, f[:ntrain-1]]), Y, lam)
        cur, yt = y[ntrain:ntrain+nval-1], y[ntrain+1:ntrain+nval]
        pred = predict_beta(coupled, np.column_stack([cur, f[ntrain:ntrain+nval-1]]))
        score = float(np.sqrt(np.mean((pred-yt)**2)))
        if score < best[0]:
            best = (score, lam)
    lam = best[1]
    X, Y = y[:ntrain+nval-1], y[1:ntrain+nval]
    local = ridge_fit(X, Y, lam)
    coupled = ridge_fit(np.column_stack([X, f[:ntrain+nval-1]]), Y, lam)
    cur, yt = y[ntrain+nval-1:-1], y[ntrain+nval:]
    local_pred = predict_beta(local, cur)
    coupled_pred = predict_beta(coupled, np.column_stack([cur, f[ntrain+nval-1:-1]]))
    local_rmse = float(np.sqrt(np.mean((local_pred-yt)**2)))
    coupled_rmse = float(np.sqrt(np.mean((coupled_pred-yt)**2)))
    observed_delta = local_rmse - coupled_rmse
    rng = np.random.default_rng(PERM_SEED)
    perm_delta = []
    for _ in range(N_PERM):
        fp = rng.permutation(f[ntrain+nval-1:-1])
        pred = predict_beta(coupled, np.column_stack([cur, fp]))
        perm_rmse = float(np.sqrt(np.mean((pred-yt)**2)))
        perm_delta.append(local_rmse-perm_rmse)
    perm_delta = np.asarray(perm_delta)
    return {
        "status":"ok","market":market,"B":B,"state":state,"periods":len(y),
        "ntrain":ntrain,"nval":nval,"ntest":len(yt),"lambda":float(lam),
        "local_rmse":local_rmse,"coupled_rmse":coupled_rmse,"delta_rmse":observed_delta,
        "perm_delta_mean":float(perm_delta.mean()),"perm_delta_sd":float(perm_delta.std()),
        "perm_delta_q025":float(np.quantile(perm_delta,0.025)),
        "perm_delta_q975":float(np.quantile(perm_delta,0.975)),
        "perm_p_improve":float((1+np.sum(perm_delta>=observed_delta))/(N_PERM+1)),
        "factor_rho1":float(np.corrcoef(f[1:ntrain],f[:ntrain-1])[0,1]),
        "scaling_fit":"train_only","factor_fit":"development_markets_train_only",
        "validation_market_excluded_from_factor":True,"rho":RHO,
    }

def main():
    development_rows = {m: load_market(m,*spec) for m,spec in DEVELOPMENT_MARKETS.items()}
    validation_rows = {m: load_market(m,*spec) for m,spec in VALIDATION_MARKETS.items()}
    _, rows = common_daily_rows({**development_rows, **validation_rows})
    results = []
    for B in BLOCKS:
        W,H,k = CFG[B]
        for state_name,input_dim in INFORMATION_STATES:
            series = {m: gamma_series(r,B,W,H,k,input_dim) for m,r in rows.items()}
            for market in VALIDATION_MARKETS:
                validation, dates = series[market]
                dev_arrays = {m: series[m][0] for m in DEVELOPMENT_MARKETS}
                n = len(dates)
                record = {"market":market,"B":B,"state":state_name,"periods":n,
                          "start":dates[0] if dates else None,"end":dates[-1] if dates else None,
                          "required_minimum":20,"validation_market_excluded_from_factor":True}
                if n < 20:
                    record["status"]="insufficient_periods"; results.append(record); print(json.dumps(record),flush=True); continue
                ntrain,nval = int(0.60*n),int(0.20*n)
                results.append({**record,**evaluate_external(dev_arrays,validation,ntrain,nval,market,B,state_name)})
                print(json.dumps(results[-1]),flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/future_market_validation.json").write_text(json.dumps(results,indent=2))
    with open("results/future_market_validation.csv","w",newline="",encoding="utf-8") as handle:
        fields=sorted({key for row in results for key in row})
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(results)

if __name__=="__main__":
    main()
