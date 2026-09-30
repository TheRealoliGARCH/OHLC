from __future__ import annotations

import csv, io, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

RHO = 0.03
MARKETS = {
    "SENSEX": ("local", "data/SENSEX.csv"),
    "DAX": ("local", "data/DAX.csv"),
    "FTSE100": ("local", "data/FTSE100.csv"),
    "SP500": ("local", "data/SP500.csv"),
    "SMI": ("local", "data/SMI.csv"),
}
BLOCKS = (20, 40, 60)
CFG = {20: (40, 5, 10), 40: (20, 5, 3), 60: (15, 3, 3)}
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
N_PERM = 1000
PERM_SEED = 20260930

def parse_float(s):
    s = s.strip().replace(",", "").replace("%", "")
    if s in ("", "-", "—", "nan", "NaN"):
        return np.nan
    return float(s)

def load_market(name, source, path_or_url):
    if source == "local":
        text = Path(path_or_url).read_text(encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported market source: {source}")
    rows = list(csv.DictReader(io.StringIO(text)))
    out = []
    for r in rows:
        d = (r.get("Date") or r.get("date") or "").strip()
        date = None
        for fmt in ("%d-%B-%Y", "%m/%d/%Y", "%Y-%m-%d"):
            try:
                import datetime as dt
                date = dt.datetime.strptime(d, fmt).date().isoformat()
                break
            except ValueError:
                pass
        if date is None:
            continue
        def col(*names):
            for n in names:
                if n in r:
                    return parse_float(r[n])
            return np.nan
        o, h, l, c = col("Open"), col("High"), col("Low"), col("Close", "Price")
        if np.isfinite(o+h+l+c) and h > l:
            out.append((date, o, h, l, c))
    out.sort()
    return out

def cumulant_state(block):
    o = np.asarray([x[1] for x in block], float)
    h = np.asarray([x[2] for x in block], float)
    l = np.asarray([x[3] for x in block], float)
    c = np.asarray([x[4] for x in block], float)
    R = h-l
    good = np.isfinite(R) & (R > 0)
    R, o, c = R[good], o[good], c[good]
    q = (c-o)/R
    if len(R) < 8:
        return None
    rc, qc = R-R.mean(), q-q.mean()
    m20, m11, m02 = np.mean(rc**2), np.mean(rc*qc), np.mean(qc**2)
    m30, m21, m12, m03 = np.mean(rc**3), np.mean(rc**2*qc), np.mean(rc*qc**2), np.mean(qc**3)
    m40, m31, m22, m13, m04 = (
        np.mean(rc**4), np.mean(rc**3*qc), np.mean(rc**2*qc**2),
        np.mean(rc*qc**3), np.mean(qc**4)
    )
    return np.array([
        m20, m11, m02, m30, m21, m12, m03,
        m40-3*m20*m20,
        m31-3*m20*m11,
        m22-m20*m02-2*m11*m11,
        m13-3*m02*m11,
        m04-3*m02*m02,
    ], float)

def block_states(rows, B):
    states, dates = [], []
    for j in range(len(rows)//B):
        z = cumulant_state(rows[j*B:(j+1)*B])
        if z is not None:
            states.append(z)
            dates.append(rows[(j+1)*B-1][0])
    return np.asarray(states), dates

def ridge_fit(X, Y, lam):
    X1 = np.column_stack([np.ones(len(X)), X])
    P = np.eye(X1.shape[1]); P[0,0] = 0
    return np.linalg.solve(X1.T@X1 + lam*P, X1.T@Y)

def predict_beta(beta, X):
    return np.column_stack([np.ones(len(X)), X]) @ beta

def knn_prediction(X, Y, x, k):
    d = np.sum((X-x[None,:])**2, axis=1)
    ii = np.argsort(d)[:min(k, len(X))]
    return Y[ii].mean(axis=0)

def knn_residuals(X, Y, k):
    out = []
    for i in range(len(X)):
        if len(X) == 1:
            pred = Y[i]
        else:
            d = np.sum((X-X[i][None,:])**2, axis=1); d[i] = np.inf
            ii = np.argsort(d)[:min(k, len(X)-1)]
            pred = Y[ii].mean(axis=0)
        out.append(Y[i]-pred)
    return np.asarray(out)

def bounded_functions():
    f = [lambda x,j=j: np.tanh(x[:,j]) for j in range(9)]
    f.extend([
        lambda x: np.tanh(np.linalg.norm(x,axis=1)),
        lambda x: np.tanh(np.linalg.norm(x,axis=1)/math.sqrt(x.shape[1])),
        lambda x: np.tanh(x[:,0]*x[:,1]),
        lambda x: np.tanh(x[:,1]*x[:,2]),
        lambda x: np.tanh(x[:,0]*x[:,3]),
        lambda x: np.tanh(0.5*x[:,0]-0.5*x[:,3]+0.7071*x[:,5]),
        lambda x: np.tanh(0.577*x[:,0]+0.577*x[:,1]+0.577*x[:,2]),
        lambda x: np.tanh(0.5*x[:,2]-0.5*x[:,7]+0.7071*x[:,8]),
        lambda x: np.tanh(np.mean(x[:,:6],axis=1)),
    ])
    return f

FUNCTIONS = bounded_functions()

def robust_expectation(values, rho=RHO, upper=True):
    v = np.clip(np.asarray(values,float), -1.0, 1.0)
    x = v if upper else -v
    def objective(logeta):
        eta = math.exp(logeta)
        a = x/eta
        m = float(np.max(a))
        lse = m + math.log(float(np.mean(np.exp(a-m))))
        return eta*rho + eta*lse
    res = minimize_scalar(objective, bounds=(-7.0,7.0), method="bounded",
                          options={"xatol":2e-5})
    val = float(res.fun)
    return val if upper else -val

def ambiguity_state(states, t, input_dim, k):
    X, Y = states[:t-1], states[1:t]
    if len(X) < 16:
        return None
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-10] = 1.0
    Xs, Ys = (X-mu)/sd, (Y-mu)/sd
    sel = np.arange(input_dim)
    preds, residuals = [], []
    preds.append(Xs[-1].copy()); residuals.append(Ys-Xs)
    beta = ridge_fit(Xs[:,sel], Ys, 10.0)
    preds.append(predict_beta(beta, Xs[-1:,sel])[0])
    residuals.append(Ys-predict_beta(beta, Xs[:,sel]))
    preds.append(knn_prediction(Xs[:,sel], Ys, Xs[-1,sel], k))
    residuals.append(knn_residuals(Xs[:,sel], Ys, k))
    lows, highs = [], []
    for pred, resid in zip(preds, residuals):
        support = pred[None,:] + resid
        V = np.column_stack([fn(support) for fn in FUNCTIONS])
        lows.append([robust_expectation(V[:,j], upper=False) for j in range(V.shape[1])])
        highs.append([robust_expectation(V[:,j], upper=True) for j in range(V.shape[1])])
    return np.r_[np.min(lows,axis=0), np.max(highs,axis=0)]

def gamma_series(rows, B, W, H, k, input_dim):
    states, dates = block_states(rows, B)
    out, od = [], []
    for t in range(max(W+1,16), len(states)):
        g = ambiguity_state(states, t, input_dim, k)
        if g is not None:
            out.append(g); od.append(dates[t-1])
    return np.asarray(out), od

def common_daily_rows(rows):
    maps={m:{r[0]:r for r in rr} for m,rr in rows.items()}
    dates=sorted(set.intersection(*(set(mp) for mp in maps.values())))
    return dates,{m:[maps[m][d] for d in dates] for m in maps}

def normalize_train(arrays, nfit):
    # Freeze each market's standardization using training observations only.
    # The frozen transform is then applied unchanged to validation and test.
    mu={m:a[:nfit].mean(0) for m,a in arrays.items()}
    sd={m:a[:nfit].std(0) for m,a in arrays.items()}
    for m in sd: sd[m][sd[m]<1e-10]=1.0
    return {m:(a-mu[m])/sd[m] for m,a in arrays.items()}

def leave_one_out_factor(z, omit, ntrain):
    others=[m for m in z if m!=omit]
    G=np.mean(np.stack([z[m] for m in others],axis=0),axis=0)
    center=G[:ntrain].mean(0)
    _,_,Vt=np.linalg.svd(G[:ntrain]-center,full_matrices=False)
    w=Vt[0]
    return (G-center)@w

def evaluate(arrays, omit, ntrain, nval):
    z=normalize_train(arrays,ntrain)
    f=leave_one_out_factor(z,omit,ntrain)
    y=z[omit]
    best=(np.inf,None)
    for lam in LAMBDAS:
        X=y[:ntrain-1]; Y=y[1:ntrain]
        b=ridge_fit(X,Y,lam)
        a=ridge_fit(np.column_stack([X,f[:ntrain-1]]),Y,lam)
        cur=y[ntrain:ntrain+nval-1]; yt=y[ntrain+1:ntrain+nval]
        pa=predict_beta(a,np.column_stack([cur,f[ntrain:ntrain+nval-1]]))
        score=float(np.sqrt(np.mean((pa-yt)**2)))
        if score<best[0]:
            best=(score,lam)
    lam=best[1]
    X=y[:ntrain+nval-1]; Y=y[1:ntrain+nval]
    b=ridge_fit(X,Y,lam)
    a=ridge_fit(np.column_stack([X,f[:ntrain+nval-1]]),Y,lam)
    cur=y[ntrain+nval-1:-1]; yt=y[ntrain+nval:]
    pb=predict_beta(b,cur)
    pa=predict_beta(a,np.column_stack([cur,f[ntrain+nval-1:-1]]))
    rb=float(np.sqrt(np.mean((pb-yt)**2)))
    ra=float(np.sqrt(np.mean((pa-yt)**2)))
    rng=np.random.default_rng(PERM_SEED)
    perm=[]
    perm_delta=[]
    testf=f[ntrain+nval-1:-1]
    for _ in range(N_PERM):
        fp=rng.permutation(testf)
        pp=predict_beta(a,np.column_stack([cur,fp]))
        pr=float(np.sqrt(np.mean((pp-yt)**2)))
        perm.append(pr)
        perm_delta.append(rb-pr)
    perm_delta=np.asarray(perm_delta)
    # One-sided randomization p-value for an improvement (larger delta is better).
    perm_p_improve=float((1+np.sum(perm_delta>=rb-ra))/(N_PERM+1))
    return {
        "n":len(y),"ntrain":ntrain,"nval":nval,"ntest":len(yt),
        "lambda":float(lam),"local_rmse":rb,"coupled_rmse":ra,
        "delta_rmse":rb-ra,"perm_mean_rmse":float(np.mean(perm)),
        "perm_sd_rmse":float(np.std(perm)),
        "perm_delta_mean":float(np.mean(perm_delta)),
        "perm_delta_sd":float(np.std(perm_delta)),
        "perm_delta_q025":float(np.quantile(perm_delta,0.025)),
        "perm_delta_q975":float(np.quantile(perm_delta,0.975)),
        "perm_p_improve":perm_p_improve,
        "perm_delta_distribution":perm_delta.tolist(),
        "factor_rho1":float(np.corrcoef(f[1:ntrain],f[:ntrain-1])[0,1]),
        "scaling_fit":"train_only",
        "factor_fit":"train_only",
    }

def main():
    rows0={m:load_market(m,*spec) for m,spec in MARKETS.items()}
    dates_daily,rows=common_daily_rows(rows0)
    all_results=[]
    for B in BLOCKS:
        W,H,k=CFG[B]
        for state_name,input_dim in (("low",3),("full",12)):
            series={m:gamma_series(r,B,W,H,k,input_dim) for m,r in rows.items()}
            arrays={m:g for m,(g,d) in series.items()}
            dates=series["SENSEX"][1]
            n=len(dates)
            if n<20:
                raise RuntimeError(f"Too few aligned periods for B={B}, state={state_name}: {n}")
            ntrain=int(0.60*n); nval=int(0.20*n)
            for market in arrays:
                res=evaluate(arrays,market,ntrain,nval)
                res.update({"B":B,"info_state":state_name,"market":market,
                            "periods":n,"start":dates[0],"end":dates[-1],"rho":RHO})
                all_results.append(res)
                print(json.dumps(res),flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/coupled_ambiguity_factor.json").write_text(json.dumps(all_results,indent=2))
    with open("results/coupled_ambiguity_factor.csv","w",newline="") as f:
        fields=sorted(k for k in all_results[0] if k != "perm_delta_distribution")
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();
        w.writerows({k:v for k,v in r.items() if k in fields} for r in all_results)

if __name__=="__main__":
    main()
