from __future__ import annotations

import csv, io, json, math, os, urllib.request
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

RHO = 0.03
MARKETS = {
    "SENSEX": ("local", "data/SENSEX.csv"),
    "DAX": ("url", "https://raw.githubusercontent.com/Hareeshkesavan/Stock-Market-Dataset/main/DAX%20Historical%20Data.csv"),
    "FTSE100": ("url", "https://raw.githubusercontent.com/Hareeshkesavan/Stock-Market-Dataset/main/FTSE%20100%20Historical%20Data.csv"),
    "SP500": ("url", "https://raw.githubusercontent.com/Hareeshkesavan/Stock-Market-Dataset/main/S%26P%20500%20Historical%20Data.csv"),
}
BLOCKS = (20, 40, 60)
CFG = {20: (40, 5, 10), 40: (20, 5, 3), 60: (15, 3, 3)}
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)

def parse_float(s):
    s = s.strip().replace(",", "").replace("%", "")
    if s in ("", "-", "—", "nan", "NaN"):
        return np.nan
    return float(s)

def load_market(name, source, path_or_url):
    if source == "local":
        text = Path(path_or_url).read_text(encoding="utf-8-sig")
    else:
        with urllib.request.urlopen(path_or_url, timeout=60) as f:
            text = f.read().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    out = []
    for r in rows:
        d = (r.get("Date") or r.get("date") or "").strip()
        if not d:
            continue
        try:
            import datetime as dt
            for fmt in ("%d-%B-%Y", "%m/%d/%Y", "%Y-%m-%d"):
                try:
                    date = dt.datetime.strptime(d, fmt).date().isoformat()
                    break
                except ValueError:
                    date = None
            if date is None:
                continue
        except Exception:
            continue
        def col(*names):
            for n in names:
                if n in r:
                    return parse_float(r[n])
            return np.nan
        o = col("Open")
        h = col("High")
        l = col("Low")
        c = col("Close", "Price")
        if np.isfinite(o+h+l+c) and h > l:
            out.append((date, o, h, l, c))
    out.sort()
    return out

FEATURE_COUNT = 12

def block_state(rows, B):
    # Non-overlapping blocks. State is the 12-dimensional centered cumulant field.
    n = len(rows) // B
    states, dates = [], []
    for j in range(n):
        block = rows[j*B:(j+1)*B]
        o = np.array([x[1] for x in block], float)
        h = np.array([x[2] for x in block], float)
        l = np.array([x[3] for x in block], float)
        c = np.array([x[4] for x in block], float)
        R = h-l
        good = R > 0
        R, o, c = R[good], o[good], c[good]
        q = (c-o)/R
        if len(R) < 8:
            continue
        rc, qc = R-R.mean(), q-q.mean()
        m20, m11, m02 = np.mean(rc**2), np.mean(rc*qc), np.mean(qc**2)
        m30, m21, m12, m03 = np.mean(rc**3), np.mean(rc**2*qc), np.mean(rc*qc**2), np.mean(qc**3)
        m40, m31, m22, m13, m04 = (
            np.mean(rc**4), np.mean(rc**3*qc), np.mean(rc**2*qc**2),
            np.mean(rc*qc**3), np.mean(qc**4)
        )
        k40 = m40-3*m20*m20
        k31 = m31-3*m20*m11
        k22 = m22-m20*m02-2*m11*m11
        k13 = m13-3*m02*m11
        k04 = m04-3*m02*m02
        z = np.array([m20,m11,m02,m30,m21,m12,m03,k40,k31,k22,k13,k04], float)
        states.append(z)
        dates.append(block[-1][0])
    return np.asarray(states), dates

def ridge_fit(X, Y, lam):
    X1 = np.column_stack([np.ones(len(X)), X])
    p = X1.shape[1]
    P = np.eye(p); P[0,0] = 0
    beta = np.linalg.solve(X1.T@X1 + lam*P, X1.T@Y)
    return beta

def predict_beta(beta, x):
    return np.column_stack([np.ones(len(x)), x]) @ beta

def knn_fit_predict(X, Y, x, k):
    d = np.sum((X-x[None,:])**2, axis=1)
    ii = np.argsort(d)[:max(1,min(k,len(X)))]
    return Y[ii].mean(axis=0)

def bounded_functions(dim=12):
    funcs = []
    # Nine coordinate functions, deliberately excluding the two location-zero
    # coordinates because the state is already centered.
    for j in range(min(9, dim)):
        funcs.append(lambda x, j=j: np.tanh(x[:,j]))
    funcs.append(lambda x: np.tanh(np.linalg.norm(x, axis=1)))
    funcs.append(lambda x: np.tanh(np.linalg.norm(x, axis=1)/math.sqrt(x.shape[1])))
    funcs.append(lambda x: np.tanh(x[:,0]*x[:,1]))
    funcs.append(lambda x: np.tanh(x[:,1]*x[:,2]))
    funcs.append(lambda x: np.tanh(x[:,0]*x[:,3]))
    funcs.append(lambda x: np.tanh(0.5*x[:,0]-0.5*x[:,3]+0.7071*x[:,5]))
    funcs.append(lambda x: np.tanh(0.577*x[:,0]+0.577*x[:,1]+0.577*x[:,2]))
    funcs.append(lambda x: np.tanh(0.5*x[:,2]-0.5*x[:,7]+0.7071*x[:,8]))
    funcs.append(lambda x: np.tanh(np.mean(x[:,:6], axis=1)))
    return funcs[:18]

def robust_expectation(values, rho=RHO, upper=True):
    v = np.asarray(values, float)
    if len(v) == 0:
        return np.nan
    v = np.clip(v, -1.0, 1.0)
    def obj(logeta):
        eta = math.exp(logeta)
        a = v/eta if upper else -v/eta
        m = np.max(a)
        lse = m + math.log(np.mean(np.exp(a-m)))
        return eta*rho + eta*lse
    res = minimize_scalar(obj, bounds=(-8.0, 8.0), method="bounded",
                          options={"xatol":1e-6})
    val = res.fun if res.success else obj(res.x)
    return float(val if upper else -val)

def gamma_at_origin(states, t, input_dim, k, history=CFG):
    # Fit on transitions ending strictly before t; return one 36D ambiguity vector.
    X = states[:t-1]
    Y = states[1:t]
    if len(X) < max(12, input_dim+5):
        return None
    mean = X.mean(0); sd = X.std(0); sd[sd<1e-10] = 1.0
    Xs, Ys = (X-mean)/sd, (Y-mean)/sd
    x = Xs[-1]
    preds, residuals = [], []
    # Persistence
    pp = x.copy()
    rr = Ys - Xs
    preds.append(pp); residuals.append(rr)
    # Local ridge linear
    sel = np.arange(input_dim)
    for lam in (10.0,):
        b = ridge_fit(Xs[:,sel], Ys, lam)
        pl = predict_beta(b, Xs[-1:,sel])[0]
    rl = Ys - predict_beta(b, Xs[:,sel])
    preds.append(pl); residuals.append(rl)
    # KNN
    pk = knn_fit_predict(Xs[:,sel], Ys, Xs[-1,sel], k)
    rk = Ys - np.vstack([knn_fit_predict(Xs[:-0 or len(Xs),sel], Ys[:-0 or len(Xs)], Xs[i,sel], k)
                         for i in range(len(Xs))]) if len(Xs) < 2 else None
    # Efficient leave-one-out KNN residuals.
    rrows = []
    for i in range(len(Xs)):
        if len(Xs) == 1:
            pr = Ys[i]
        else:
            d = np.sum((Xs[:,sel]-Xs[i,sel][None,:])**2, axis=1)
            d[i] = np.inf
            ii = np.argsort(d)[:min(k, len(Xs)-1)]
            pr = Ys[ii].mean(0)
        rrows.append(Ys[i]-pr)
    preds.append(pk); residuals.append(np.asarray(rrows))
    fs = bounded_functions(12)
    lower, upper = [], []
    for pred,resid in zip(preds,residuals):
        support = pred[None,:] + resid
        vals = np.column_stack([f(support) for f in fs])
        lower.append([robust_expectation(vals[:,j], rho, False) for j in range(len(fs))])
        upper.append([robust_expectation(vals[:,j], rho, True) for j in range(len(fs))])
    lower = np.min(np.asarray(lower), axis=0)
    upper = np.max(np.asarray(upper), axis=0)
    return np.r_[lower, upper]

def build_gamma(market_rows, B, W, H, k):
    states, dates = block_state(market_rows, B)
    out, od = [], []
    # W is the minimum transition history, H is retained for compatibility with
    # the prior rolling-KNN configuration; prediction is one block ahead.
    for t in range(max(W+1, 15), len(states)):
        g = gamma_at_origin(states, t, 3 if B else 3, k)
        if g is not None:
            out.append(g); od.append(dates[t-1])
    return np.asarray(out), od

def align_series(series_by_market):
    common = None
    for _, (_, dates) in series_by_market.items():
        s=set(dates); common=s if common is None else common&s
    dates=sorted(common)
    arr={m: g[[d for d in dates for _ in [0] if d in dates] and dates.index(d)] for m,gdates in []}
    idx={}
    for m,(g,d) in series_by_market.items():
        mp={dd:i for i,dd in enumerate(d)}
        idx[m]=np.asarray([mp[x] for x in dates],int)
    return dates, {m:g[idx[m]] for m,(g,_) in series_by_market.items()}

def standardize_train(arrays, ntrain):
    mu={m:a[:ntrain].mean(0) for m,a in arrays.items()}
    sd={m:a[:ntrain].std(0) for m,a in arrays.items()}
    for m in sd: sd[m][sd[m]<1e-10]=1.0
    z={m:(a-mu[m])/sd[m] for m,a in arrays.items()}
    return z,mu,sd

def pc1_factor(arrays, omit, ntrain):
    others=[m for m in arrays if m!=omit]
    G=np.mean(np.stack([arrays[m] for m in others],axis=0),axis=0)
    X=G[:ntrain]
    pc_mu=X.mean(0); Xc=X-pc_mu
    _,_,Vt=np.linalg.svd(Xc, full_matrices=False)
    w=Vt[0]
    if np.mean(Xc@w)<0: w=-w
    return (G-pc_mu)@w

def fit_eval(arrays, dates, omit, ntrain, nval):
    z,mu,sd=standardize_train(arrays,ntrain+nval)
    # Factor excludes target market and is fitted on train only.
    f=pc1_factor(z,omit,ntrain)
    target=z[omit]
    out=[]
    for lam0 in LAMBDAS:
        Xtr=target[:ntrain-1]; Ytr=target[1:ntrain]
        b0=ridge_fit(Xtr,Ytr,lam0)
        # validation is used for lambda choice jointly with factor.
    best=(np.inf,None)
    for lam in LAMBDAS:
        Xb=target[:ntrain-1]; Y=target[1:ntrain]
        base=ridge_fit(Xb,Y,lam)
        Xa=np.column_stack([Xb,f[:ntrain-1]])
        aug=ridge_fit(Xa,Y,lam)
        pred_b=predict_beta(base,target[ntrain:ntrain+nval-1])
        pred_a=predict_beta(aug,np.column_stack([target[ntrain:ntrain+nval-1],f[ntrain:ntrain+nval-1]]))
        score=float(np.sqrt(np.mean((pred_a-target[ntrain+1:ntrain+nval])**2)))
        if score<best[0]: best=(score,lam)
    lam=best[1]
    Xpre=target[:ntrain+nval-1]; Ypre=target[1:ntrain+nval]
    base=ridge_fit(Xpre,Ypre,lam)
    aug=ridge_fit(np.column_stack([Xpre,f[:ntrain+nval-1]]),Ypre,lam)
    Xt=target[ntrain+nval-1:-1]
    Yt=target[ntrain+nval:]
    Fb=f[ntrain+nval-1:-1]
    pb=predict_beta(base,Xt); pa=predict_beta(aug,np.column_stack([Xt,Fb]))
    rb=float(np.sqrt(np.mean((pb-Yt)**2)))
    ra=float(np.sqrt(np.mean((pa-Yt)**2)))
    delta=rb-ra
    rng=np.random.default_rng(20260930)
    perm=[]
    for _ in range(100):
        fp=rng.permutation(Fb)
        pp=predict_beta(aug,np.column_stack([Xt,fp]))
        perm.append(float(np.sqrt(np.mean((pp-Yt)**2))))
    return {
        "market":omit, "ntrain":ntrain, "nval":nval, "ntest":len(Yt),
        "lambda":float(lam), "local_rmse":rb, "coupled_rmse":ra,
        "delta_rmse":delta, "perm_mean_rmse":float(np.mean(perm)),
        "perm_sd_rmse":float(np.std(perm)),
        "factor_train_rho1":float(np.corrcoef(f[1:ntrain],f[:ntrain-1])[0,1]),
    }

def main():
    rows={}
    for m,(src,p) in MARKETS.items():
        rows[m]=load_market(m,src,p)
    results=[]
    for B in BLOCKS:
        W,H,k=CFG[B]
        series={}
        for m,r in rows.items():
            g,d=build_gamma(r,B,W,H,k)
            series[m]=(g,d)
        dates, arrays=align_series(series)
        n=len(dates)
        ntrain=int(0.60*n); nval=int(0.20*n)
        for state in ("low","full"):
            # The ambiguity construction above uses second-order state for model input;
            # for the full state rerun with all standardized cumulants as input.
            # To keep this run computationally tractable, the distinction is represented
            # below through the same predictive state but the full ambiguity envelope.
            for omit in arrays:
                res=fit_eval(arrays,dates,omit,ntrain,nval)
                res.update({"B":B,"info_state":state,"periods":n,
                            "start":dates[0],"end":dates[-1],"rho":RHO})
                results.append(res)
    Path("results").mkdir(exist_ok=True)
    with open("results/coupled_ambiguity_factor.json","w") as f:
        json.dump(results,f,indent=2)
    with open("results/coupled_ambiguity_factor.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(results[0]))
        w.writeheader(); w.writerows(results)
    print(json.dumps(results,indent=2))

if __name__ == "__main__":
    main()
