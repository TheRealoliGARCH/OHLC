from __future__ import annotations

import numpy as np


def _central_moment(x: np.ndarray, order: int) -> float:
    return float(np.mean((x - np.mean(x)) ** order))


def _standardized(m2: float, m3: float, m4: float):
    if m2 <= np.finfo(float).eps:
        return 0.0, 0.0, 0.0
    sigma = np.sqrt(m2)
    return float(sigma), float(m3 / sigma**3), float(m4 / m2**2 - 3.0)


def rolling_features(r: np.ndarray, q: np.ndarray, window: int) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    q = np.asarray(q, dtype=float)
    if r.ndim != 1 or q.ndim != 1 or r.size != q.size:
        raise ValueError("r and q must be one-dimensional arrays of equal length.")
    if window < 2 or window > r.size:
        raise ValueError("window must satisfy 2 <= window <= len(r).")
    out = np.full((r.size, 7), np.nan)
    for t in range(window - 1, r.size):
        rw = r[t-window+1:t+1]
        qw = q[t-window+1:t+1]
        sr, skr, kur = _standardized(_central_moment(rw,2), _central_moment(rw,3), _central_moment(rw,4))
        sq, skq, kuq = _standardized(_central_moment(qw,2), _central_moment(qw,3), _central_moment(qw,4))
        rc = rw - np.mean(rw)
        qc = qw - np.mean(qw)
        denom = np.sqrt(np.mean(rc**2) * np.mean(qc**2))
        corr = 0.0 if denom <= np.finfo(float).eps else float(np.mean(rc*qc) / denom)
        out[t] = [sr, skr, kur, sq, skq, kuq, corr]
    return out
