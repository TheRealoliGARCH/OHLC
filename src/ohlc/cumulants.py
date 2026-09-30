from __future__ import annotations

import numpy as np

FEATURE_NAMES = (
    "k10_r", "k01_q", "k20_r", "k11_rq", "k02_q",
    "k30_r", "k21_rq", "k12_rq", "k03_q",
    "k40_r", "k31_rq", "k22_rq", "k13_rq", "k04_q",
)

def _central_moments(x, y):
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    return {(a,b): float(np.mean(xc**a * yc**b))
            for a in range(5) for b in range(5-a) if a+b > 0}

def joint_cumulants(r, q):
    """Centered joint cumulants of (R,q) through total order four.

    The first-order entries are zero by construction because this field is
    defined from centered variables. This keeps the feature vector fixed at
    14 entries while separating location (means) from shape/dependence.
    """
    r, q = np.asarray(r, float), np.asarray(q, float)
    if r.ndim != 1 or q.ndim != 1 or r.size != q.size or r.size < 2:
        raise ValueError("r and q must be one-dimensional arrays of equal length >= 2.")
    m = _central_moments(r, q)
    # The field is defined in centered coordinates: first-order central
    # cumulants vanish identically. Location information is carried by the
    # state variables themselves, not by the cumulant field.
    k20, k11, k02 = m[(2,0)], m[(1,1)], m[(0,2)]
    k30, k21, k12, k03 = m[(3,0)], m[(2,1)], m[(1,2)], m[(0,3)]
    k40 = m[(4,0)] - 3*k20*k20
    k31 = m[(3,1)] - 3*k20*k11
    k22 = m[(2,2)] - k20*k02 - 2*k11*k11
    k13 = m[(1,3)] - 3*k02*k11
    k04 = m[(0,4)] - 3*k02*k02
    return np.array([0.0, 0.0, k20, k11, k02, k30, k21, k12, k03,
                     k40, k31, k22, k13, k04], float)

def rolling_features(r, q, window):
    """Rolling joint cumulants of (R,q)."""
    r, q = np.asarray(r, float), np.asarray(q, float)
    if r.ndim != 1 or q.ndim != 1 or r.size != q.size:
        raise ValueError("r and q must be one-dimensional arrays of equal length.")
    if window < 2 or window > r.size:
        raise ValueError("window must satisfy 2 <= window <= len(r).")
    out = np.full((r.size, len(FEATURE_NAMES)), np.nan)
    for t in range(window-1, r.size):
        out[t] = joint_cumulants(r[t-window+1:t+1], q[t-window+1:t+1])
    return out
