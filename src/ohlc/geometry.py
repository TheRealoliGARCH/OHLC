from __future__ import annotations

import numpy as np


def validate_ohlc(ohlc: np.ndarray, atol: float = 1e-12) -> None:
    x = np.asarray(ohlc, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("OHLC data must have shape (n, 4).")
    o, h, l, c = x.T
    if np.any(h + atol < np.maximum(o, c)):
        raise ValueError("High must be >= open and close.")
    if np.any(l - atol > np.minimum(o, c)):
        raise ValueError("Low must be <= open and close.")


def ohlc_to_geometry(ohlc: np.ndarray):
    """Return the exact four-state representation (O,R,u,v).

    R = H-L,
    u = (H-O)/R,
    v = (C-O)/R.

    For every admissible candle, 0 <= u <= 1 and u-1 <= v <= u.
    """
    x = np.asarray(ohlc, dtype=float)
    validate_ohlc(x)
    o, h, l, c = x.T
    r = h - l
    if np.any(r <= 0.0):
        raise ValueError("Each observation must have strictly positive range.")
    u = (h - o) / r
    v = (c - o) / r
    return o, r, u, v


def geometry_to_ohlc(open_price, range_value, high_location, close_location) -> np.ndarray:
    """Reconstruct OHLC exactly from (O,R,u,v)."""
    o = np.asarray(open_price, dtype=float)
    r = np.asarray(range_value, dtype=float)
    u = np.asarray(high_location, dtype=float)
    v = np.asarray(close_location, dtype=float)

    if np.any(r <= 0.0):
        raise ValueError("Range must be strictly positive.")
    tol = 1e-12
    if np.any(u < -tol) or np.any(u > 1.0 + tol):
        raise ValueError("High location must lie in [0, 1].")
    if np.any(v < u - 1.0 - tol) or np.any(v > u + tol):
        raise ValueError("Close location must lie between low and high.")

    h = o + u * r
    l = h - r
    c = o + v * r
    return np.column_stack([o, h, l, c])
