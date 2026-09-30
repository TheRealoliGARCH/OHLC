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
    x = np.asarray(ohlc, dtype=float)
    validate_ohlc(x)
    o, h, l, c = x.T
    r = h - l
    if np.any(r <= 0.0):
        raise ValueError("Each observation must have strictly positive range.")
    q = (c - o) / r
    return o, r, q


def geometry_to_ohlc(open_price, range_value, close_location) -> np.ndarray:
    o = np.asarray(open_price, dtype=float)
    r = np.asarray(range_value, dtype=float)
    q = np.asarray(close_location, dtype=float)
    if np.any(r <= 0.0):
        raise ValueError("Range must be strictly positive.")
    if np.any(q < -1.0) or np.any(q > 1.0):
        raise ValueError("Close-location must lie in [-1, 1].")
    h = o + 0.5 * r * (1.0 + q)
    l = o - 0.5 * r * (1.0 - q)
    c = o + r * q
    return np.column_stack([o, h, l, c])
