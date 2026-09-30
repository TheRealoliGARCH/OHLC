from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .cumulants import rolling_features
from .geometry import geometry_to_ohlc, ohlc_to_geometry


@dataclass(frozen=True)
class CumulantOHLCModel:
    a1: float = 0.0; a2: float = 0.0; a3: float = 0.0; a4: float = 0.0
    b1: float = 0.0; b2: float = 0.0; b3: float = 0.0; b4: float = 0.0
    c1: float = 0.0; c2: float = 0.0; c3: float = 0.0; c4: float = 0.0
    d1: float = 0.0; d2: float = 0.0; d3: float = 0.0; d4: float = 0.0

    def predict_one(self, window: np.ndarray) -> np.ndarray:
        o, r, q = ohlc_to_geometry(window)
        sigma_r, skew_r, kurt_r, _, _, _, corr = rolling_features(r, q, len(r))[-1]
        o_next = o[-1] + self.a1*sigma_r + self.a2*sigma_r*skew_r + self.a3*sigma_r*kurt_r + self.a4*sigma_r*corr
        r_raw = r[-1] + self.c1*sigma_r + self.c2*sigma_r*abs(skew_r) + self.c3*sigma_r*kurt_r + self.c4*r[-1]*corr**2
        r_next = max(r_raw, 1e-12)
        q_raw = self.d1*q[-1] + self.d2*skew_r + self.d3*corr + self.d4*kurt_r*q[-1]
        q_next = np.tanh(q_raw)
        close_adjustment = self.b1*sigma_r + self.b2*sigma_r*skew_r + self.b3*sigma_r*kurt_r + self.b4*sigma_r*corr
        q_next = np.tanh(q_next + close_adjustment / r_next)
        return geometry_to_ohlc(o_next, r_next, q_next)[0]

    def predict(self, ohlc: np.ndarray, window: int) -> np.ndarray:
        x = np.asarray(ohlc, dtype=float)
        if window < 2 or window >= len(x):
            raise ValueError("window must satisfy 2 <= window < len(ohlc).")
        ohlc_to_geometry(x)
        return np.asarray([self.predict_one(x[t-window:t]) for t in range(window, len(x))])
