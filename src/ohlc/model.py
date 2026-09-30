from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .cumulants import FEATURE_NAMES, rolling_features
from .geometry import geometry_to_ohlc, ohlc_to_geometry


@dataclass(frozen=True)
class CumulantOHLCModel:
    """Reference cumulant-field transition map on (O,R,u,v)."""
    a1: float = 0.0; a2: float = 0.0; a3: float = 0.0; a4: float = 0.0
    c1: float = 0.0; c2: float = 0.0; c3: float = 0.0; c4: float = 0.0
    d1: float = 0.0; d2: float = 0.0; d3: float = 0.0; d4: float = 0.0
    e1: float = 0.0; e2: float = 0.0; e3: float = 0.0; e4: float = 0.0

    def _features(self, window):
        o, r, u, v = ohlc_to_geometry(window)
        return dict(zip(FEATURE_NAMES, rolling_features(r, v, len(r))[-1]))

    def predict_one(self, window):
        o, r, u, v = ohlc_to_geometry(window)
        k = self._features(window)
        scale = np.sqrt(max(k["k20_r"], 0.0))
        skew = k["k30_r"] / max(scale**3, 1e-12)
        kurt = k["k40_r"] / max(k["k20_r"]**2, 1e-12)
        dep = k["k11_rq"] / max(
            np.sqrt(max(k["k20_r"], 0.0) * max(k["k02_q"], 0.0)), 1e-12
        )
        phi = np.array([scale, scale*skew, scale*kurt, scale*dep])

        o_next = o[-1] + np.dot([self.a1,self.a2,self.a3,self.a4], phi)
        r_next = max(r[-1] + np.dot([self.c1,self.c2,self.c3,self.c4], phi), 1e-12)

        u_raw = u[-1] + np.dot([self.d1,self.d2,self.d3,self.d4], phi)
        u_next = float(np.clip(u_raw, 0.0, 1.0))

        v_raw = v[-1] + np.dot([self.e1,self.e2,self.e3,self.e4], phi)
        v_next = float(np.clip(v_raw, u_next - 1.0, u_next))

        return geometry_to_ohlc(o_next, r_next, u_next, v_next)[0]

    def predict(self, ohlc, window):
        x = np.asarray(ohlc, float)
        if window < 2 or window >= len(x):
            raise ValueError("window must satisfy 2 <= window < len(ohlc).")
        ohlc_to_geometry(x)
        return np.asarray([self.predict_one(x[t-window:t]) for t in range(window, len(x))])
