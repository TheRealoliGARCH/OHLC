import numpy as np
from ohlc.cumulants import rolling_features

def test_constant_series_is_handled():
    out = rolling_features(np.ones(5), np.zeros(5), 3)
    np.testing.assert_allclose(out[2], np.zeros(7))

def test_features_finite():
    out = rolling_features(np.array([1.,2.,3.,2.,4.,3.]), np.array([-.2,.1,.4,0.,-.1,.2]), 4)
    assert np.all(np.isfinite(out[3]))
