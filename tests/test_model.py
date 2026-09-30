import numpy as np
from ohlc.model import CumulantOHLCModel

def sample():
    return np.array([[100.,105.,98.,103.],[103.,107.,101.,104.],[104.,110.,102.,109.],[109.,112.,106.,107.]])

def test_zero_model_reproduces_last_geometry():
    x = sample()
    np.testing.assert_allclose(CumulantOHLCModel().predict_one(x), x[-1])

def test_prediction_admissible():
    x = sample()
    m = CumulantOHLCModel(a1=.01,a2=.01,a3=.01,a4=.01,c1=.02,c2=.01,c3=.01,c4=.01,d1=.2,d2=.1,d3=.1,d4=.1)
    p = m.predict_one(x)
    assert p[1] >= max(p[0],p[3])
    assert p[2] <= min(p[0],p[3])
