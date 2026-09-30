import numpy as np
from ohlc.model import CumulantOHLCModel

def sample():
    return np.array([
        [100.,105.,98.,103.],[103.,107.,101.,104.],
        [104.,110.,102.,109.],[109.,112.,106.,107.],
        [107.,115.,104.,113.]
    ])

def test_zero_model_reproduces_last_state():
    x=sample()
    np.testing.assert_allclose(CumulantOHLCModel().predict_one(x), x[-1])

def test_prediction_is_admissible():
    m=CumulantOHLCModel(a1=.01,a2=.01,a3=.01,a4=.01,
                        c1=.02,c2=.01,c3=.01,c4=.01,
                        d1=.02,d2=.01,d3=.01,d4=.01)
    p=m.predict_one(sample())
    assert p[1] >= max(p[0],p[3])
    assert p[2] <= min(p[0],p[3])

def test_walk_forward_shape():
    assert CumulantOHLCModel().predict(sample(),3).shape == (2,4)
