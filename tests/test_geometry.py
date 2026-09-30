import numpy as np
from ohlc.geometry import geometry_to_ohlc, ohlc_to_geometry

def test_geometry_round_trip():
    x=np.array([[100.,105.,98.,103.],[103.,106.,101.,102.]])
    state=ohlc_to_geometry(x)
    np.testing.assert_allclose(x, geometry_to_ohlc(*state))

def test_admissibility():
    y=geometry_to_ohlc(np.array([100.,110.]),np.array([10.,20.]),np.array([.5,.25]),np.array([.3,-.2]))
    assert np.all(y[:,1] >= np.maximum(y[:,0],y[:,3]))
    assert np.all(y[:,2] <= np.minimum(y[:,0],y[:,3]))
