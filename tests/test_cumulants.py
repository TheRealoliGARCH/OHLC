import numpy as np
from ohlc.cumulants import FEATURE_NAMES, joint_cumulants, rolling_features

def test_feature_count():
    assert len(joint_cumulants(np.arange(1.,5.), np.array([-.2,0.,.2,.4]))) == 14
    assert len(FEATURE_NAMES) == 14

def test_constant_series():
    np.testing.assert_allclose(
        rolling_features(np.ones(5), np.zeros(5), 3)[2], np.zeros(14)
    )

def test_k22_identity():
    r=np.array([1.,2.,3.,4.,5.]); q=np.array([-.4,-.2,0.,.2,.4])
    k=joint_cumulants(r,q); rc=r-r.mean(); qc=q-q.mean()
    expected=np.mean(rc**2*qc**2)-np.mean(rc**2)*np.mean(qc**2)-2*np.mean(rc*qc)**2
    np.testing.assert_allclose(k[11], expected)
