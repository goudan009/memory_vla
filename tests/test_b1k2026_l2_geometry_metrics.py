import numpy as np
import pytest
from benchmarks.b1k2026.evaluation.l2_geometry_metrics import (
    calibrated_ray, attention_target_distance, triangulate_feature, displacement_response,
)


def test_calibration_requires_verification():
    with pytest.raises(ValueError):
        calibrated_ray([0,0], np.eye(3), np.eye(4))
    o,d=calibrated_ray([0,0], np.eye(3), np.eye(4),verified=True)
    np.testing.assert_allclose(o,[0,0,0])
    np.testing.assert_allclose(d,[0,0,1])


def test_forward_and_backward_distances():
    a=attention_target_distance([[0,0,0],[0,0,0]],[[0,0,1],[0,0,-1]],[1,1],[0,0,2])
    assert a["weighted_distance_m"]==pytest.approx(1.)
    assert a["forward_weight_fraction"]==pytest.approx(.5)


def test_feature_triangulation_and_invalid():
    o=np.array([[0.,0,0],[1.,0,0]])
    x=np.array([.5,0,2])
    d=x-o
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    kw=dict(same_feature_verified=True)
    result=triangulate_feature(o,d,[1,1],["a","b"],**kw)
    assert result["valid"]
    np.testing.assert_allclose(result["point_m"],x,atol=1e-9)
    assert result["rms_residual_m"]<1e-9
    assert not triangulate_feature(o,d,[1,1],["a","a"],**kw)["valid"]
    assert not triangulate_feature(o,[[0,0,1],[0,0,1]],[1,1],["a","b"],**kw)["valid"]
    assert not triangulate_feature(o,-d,[1,1],["a","b"],**kw)["valid"]
    assert not triangulate_feature(o,d,[1,1],["a","b"])["valid"]


def test_displacement_response():
    r=displacement_response([.05,0,0],[.025,.01,0],paired_verified=True)
    assert r["gain"]==pytest.approx(.5)
    assert r["orthogonal_error_m"]==pytest.approx(.01)
    assert not displacement_response([0,0,0],[1,0,0],paired_verified=True)["valid"]
    assert not displacement_response([.05,0,0],[.05,0,0])["valid"]
