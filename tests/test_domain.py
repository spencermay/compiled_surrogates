import numpy as np
import pytest

from compiled_surrogates import Box
from compiled_surrogates.eligibility import BoxRegion


# -- Box unit behavior -----------------------------------------------------


def test_box_rejects_bad_bounds():
    with pytest.raises(ValueError):
        Box(x=(2.0, 1.0))  # low >= high
    with pytest.raises(ValueError):
        Box()  # empty


def test_box_names_sorted():
    assert Box(b=(0, 1), a=(0, 1)).names == ["a", "b"]


def test_box_contains_point():
    box = Box(x=(-1.0, 1.0), y=(0.0, 2.0))
    assert box.contains_point({"x": 0.0, "y": 1.0})
    assert not box.contains_point({"x": 5.0, "y": 1.0})
    assert not box.contains_point({"x": 0.0})  # missing a name -> out


def test_box_sample_within_bounds_and_count():
    box = Box(x=(-2.0, 2.0), y=(10.0, 20.0))
    pts = box.sample(50, seed=0)
    assert len(pts) == 50
    for p in pts:
        assert -2.0 <= p["x"] <= 2.0
        assert 10.0 <= p["y"] <= 20.0


def test_box_sample_deterministic_with_seed():
    box = Box(x=(0.0, 1.0))
    a = box.sample(10, seed=3)
    b = box.sample(10, seed=3)
    assert all(ai.keys() == bi.keys() for ai, bi in zip(a, b))
    assert all(ai["x"] == bi["x"] for ai, bi in zip(a, b))


def test_box_vector_parameter_dims_and_sampling():
    box = Box(theta=[(-2.0, 2.0), (0.0, 1.0)], t=(5.0, 6.0))
    assert box.is_vector("theta")
    assert not box.is_vector("t")
    assert box.n_components("theta") == 2
    assert box.ndim == 3  # 2 + 1
    pts = box.sample(20, seed=0)
    for p in pts:
        assert isinstance(p["theta"], np.ndarray)
        assert p["theta"].shape == (2,)
        assert -2.0 <= p["theta"][0] <= 2.0
        assert 0.0 <= p["theta"][1] <= 1.0
        assert isinstance(p["t"], float)
        assert 5.0 <= p["t"] <= 6.0


def test_box_vector_contains_point():
    box = Box(theta=[(-1.0, 1.0), (0.0, 2.0)])
    assert box.contains_point({"theta": [0.0, 1.0]})
    assert not box.contains_point({"theta": [5.0, 1.0]})
    assert not box.contains_point({"theta": [0.0]})  # wrong length


def test_box_flat_bounds_follows_order():
    box = Box(theta=[(-2.0, 2.0), (0.0, 1.0)], t=(5.0, 6.0))
    lo, hi = box.flat_bounds(["theta", "t"])  # theta components first
    assert lo.tolist() == [-2.0, 0.0, 5.0]
    assert hi.tolist() == [2.0, 1.0, 6.0]


def test_box_rejects_malformed_vector_spec():
    with pytest.raises(ValueError):
        Box(theta=[(-1.0, 1.0), (2.0, 1.0)])  # second pair low>=high


# -- BoxRegion -------------------------------------------------------------


def test_box_region_membership():
    region = BoxRegion(np.array([-1.0, 0.0]), np.array([1.0, 2.0]))
    assert region.contains_one(np.array([0.0, 1.0]))
    assert not region.contains_one(np.array([5.0, 1.0]))
    mask = region.contains(np.array([[0.0, 1.0], [5.0, 1.0]]))
    assert mask.tolist() == [True, False]
