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
    assert a == b


# -- BoxRegion -------------------------------------------------------------


def test_box_region_membership():
    region = BoxRegion(np.array([-1.0, 0.0]), np.array([1.0, 2.0]))
    assert region.contains_one(np.array([0.0, 1.0]))
    assert not region.contains_one(np.array([5.0, 1.0]))
    mask = region.contains(np.array([[0.0, 1.0], [5.0, 1.0]]))
    assert mask.tolist() == [True, False]
