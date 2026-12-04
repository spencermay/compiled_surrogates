import numpy as np
import pytest

from compiled_surrogates.eligibility import BallRegion


def test_contains_training_points():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.0, 2.0]])
    region = BallRegion(X)
    assert np.all(region.contains(X))  # every training point is eligible


def test_far_point_excluded():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(40, 2))
    region = BallRegion(X)
    assert not region.contains_one(np.array([100.0, 100.0]))


def test_interpolating_point_included():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(200, 2))
    region = BallRegion(X)
    # a point near the dense centre should be eligible
    assert region.contains_one(np.array([0.0, 0.0]))


def test_one_dimensional_region_works():
    # the convex hull would be degenerate here; the ball region must not be
    X = np.linspace(0, 10, 50).reshape(-1, 1)
    region = BallRegion(X)
    assert region.contains_one(np.array([5.0]))
    assert not region.contains_one(np.array([1000.0]))


def test_single_point_region():
    region = BallRegion(np.array([[1.0, 2.0]]))
    assert region.contains_one(np.array([1.0, 2.0]))


def test_multiplier_widens_region():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, size=(30, 2))
    tight = BallRegion(X, radius_multiplier=0.5)
    wide = BallRegion(X, radius_multiplier=5.0)
    assert wide.radius > tight.radius
    probe = np.array([2.5, 2.5])
    # widening can only add coverage, never remove it
    assert (not tight.contains_one(probe)) or wide.contains_one(probe)


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        BallRegion(np.empty((0, 2)))
