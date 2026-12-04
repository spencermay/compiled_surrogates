import numpy as np
import pytest

from compiled_surrogates.features import feature_row, flatten, stack_rows


def test_flatten_scalar():
    assert flatten(3.0).tolist() == [3.0]


def test_flatten_vector_and_array():
    assert flatten([1, 2, 3]).tolist() == [1.0, 2.0, 3.0]
    assert flatten(np.array([[1.0, 2.0]])).tolist() == [1.0, 2.0]


def test_feature_row_orders_positional_then_sorted_kwargs():
    row = feature_row((1.0, 2.0), {"b": 4.0, "a": 3.0})
    assert row.tolist() == [1.0, 2.0, 3.0, 4.0]  # a before b


def test_feature_row_empty():
    assert feature_row((), {}).shape == (0,)


def test_stack_rows_consistent():
    rows = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    out = stack_rows(rows, what="varying inputs")
    assert out.shape == (2, 2)


def test_stack_rows_inconsistent_raises():
    rows = [np.array([1.0]), np.array([1.0, 2.0])]
    with pytest.raises(ValueError):
        stack_rows(rows, what="varying inputs")
