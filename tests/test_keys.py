import numpy as np

from compiled_surrogates.keys import call_key, canonical, identity_digest


def test_equal_scalar_inputs_key_equally():
    assert call_key((1.0, 2.0), {}) == call_key((1.0, 2.0), {})


def test_different_inputs_key_differently():
    assert call_key((1.0,), {}) != call_key((2.0,), {})


def test_args_vs_kwargs_distinguished():
    assert call_key((1.0,), {}) != call_key((), {"x": 1.0})


def test_equal_arrays_key_equally_regardless_of_identity():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 3.0])
    assert a is not b
    assert call_key((a,), {}) == call_key((b,), {})


def test_array_shape_matters():
    assert call_key((np.zeros((2, 2)),), {}) != call_key((np.zeros(4),), {})


def test_array_dtype_matters():
    assert call_key((np.zeros(3, dtype=np.int64),), {}) != call_key(
        (np.zeros(3, dtype=np.float64),), {}
    )


def test_list_and_tuple_do_not_collide():
    assert canonical([1, 2]) != canonical((1, 2))


def test_negative_zero_and_zero_key_equally():
    assert call_key((-0.0,), {}) == call_key((0.0,), {})


def test_nan_keys_stably():
    assert call_key((float("nan"),), {}) == call_key((float("nan"),), {})


def test_numpy_scalar_matches_python_scalar():
    assert call_key((np.float64(1.5),), {}) == call_key((1.5,), {})


def test_identity_differs_by_version():
    a = identity_digest(version="v1", context={})
    b = identity_digest(version="v2", context={})
    assert a != b


def test_identity_differs_by_context():
    a = identity_digest(version="v1", context={"data": "A"})
    b = identity_digest(version="v1", context={"data": "B"})
    assert a != b


def test_identity_stable_for_equal_inputs():
    a = identity_digest(version="v1", context={"n": 3}, config={"k": 1})
    b = identity_digest(version="v1", context={"n": 3}, config={"k": 1})
    assert a == b


def test_unsupported_type_raises():
    import pytest

    with pytest.raises(TypeError):
        canonical(object())
