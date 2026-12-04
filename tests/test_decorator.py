import numpy as np
import pytest

from compiled_surrogates import (
    MemoizationPolicy,
    ObservationPolicy,
    surrogate,
)


def test_wrapped_is_callable_and_correct():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    assert f(2, 3) == 5


def test_preserves_name_and_doc():
    @surrogate(version="v1")
    def f(x):
        "docstring"
        return x

    assert f.__name__ == "f"
    assert f.__doc__ == "docstring"


def test_memoization_avoids_recompute():
    calls = {"n": 0}

    @surrogate(version="v1")
    def f(x):
        calls["n"] += 1
        return x * x

    assert f(3) == 9
    assert f(3) == 9  # served from cache
    assert calls["n"] == 1
    assert f.stats.cache_hits == 1
    assert f.stats.exact_evals == 1


def test_different_versions_have_distinct_identity():
    @surrogate(version="v1")
    def f(x):
        return x

    @surrogate(version="v2")
    def g(x):
        return x

    assert f.identity != g.identity


def test_observation_recorded_on_exact_eval():
    @surrogate(version="v1")
    def f(x):
        return x + 1

    f(10)
    obs = f.observations
    assert len(obs) == 1
    assert obs[0].output == 11
    assert obs[0].provenance == "observed"
    assert obs[0].cost_s >= 0.0


def test_cache_hit_is_not_a_new_observation():
    @surrogate(version="v1")
    def f(x):
        return x

    f(5)
    f(5)  # cache hit
    assert len(f.observations) == 1
    assert f.observation_info()["seen"] == 1


def test_mutable_input_is_snapshotted():
    @surrogate(version="v1")
    def f(arr):
        return float(arr.sum())

    a = np.array([1.0, 2.0, 3.0])
    f(a)
    a[0] = 999.0  # mutate the caller's array after the call
    stored = f.observations[0].args[0]
    assert stored[0] == 1.0  # stored copy is unaffected


def test_mutable_output_is_snapshotted():
    @surrogate(version="v1")
    def f(n):
        return [0.0] * n

    out = f(3)
    out[0] = 5.0  # mutate the returned list
    assert f.observations[0].output[0] == 0.0


def test_immutable_io_opt_out_skips_snapshot():
    @surrogate(version="v1", immutable_io=True)
    def f(arr):
        return float(arr.sum())

    a = np.array([1.0, 2.0])
    f(a)
    # With the opt-out, the stored arg aliases the caller's array.
    assert f.observations[0].args[0] is a


def test_stochastic_functions_rejected():
    with pytest.raises(ValueError):

        @surrogate(version="v1", deterministic=False)
        def f(x):
            return x


def test_policies_thread_through():
    @surrogate(
        version="v1",
        memoize=MemoizationPolicy(max_entries=1),
        observe=ObservationPolicy(max_samples=2, retention="fifo"),
    )
    def f(x):
        return x

    for i in range(5):
        f(i)
    assert f.cache_info()["max_entries"] == 1
    assert f.cache_info()["entries"] == 1  # bounded
    assert f.observation_info()["retained"] == 2  # bounded
    assert f.observation_info()["seen"] == 5


def test_prepare_and_activate_not_yet_implemented():
    @surrogate(version="v1")
    def f(x):
        return x

    with pytest.raises(NotImplementedError):
        f.prepare()
    with pytest.raises(NotImplementedError):
        f.activate()
