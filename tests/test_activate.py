import numpy as np
import pytest

from compiled_surrogates import surrogate


def _train_quadratic(f, n=150, lo=-2.0, hi=2.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(n, 2))
    for x, y in pts:
        f(float(x), float(y))
    return pts


def _prepare_and_activate(f, metric="rmse"):
    report = f.prepare(seed=0)
    best = report.best(metric=metric)
    f.activate(best.model_id)
    return report, best


def test_activate_sets_active_model():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f)
    _, best = _prepare_and_activate(f)
    assert f.active_model_id == best.model_id
    info = f.active_model_info()
    assert info["model_id"] == best.model_id
    assert info["region_points"] > 0


def test_surrogate_serves_eligible_input_without_exact_eval():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f)
    _prepare_and_activate(f)
    exact_before = f.stats.exact_evals

    # a fresh in-region point (not previously called -> not a cache hit)
    out = f(0.123, -0.456)
    assert f.stats.surrogate_hits == 1
    assert f.stats.exact_evals == exact_before  # no new exact evaluation
    # polynomial surrogate on a quadratic is accurate
    assert abs(out - (0.123**2 + 0.456**2)) < 1e-3


def test_surrogate_prediction_not_cached_or_recorded():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f)
    _prepare_and_activate(f)
    obs_before = len(f.observations)
    cache_before = f.cache_info()["entries"]

    f(0.321, 0.654)  # served by surrogate
    assert len(f.observations) == obs_before  # not recorded as a label
    assert f.cache_info()["entries"] == cache_before  # not cached


def test_out_of_region_input_falls_back_to_exact():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f, lo=-2.0, hi=2.0)
    _prepare_and_activate(f)
    exact_before = f.stats.exact_evals

    out = f(1000.0, 1000.0)  # far outside the training region
    assert f.stats.exact_evals == exact_before + 1  # exact fallback ran
    assert out == 1000.0**2 + 1000.0**2  # exact value
    # and the fallback was recorded as an observation
    assert any(o.args == (1000.0, 1000.0) for o in f.observations)


def test_exact_cache_hit_takes_precedence_over_surrogate():
    calls = {"n": 0}

    @surrogate(version="v1")
    def f(x, y):
        calls["n"] += 1
        return x * x + y * y

    _train_quadratic(f)
    before = calls["n"]
    f(1.0, 1.0)  # exact eval + cache store
    assert calls["n"] == before + 1
    _prepare_and_activate(f)
    f(1.0, 1.0)  # identical input: served from exact cache, not surrogate
    assert f.stats.cache_hits >= 1
    assert f.stats.surrogate_hits == 0


def test_deactivate_returns_to_exact():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f)
    _prepare_and_activate(f)
    f.deactivate()
    assert f.active_model_id is None
    exact_before = f.stats.exact_evals
    f(0.111, 0.222)  # no active surrogate -> exact
    assert f.stats.exact_evals == exact_before + 1
    assert f.stats.surrogate_hits == 0


def test_vector_output_surrogate_shape_preserved():
    @surrogate(version="v1")
    def f(x, y):
        return np.array([x + y, x - y])

    rng = np.random.default_rng(0)
    for x, y in rng.uniform(-2, 2, size=(120, 2)):
        f(float(x), float(y))
    _prepare_and_activate(f)
    out = f(0.3, 0.7)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2,)
    assert np.allclose(out, [1.0, -0.4], atol=1e-3)


def test_activate_rejects_foreign_model_id():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    _train_quadratic(f)
    report = f.prepare(seed=0)
    good_id = report.best().model_id

    @surrogate(version="v2")
    def g(x, y):
        return x + y

    with pytest.raises(KeyError):
        g.activate(good_id)  # id belongs to f, not g


def test_context_param_input_routes_on_varying_only():
    @surrogate(version="v1", context_params=["data"])
    def f(x, data):
        return x * data["scale"]

    data = {"scale": 3.0}
    rng = np.random.default_rng(0)
    for x in rng.uniform(-5, 5, size=80):
        f(float(x), data)
    report = f.prepare(context={"data": data}, seed=0)
    f.activate(report.best().model_id)

    exact_before = f.stats.exact_evals
    out = f(1.234, data)  # eligible varying input
    assert f.stats.surrogate_hits == 1
    assert f.stats.exact_evals == exact_before
    assert abs(out - 1.234 * 3.0) < 1e-3
