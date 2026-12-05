import numpy as np
import pytest

from compiled_surrogates import surrogate


def _train_quadratic(f, n=120, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-2.0, 2.0, size=(n, 2))
    for x, y in pts:
        f(float(x), float(y))


def test_prepare_insufficient_data_reports_not_raises():
    @surrogate(version="v1")
    def f(x):
        return x * x

    f(1.0)
    f(2.0)
    report = f.prepare(min_samples=8)
    assert report.insufficient
    assert "need at least 8" in report.message
    # acceptance on an insufficient report is False, never an error
    assert report.accepted(metric="rmse", threshold=1e9) is False


def test_prepare_fits_portfolio_and_reports_metrics():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f)
    report = f.prepare(seed=0)
    assert not report.insufficient
    assert report.n_train + report.n_validation == report.n_observations
    names = {c.model_name for c in report.candidates}
    assert names == {
        "polynomial",
        "rbf",
        "tree_ensemble",
        "gaussian_process",
        "mlp",
    }
    assert all(c.ok for c in report.candidates)


def test_polynomial_nearly_exact_on_quadratic():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f, n=150)
    report = f.prepare(seed=1)
    best = report.best(metric="rmse")
    # a degree-2 polynomial fits a quadratic almost exactly
    assert best.metrics.rmse < 1e-6


def test_accepted_respects_threshold():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train_quadratic(f, n=150)
    report = f.prepare(seed=2)
    assert report.accepted(metric="rmse", threshold=1e-3)
    assert not report.accepted(metric="rmse", threshold=1e-12)


def test_context_param_excluded_from_features():
    # 'data' is fixed context; the surrogate should learn over x only.
    @surrogate(version="v1", context_params=["data"])
    def f(x, data):
        return x * data["scale"]

    data = {"scale": 3.0}
    rng = np.random.default_rng(0)
    for x in rng.uniform(-5, 5, size=60):
        f(float(x), data)

    report = f.prepare(context={"data": data}, seed=0)
    assert report.meta["n_features"] == 1  # x only, data excluded
    best = report.best()
    assert best.metrics.rmse < 1e-6  # linear in x, fits exactly


def test_context_param_not_in_cache_key():
    calls = {"n": 0}

    @surrogate(version="v1", context_params=["data"])
    def f(x, data):
        calls["n"] += 1
        return x + len(data)

    # same x, different (but fixed-identity) data object contents would
    # change results; here the usage pattern holds data constant.
    d = [1, 2, 3]
    f(1.0, d)
    f(1.0, d)  # same varying input -> cache hit, context ignored in key
    assert calls["n"] == 1
    assert f.stats.cache_hits == 1


def test_prepare_rejects_invalid_data_source():
    @surrogate(version="v1")
    def f(x):
        return x

    with pytest.raises(ValueError):
        f.prepare(data_source="bogus")


def test_sampled_without_domain_or_budget_rejected():
    @surrogate(version="v1")
    def f(x):
        return x

    with pytest.raises(ValueError):
        f.prepare(data_source="observed+sampled")  # no domain/budget


def test_unknown_context_param_rejected_at_decoration():
    with pytest.raises(ValueError):

        @surrogate(version="v1", context_params=["not_a_param"])
        def f(x):
            return x


def test_ranked_orders_best_first():
    @surrogate(version="v1")
    def f(x, y):
        return np.sin(x) + np.cos(y)

    _train_quadratic(f, n=140)
    report = f.prepare(seed=3)
    ranked = report.ranked(metric="rmse")
    rmses = [c.metrics.rmse for c in ranked]
    assert rmses == sorted(rmses)
