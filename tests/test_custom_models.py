import numpy as np
import pytest
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compiled_surrogates import surrogate
from compiled_surrogates.models import (
    SklearnModel,
    SurrogateModel,
    as_surrogate_model,
    build_portfolio,
)


def _train(f, n=80, seed=0):
    rng = np.random.default_rng(seed)
    for x, y in rng.uniform(-2, 2, size=(n, 2)):
        f(float(x), float(y))


# -- dispatch by type ------------------------------------------------------


def test_builtin_name_resolves():
    m = as_surrogate_model("polynomial")
    assert m.name == "polynomial"


def test_sklearn_estimator_wrapped():
    m = as_surrogate_model(KNeighborsRegressor(3))
    assert isinstance(m, SklearnModel)
    assert m.name == "KNeighborsRegressor"


def test_pipeline_wrapped():
    pipe = make_pipeline(StandardScaler(), KNeighborsRegressor(3))
    m = as_surrogate_model(pipe)
    assert isinstance(m, SklearnModel)
    assert m.name == "Pipeline"


def test_surrogate_model_passed_through():
    from compiled_surrogates.models import RBFModel

    orig = RBFModel()
    assert as_surrogate_model(orig) is orig


def test_non_sklearn_object_rejected_by_type():
    class FakeBackend:  # has fit/predict but is not a BaseEstimator
        def fit(self, X, y):
            return self

        def predict(self, X):
            return X[:, 0]

    with pytest.raises(TypeError):
        as_surrogate_model(FakeBackend())


def test_unknown_name_rejected():
    with pytest.raises(ValueError):
        as_surrogate_model("no_such_model")


# -- fresh() gives independent unfitted copies -----------------------------


def test_fresh_builtin_is_unfitted_copy():
    from compiled_surrogates.models import PolynomialModel

    m = PolynomialModel(degree=3)
    X = np.random.default_rng(0).uniform(-1, 1, size=(30, 2))
    m.fit(X, (X**2).sum(axis=1))
    fresh = m.fresh()
    assert fresh is not m
    assert fresh.degree == 3  # hyperparameters preserved
    with pytest.raises(RuntimeError):
        fresh.predict(X)  # fresh copy is not fitted


def test_fresh_sklearn_does_not_leak_fit_state():
    est = KNeighborsRegressor(3)
    m = SklearnModel(est)
    X = np.random.default_rng(0).uniform(-1, 1, size=(30, 2))
    m.fit(X, X.sum(axis=1))
    fresh = m.fresh()
    assert fresh is not m
    with pytest.raises(RuntimeError):
        fresh.predict(X)  # not yet fitted


# -- full lifecycle through prepare ----------------------------------------


def test_prepare_with_bare_sklearn_estimator():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train(f)
    report = f.prepare(models=[KNeighborsRegressor(5)], seed=0)
    assert len(report.candidates) == 1
    c = report.candidates[0]
    assert c.ok
    assert c.model_name == "KNeighborsRegressor"
    assert c.break_even is not None  # lifecycle applies to custom models


def test_prepare_mixed_builtin_and_custom():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    _train(f)
    report = f.prepare(
        models=["polynomial", KNeighborsRegressor(5)], seed=0
    )
    names = {c.model_name for c in report.candidates}
    assert names == {"polynomial", "KNeighborsRegressor"}


def test_custom_model_activates_and_persists(tmp_path):
    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def f(x, y):
        return x * x + y * y

    _train(f)
    report = f.prepare(models=[KNeighborsRegressor(5)], seed=0)
    model_id = report.best().model_id

    # fresh wrapper loads the custom model from disk and serves it
    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def g(x, y):
        return x * x + y * y

    g.activate(model_id)
    assert g.active_model_info()["model_name"] == "KNeighborsRegressor"
    g(0.3, 0.4)
    assert g.stats.surrogate_hits == 1


def test_custom_estimator_not_gated():
    # GP gate keys on built-in name only; a custom estimator at high dim is
    # offered (may fail at fit, but is never silently skipped)
    models, skipped = build_portfolio(
        [KNeighborsRegressor(3)], n_features=50, n_samples=50
    )
    assert len(models) == 1
    assert skipped == []
