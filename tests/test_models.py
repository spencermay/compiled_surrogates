import numpy as np
import pytest

from compiled_surrogates.models import (
    PolynomialModel,
    RBFModel,
    TreeEnsembleModel,
    build_portfolio,
    default_portfolio,
)

ALL_MODELS = [PolynomialModel, RBFModel, TreeEnsembleModel]


def _quadratic_data(n=120, d=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, d))
    y = (X**2).sum(axis=1)
    return X, y


@pytest.mark.parametrize("Model", ALL_MODELS)
def test_fit_predict_shapes_single_target(Model):
    X, y = _quadratic_data()
    m = Model().fit(X, y)
    pred = m.predict(X[:10])
    assert pred.shape == (10,)  # 1-D in, 1-D out


@pytest.mark.parametrize("Model", ALL_MODELS)
def test_fit_predict_multi_target(Model):
    X, y = _quadratic_data()
    Y = np.column_stack([y, 2 * y])
    m = Model().fit(X, Y)
    pred = m.predict(X[:5])
    assert pred.shape == (5, 2)


@pytest.mark.parametrize("Model", ALL_MODELS)
def test_models_learn_smooth_signal(Model):
    X, y = _quadratic_data(n=200)
    m = Model().fit(X[:160], y[:160])
    pred = m.predict(X[160:])
    rmse = np.sqrt(np.mean((pred - y[160:]) ** 2))
    scale = np.std(y[160:])
    assert rmse / scale < 0.5  # each model captures most of the variance


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        PolynomialModel().predict(np.zeros((1, 2)))


def test_build_portfolio_default():
    models = build_portfolio()
    assert [m.name for m in models] == default_portfolio()


def test_build_portfolio_unknown_raises():
    with pytest.raises(ValueError):
        build_portfolio(["polynomial", "does_not_exist"])
