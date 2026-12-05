import numpy as np
import pytest

from compiled_surrogates.models import (
    GaussianProcessModel,
    MLPModel,
    PolynomialModel,
    RBFModel,
    TreeEnsembleModel,
    build_portfolio,
    default_portfolio,
)

ALL_MODELS = [
    PolynomialModel,
    RBFModel,
    TreeEnsembleModel,
    GaussianProcessModel,
    MLPModel,
]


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
    models, skipped = build_portfolio(n_features=2, n_samples=100)
    assert [m.name for m in models] == default_portfolio()
    assert skipped == []


def test_build_portfolio_unknown_raises():
    with pytest.raises(ValueError):
        build_portfolio(["polynomial", "does_not_exist"])


def test_gp_gated_out_at_high_dimension():
    from compiled_surrogates.models import GP_MAX_DIM

    models, skipped = build_portfolio(n_features=GP_MAX_DIM + 1, n_samples=50)
    assert "gaussian_process" not in [m.name for m in models]
    assert any(s.name == "gaussian_process" for s in skipped)


def test_gp_gated_out_at_large_sample_count():
    from compiled_surrogates.models import GP_MAX_SAMPLES

    models, skipped = build_portfolio(
        n_features=2, n_samples=GP_MAX_SAMPLES + 1
    )
    assert "gaussian_process" not in [m.name for m in models]
    assert any(s.name == "gaussian_process" for s in skipped)


def test_gp_offered_within_gates():
    models, skipped = build_portfolio(n_features=3, n_samples=100)
    assert "gaussian_process" in [m.name for m in models]
    assert skipped == []


def test_explicit_gp_request_still_gated():
    # asking for the GP by name at too high a dimension skips, not forces
    models, skipped = build_portfolio(
        ["gaussian_process"], n_features=50, n_samples=50
    )
    assert models == []
    assert [s.name for s in skipped] == ["gaussian_process"]


def test_gates_not_applied_when_shape_unknown():
    models, skipped = build_portfolio(["gaussian_process"])
    assert [m.name for m in models] == ["gaussian_process"]
    assert skipped == []
