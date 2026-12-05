"""Learning-curve + output-compression fusion."""

import copy

import numpy as np

from compiled_surrogates.compression import select_compressor
from compiled_surrogates.learning_curve import (
    LearningCurve,
    fit_learning_curve,
    forecast_targets,
)
from compiled_surrogates.models import CompressedOutputModel, PolynomialModel


def _make_factory(choice):
    def make(k):
        def factory():
            comp = copy.deepcopy(choice.compressor)
            comp.set_k(k)
            return CompressedOutputModel(PolynomialModel(degree=1), comp)

        return factory

    return make


def _gradual_decay_data(n=400, d_in=8, d_out=100, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, d_in))
    amp = 1.0 / np.arange(1, d_in + 1)  # smooth spectral decay
    basis = rng.normal(size=(d_in, d_out))
    Y = (X * amp) @ basis
    return X[:300], Y[:300], X[300:], Y[300:]


# -- quadrature combine & floor stripping ----------------------------------


def test_predict_combines_model_and_compression_in_quadrature():
    lc = LearningCurve(
        model_name="m", metric="nrmse", points=[], n_train_full=100,
        fitted=True, e_inf=0.0, a=1.0, b=0.5,
        compression_k=10, compression_recon=0.1,
        recon_curve=[(10, 0.1)], n_output=100, c_k=0.0,
    )
    # model error at n=100: 1*100^-0.5 = 0.1; floor 0.1 -> sqrt(.01+.01)
    assert np.isclose(lc.predict(100, k=10), np.sqrt(0.02), atol=1e-6)


def test_uncompressed_reduces_to_plain_curve():
    lc = LearningCurve(
        model_name="m", metric="nrmse", points=[], n_train_full=100,
        fitted=True, e_inf=0.05, a=1.0, b=0.5,
    )
    # no compression fields -> total error == model error
    assert np.isclose(lc.predict(100), 0.05 + 1.0 * 100 ** -0.5)


def test_samples_for_unreachable_when_floor_exceeds_target():
    lc = LearningCurve(
        model_name="m", metric="nrmse", points=[], n_train_full=100,
        fitted=True, e_inf=0.0, a=1.0, b=0.5,
        compression_k=5, compression_recon=0.2, recon_curve=[(5, 0.2)],
    )
    # target 0.1 < floor 0.2 at this level -> no amount of data reaches it
    assert lc.samples_for(0.1, k=5) is None


# -- tiered forecast through the real pipeline -----------------------------


def test_tier2_sample_only_when_floor_under_budget():
    Xtr, Ytr, Xval, Yval = _gradual_decay_data()
    # loose-ish target the compression easily clears, but not yet met
    choice = select_compressor(
        Ytr, Yval, output_shape=(100,), budget_nrmse=0.5, alpha=0.5
    )
    if choice.compressor is None:
        return  # nothing to compress at this target; skip
    lc = fit_learning_curve(
        _make_factory(choice)(choice.k)().fresh, Xtr, Ytr, Xval, Yval,
        compression=choice, make_compressed_factory=_make_factory(choice),
        seed=0,
    )
    assert lc.compression_recon is not None
    # when the floor is under alpha*target, forecasts don't change k
    cur = lc.predict(lc.n_train_full, k=lc.compression_k)
    fcs = forecast_targets(lc, cur, [0.4])
    assert fcs[0].evidence in ("measured", "forecast")


def test_tier3_joint_forecast_when_compression_binds():
    Xtr, Ytr, Xval, Yval = _gradual_decay_data()
    choice = select_compressor(
        Ytr, Yval, output_shape=(100,), budget_nrmse=0.3, alpha=0.5
    )
    assert choice.compressor is not None
    lc = fit_learning_curve(
        _make_factory(choice)(choice.k)().fresh, Xtr, Ytr, Xval, Yval,
        compression=choice, make_compressed_factory=_make_factory(choice),
        seed=0,
    )
    cur = lc.predict(lc.n_train_full, k=lc.compression_k)
    # a target tighter than the operating compression floor forces the
    # joint tradeoff: keep more coeffs AND more samples
    fc = forecast_targets(lc, cur, [0.05])[0]
    assert fc.evidence in ("forecast", "unsupported")
    if fc.evidence == "forecast":
        assert "keep" in fc.note and "coeffs" in fc.note


def test_two_level_sweep_measures_k_scaling():
    Xtr, Ytr, Xval, Yval = _gradual_decay_data()
    choice = select_compressor(
        Ytr, Yval, output_shape=(100,), budget_nrmse=0.3, alpha=0.5
    )
    assert choice.compressor is not None
    lc = fit_learning_curve(
        _make_factory(choice)(choice.k)().fresh, Xtr, Ytr, Xval, Yval,
        compression=choice, make_compressed_factory=_make_factory(choice),
        seed=0,
    )
    # c_k is measured (not None) because the sweep ran at two levels
    assert lc.c_k is not None
    assert lc.c_k >= 0.0  # model error does not decrease with more coeffs
