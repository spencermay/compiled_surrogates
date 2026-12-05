import numpy as np
import pytest

from compiled_surrogates import surrogate
from compiled_surrogates.models import (
    AUTO_COMPRESS_OUTPUTS_DIM,
    CompressedOutputModel,
    PolynomialModel,
)


def _low_rank_fn(out_dim, seed=0):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(2, out_dim))  # rank-2 basis

    @surrogate(version="v1")
    def f(x, y):
        return np.array([np.sin(x) + y, x * y]) @ B

    return f


# -- wrapper unit behavior -------------------------------------------------


def test_compressed_model_reconstructs_full_output():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(120, 2))
    B = rng.normal(size=(2, 80))
    Y = np.column_stack([np.sin(X[:, 0]) + X[:, 1], X[:, 0] * X[:, 1]]) @ B

    m = CompressedOutputModel(PolynomialModel()).fit(X, Y)
    pred = m.predict(X[:10])
    assert pred.shape == (10, 80)  # reconstructed to full output dim


def test_compressed_model_picks_few_components_for_low_rank():
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(150, 2))
    B = rng.normal(size=(2, 100))
    Y = np.column_stack([np.sin(X[:, 0]) + X[:, 1], X[:, 0] * X[:, 1]]) @ B

    m = CompressedOutputModel(PolynomialModel()).fit(X, Y)
    # intrinsic rank is 2, so PCA should keep very few components
    assert m._k <= 5


def test_compressed_name_reflects_inner():
    m = CompressedOutputModel(PolynomialModel())
    assert m.name == "polynomial+pca"


def test_fresh_is_independent_unfitted():
    m = CompressedOutputModel(PolynomialModel())
    X = np.random.default_rng(0).uniform(-1, 1, size=(60, 2))
    Y = np.random.default_rng(1).normal(size=(60, 60))
    m.fit(X, Y)
    fresh = m.fresh()
    with pytest.raises(RuntimeError):
        fresh.predict(X)


# -- auto-wrapping in prepare ----------------------------------------------


def test_high_dim_output_auto_compresses():
    f = _low_rank_fn(out_dim=120)
    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(100, 2)):
        f(float(a), float(b))
    report = f.prepare(models=["polynomial"], seed=0)
    # dim 120 >= default threshold -> wrapped
    assert report.candidates[0].model_name == "polynomial+pca"


def test_low_dim_output_not_compressed():
    @surrogate(version="v1")
    def f(x, y):
        return np.array([x + y, x - y, x * y])  # 3-dim output

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(60, 2)):
        f(float(a), float(b))
    report = f.prepare(models=["polynomial"], seed=0)
    assert report.candidates[0].model_name == "polynomial"  # untouched


def test_auto_compress_can_be_disabled():
    f = _low_rank_fn(out_dim=120)
    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(100, 2)):
        f(float(a), float(b))
    report = f.prepare(
        models=["polynomial"], seed=0, auto_compress_outputs=None
    )
    assert report.candidates[0].model_name == "polynomial"


def test_threshold_is_configurable():
    @surrogate(version="v1")
    def f(x, y):
        return np.array([x + y, x - y, x * y, x, y])  # 5-dim

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(60, 2)):
        f(float(a), float(b))
    # lower the threshold so a 5-dim output triggers compression
    report = f.prepare(models=["polynomial"], seed=0, auto_compress_outputs=4)
    assert report.candidates[0].model_name == "polynomial+pca"


def test_compressed_accuracy_matches_full_on_low_rank():
    f = _low_rank_fn(out_dim=150)
    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(150, 2)):
        f(float(a), float(b))
    comp = f.prepare(models=["polynomial"], seed=0).candidates[0]
    full = f.prepare(
        models=["polynomial"], seed=0, auto_compress_outputs=None
    ).candidates[0]
    # compression of a truly low-rank output loses negligible accuracy
    assert comp.metrics.nrmse < full.metrics.nrmse * 2 + 1e-6


def test_compressed_model_persists_and_reactivates(tmp_path):
    rng = np.random.default_rng(0)
    B = rng.normal(size=(2, 100))

    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def f(x, y):
        return np.array([np.sin(x) + y, x * y]) @ B

    for a, b in rng.uniform(-2, 2, size=(100, 2)):
        f(float(a), float(b))
    report = f.prepare(models=["polynomial"], seed=0)
    mid = report.best().model_id
    f.activate(mid)
    out = f(0.3, 0.4)

    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def g(x, y):
        return np.array([np.sin(x) + y, x * y]) @ B

    g.activate(mid)
    assert np.allclose(g(0.3, 0.4), out)
