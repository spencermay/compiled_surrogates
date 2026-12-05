import numpy as np
import pytest

from compiled_surrogates import Box, surrogate
from compiled_surrogates.features import input_shapes
from compiled_surrogates.models import ConvNetModel


# -- shape metadata (no torch needed) --------------------------------------


def test_input_shapes_records_native_geometry():
    grid = np.zeros((8, 8))
    shapes = input_shapes((grid,), {})
    assert shapes == ((8, 8),)


def test_input_shapes_feature_row_order():
    shapes = input_shapes((np.zeros((4,)),), {"b": np.zeros((2, 3))})
    # positional first, then sorted kwargs
    assert shapes == ((4,), (2, 3))


def test_set_input_shapes_pins_single_grid():
    m = ConvNetModel()
    m.set_input_shapes(((8, 8),))
    assert m.input_shape == (8, 8)


def test_set_input_shapes_rejects_multiple_inputs():
    m = ConvNetModel()
    with pytest.raises(ValueError):
        m.set_input_shapes(((8, 8), (4,)))


def test_set_input_shapes_rejects_3d():
    m = ConvNetModel()
    with pytest.raises(ValueError):
        m.set_input_shapes(((4, 4, 4),))


def test_explicit_input_shape_overrides():
    m = ConvNetModel(input_shape=(10, 10))
    m.set_input_shapes(((8, 8),))  # ignored because explicit
    assert m.input_shape == (10, 10)


def test_cnn_not_in_default_portfolio():
    from compiled_surrogates.models import default_portfolio

    assert "cnn" not in default_portfolio()


# -- sampled-path rejection (no torch needed) ------------------------------


def test_structured_model_rejects_sampled_data():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    with pytest.raises(ValueError):
        f.prepare(
            data_source="sampled",
            domain=Box(x=(0, 1), y=(0, 1)),
            max_new_exact_calls=30,
            models=["cnn"],
        )


# -- live CNN (needs torch) ------------------------------------------------

torch = pytest.importorskip("torch")


def _grid_fn(n=6):
    W = np.outer(np.linspace(-1, 1, n), np.linspace(1, -1, n))

    @surrogate(version="v1")
    def f(grid):
        return float((np.asarray(grid) * W).sum())

    return f, W


def test_cnn_fits_grid_input():
    f, W = _grid_fn()
    rng = np.random.default_rng(0)
    for _ in range(150):
        f(rng.uniform(-1, 1, size=(6, 6)))
    report = f.prepare(models=[ConvNetModel(epochs=150)], seed=0)
    c = report.candidates[0]
    assert c.ok
    # learns spatial structure better than chance (nrmse well below 1)
    assert c.metrics.nrmse < 0.6


def test_cnn_activates_and_predicts():
    f, W = _grid_fn()
    rng = np.random.default_rng(0)
    for _ in range(150):
        f(rng.uniform(-1, 1, size=(6, 6)))
    report = f.prepare(models=[ConvNetModel(epochs=150)], seed=0)
    f.activate(report.best().model_id)
    assert f.active_model_info()["model_name"] == "cnn"
    g = rng.uniform(-1, 1, size=(6, 6))
    f(g)
    assert f.stats.surrogate_hits == 1


def test_cnn_persists_and_reloads(tmp_path):
    W = np.outer(np.linspace(-1, 1, 6), np.linspace(1, -1, 6))

    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def f(grid):
        return float((np.asarray(grid) * W).sum())

    rng = np.random.default_rng(0)
    for _ in range(120):
        f(rng.uniform(-1, 1, size=(6, 6)))
    report = f.prepare(models=[ConvNetModel(epochs=80)], seed=0)
    mid = report.best().model_id
    f.activate(mid)
    probe = rng.uniform(-1, 1, size=(6, 6))
    in_proc = f(probe)

    # fresh wrapper: load CNN from state_dict and predict identically
    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def g(grid):
        return float((np.asarray(grid) * W).sum())

    g.activate(mid)
    assert np.isclose(g(probe), in_proc, atol=1e-5)


def test_cnn_one_dimensional_sequence():
    # 1-D structured input -> Conv1d path
    w = np.linspace(-1, 1, 10)

    @surrogate(version="v1")
    def f(seq):
        return float((np.asarray(seq) * w).sum())

    rng = np.random.default_rng(0)
    for _ in range(150):
        f(rng.uniform(-1, 1, size=(10,)))
    report = f.prepare(models=[ConvNetModel(epochs=150)], seed=0)
    assert report.candidates[0].ok
