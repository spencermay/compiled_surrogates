import numpy as np
import pytest

from compiled_surrogates import Box, surrogate


def test_cold_start_sampled_from_scratch():
    calls = {"n": 0}

    @surrogate(version="v1")
    def f(x, y):
        calls["n"] += 1
        return x * x + y * y

    assert len(f.observations) == 0  # never called
    report = f.prepare(
        data_source="sampled",
        domain=Box(x=(-2.0, 2.0), y=(-2.0, 2.0)),
        max_new_exact_calls=100,
        seed=0,
    )
    assert not report.insufficient
    assert calls["n"] == 100  # sampling evaluated the real function
    assert report.meta["n_sampled"] == 100
    assert len(f.observations) == 100
    assert all(o.provenance == "sampled" for o in f.observations)
    best = report.best()
    assert best.metrics.rmse < 1e-6  # polynomial fits a quadratic exactly


def test_validation_distribution_declared_domain():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    report = f.prepare(
        data_source="sampled",
        domain=Box(x=(0, 1), y=(0, 1)),
        max_new_exact_calls=40,
        seed=0,
    )
    assert report.validation_distribution == "declared input domain"


def test_observed_plus_sampled_augments():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    rng = np.random.default_rng(0)
    for x, y in rng.uniform(-1, 1, size=(20, 2)):
        f(float(x), float(y))  # 20 observed
    report = f.prepare(
        data_source="observed+sampled",
        domain=Box(x=(-2, 2), y=(-2, 2)),
        max_new_exact_calls=50,
        seed=0,
    )
    # observed (20) + sampled (50) both feed training
    assert report.n_observations == 70
    provs = {o.provenance for o in f.observations}
    assert provs == {"observed", "sampled"}


def test_sampled_only_ignores_observed():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    # one observed call that would be too few on its own
    f(0.5, 0.5)
    report = f.prepare(
        data_source="sampled",
        domain=Box(x=(0, 1), y=(0, 1)),
        max_new_exact_calls=30,
        seed=0,
    )
    # training used only the 30 sampled points, not the 1 observed
    assert report.n_observations == 30


def test_activation_uses_box_region():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    report = f.prepare(
        data_source="sampled",
        domain=Box(x=(-2.0, 2.0), y=(-2.0, 2.0)),
        max_new_exact_calls=100,
        seed=0,
    )
    f.activate(report.best().model_id)
    info = f.active_model_info()
    assert info["region_kind"] == "box"
    assert info["domain_spec"] == {
        "x": [(-2.0, 2.0)],
        "y": [(-2.0, 2.0)],
    }

    # in-domain served by surrogate; out-of-domain falls back to exact
    f(0.5, 0.5)
    f(100.0, 100.0)
    assert f.stats.surrogate_hits == 1
    assert f.stats.ood_fallbacks == 1


def test_context_param_cold_start():
    @surrogate(version="v1", context_params=["data"])
    def f(theta, data):
        return theta * data["scale"]

    data = {"scale": 3.0}
    report = f.prepare(
        context={"data": data},
        data_source="sampled",
        domain=Box(theta=(-5.0, 5.0)),
        max_new_exact_calls=40,
        seed=0,
    )
    assert report.meta["n_features"] == 1  # theta only; data is context
    f.activate(report.best().model_id)
    assert abs(f(2.0, data) - 6.0) < 1e-6


def test_wall_time_budget_caps_sampling():
    import time

    @surrogate(version="v1")
    def f(x):
        time.sleep(0.01)
        return x

    report = f.prepare(
        data_source="sampled",
        domain=Box(x=(0, 1)),
        max_new_exact_calls=1000,
        wall_time_budget_s=0.05,
        min_samples=1,
        seed=0,
    )
    # the budget stops sampling well before 1000 calls
    assert report.meta["n_sampled"] < 1000


def test_domain_must_cover_all_varying_params():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    with pytest.raises(ValueError):
        f.prepare(
            data_source="sampled",
            domain=Box(x=(0, 1)),  # missing y
            max_new_exact_calls=10,
        )


def test_domain_name_must_be_varying_param():
    @surrogate(version="v1")
    def f(x):
        return x

    with pytest.raises(ValueError):
        f.prepare(
            data_source="sampled",
            domain=Box(x=(0, 1), bogus=(0, 1)),
            max_new_exact_calls=10,
        )


def test_sampled_context_missing_raises():
    @surrogate(version="v1", context_params=["data"])
    def f(theta, data):
        return theta

    with pytest.raises(ValueError):
        f.prepare(
            data_source="sampled",
            domain=Box(theta=(0, 1)),
            max_new_exact_calls=10,
            # no context supplied for 'data'
        )


def test_vector_varying_input_cold_start():
    @surrogate(version="v1")
    def f(theta, t):
        theta = np.asarray(theta)
        return float(theta @ np.array([1.0, -2.0, 0.5]) + 3.0 * t)

    report = f.prepare(
        data_source="sampled",
        domain=Box(theta=[(-2, 2), (-2, 2), (-2, 2)], t=(0, 5)),
        max_new_exact_calls=120,
        seed=0,
    )
    assert report.meta["n_features"] == 4  # 3 theta components + 1 t
    best = report.best()
    assert best.metrics.rmse < 1e-6  # linear -> fits essentially exactly

    f.activate(best.model_id)
    info = f.active_model_info()
    assert info["region_kind"] == "box"
    assert info["domain_vectors"] == ["theta"]

    tv = np.array([1.0, 0.5, -1.0])
    exact = float(tv @ [1.0, -2.0, 0.5] + 3.0 * 2.0)
    assert abs(f(tv, 2.0) - exact) < 1e-6  # surrogate matches exact


def test_vector_input_out_of_box_falls_back():
    @surrogate(version="v1")
    def f(theta):
        return float(np.asarray(theta).sum())

    report = f.prepare(
        data_source="sampled",
        domain=Box(theta=[(-1, 1), (-1, 1)]),
        max_new_exact_calls=60,
        seed=0,
    )
    f.activate(report.best().model_id)
    f(np.array([0.5, -0.5]))      # in-box -> surrogate
    f(np.array([100.0, 0.0]))     # one component far outside -> exact
    assert f.stats.surrogate_hits == 1
    assert f.stats.ood_fallbacks == 1


def test_feature_layout_independent_of_call_style():
    # regression: positional, keyword, and sampled (all-keyword) calls must
    # produce the same cache key and feature-row layout
    @surrogate(version="v1")
    def f(theta, t):
        return float(np.asarray(theta).sum() + t)

    tv = np.array([1.0, 2.0, 3.0])
    positional, _ = f._split_args((tv, 0.5), {})
    keyword, _ = f._split_args((), {"theta": tv, "t": 0.5})
    from compiled_surrogates.keys import call_key

    assert call_key(positional, {}) == call_key(keyword, {})


def test_vector_input_dimension_mismatch_surfaces():
    # function requires length-3; declaring length-2 makes it raise during
    # sampling (the error is propagated, not swallowed)
    @surrogate(version="v1")
    def f(theta):
        theta = np.asarray(theta)
        if theta.shape != (3,):
            raise ValueError("theta must be length 3")
        return float(theta.sum())

    with pytest.raises(ValueError):
        f.prepare(
            data_source="sampled",
            domain=Box(theta=[(-1, 1), (-1, 1)]),  # wrong: length 2
            max_new_exact_calls=10,
            min_samples=1,
        )


def test_box_region_persists_and_reactivates(tmp_path):
    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def f(x, y):
        return x * x + y * y

    report = f.prepare(
        data_source="sampled",
        domain=Box(x=(-2.0, 2.0), y=(-2.0, 2.0)),
        max_new_exact_calls=100,
        seed=0,
    )
    model_id = report.best().model_id

    # fresh wrapper, no prepare: load from registry and confirm box region
    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def g(x, y):
        return x * x + y * y

    g.activate(model_id)
    assert g.active_model_info()["region_kind"] == "box"
    g(0.3, 0.4)
    assert g.stats.surrogate_hits == 1
