import numpy as np
import pytest

from compiled_surrogates import Registry, surrogate


def _train(f, n=120, seed=0):
    rng = np.random.default_rng(seed)
    for x, y in rng.uniform(-2, 2, size=(n, 2)):
        f(float(x), float(y))


def _fresh_quadratic(cache_dir):
    @surrogate(version="v1", cache_dir=str(cache_dir))
    def f(x, y):
        return x * x + y * y

    return f


# -- Registry unit behavior ------------------------------------------------


def test_prepare_persists_successful_candidates(tmp_path):
    f = _fresh_quadratic(tmp_path / "cache")
    _train(f)
    report = f.prepare(seed=0)

    reg = f.registry
    ok_ids = {c.model_id for c in report.candidates if c.ok}
    persisted = set(reg.list_ids(f.identity))
    assert ok_ids == persisted
    for mid in ok_ids:
        assert reg.has(f.identity, mid)


def test_persist_false_writes_nothing(tmp_path):
    f = _fresh_quadratic(tmp_path / "cache")
    _train(f)
    f.prepare(seed=0, persist=False)
    assert f.registry.list_ids(f.identity) == []


def test_loaded_candidate_round_trips_metrics(tmp_path):
    f = _fresh_quadratic(tmp_path / "cache")
    _train(f)
    report = f.prepare(seed=0)
    best = report.best()

    loaded = f.registry.load(f.identity, best.model_id)
    assert loaded.model_id == best.model_id
    assert loaded.model_name == best.model_name
    assert np.isclose(loaded.metrics.rmse, best.metrics.rmse)
    # held-out predictions survive, so exceedance recomputes identically
    assert np.isclose(
        loaded.metrics.exceedance(0.01), best.metrics.exceedance(0.01)
    )


def test_loaded_model_predicts_same_as_original(tmp_path):
    f = _fresh_quadratic(tmp_path / "cache")
    _train(f)
    report = f.prepare(seed=0)
    best = report.best()

    probe = np.array([[0.3, -0.7]])
    original = best.model.predict(probe)
    loaded = f.registry.load(f.identity, best.model_id)
    assert np.allclose(loaded.model.predict(probe), original)


def test_load_unknown_raises(tmp_path):
    reg = Registry(tmp_path / "cache")
    with pytest.raises(KeyError):
        reg.load("someidentity", "someidentity:polynomial:r0")


def test_delete_removes_artifact(tmp_path):
    f = _fresh_quadratic(tmp_path / "cache")
    _train(f)
    report = f.prepare(seed=0)
    mid = report.best().model_id
    assert f.registry.delete(f.identity, mid) is True
    assert not f.registry.has(f.identity, mid)
    assert f.registry.delete(f.identity, mid) is False  # already gone


def test_save_rejects_failed_candidate(tmp_path):
    from compiled_surrogates.report import CandidateResult

    reg = Registry(tmp_path / "cache")
    failed = CandidateResult(
        model_id="id:polynomial:r0",
        model_name="polynomial",
        metrics=None,
        fit_time_s=0.0,
        predict_time_s=0.0,
        n_train=0,
        n_validation=0,
        error="boom",
    )
    with pytest.raises(ValueError):
        reg.save("id", failed)


# -- Activation across a "fresh process" -----------------------------------


def test_activate_from_registry_without_prepare(tmp_path):
    cache = tmp_path / "cache"

    # Process 1: prepare + persist, capture the chosen model id.
    f1 = _fresh_quadratic(cache)
    _train(f1)
    report = f1.prepare(seed=0)
    model_id = report.best().model_id

    # Process 2: a brand-new wrapper over the same function/version/config,
    # no observations, no prepare. It must activate from disk.
    f2 = _fresh_quadratic(cache)
    assert f2._prepared == {}  # nothing prepared in-process
    f2.activate(model_id)
    assert f2.active_model_id == model_id

    out = f2(0.4, 0.6)  # eligible input served by the loaded surrogate
    assert f2.stats.surrogate_hits == 1
    assert abs(out - (0.4**2 + 0.6**2)) < 1e-3


def test_activate_missing_from_registry_raises(tmp_path):
    f = _fresh_quadratic(tmp_path / "cache")
    with pytest.raises(KeyError):
        f.activate(f"{f.identity}:polynomial:r0")  # never prepared/persisted


def test_identity_namespacing_isolates_versions_on_disk(tmp_path):
    cache = tmp_path / "cache"

    @surrogate(version="v1", cache_dir=str(cache))
    def f1(x, y):
        return x + y

    @surrogate(version="v2", cache_dir=str(cache))
    def f2(x, y):
        return x + y

    _train(f1)
    _train(f2)
    r1 = f1.prepare(seed=0)
    f2.prepare(seed=0)

    # v2 cannot activate a v1 model id: different identity namespace.
    with pytest.raises(KeyError):
        f2.activate(r1.best().model_id)
