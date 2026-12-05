import time

import numpy as np
import pytest

from compiled_surrogates import Verdict, diagnose_surrogates, surrogate


def _slow_smooth():
    @surrogate(version="v1")
    def f(x, y):
        time.sleep(0.002)
        return np.sin(1.5 * x) * np.cos(1.2 * y)

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-3, 3, size=(150, 2)):
        f(float(a), float(b))
    return f


# -- verdicts --------------------------------------------------------------


def test_expensive_smooth_recommends_surrogate():
    f = _slow_smooth()
    d = f.diagnose()
    assert d.verdict is Verdict.USE_SURROGATE
    assert d.model_id is not None
    # the chosen model is activatable by the returned id
    f.activate(d.model_id)
    assert f.active_model_id == d.model_id


def test_cheap_repetitive_recommends_memoization():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    rng = np.random.default_rng(0)
    pts = rng.uniform(-2, 2, size=(20, 2))
    for _ in range(10):  # heavy repetition
        for a, b in pts:
            f(float(a), float(b))
    d = diagnose_surrogates(f)
    assert d.verdict is Verdict.USE_MEMOIZATION
    assert d.model_id is None


def test_cheap_nonrepetitive_recommends_exact():
    @surrogate(version="v1")
    def f(x, y):
        return x * y

    rng = np.random.default_rng(1)
    for a, b in rng.uniform(-2, 2, size=(60, 2)):  # all distinct
        f(float(a), float(b))
    d = diagnose_surrogates(f)
    assert d.verdict is Verdict.USE_EXACT
    assert d.model_id is None


def test_insufficient_data_recommends_exact():
    @surrogate(version="v1")
    def f(x):
        return x * x

    f(1.0)
    f(2.0)  # too few to prepare
    d = diagnose_surrogates(f)
    assert d.verdict is Verdict.USE_EXACT
    assert d.report.insufficient


# -- suggested config & apply ---------------------------------------------


def test_suggested_config_sizes_cache_to_working_set():
    f = _slow_smooth()
    d = f.diagnose()
    cfg = d.suggested_config
    # 150 distinct inputs -> ~187 with headroom
    assert cfg.max_entries is not None
    assert cfg.max_entries >= 150


def test_apply_config_reconfigures_without_changing_identity():
    f = _slow_smooth()
    id_before = f.identity
    d = f.diagnose()
    changed = f.apply_config(d.suggested_config)
    assert f.identity == id_before  # operational knobs are not identity
    if "max_entries" in changed:
        assert f.cache_info()["max_entries"] == changed["max_entries"]
    if "model" in changed:
        assert f.model_choice == changed["model"]


def test_apply_config_keeps_prepared_model_activatable():
    f = _slow_smooth()
    d = f.diagnose()
    assert d.model_id is not None
    f.apply_config(d.suggested_config)
    # identity unchanged, so the model prepared before apply still loads
    f.activate(d.model_id)
    assert f.active_model_id == d.model_id


def test_surrogate_verdict_pins_model_in_config():
    f = _slow_smooth()
    d = f.diagnose()
    assert d.suggested_config.model == d.report.candidate(d.model_id).model_name


def test_observation_budget_suggested_from_learning_curve():
    @surrogate(version="v1", observe=__import__(
        "compiled_surrogates"
    ).ObservationPolicy(max_samples=100000))
    def f(x, y):
        time.sleep(0.002)
        return np.sin(1.5 * x) * np.cos(1.2 * y)

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-3, 3, size=(200, 2)):
        f(float(a), float(b))
    # learning curve lets the config suggest trimming an oversized budget
    d = f.diagnose(learning_curve=True)
    cfg = d.suggested_config
    if d.verdict is Verdict.USE_SURROGATE:
        assert cfg.max_samples is not None
        assert cfg.max_samples < 100000


def test_source_snippet_contains_measured_settings():
    f = _slow_smooth()
    d = f.diagnose()
    snippet = d.suggested_config.source_snippet(version="v2")
    assert "@surrogate(" in snippet
    assert 'version="v2"' in snippet


def test_sampled_diagnosis_cold_start():
    from compiled_surrogates import Box

    # never called; diagnose by sampling a declared domain
    @surrogate(version="v1")
    def f(x, y):
        time.sleep(0.002)
        return np.sin(x) * np.cos(y)

    d = diagnose_surrogates(
        f,
        domain=Box(x=(-3, 3), y=(-3, 3)),
        max_new_exact_calls=150,
        seed=0,
    )
    assert d.report.validation_distribution == "declared input domain"
    assert d.verdict in (Verdict.USE_SURROGATE, Verdict.USE_EXACT)


def test_acceptance_threshold_affects_verdict():
    f = _slow_smooth()
    # an impossible target -> not accepted -> not use_surrogate
    strict = f.diagnose(acceptance={"metric": "nrmse", "threshold": 1e-9})
    assert strict.verdict is not Verdict.USE_SURROGATE
