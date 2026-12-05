import numpy as np
import pytest

from compiled_surrogates import AutoPolicy, surrogate


def _quad():
    @surrogate(
        version="v1",
        automation=AutoPolicy(
            prepare_every=30,
            acceptance={"metric": "nrmse", "threshold": 0.1},
            min_samples=20,
        ),
    )
    def f(x, y):
        return x * x + y * y

    return f


# -- default: automation off -----------------------------------------------


def test_no_automation_by_default():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(60, 2)):
        f(float(a), float(b))
    assert f.stats.auto_preps == 0
    assert f.stats.auto_activations == 0
    assert f.active_model_id is None
    assert f.automation_info()["enabled"] is False


# -- auto-preparation ------------------------------------------------------

def test_auto_prepare_triggers_after_enough_observations():
    @surrogate(
        version="v1",
        automation=AutoPolicy(prepare_every=30, min_samples=20),
    )
    def f(x, y):
        return x * x + y * y

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(35, 2)):
        f(float(a), float(b))
    assert f.stats.auto_preps >= 1


def test_auto_prepare_respects_min_samples():
    @surrogate(
        version="v1",
        automation=AutoPolicy(prepare_every=5, min_samples=100),
    )
    def f(x, y):
        return x + y

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(20, 2)):
        f(float(a), float(b))
    assert f.stats.auto_preps == 0  # never reached min_samples


# -- auto-activation is a separate switch ----------------------------------


def test_auto_prepare_without_acceptance_never_activates():
    @surrogate(
        version="v1",
        automation=AutoPolicy(prepare_every=30, min_samples=20),
    )
    def f(x, y):
        return x * x + y * y

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(60, 2)):
        f(float(a), float(b))
    assert f.stats.auto_preps >= 1
    assert f.stats.auto_activations == 0
    assert f.active_model_id is None


def test_auto_activation_when_acceptance_passes():
    f = _quad()
    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(35, 2)):
        f(float(a), float(b))
    assert f.stats.auto_activations >= 1
    assert f.active_model_id is not None


def test_auto_activation_blocked_by_impossible_acceptance():
    @surrogate(
        version="v1",
        automation=AutoPolicy(
            prepare_every=30,
            acceptance={"metric": "nrmse", "threshold": 1e-12},
            min_samples=20,
        ),
    )
    def f(x, y):
        return np.sin(x) + np.cos(y)  # can't hit 1e-12 nrmse

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(40, 2)):
        f(float(a), float(b))
    assert f.stats.auto_preps >= 1
    assert f.stats.auto_activations == 0


# -- audits ----------------------------------------------------------------


def test_audits_run_after_activation():
    f = _quad()
    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(35, 2)):  # triggers activation
        f(float(a), float(b))
    assert f.active_model_id is not None
    # add audit cadence by reconfiguring not available; make a fresh one
    @surrogate(
        version="v1",
        automation=AutoPolicy(
            prepare_every=30,
            acceptance={"metric": "nrmse", "threshold": 0.1},
            audit_every=5,
            min_samples=20,
        ),
    )
    def g(x, y):
        return x * x + y * y

    for a, b in rng.uniform(-2, 2, size=(35, 2)):
        g(float(a), float(b))
    assert g.active_model_id is not None
    before = g.stats.audits
    # drive in-region surrogate hits
    for a, b in rng.uniform(-1.5, 1.5, size=(20, 2)):
        g(float(a), float(b))
    assert g.stats.audits > before
    # polynomial is near-exact on a quadratic, so audit error is tiny
    assert g.automation_info()["mean_audit_error"] < 1e-3


def test_audited_call_returns_exact_value():
    @surrogate(
        version="v1",
        automation=AutoPolicy(
            prepare_every=30,
            acceptance={"metric": "nrmse", "threshold": 0.5},
            audit_every=1,  # audit every surrogate hit
            min_samples=20,
        ),
    )
    def f(x, y):
        return x * x + y * y

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(35, 2)):
        f(float(a), float(b))
    assert f.active_model_id is not None
    # a fresh in-region point: served by surrogate but audited (every hit),
    # so the returned value must equal the exact result
    out = f(0.123, -0.234)
    assert abs(out - (0.123**2 + 0.234**2)) < 1e-9  # exact, not approximate
    assert f.stats.audits >= 1


# -- fail-closed -----------------------------------------------------------


def test_auto_prepare_failure_does_not_break_calls():
    @surrogate(
        version="v1",
        automation=AutoPolicy(prepare_every=10, min_samples=5),
    )
    def f(x):
        return x * x

    def boom(*a, **k):
        raise RuntimeError("prep exploded")

    f.prepare = boom
    rng = np.random.default_rng(0)
    results = [f(float(v)) for v in rng.uniform(-2, 2, size=(15,))]
    assert len(results) == 15  # every call returned despite prep failures
    assert f.stats.automation_failures >= 1


def test_automation_info_shape():
    f = _quad()
    info = f.automation_info()
    assert info["enabled"] is True
    for k in ("auto_preps", "auto_activations", "audits", "audit_cost_s"):
        assert k in info
