import numpy as np
import pytest

from compiled_surrogates import surrogate
from compiled_surrogates.breakeven import MIN_OOD_SAMPLES, compute_break_even


# -- pure cost-model unit tests -------------------------------------------


def test_breakeven_basic_payoff():
    # baseline 1.0s/call, surrogate 0.1s/call, prep 9s -> 9 / 0.9 = 10 calls
    be = compute_break_even(
        c_exact=1.0,
        c_pred=0.1,
        prep_cost_s=9.0,
        repeat_rate=0.0,
        p_ood_hist=0.0,
        n_ood_eval=100,
    )
    assert be.baseline_per_call_s == 1.0
    assert be.surrogate_best_per_call_s == 0.1
    assert np.isclose(be.breakeven_calls_best, 10.0)
    assert be.pays_off_best_case


def test_repeat_rate_lowers_baseline_and_delays_payoff():
    low = compute_break_even(
        c_exact=1.0, c_pred=0.1, prep_cost_s=1.0,
        repeat_rate=0.0, p_ood_hist=0.0, n_ood_eval=50,
    )
    high = compute_break_even(
        c_exact=1.0, c_pred=0.1, prep_cost_s=1.0,
        repeat_rate=0.8, p_ood_hist=0.0, n_ood_eval=50,
    )
    # a more repetitive workload makes memoization stronger, so the
    # surrogate takes more calls to pay off
    assert high.breakeven_calls_best > low.breakeven_calls_best


def test_ood_raises_surrogate_cost_and_can_kill_payoff():
    # best case pays off, but at high OOD the surrogate costs more than
    # the baseline and never pays off
    be = compute_break_even(
        c_exact=1.0, c_pred=0.1, prep_cost_s=1.0,
        repeat_rate=0.0, p_ood_hist=0.95, n_ood_eval=50,
    )
    assert be.pays_off_best_case
    assert be.breakeven_calls_real is None  # OOD case: never
    assert "does not pay off" in be.recommendation


def test_does_not_pay_off_even_best_case():
    # surrogate prediction already costs more than the baseline per call
    be = compute_break_even(
        c_exact=1.0, c_pred=2.0, prep_cost_s=1.0,
        repeat_rate=0.0, p_ood_hist=0.0, n_ood_eval=50,
    )
    assert not be.pays_off_best_case
    assert be.breakeven_calls_best is None
    assert "prefer exact execution with memoization" in be.recommendation


def test_insufficient_ood_evidence_is_unsupported():
    be = compute_break_even(
        c_exact=1.0, c_pred=0.1, prep_cost_s=1.0,
        repeat_rate=0.0, p_ood_hist=0.2, n_ood_eval=MIN_OOD_SAMPLES - 1,
    )
    assert not be.ood_supported
    assert be.breakeven_calls_real is None
    assert "unsupported" in be.recommendation


# -- integration through prepare ------------------------------------------


def _train(f, n=120, lo=-2.0, hi=2.0, seed=0):
    rng = np.random.default_rng(seed)
    for x, y in rng.uniform(lo, hi, size=(n, 2)):
        f(float(x), float(y))


def test_prepare_attaches_break_even_from_measured_costs():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train(f)
    report = f.prepare(seed=0)
    best = report.best()
    be = best.break_even
    assert be is not None
    assert be.c_exact > 0.0
    assert be.repeat_rate == 0.0  # no repeats in this run
    assert be.n_ood_eval == report.n_validation


def test_repeat_rate_measured_from_cache_hits_over_calls():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    pts = np.random.default_rng(0).uniform(-2, 2, size=(100, 2))
    for x, y in pts:
        f(float(x), float(y))
    for x, y in pts[:25]:  # 25 repeats -> cache hits
        f(float(x), float(y))

    report = f.prepare(seed=0)
    be = report.best().break_even
    # cache_hits=25, calls=125 -> 0.2
    assert np.isclose(be.repeat_rate, 25 / 125)


def test_break_even_persists_and_reloads(tmp_path):
    @surrogate(version="v1", cache_dir=str(tmp_path / "cache"))
    def f(x, y):
        return x * x + y * y

    _train(f)
    report = f.prepare(seed=0)
    best = report.best()

    loaded = f.registry.load(f.identity, best.model_id)
    assert loaded.break_even is not None
    assert np.isclose(loaded.break_even.c_exact, best.break_even.c_exact)
    assert (
        loaded.break_even.breakeven_calls_best
        == best.break_even.breakeven_calls_best
    )


def test_break_even_none_when_no_exact_cost_measured():
    # all calls are cache hits after the first, but we still need >= 8
    # distinct observations; force c_exact measurement away by checking a
    # candidate whose c_exact is zero via a monkeypatched stat.
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train(f)
    f.stats.exact_cost_s = 0.0  # pretend no exact time was recorded
    report = f.prepare(seed=0)
    assert report.best().break_even is None


# -- live OOD counter ------------------------------------------------------


def test_live_ood_counter_tracks_region_misses():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _train(f, lo=-2.0, hi=2.0)
    report = f.prepare(seed=0)
    f.activate(report.best().model_id)

    f(0.1, 0.2)        # in-region -> surrogate hit
    f(0.3, -0.4)       # in-region -> surrogate hit
    f(999.0, 999.0)    # OOD -> fallback + counted
    assert f.stats.surrogate_hits == 2
    assert f.stats.ood_fallbacks == 1
    assert np.isclose(f.stats.live_ood_rate(), 1 / 3)


def test_live_ood_rate_none_before_any_routing():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    assert f.stats.live_ood_rate() is None
