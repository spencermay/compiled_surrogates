import numpy as np
import pytest

from compiled_surrogates import surrogate
from compiled_surrogates.learning_curve import (
    MAX_EXTRAPOLATION_FACTOR,
    CurvePoint,
    LearningCurve,
    forecast_targets,
)


# -- curve math unit tests -------------------------------------------------


def _fitted_curve(e_inf, a, b, n_full=200, metric="nrmse"):
    return LearningCurve(
        model_name="m",
        metric=metric,
        points=[CurvePoint(32, 0.3, 0.28, 0.32, 3)],
        n_train_full=n_full,
        fitted=True,
        e_inf=e_inf,
        a=a,
        b=b,
    )


def test_predict_and_samples_for_are_consistent():
    c = _fitted_curve(e_inf=0.0, a=1.0, b=0.5)
    n = c.samples_for(0.1)  # 1 * n^-0.5 = 0.1 -> n = 100
    assert np.isclose(n, 100.0, rtol=1e-6)
    assert np.isclose(c.predict(n), 0.1, rtol=1e-6)


def test_target_below_floor_is_unsupported():
    c = _fitted_curve(e_inf=0.05, a=1.0, b=0.5)  # cannot get below 0.05
    [fc] = forecast_targets(c, current_error=0.2, targets=[0.01])
    assert fc.evidence == "unsupported"
    assert "floor" in fc.note


def test_measured_when_already_meets_target():
    c = _fitted_curve(e_inf=0.0, a=1.0, b=0.5)
    [fc] = forecast_targets(c, current_error=0.01, targets=[0.05])
    assert fc.evidence == "measured"
    assert fc.additional_samples_lo == 0


def test_forecast_gives_positive_sample_range():
    c = _fitted_curve(e_inf=0.0, a=1.0, b=0.5, n_full=100)
    # current 0.1 at n=100; target 0.05 needs n=400 -> ~300 more
    [fc] = forecast_targets(c, current_error=0.1, targets=[0.05])
    assert fc.evidence == "forecast"
    assert fc.additional_samples_lo > 0
    assert fc.additional_samples_hi >= fc.additional_samples_lo


def test_too_far_extrapolation_is_unsupported():
    c = _fitted_curve(e_inf=0.0, a=1.0, b=0.5, n_full=100)
    # target so tight that n* is way beyond MAX_EXTRAPOLATION_FACTOR * 100
    tiny = 0.001  # n* = (1/0.001)^2 = 1e6, far beyond 1000
    [fc] = forecast_targets(c, current_error=0.1, targets=[tiny])
    assert fc.evidence == "unsupported"
    assert "extrapolation too far" in fc.note


def test_forecast_table_carries_time_tradeoffs():
    import time as _time

    @surrogate(version="v1")
    def f(x, y):
        _time.sleep(0.002)  # expensive enough that break-even is meaningful
        return np.sin(1.5 * x) * np.cos(1.2 * y)

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-3, 3, size=(160, 2)):
        f(float(a), float(b))
    report = f.prepare(seed=0, learning_curve=True)
    rows = report.forecast_table()
    # every row sourced from a real candidate carries pay-off + prep fields
    for r in rows:
        if r.evidence in ("measured", "forecast"):
            assert r.pays_off is not None
            assert r.additional_prep_time_hi_s is not None
    # the rendered summary shows the new columns
    s = report.forecast_summary()
    assert "break-even" in s and "add.prep" in s


def test_unfitted_curve_targets_are_unsupported():
    c = LearningCurve(
        model_name="m",
        metric="nrmse",
        points=[],
        n_train_full=50,
        fitted=False,
        reason="not enough sizes",
    )
    [fc] = forecast_targets(c, current_error=0.2, targets=[0.1])
    assert fc.evidence == "unsupported"


# -- integration through prepare ------------------------------------------


def _learnable(f, n=400, seed=0):
    rng = np.random.default_rng(seed)
    for x, y in rng.uniform(-3, 3, size=(n, 2)):
        f(float(x), float(y))


def test_prepare_without_flag_has_no_curves():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    _learnable(f, n=60)
    report = f.prepare(seed=0)
    assert all(c.learning_curve is None for c in report.candidates)
    # forecast table degrades gracefully: all unsupported, no crash
    rows = report.forecast_table()
    assert all(r.evidence == "unsupported" for r in rows)


def test_prepare_with_flag_builds_curves_and_table():
    @surrogate(version="v1")
    def f(x, y):
        return np.sin(1.5 * x) * np.cos(1.2 * y)

    _learnable(f, n=400)
    report = f.prepare(seed=0, learning_curve=True)
    assert any(
        c.learning_curve is not None and c.learning_curve.fitted
        for c in report.candidates
    )
    rows = report.forecast_table()
    assert len(rows) == 3  # default three targets
    # a flexible model should at least measure or forecast the loosest target
    assert rows[0].evidence in ("measured", "forecast")


def test_easy_function_measures_loose_target():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y  # polynomial fits exactly

    _learnable(f, n=200)
    report = f.prepare(seed=0, learning_curve=True)
    rows = report.forecast_table(targets=(0.05,))
    assert rows[0].evidence == "measured"
    assert rows[0].additional_samples_lo == 0


def test_validation_distribution_labeled_observed():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    _learnable(f, n=60)
    report = f.prepare(seed=0, learning_curve=True)
    assert report.validation_distribution == "observed usage"
    assert "observed usage" in report.forecast_summary()


def test_wall_time_budget_stops_sweep_gracefully():
    @surrogate(version="v1")
    def f(x, y):
        return np.sin(x) + np.cos(y)

    _learnable(f, n=400)
    # an essentially-zero budget: the sweep should stop early and not crash;
    # curves may be unfitted (too few sizes measured)
    report = f.prepare(
        seed=0, learning_curve=True, wall_time_budget_s=1e-9
    )
    rows = report.forecast_table()
    assert len(rows) == 3  # still produces a table
