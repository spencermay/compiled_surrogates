import numpy as np
import pytest

from compiled_surrogates import surrogate
from compiled_surrogates.cross_val import (
    choose_n_folds,
    cross_validate_model,
)
from compiled_surrogates.models import PolynomialModel


def _quad(f, n=120, seed=0):
    rng = np.random.default_rng(seed)
    for a, b in rng.uniform(-2, 2, size=(n, 2)):
        f(float(a), float(b))


# -- cross_validate_model unit behavior ------------------------------------


def test_cv_produces_out_of_fold_predictions_for_all_points():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(100, 2))
    Y = (X**2).sum(axis=1)
    cv = cross_validate_model(PolynomialModel, X, Y, n_folds=5, seed=0)
    # every point is predicted exactly once, out of fold
    assert cv.oof_pred.shape[0] == 100
    assert cv.n_folds == 5
    assert cv.mean_error >= 0.0


def test_cv_reports_spread_across_folds():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(80, 2))
    Y = np.sin(X[:, 0]) + np.cos(X[:, 1])  # not exactly fit -> nonzero spread
    cv = cross_validate_model(PolynomialModel, X, Y, n_folds=5, seed=0)
    assert cv.std_error >= 0.0
    assert len(cv.fold_errors) == 5


def test_choose_n_folds_clamps_to_data():
    assert choose_n_folds(100, 5) == 5
    assert choose_n_folds(6, 5) == 3  # 6 // 2 = 3
    assert choose_n_folds(3, 5) == 2  # never below 2


# -- integration through prepare -------------------------------------------


def test_prepare_cv_opt_in_sets_std_and_folds():
    @surrogate(version="v1")
    def f(x, y):
        return np.sin(x) + np.cos(y)

    _quad(f)
    report = f.prepare(models=["polynomial", "rbf"], seed=0, cross_validation=5)
    assert report.meta["cross_validation"] == 5
    for c in report.candidates:
        if c.ok:
            assert c.cv_std is not None
            assert c.cv_folds == 5


def test_prepare_default_is_single_split():
    @surrogate(version="v1")
    def f(x, y):
        return x + y

    _quad(f)
    report = f.prepare(models=["polynomial"], seed=0)  # default: no CV
    assert report.meta["cross_validation"] is None
    assert report.candidates[0].cv_std is None


def test_cv_final_model_trained_on_all_data():
    @surrogate(version="v1")
    def f(x, y):
        return x * x + y * y

    _quad(f, n=100)
    report = f.prepare(models=["polynomial"], seed=0, cross_validation=5)
    best = report.best()
    # under CV the deployed model is fit on all observations
    assert best.n_train == 100


def test_cv_tie_break_prefers_cheaper_within_one_std():
    from compiled_surrogates import PreparationReport
    from compiled_surrogates.report import CandidateResult
    from compiled_surrogates.validation import compute_metrics

    yt = np.zeros(20)

    def cand(name, err, std, fit_s, pred_s):
        m = compute_metrics(yt, np.full(20, err))
        return CandidateResult(
            model_id=name, model_name=name, metrics=m,
            fit_time_s=fit_s, predict_time_s=pred_s,
            n_train=10, n_validation=20, cv_std=std, cv_folds=5,
        )

    pricey = cand("pricey", 0.010, 0.01, 0.5, 0.05)   # best mean
    cheap = cand("cheap", 0.011, 0.01, 0.001, 0.0001)  # within 1 std, cheaper
    report = PreparationReport(
        identity="x", data_source="observed", n_observations=30,
        n_train=10, n_validation=20, candidates=[pricey, cheap],
    )
    # pricey ranks first by mean, but cheap wins best() via tie-break
    assert report.ranked(metric="max_error")[0].model_name == "pricey"
    assert report.best(metric="max_error").model_name == "cheap"


def test_single_split_best_is_pure_mean():
    from compiled_surrogates import PreparationReport
    from compiled_surrogates.report import CandidateResult
    from compiled_surrogates.validation import compute_metrics

    yt = np.zeros(20)

    def cand(name, err, fit_s):
        m = compute_metrics(yt, np.full(20, err))
        return CandidateResult(
            model_id=name, model_name=name, metrics=m,
            fit_time_s=fit_s, predict_time_s=0.0,
            n_train=10, n_validation=20,  # no cv_std -> single split
        )

    a = cand("a", 0.010, 0.5)
    b = cand("b", 0.011, 0.001)
    report = PreparationReport(
        identity="x", data_source="observed", n_observations=30,
        n_train=10, n_validation=20, candidates=[a, b],
    )
    # no CV std -> no tie-break, lowest mean wins even if pricier
    assert report.best(metric="max_error").model_name == "a"
