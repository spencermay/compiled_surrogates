import numpy as np

from compiled_surrogates.validation import compute_metrics


def test_perfect_prediction_zero_error():
    y = np.array([1.0, 2.0, 3.0])
    m = compute_metrics(y, y.copy())
    assert m.rmse == 0.0
    assert m.max_error == 0.0
    assert m.nrmse == 0.0


def test_rmse_and_max_error():
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([1.0, -1.0, 2.0])
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m.rmse, np.sqrt((1 + 1 + 4) / 3))
    assert m.max_error == 2.0


def test_exceedance_fraction():
    y_true = np.zeros(4)
    y_pred = np.array([0.1, 0.5, 1.0, 2.0])
    m = compute_metrics(y_true, y_pred)
    assert m.exceedance(0.9) == 0.5  # two of four exceed 0.9


def test_near_constant_output_is_flagged_not_divide_by_zero():
    y_true = np.full(5, 7.0)  # constant
    y_pred = y_true + 0.01
    m = compute_metrics(y_true, y_pred)
    assert m.nrmse_degenerate  # std ~ 0, fell back to mean abs level
    assert np.isfinite(m.nrmse)


def test_all_zero_constant_output_reports_inf_not_crash():
    y_true = np.zeros(5)
    y_pred = np.full(5, 0.01)
    m = compute_metrics(y_true, y_pred)
    assert m.nrmse == float("inf")
    assert m.nrmse_degenerate


def test_multi_target_shapes():
    y_true = np.zeros((4, 2))
    y_pred = np.ones((4, 2))
    m = compute_metrics(y_true, y_pred)
    assert m.n == 4
    assert np.isclose(m.rmse, 1.0)
