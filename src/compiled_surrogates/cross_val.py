"""K-fold cross-validation for model selection.

A single train/validation split is a noisy estimate of generalization:
which model "wins" can be an artifact of which points landed in the
holdout. K-fold cross-validation fits each candidate on rotating folds,
so every point is predicted exactly once as an out-of-fold validation
point, and the per-fold errors give a *spread* -- real uncertainty on the
comparison, not a single number.

This is the default evaluation path in ``prepare``. It uses scikit-learn's
``KFold`` for the index splitting (the standard, model-agnostic) but runs
our own fit/predict loop per fold, so it works for any ``SurrogateModel``
backend, not just scikit-learn estimators.

``cross_validate_model`` returns, per candidate:

* the **out-of-fold predictions** for all n points (a better ``Metrics``
  basis than one holdout -- more data, nothing wasted);
* the **per-fold error** mean and std (the std feeds tie-breaking in
  selection: two models within ~1 std are statistically indistinguishable,
  so the cheaper one wins);
* mean per-fold fit and predict timings (for break-even).

The deployed model is fit separately on *all* data by the caller, since
CV has already estimated generalization.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold

from .validation import compute_metrics

__all__ = ["CVResult", "cross_validate_model", "choose_n_folds"]


@dataclass
class CVResult:
    oof_pred: np.ndarray
    """Out-of-fold predictions for every training point (n x t)."""
    oof_true: np.ndarray
    """The matching ground truth (n x t), row order matches oof_pred."""
    fold_errors: list[float]
    """Per-fold held-out error (the ``metric``), one per completed fold."""
    mean_error: float
    std_error: float
    mean_fit_time_s: float
    mean_predict_time_s: float
    n_folds: int

    @property
    def ok(self) -> bool:
        return len(self.fold_errors) > 0


def choose_n_folds(
    n_samples: int, requested: int, *, min_fold_size: int = 2
) -> int:
    """Clamp the fold count to what the data supports.

    Never more folds than samples allow with at least ``min_fold_size``
    points held out per fold, and at least 2 folds for CV to mean anything.
    """
    max_folds = max(2, n_samples // min_fold_size)
    return max(2, min(requested, max_folds))


def cross_validate_model(
    model_factory,
    X: np.ndarray,
    Y: np.ndarray,
    *,
    n_folds: int,
    metric: str = "nrmse",
    seed: int | None = 0,
    deadline: float | None = None,
) -> CVResult:
    """K-fold CV of one model. ``model_factory`` returns a fresh model.

    Out-of-fold predictions are collected for every point. If the wall-time
    ``deadline`` passes mid-sweep, the remaining folds are skipped and the
    result reflects whatever folds completed (out-of-fold rows for
    unfinished folds are left as NaN and excluded from metrics).
    """
    X = np.asarray(X, dtype=float)
    Y2 = np.asarray(Y, dtype=float)
    y_1d = Y2.ndim == 1
    if y_1d:
        Y2 = Y2.reshape(-1, 1)
    n = X.shape[0]

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.full_like(Y2, np.nan, dtype=float)
    fold_errors: list[float] = []
    fit_times: list[float] = []
    pred_times: list[float] = []

    for tr_idx, va_idx in kf.split(X):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        try:
            mdl = model_factory()
            t0 = time.perf_counter()
            mdl.fit(X[tr_idx], Y[tr_idx])
            fit_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            pred = mdl.predict(X[va_idx])
            pred_times.append(time.perf_counter() - t1)
            pred = np.asarray(pred, dtype=float).reshape(len(va_idx), -1)
            oof[va_idx] = pred
            m = compute_metrics(Y2[va_idx], pred)
            val = getattr(m, metric)
            if np.isfinite(val):
                fold_errors.append(float(val))
        except Exception:
            continue

    done = ~np.isnan(oof).any(axis=1)
    oof_pred = oof[done]
    oof_true = Y2[done]
    mean_err = float(np.mean(fold_errors)) if fold_errors else float("inf")
    std_err = float(np.std(fold_errors)) if len(fold_errors) > 1 else 0.0
    return CVResult(
        oof_pred=oof_pred.reshape(-1) if y_1d else oof_pred,
        oof_true=oof_true.reshape(-1) if y_1d else oof_true,
        fold_errors=fold_errors,
        mean_error=mean_err,
        std_error=std_err,
        mean_fit_time_s=float(np.mean(fit_times)) if fit_times else 0.0,
        mean_predict_time_s=(
            float(np.mean(pred_times)) if pred_times else 0.0
        ),
        n_folds=len(fold_errors),
    )
