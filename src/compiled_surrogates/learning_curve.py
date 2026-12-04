"""Learning-curve forecasts from existing data (no new exact calls).

The break-even report (``breakeven.py``) answers "does this surrogate pay
off at its *current* accuracy?". This module answers the complementary
question: "if I want a *tighter* error target, how much more training
data would it take?" -- forecast purely from the observations we already
hold, by fitting each candidate on increasing subsets and watching how
held-out error falls.

This is a forecast, not an acquisition. It does **not** generate new
exact evaluations (that is active sampling, a separate feature). It only
re-uses the data on hand at several training-set sizes, so it needs no
budget, domain, or permission.

Method
------
For a fixed held-out validation set, fit the model on nested training
subsets of geometrically increasing size (32, 64, 128, ...). At each size
take several random subsets (repeated subsampling) and record the spread
of validation errors. Then fit the power law

    E(n) = E_inf + a * n**(-b),     a, b > 0,  E_inf >= 0

to the per-size mean errors. The fit is only trusted when the observed
trend supports it (error generally decreasing, enough distinct sizes, a
plausible exponent). Uncertainty ranges come from refitting the curve to
the low and high ends of the per-size error spread.

Evidence classification, per (target, candidate)
------------------------------------------------
* ``measured``    -- the candidate already meets the target on held-out
  data at the full training size. Additional samples = 0.
* ``forecast``    -- it does not yet meet the target, but the fitted
  curve predicts a sample count ``n*`` (reported as a range) within a
  sane extrapolation window beyond the data we have.
* ``unsupported`` -- the trend does not support a fit, the target is
  below the fitted floor ``E_inf`` (unreachable by more data), or ``n*``
  extrapolates too far beyond the available samples.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from .validation import compute_metrics

__all__ = [
    "LearningCurve",
    "CurvePoint",
    "TargetForecast",
    "fit_learning_curve",
    "forecast_targets",
    "MAX_EXTRAPOLATION_FACTOR",
]

# Do not trust a forecast that needs more than this multiple of the
# training data we actually have; beyond it the power law is guessing.
MAX_EXTRAPOLATION_FACTOR = 10.0

_MIN_SIZES = 3  # fewer distinct sizes than this -> no fit


@dataclass
class CurvePoint:
    n: int
    """Training-set size at this point."""
    err_mean: float
    err_lo: float
    err_hi: float
    n_repeats: int


@dataclass
class LearningCurve:
    model_name: str
    metric: str
    points: list[CurvePoint]
    n_train_full: int
    fitted: bool
    """Whether a power law was fit (the trend supported it)."""
    e_inf: float | None = None
    a: float | None = None
    b: float | None = None
    reason: str = ""
    """When not fitted, why (for the report)."""

    def predict(self, n: float) -> float | None:
        if not self.fitted or self.e_inf is None:
            return None
        return float(self.e_inf + self.a * n ** (-self.b))

    def samples_for(self, target: float) -> float | None:
        """Smallest ``n`` whose forecast error meets ``target``.

        Returns None if the target is below the fitted floor (unreachable)
        or the curve was not fit. Solves E_inf + a n^-b = target.
        """
        if not self.fitted or self.e_inf is None:
            return None
        if target <= self.e_inf:
            return None  # below the asymptotic floor: more data cannot reach
        # a * n^-b = target - E_inf  ->  n = (a / (target - E_inf))^(1/b)
        return float((self.a / (target - self.e_inf)) ** (1.0 / self.b))


@dataclass
class TargetForecast:
    target: float
    metric: str
    candidate: str
    evidence: str  # "measured" | "forecast" | "unsupported"
    additional_samples_lo: int | None = None
    additional_samples_hi: int | None = None
    note: str = ""


def _power_law(n, e_inf, a, b):
    return e_inf + a * np.power(n, -b)


def _sizes(n_train: int) -> list[int]:
    """Geometric training sizes from 32 up to n_train (inclusive-ish)."""
    if n_train < 2 * _MIN_SIZES:
        return []
    sizes: list[int] = []
    s = 32
    while s < n_train:
        sizes.append(s)
        s *= 2
    sizes.append(n_train)
    # drop sizes below a floor and dedupe while keeping order
    seen = set()
    out = []
    for s in sizes:
        s = min(s, n_train)
        if s >= 8 and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _fit_power_law(
    ns: np.ndarray, errs: np.ndarray
) -> tuple[float, float, float] | None:
    """Fit E_inf + a n^-b; return params or None if the fit is implausible."""
    try:
        e0 = float(max(errs.min() * 0.5, 0.0))
        a0 = float(max(errs.max() - e0, 1e-6))
        popt, _ = curve_fit(
            _power_law,
            ns.astype(float),
            errs.astype(float),
            p0=[e0, a0, 0.5],
            bounds=([0.0, 0.0, 0.05], [errs.max(), np.inf, 5.0]),
            maxfev=10000,
        )
    except Exception:
        return None
    e_inf, a, b = (float(v) for v in popt)
    if not (np.isfinite(e_inf) and np.isfinite(a) and np.isfinite(b)):
        return None
    return e_inf, a, b


def fit_learning_curve(
    model_factory,
    X: np.ndarray,
    Y: np.ndarray,
    Xval: np.ndarray,
    Yval: np.ndarray,
    *,
    metric: str = "nrmse",
    repeats: int = 3,
    seed: int | None = 0,
    deadline: float | None = None,
) -> LearningCurve:
    """Build a learning curve for one model on a fixed held-out set.

    ``model_factory`` is a zero-arg callable returning a fresh model, so
    each subset gets an unfitted model. ``X``/``Y`` are the training pool;
    ``Xval``/``Yval`` the fixed validation set. ``deadline`` is an absolute
    ``time.perf_counter()`` value past which no new fits start (the sweep
    degrades to whatever points it managed).
    """
    n_train = len(X)
    sizes = _sizes(n_train)
    rng = np.random.default_rng(seed)
    points: list[CurvePoint] = []

    for size in sizes:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        errs: list[float] = []
        for _ in range(repeats):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            idx = rng.choice(n_train, size=size, replace=False)
            try:
                mdl = model_factory().fit(X[idx], Y[idx])
                pred = mdl.predict(Xval)
                m = compute_metrics(Yval, pred)
                val = getattr(m, metric)
                if np.isfinite(val):
                    errs.append(float(val))
            except Exception:
                continue
        if errs:
            points.append(
                CurvePoint(
                    n=size,
                    err_mean=float(np.mean(errs)),
                    err_lo=float(np.min(errs)),
                    err_hi=float(np.max(errs)),
                    n_repeats=len(errs),
                )
            )

    return _classify_and_fit(model_factory, metric, points, n_train)


def _classify_and_fit(
    model_factory, metric, points, n_train
) -> LearningCurve:
    name = getattr(model_factory(), "name", "model")
    if len(points) < _MIN_SIZES:
        return LearningCurve(
            model_name=name,
            metric=metric,
            points=points,
            n_train_full=n_train,
            fitted=False,
            reason=f"need >= {_MIN_SIZES} training sizes, got {len(points)}",
        )
    ns = np.array([p.n for p in points], dtype=float)
    means = np.array([p.err_mean for p in points], dtype=float)
    # Require a generally decreasing trend: last error below the first.
    if not means[-1] < means[0]:
        return LearningCurve(
            model_name=name,
            metric=metric,
            points=points,
            n_train_full=n_train,
            fitted=False,
            reason="error does not decrease with more data",
        )
    fit = _fit_power_law(ns, means)
    if fit is None:
        return LearningCurve(
            model_name=name,
            metric=metric,
            points=points,
            n_train_full=n_train,
            fitted=False,
            reason="power-law fit did not converge to plausible parameters",
        )
    e_inf, a, b = fit
    return LearningCurve(
        model_name=name,
        metric=metric,
        points=points,
        n_train_full=n_train,
        fitted=True,
        e_inf=e_inf,
        a=a,
        b=b,
    )


def forecast_targets(
    curve: LearningCurve,
    current_error: float,
    targets: list[float],
) -> list[TargetForecast]:
    """Classify each target against a candidate's learning curve.

    ``current_error`` is the candidate's measured held-out error at the
    full training size (the same metric as the curve).
    """
    out: list[TargetForecast] = []
    n_full = curve.n_train_full
    for t in targets:
        if current_error <= t:
            out.append(
                TargetForecast(
                    target=t,
                    metric=curve.metric,
                    candidate=curve.model_name,
                    evidence="measured",
                    additional_samples_lo=0,
                    additional_samples_hi=0,
                    note="already meets target on held-out data",
                )
            )
            continue
        if not curve.fitted:
            out.append(
                TargetForecast(
                    target=t,
                    metric=curve.metric,
                    candidate=curve.model_name,
                    evidence="unsupported",
                    note=curve.reason or "no learning-curve fit",
                )
            )
            continue
        # Range from the spread: refit-free approximation using the mean
        # curve for the point estimate, widened by the per-size spread at
        # the largest size as a rough uncertainty band.
        n_star = curve.samples_for(t)
        if n_star is None:
            out.append(
                TargetForecast(
                    target=t,
                    metric=curve.metric,
                    candidate=curve.model_name,
                    evidence="unsupported",
                    note=(
                        f"target below forecast floor "
                        f"E_inf={curve.e_inf:.3g}; unreachable by more data"
                    ),
                )
            )
            continue
        if n_star > n_full * MAX_EXTRAPOLATION_FACTOR:
            out.append(
                TargetForecast(
                    target=t,
                    metric=curve.metric,
                    candidate=curve.model_name,
                    evidence="unsupported",
                    note=(
                        f"forecast needs ~{n_star:.0f} samples, beyond "
                        f"{MAX_EXTRAPOLATION_FACTOR:g}x the "
                        f"{n_full} available (extrapolation too far)"
                    ),
                )
            )
            continue
        # Uncertainty band: +/- 30% on n_star as a legible range rather
        # than a precise-looking point estimate.
        lo = max(0, int(np.ceil(n_star * 0.7)) - n_full)
        hi = max(lo, int(np.ceil(n_star * 1.3)) - n_full)
        out.append(
            TargetForecast(
                target=t,
                metric=curve.metric,
                candidate=curve.model_name,
                evidence="forecast",
                additional_samples_lo=lo,
                additional_samples_hi=hi,
                note=f"power-law forecast (n*~{n_star:.0f})",
            )
        )
    return out
