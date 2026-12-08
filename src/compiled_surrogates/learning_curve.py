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
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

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

    # -- compression-aware fields (set only when compression is active) --
    compression_k: int | None = None
    """The compression level the model error was primarily measured at."""
    compression_recon: float | None = None
    """Reconstruction nRMSE at ``compression_k`` (the compression floor at
    the operating level). The observed total error combines the model
    error and this floor in quadrature."""
    recon_curve: list[tuple[int, float]] | None = None
    """Measured (k, reconstruction nRMSE) -- the compression floor vs level."""
    n_output: int | None = None
    """Full (uncompressed) output dimension."""
    # Joint model-error surface m(n, k)^2 = a_m * n^(-b) * k^(c_k):
    c_k: float | None = None
    """Exponent of the model error's growth with retained coefficients k.
    None when only a single level was measured (model error assumed
    k-independent)."""

    def _model_error(self, n: float, k: int | None = None) -> float | None:
        """Forecast *model-only* error (excludes compression floor)."""
        if not self.fitted or self.e_inf is None:
            return None
        base = self.e_inf + self.a * n ** (-self.b)
        if k is None or self.c_k is None or self.compression_k is None:
            return float(base)
        # scale model error by the k-dependence relative to the level it
        # was fit at: m(n,k) = m(n,k0) * (k / k0)^(c_k / 2)
        scale = (k / self.compression_k) ** (self.c_k / 2.0)
        return float(base * scale)

    def predict(self, n: float, k: int | None = None) -> float | None:
        """Forecast *total* error (model error combined with the
        compression floor in quadrature) at training size n and level k."""
        m = self._model_error(n, k)
        if m is None:
            return None
        if self.compression_recon is None:
            return m  # uncompressed: total == model error
        k_use = k if k is not None else self.compression_k
        c = (
            self._recon_at(k_use)
            if k is not None
            else self.compression_recon
        )
        return float(np.sqrt(m**2 + c**2))

    def _recon_at(self, k: int | None) -> float:
        if k is None or not self.recon_curve:
            return self.compression_recon or 0.0
        curve = sorted(self.recon_curve)
        ks = [c[0] for c in curve]
        errs = [c[1] for c in curve]
        if k <= ks[0]:
            return errs[0]
        if k >= ks[-1]:
            return errs[-1]
        return float(np.interp(k, ks, errs))

    def samples_for(self, target: float, k: int | None = None) -> float | None:
        """Smallest ``n`` whose forecast *total* error meets ``target`` at
        compression level ``k`` (the operating level when k is None).

        Solves sqrt(m(n,k)^2 + c(k)^2) = target for n. Returns None when
        the target is unreachable at this level (compression floor or model
        floor already exceeds it).
        """
        if not self.fitted or self.e_inf is None:
            return None
        c = self._recon_at(k) if self.compression_recon is not None else 0.0
        if target <= c:
            return None  # compression floor alone exceeds the target
        # required model error to hit target given the floor (quadrature)
        m_req = float(np.sqrt(target**2 - c**2))
        # scale the model floor E_inf to this k
        scale = 1.0
        if k is not None and self.c_k is not None and self.compression_k:
            scale = (k / self.compression_k) ** (self.c_k / 2.0)
        e_inf_k = self.e_inf * scale
        if m_req <= e_inf_k:
            return None  # model floor at this k still exceeds requirement
        a_k = self.a * scale
        return float((a_k / (m_req - e_inf_k)) ** (1.0 / self.b))


@dataclass
class TargetForecast:
    target: float
    metric: str
    candidate: str
    evidence: str  # "measured" | "forecast" | "unsupported"
    additional_samples_lo: int | None = None
    additional_samples_hi: int | None = None
    note: str = ""
    # Time trade-offs, attached by the report from the chosen candidate.
    additional_prep_time_lo_s: float | None = None
    additional_prep_time_hi_s: float | None = None
    """Forecast extra preparation time to gather+fit the additional
    samples (scaled from the candidate's measured fit time)."""
    breakeven_phrase: str | None = None
    """Readable break-even for the chosen candidate (same wording as the
    review table): future calls after activation to repay preparation."""
    pays_off: bool | None = None
    """Whether the candidate pays off at all (None if cost not measured)."""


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
    """Fit E_inf + a n^-b; return params or None if the fit is implausible.

    The fit is **weighted toward the larger-n points** (via ``sigma`` ∝
    1/n). An unweighted fit lets the small-n, high-error points dominate
    the least-squares residual and drags the fitted slope/floor toward the
    steep early regime -- but the forecast extrapolates from the *largest*
    n we have, so the fit must honor the local behavior there. Recency
    weighting makes the extrapolation anchor on the slope we are actually
    standing on, which is where the forecast is both most used and (unweighted)
    most biased.
    """
    try:
        ns = ns.astype(float)
        errs = errs.astype(float)
        e0 = float(max(errs.min() * 0.5, 0.0))
        a0 = float(max(errs.max() - e0, 1e-6))
        # sigma is curve_fit's per-point std (smaller => more influence);
        # sigma ∝ 1/n weights larger samples more. Normalized so the
        # average weight is ~1 (keeps p0/bounds scaling intuitive).
        sigma = (ns.mean() / ns)
        with warnings.catch_warnings():
            # We use only the fitted parameters, never the covariance, so
            # "Covariance of the parameters could not be estimated" (raised
            # on an exact/near-perfect fit or too few distinct sizes) is
            # benign noise, not a problem with the forecast.
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(
                _power_law,
                ns,
                errs,
                p0=[e0, a0, 0.5],
                sigma=sigma,
                absolute_sigma=False,
                bounds=([0.0, 0.0, 0.05], [errs.max(), np.inf, 5.0]),
                maxfev=10000,
            )
    except Exception:
        return None
    e_inf, a, b = (float(v) for v in popt)
    if not (np.isfinite(e_inf) and np.isfinite(a) and np.isfinite(b)):
        return None
    return e_inf, a, b


def _sweep_one_level(
    model_factory, X, Y, Xval, Yval, sizes, metric, repeats, rng, deadline
) -> list[CurvePoint]:
    """Measure held-out *total* error at each training size for one model
    configuration (one compression level, baked into model_factory)."""
    n_train = len(X)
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
                m = compute_metrics(Yval, mdl.predict(Xval))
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
    return points


def _model_errors(points, c_recon: float) -> list[tuple[int, float]]:
    """Strip the compression floor out of observed total error (quadrature)
    to isolate model-only error at each size: m^2 = max(0, total^2 - c^2)."""
    out = []
    for p in points:
        m2 = max(0.0, p.err_mean**2 - c_recon**2)
        out.append((p.n, float(np.sqrt(m2))))
    return out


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
    compression=None,
    make_compressed_factory=None,
) -> LearningCurve:
    """Build a learning curve for one model on a fixed held-out set.

    ``model_factory`` is a zero-arg callable returning a fresh model. When
    output compression is active, ``compression`` is the chosen
    ``CompressionChoice`` and ``make_compressed_factory(k)`` returns a
    zero-arg factory building the inner model wrapped at compression level
    ``k``. The sweep then runs at two levels (the operating level and a
    finer one) to fit how model error scales with k, and the forecast
    combines model error with the measured compression floor in quadrature.

    Without compression, this reduces exactly to the single-level power-law
    learning curve.
    """
    n_train = len(X)
    sizes = _sizes(n_train)
    rng = np.random.default_rng(seed)

    # Uncompressed (or no joint factory): single-level sweep, as before.
    if compression is None or compression.compressor is None or (
        make_compressed_factory is None
    ):
        points = _sweep_one_level(
            model_factory, X, Y, Xval, Yval, sizes, metric, repeats, rng,
            deadline,
        )
        return _classify_and_fit(model_factory, metric, points, n_train)

    # Compression active: measure model error at two levels (k0 and a
    # finer k1), isolate model-only error via the measured floor, and fit
    # the joint surface m(n,k)^2 = a n^-b k^c_k.
    k0 = compression.k
    t = compression.recon_curve[-1][0] if compression.recon_curve else k0
    k1 = min(t, max(k0 + 1, int(round(k0 * 2))))

    pts0 = _sweep_one_level(
        make_compressed_factory(k0), X, Y, Xval, Yval, sizes, metric,
        repeats, rng, deadline,
    )
    c0 = compression.recon_at(k0)
    # Fit the power law to model-only error (floor stripped in quadrature),
    # so e_inf/a/b describe the data-dependent part, not the fixed floor.
    model_pts = [
        CurvePoint(n=n, err_mean=m, err_lo=m, err_hi=m, n_repeats=1)
        for n, m in _model_errors(pts0, c0)
    ]
    curve = _classify_and_fit(model_factory, metric, model_pts, n_train)
    curve.points = pts0  # report the observed (total) errors, not stripped
    curve.compression_k = k0
    curve.compression_recon = c0
    curve.recon_curve = list(compression.recon_curve or [])
    curve.n_output = t

    if k1 != k0 and (deadline is None or time.perf_counter() < deadline):
        pts1 = _sweep_one_level(
            make_compressed_factory(k1), X, Y, Xval, Yval, sizes, metric,
            repeats, rng, deadline,
        )
        c1 = compression.recon_at(k1)
        curve.c_k = _fit_k_exponent(pts0, c0, k0, pts1, c1, k1)

    return curve


def _fit_k_exponent(pts0, c0, k0, pts1, c1, k1) -> float | None:
    """Estimate c_k in m(n,k)^2 ∝ k^c_k from model errors at two levels.

    At matched training sizes, (m1/m0)^2 = (k1/k0)^c_k, so
    c_k = mean over sizes of 2*log(m1/m0) / log(k1/k0).
    """
    m0 = dict(_model_errors(pts0, c0))
    m1 = dict(_model_errors(pts1, c1))
    shared = sorted(set(m0) & set(m1))
    ratios = []
    for n in shared:
        if m0[n] > 1e-12 and m1[n] > 1e-12:
            ratios.append(2.0 * np.log(m1[n] / m0[n]) / np.log(k1 / k0))
    if not ratios:
        return None
    # model error should not *decrease* with more coefficients; clamp >= 0
    return float(max(0.0, np.median(ratios)))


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
    *,
    alpha: float = 0.5,
) -> list[TargetForecast]:
    """Classify each target against a candidate's (compression-aware) curve.

    ``current_error`` is the candidate's measured held-out error at the
    full training size. When compression is active, the forecast is tiered:

    1. already meets target -> measured;
    2. compression floor is under budget (c(k) <= alpha*target) -> forecast
       samples at the current level;
    3. compression is binding (c(k) > alpha*target) -> find a finer level
       k' with c(k') <= alpha*target and forecast the *joint* (keep k'
       coeffs AND n' samples), using the measured k-dependence of the
       model error.
    """
    out: list[TargetForecast] = []
    n_full = curve.n_train_full
    for t in targets:
        out.append(
            _forecast_one(curve, current_error, t, n_full, alpha)
        )
    return out


def _mk(curve, t, evidence, **kw):
    return TargetForecast(
        target=t, metric=curve.metric, candidate=curve.model_name,
        evidence=evidence, **kw,
    )


def _band(n_star, n_full):
    lo = max(0, int(np.ceil(n_star * 0.7)) - n_full)
    hi = max(lo, int(np.ceil(n_star * 1.3)) - n_full)
    return lo, hi


def _forecast_one(curve, current_error, t, n_full, alpha) -> TargetForecast:
    if current_error <= t:
        return _mk(
            curve, t, "measured", additional_samples_lo=0,
            additional_samples_hi=0,
            note="already meets target on held-out data",
        )
    if not curve.fitted:
        return _mk(curve, t, "unsupported",
                   note=curve.reason or "no learning-curve fit")

    compressed = curve.compression_recon is not None
    k0 = curve.compression_k

    # Tier 3 trigger: compression floor at the operating level is binding.
    if compressed and curve.compression_recon > alpha * t:
        return _forecast_joint(curve, t, n_full, alpha, k0)

    # Tiers 1-2: forecast samples at the operating level (k0).
    n_star = curve.samples_for(t, k=k0 if compressed else None)
    if n_star is None:
        floor = curve.e_inf if not compressed else max(
            curve.e_inf, curve.compression_recon
        )
        return _mk(curve, t, "unsupported",
                   note=(f"target below forecast floor ~{floor:.3g}; "
                         "unreachable by more data at this compression"))
    if n_star > n_full * MAX_EXTRAPOLATION_FACTOR:
        return _mk(curve, t, "unsupported",
                   note=(f"forecast needs ~{n_star:.0f} samples, beyond "
                         f"{MAX_EXTRAPOLATION_FACTOR:g}x the {n_full} "
                         "available (extrapolation too far)"))
    # The fit predicts the target is reachable at n* <= the data we already
    # have -- yet the measured held-out error (checked first, above) did
    # NOT meet the target. That is the fitted curve contradicting the
    # measurement near the current sample floor, exactly where a power law
    # is least reliable. Trust the measurement: report that we cannot
    # support the target, never a confident "0 more samples".
    if n_star <= n_full:
        return _mk(curve, t, "unsupported",
                   note=(f"fit is over-optimistic near the current sample "
                         f"floor (predicts n*~{n_star:.0f} <= {n_full} "
                         "available, but the measured error has not met the "
                         "target); treat as not yet achievable"))
    lo, hi = _band(n_star, n_full)
    return _mk(curve, t, "forecast", additional_samples_lo=lo,
               additional_samples_hi=hi,
               note=f"power-law forecast (n*~{n_star:.0f})")


def _forecast_joint(curve, t, n_full, alpha, k0) -> TargetForecast:
    """Tier 3: compression is binding. Find a finer level k' whose floor is
    under budget, then forecast the samples needed at k'."""
    # Finest level we can reach is the full output; find k' with
    # c(k') <= alpha*t using the measured reconstruction curve.
    kp = None
    for k, c in sorted(curve.recon_curve or []):
        if c <= alpha * t:
            kp = k
            break
    if kp is None:
        return _mk(curve, t, "unsupported",
                   note=(f"even keeping all coefficients, compression floor "
                         f"stays above alpha*target={alpha*t:.3g}; the "
                         "output cannot be represented that accurately"))
    n_star = curve.samples_for(t, k=kp)
    if n_star is None:
        return _mk(curve, t, "unsupported",
                   note=(f"at the required compression (keep {kp} coeffs) the "
                         "model's own floor still exceeds the target; more "
                         "data will not help"))
    if n_star > n_full * MAX_EXTRAPOLATION_FACTOR:
        return _mk(curve, t, "unsupported",
                   note=(f"needs keep {kp} coeffs AND ~{n_star:.0f} samples, "
                         f"beyond {MAX_EXTRAPOLATION_FACTOR:g}x the {n_full} "
                         "available"))
    lo, hi = _band(n_star, n_full)
    k_note = (
        "model-error k-scaling measured at two levels"
        if curve.c_k is not None
        else "model-error assumed k-independent"
    )
    return _mk(curve, t, "forecast", additional_samples_lo=lo,
               additional_samples_hi=hi,
               note=(f"joint forecast: keep {kp} coeffs (was {k0}) AND "
                     f"~{n_star:.0f} samples total; {k_note}"))
