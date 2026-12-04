"""Preparation report and candidate records.

``prepare`` (in ``decorator.py``) builds one of these. It is an
inspectable, read-only summary: it does not activate or retrain anything.
``report.accepted(...)`` answers "does the best candidate meet this
acceptance policy?" against the already-measured held-out metrics.

Scope: observed-only data, the three-model portfolio, held-out
validation, timings, acceptance inspection, and a measured break-even
forecast per candidate (see ``breakeven.py``). Across-domain validation
and learning-curve forecasts are later iterations; fields that will carry
them are deliberately absent so the report does not imply evidence it
does not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .breakeven import BreakEven
from .validation import Metrics

__all__ = ["CandidateResult", "PreparationReport"]


@dataclass
class CandidateResult:
    model_id: str
    """Stable id for this candidate within its preparation run; the handle
    ``activate`` takes to select a prepared model without refitting."""
    model_name: str
    metrics: Metrics | None
    fit_time_s: float
    predict_time_s: float
    n_train: int
    n_validation: int
    error: str | None = None
    """Set when this candidate failed to fit/predict; metrics is then None."""
    model: Any = field(default=None, repr=False)
    """The fitted model object (in-memory; serialized by the registry in a
    later iteration). None for a failed candidate."""
    train_X: Any = field(default=None, repr=False)
    """The training feature matrix this candidate was fit on, kept so the
    eligibility region can be rebuilt at activation."""
    output_shape: tuple[int, ...] = ()
    """Shape of one exact output, to reshape flat predictions back."""
    output_scalar: bool = False
    """Whether the exact output was a scalar (predict returns a float)."""
    break_even: BreakEven | None = None
    """Measured/forecast break-even against exact+memoization (None for a
    failed candidate, or when exact cost was not measured)."""

    @property
    def ok(self) -> bool:
        return self.error is None and self.metrics is not None


@dataclass
class PreparationReport:
    identity: str
    data_source: str
    n_observations: int
    n_train: int
    n_validation: int
    candidates: list[CandidateResult]
    insufficient: bool = False
    message: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    # -- selection --------------------------------------------------------

    def ranked(self, metric: str = "rmse") -> list[CandidateResult]:
        """Successful candidates ordered best-first by a held-out metric.

        ``metric`` is one of ``"rmse"``, ``"nrmse"``, or ``"max_error"``
        (all lower-is-better).
        """
        if metric not in ("rmse", "nrmse", "max_error"):
            raise ValueError(
                "metric must be 'rmse', 'nrmse', or 'max_error'"
            )
        ok = [c for c in self.candidates if c.ok]
        return sorted(ok, key=lambda c: getattr(c.metrics, metric))

    def best(self, metric: str = "rmse") -> CandidateResult | None:
        ranked = self.ranked(metric)
        return ranked[0] if ranked else None

    def candidate(self, model_id: str) -> CandidateResult | None:
        """Look up a candidate by its ``model_id`` (None if not found)."""
        for c in self.candidates:
            if c.model_id == model_id:
                return c
        return None

    # -- acceptance inspection -------------------------------------------

    def accepted(
        self,
        *,
        metric: str = "rmse",
        threshold: float,
        max_error: float | None = None,
        max_exceedance: float | None = None,
        exceedance_threshold: float | None = None,
        min_validation: int = 1,
    ) -> bool:
        """Does the best candidate meet this acceptance policy?

        Inspects already-measured held-out metrics only; it never fits,
        retrains, or activates. Returns ``False`` (not an error) when the
        evidence is insufficient or no candidate succeeded.

        * ``metric`` + ``threshold``: the primary held-out metric
          (``"rmse"``, ``"nrmse"``, or ``"max_error"``) must be
          ``<= threshold``.
        * ``max_error``: if given, held-out max error must be ``<=`` it.
        * ``max_exceedance`` + ``exceedance_threshold``: if both given,
          the fraction of held-out errors above ``exceedance_threshold``
          must be ``<= max_exceedance``.
        * ``min_validation``: require at least this many held-out samples.
        """
        if self.insufficient:
            return False
        best = self.best(metric)
        if best is None or best.metrics is None:
            return False
        m = best.metrics
        if m.n < min_validation:
            return False
        if getattr(m, metric) > threshold:
            return False
        if max_error is not None and m.max_error > max_error:
            return False
        if max_exceedance is not None and exceedance_threshold is not None:
            if m.exceedance(exceedance_threshold) > max_exceedance:
                return False
        return True

    # -- display ----------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"Preparation report [{self.identity}] "
            f"(data_source={self.data_source})",
            f"  observations={self.n_observations} "
            f"train={self.n_train} validation={self.n_validation}",
        ]
        if self.insufficient:
            lines.append(f"  INSUFFICIENT: {self.message}")
            return "\n".join(lines)
        for c in self.candidates:
            if c.ok and c.metrics is not None:
                m = c.metrics
                lines.append(
                    f"  {c.model_name:<14} [{c.model_id}] rmse={m.rmse:.4g} "
                    f"nrmse={m.nrmse:.4g} max_err={m.max_error:.4g} "
                    f"fit={c.fit_time_s:.3g}s predict={c.predict_time_s:.3g}s"
                )
                if c.break_even is not None:
                    lines.append(c.break_even.summary())
            else:
                lines.append(f"  {c.model_name:<14} FAILED: {c.error}")
        return "\n".join(lines)

    def break_even_summary(self, metric: str = "rmse") -> str:
        """Break-even detail for the best candidate (by ``metric``)."""
        best = self.best(metric)
        if best is None:
            return "no successful candidate to report break-even for"
        if best.break_even is None:
            return (
                f"{best.model_name} [{best.model_id}]: break-even "
                "unavailable (exact cost was not measured)"
            )
        return (
            f"{best.model_name} [{best.model_id}]:\n"
            + best.break_even.summary()
        )
