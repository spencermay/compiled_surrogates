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
from .learning_curve import LearningCurve, TargetForecast, forecast_targets
from .validation import Metrics

__all__ = ["CandidateResult", "PreparationReport"]

# Default forecast targets: normalized RMSE at 5%, 2%, 1%.
DEFAULT_FORECAST_TARGETS = (0.05, 0.02, 0.01)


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
    learning_curve: LearningCurve | None = None
    """Per-size validation errors and (when the trend supports it) a
    fitted power law, for cost-to-target forecasts. None when the
    learning-curve sweep was not requested."""
    domain_spec: dict[str, list[tuple[float, float]]] | None = None
    """The declared Box per-component bounds this candidate was prepared
    with, if any (each name -> list of (low, high), length 1 for scalars).
    When present, activation uses a box eligibility region instead of the
    implicit union-of-balls region."""
    domain_vectors: tuple[str, ...] = ()
    """Names in ``domain_spec`` declared as vectors."""
    cv_std: float | None = None
    """Std of per-fold error when selected by cross-validation; None for a
    single-split evaluation. Feeds statistical tie-breaking in ``best``."""
    cv_folds: int | None = None
    """Number of CV folds completed (None for a single split)."""

    @property
    def ok(self) -> bool:
        return self.error is None and self.metrics is not None

    @property
    def total_cost_s(self) -> float:
        """Fit + inference cost, the tie-breaker among statistically
        indistinguishable candidates (cheaper wins)."""
        return self.fit_time_s + self.predict_time_s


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
    validation_distribution: str = "observed usage"
    """Which distribution the held-out errors were measured on. Always
    "observed usage" until a declared input domain exists (that arrives
    with active sampling); the "declared input domain" case is not yet
    evaluated, and the report says so rather than conflating the two."""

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
        """Best candidate, with statistical tie-breaking toward lower cost.

        The lowest-mean-error candidate is the anchor. Any candidate whose
        error is within the anchor's cross-validation std of the anchor is
        statistically indistinguishable from it; among that set the one
        with the lowest total cost (fit + inference) wins, per the design
        brief's "select using validation quality, preparation cost,
        inference cost -- not accuracy alone." Without CV std (single
        split), this reduces to lowest mean error.
        """
        ranked = self.ranked(metric)
        if not ranked:
            return None
        anchor = ranked[0]
        tol = anchor.cv_std or 0.0
        if tol <= 0.0:
            return anchor
        anchor_err = getattr(anchor.metrics, metric)
        tied = [
            c
            for c in ranked
            if getattr(c.metrics, metric) <= anchor_err + tol
        ]
        return min(tied, key=lambda c: c.total_cost_s)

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

    def summary(
        self, detail: str = "compact", target: float = 0.05
    ) -> str:
        """Render the report as text.

        ``detail="compact"`` (default) prints a one-row-per-candidate
        table — the common case for a notebook or a review prompt.
        ``detail="full"`` adds the per-candidate break-even breakdown
        (measured costs, best-case and OOD forecasts) under each row.

        ``target`` is the error bar (nrmse) used for the ``target?``
        column and to decide whether a candidate's break-even is shown;
        it has no effect in ``detail="full"``, which always prints the
        raw break-even block.
        """
        if detail not in ("compact", "full"):
            raise ValueError("detail must be 'compact' or 'full'")
        header = [
            f"Preparation report [{self.identity}] "
            f"(data_source={self.data_source})",
            f"  observations={self.n_observations} "
            f"train={self.n_train} validation={self.n_validation}",
        ]
        if self.insufficient:
            header.append(f"  INSUFFICIENT: {self.message}")
            return "\n".join(header)

        if detail == "full":
            lines = header
            for c in self.candidates:
                if c.ok and c.metrics is not None:
                    m = c.metrics
                    lines.append(
                        f"  {c.model_name:<14} [{c.model_id}] "
                        f"rmse={m.rmse:.4g} nrmse={m.nrmse:.4g} "
                        f"max_err={m.max_error:.4g} fit={c.fit_time_s:.3g}s "
                        f"predict={c.predict_time_s:.3g}s"
                    )
                    if c.break_even is not None:
                        lines.append(c.break_even.summary())
                else:
                    lines.append(f"  {c.model_name:<14} FAILED: {c.error}")
            for s in self.meta.get("skipped_models", []):
                lines.append(f"  {s['name']:<14} SKIPPED: {s['reason']}")
            if any(c.learning_curve is not None for c in self.candidates):
                lines.append("")
                lines.append(self.forecast_summary())
            return "\n".join(lines)

        return "\n".join(header + self._candidate_table(target))

    def _candidate_table(self, target: float) -> list[str]:
        """Compact one-row-per-candidate table (best first by nrmse).

        Shared by ``summary(detail="compact")`` and the review prompt so
        the two never drift. A ``target?`` column marks whether each
        candidate meets the error bar; break-even is shown only for
        candidates that meet it (an un-meetable model cannot be activated
        as-is, so amortizing its prep is not a meaningful number here).
        """
        ranked = self.ranked(metric="nrmse")
        # Widen the name column to fit compressed-model names like
        # "gaussian_process+pca" (20 chars); +2 guarantees a gap so a long
        # name never collides with the next column.
        name_w = max(
            [22]
            + [len(c.model_name) + 2 for c in self.candidates if c.model_name]
        )
        lines = [
            f"  {'model':<{name_w}}{'nrmse':<10}{'max_err':<10}{'fit':<9}"
            f"{'predict':<10}{'target?':<9}{'break-even'}"
        ]
        for c in ranked:
            m = c.metrics
            meets = m.nrmse <= target
            flag = "yes" if meets else "no"
            if not meets:
                be = "—"
            elif c.break_even is None:
                be = "n/a"
            else:
                be = c.break_even.forward_verdict()
            lines.append(
                f"  {c.model_name:<{name_w}}{m.nrmse:<10.4g}"
                f"{m.max_error:<10.4g}{c.fit_time_s:<9.3g}"
                f"{c.predict_time_s:<10.3g}{flag:<9}{be}"
            )
        for c in self.candidates:
            if not c.ok:
                lines.append(f"  {c.model_name:<{name_w}}FAILED: {c.error}")
        for s in self.meta.get("skipped_models", []):
            lines.append(f"  {s['name']:<{name_w}}SKIPPED: {s['reason']}")
        lines.append(
            f"  target? = meets nrmse<={target:g}; break-even = future "
            "calls to repay prep vs. exact+memoization"
        )
        if any(c.learning_curve is not None for c in self.candidates):
            lines.append("")
            lines.append(self.forecast_summary())
        return lines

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

    # -- cost-to-target forecast -----------------------------------------

    def forecast_table(
        self,
        targets: tuple[float, ...] = DEFAULT_FORECAST_TARGETS,
        metric: str = "nrmse",
    ) -> list[TargetForecast]:
        """Best (fewest additional samples) forecast per error target.

        For each target, considers every candidate with a learning curve,
        classifies it (measured / forecast / unsupported), and returns the
        strongest evidence available: a measured hit beats a forecast,
        which beats unsupported; among forecasts, fewer additional samples
        wins. Requires ``prepare(learning_curve=True)``.
        """
        rows: list[TargetForecast] = []
        rank = {"measured": 0, "forecast": 1, "unsupported": 2}
        for t in targets:
            best_row: TargetForecast | None = None
            best_cand: CandidateResult | None = None
            for c in self.candidates:
                if not c.ok or c.learning_curve is None or c.metrics is None:
                    continue
                current = getattr(c.metrics, metric)
                for fc in forecast_targets(c.learning_curve, current, [t]):
                    take = best_row is None
                    if not take:
                        better = rank[fc.evidence] < rank[best_row.evidence]
                        same = fc.evidence == best_row.evidence
                        fewer = (
                            fc.evidence == "forecast"
                            and same
                            and (fc.additional_samples_lo or 0)
                            < (best_row.additional_samples_lo or 0)
                        )
                        take = better or fewer
                    if take:
                        best_row, best_cand = fc, c
            if best_row is None:
                best_row = TargetForecast(
                    target=t,
                    metric=metric,
                    candidate="—",
                    evidence="unsupported",
                    note="no learning curve (run prepare(learning_curve=True))",
                )
            else:
                self._attach_time_tradeoffs(best_row, best_cand)
            rows.append(best_row)
        return rows

    @staticmethod
    def _attach_time_tradeoffs(row: "TargetForecast", cand) -> None:
        """Fill a forecast row's time columns from the chosen candidate.

        Additional preparation time is forecast by scaling the candidate's
        measured fit time by the proportional increase in training size
        (fit cost grows roughly with sample count). Calls-to-amortize is
        the candidate's measured best-case break-even. Both are forecasts;
        a 'measured' row needs no extra samples, so its extra prep is 0.
        """
        be = cand.break_even
        if be is None:
            row.pays_off = None
            row.breakeven_phrase = None
            return

        if row.evidence == "measured":
            # Target already met: the model exists, so its prep is sunk.
            # Break-even ignores sunk cost -> a forward use-it-or-not
            # verdict (immediate if cheaper per call, else not worth using).
            row.additional_prep_time_lo_s = 0.0
            row.additional_prep_time_hi_s = 0.0
            row.pays_off = be.pays_off_best_case
            row.breakeven_phrase = be.forward_verdict()
            return

        if row.evidence != "forecast":
            # Unsupported: no forecastable path to the target, so there is
            # no meaningful break-even or prep estimate to report.
            return

        # Forecast: reaching the target needs a second prep step (more
        # samples, refit). That prep is not yet spent, so break-even
        # amortizes *only* that incremental prep -- the same quantity the
        # add.prep column shows -- not the sunk prep of the current model.
        per_sample = cand.fit_time_s / max(1, cand.n_train)
        add_lo = (row.additional_samples_lo or 0) * per_sample
        add_hi = (row.additional_samples_hi or 0) * per_sample
        row.additional_prep_time_lo_s = add_lo
        row.additional_prep_time_hi_s = add_hi
        be_incremental = be.for_prep(add_hi)
        row.pays_off = be_incremental.pays_off_best_case
        row.breakeven_phrase = be_incremental.breakeven_phrase()

    def forecast_summary(
        self,
        targets: tuple[float, ...] = DEFAULT_FORECAST_TARGETS,
        metric: str = "nrmse",
    ) -> str:
        rows = self.forecast_table(targets, metric)
        lines = [
            f"Estimated additional cost to meet an error target "
            f"(validated on {self.validation_distribution} distribution):",
            f"  {'target':<14}{'candidate':<20}{'add.samples':<14}"
            f"{'add.prep':<12}{'break-even':<20}{'evidence'}",
        ]
        for r in rows:
            tgt = f"{metric}<={r.target:g}"
            if r.evidence == "measured":
                add = "0"
            elif r.evidence == "forecast":
                lo, hi = r.additional_samples_lo, r.additional_samples_hi
                # A zero-width band is one number, not a range (e.g. a
                # tier-3 joint forecast that needs no extra samples at the
                # finer compression level shows "0", not "0-0").
                add = f"{lo}" if lo == hi else f"{lo}-{hi}"
            else:
                add = "unknown"

            if r.additional_prep_time_hi_s is None:
                prep = "-"
            elif r.additional_prep_time_hi_s == 0.0:
                prep = "0s"
            else:
                prep = (
                    f"{r.additional_prep_time_lo_s:.2g}"
                    f"-{r.additional_prep_time_hi_s:.2g}s"
                )

            be = r.breakeven_phrase or "-"

            lines.append(
                f"  {tgt:<14}{r.candidate:<20}{add:<14}{prep:<12}"
                f"{be:<20}{r.evidence}"
            )
        lines.append(
            "  (break-even = future calls after activation to repay "
            "preparation vs. exact+memoization)"
        )
        return "\n".join(lines)
