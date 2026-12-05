"""One-shot diagnosis: should this function be approximated, and how?

``diagnose_surrogates`` orchestrates the pieces already built -- optional
active sampling, portfolio preparation, held-out validation, break-even --
into a single empirical verdict and a measured configuration suggestion.
It is the automation-layer entry point that turns measurements into a
decision, including the design brief's required ability to *recommend
against* a surrogate when one would not pay off.

It produces three things (the brief's "report, reusable model artifact,
and suggested decorator configuration"):

* a **verdict** -- use a surrogate, or prefer memoization, or prefer exact
  execution;
* a **model_id** for the chosen surrogate (already persisted by
  ``prepare``), so acting on the verdict is just ``fn.activate(model_id)``;
* a **SuggestedConfig** -- measured operational settings (cache size,
  observation budget, model choice) that can be applied to the live
  function in place via ``fn.apply_config(...)``, rather than a string to
  paste by hand. A source snippet is offered too, but only as a secondary
  convenience for writing a fresh decorator in a new deployment.

Recommendations come from measured behavior, not source inspection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from .domain import Box
from .report import PreparationReport

if TYPE_CHECKING:
    from .decorator import SurrogateFunction

__all__ = ["Verdict", "SuggestedConfig", "Diagnosis", "diagnose_surrogates"]


class Verdict(str, Enum):
    USE_SURROGATE = "use_surrogate"
    """A prepared surrogate meets the acceptance policy and pays off."""
    USE_MEMOIZATION = "use_memoization"
    """No surrogate pays off, but repeated calls make memoization worth
    keeping."""
    USE_EXACT = "use_exact"
    """Neither a surrogate nor memoization helps materially; just run the
    exact function."""


@dataclass
class SuggestedConfig:
    """Measured operational settings for the wrapper going forward.

    These are *operational* knobs (they do not change artifact identity),
    so ``SurrogateFunction.apply_config`` can set them on a live function
    without orphaning persisted models.
    """

    max_entries: int | None = None
    """Suggested exact-cache size, from the observed working set."""
    max_samples: int | None = None
    """Suggested observation budget, from where accuracy plateaus."""
    model: str | None = None
    """Suggested model choice to pin (the bake-off winner), or None to
    keep trying the full portfolio."""
    rationale: list[str] = field(default_factory=list)
    """Human-readable reasons for each suggestion."""

    def source_snippet(self, version: str = "v1") -> str:
        """A ``@surrogate(...)`` snippet for a fresh deployment.

        Secondary convenience only: for applying measured settings to an
        already-wrapped function, prefer ``fn.apply_config(cfg)``. This
        snippet is for writing the decorator from scratch in new code.
        """
        parts = [f'version="{version}"']
        if self.max_entries is not None:
            parts.append(f"memoize=MemoizationPolicy(max_entries={self.max_entries})")
        if self.max_samples is not None:
            parts.append(
                f"observe=ObservationPolicy(max_samples={self.max_samples})"
            )
        if self.model is not None:
            parts.append(f'model="{self.model}"')
        return "@surrogate(\n    " + ",\n    ".join(parts) + ",\n)"


@dataclass
class Diagnosis:
    verdict: Verdict
    report: PreparationReport
    model_id: str | None
    """The chosen surrogate's id (for ``activate``), set only when the
    verdict is USE_SURROGATE."""
    suggested_config: SuggestedConfig
    reason: str
    """One-line explanation of the verdict."""

    def summary(self) -> str:
        lines = [
            f"Diagnosis: {self.verdict.value}",
            f"  {self.reason}",
        ]
        if self.model_id:
            lines.append(f"  model_id: {self.model_id}")
        if self.suggested_config.rationale:
            lines.append("  suggested config:")
            for r in self.suggested_config.rationale:
                lines.append(f"    - {r}")
        return "\n".join(lines)


def diagnose_surrogates(
    fn: "SurrogateFunction",
    *,
    context: dict[str, Any] | None = None,
    domain: Box | None = None,
    max_new_exact_calls: int = 0,
    models: list[Any] | None = None,
    acceptance: dict[str, Any] | None = None,
    learning_curve: bool = False,
    wall_time_budget_s: float | None = None,
    seed: int | None = 0,
) -> Diagnosis:
    """Benchmark a wrapped function and return a verdict + suggestions.

    Runs ``fn.prepare`` (sampling when a ``domain`` and budget are given),
    reads the break-even on the best accepted candidate, and decides:

    * **USE_SURROGATE** -- a candidate meets ``acceptance`` and pays off
      (break-even is finite in the best case);
    * **USE_MEMOIZATION** -- no surrogate pays off, but the observed
      repeat rate makes memoization worthwhile;
    * **USE_EXACT** -- neither helps; run the exact function.

    ``acceptance`` is forwarded to ``report.accepted(...)``; it defaults
    to a normalized-RMSE threshold of 5%. ``learning_curve=True`` runs the
    cost-to-target sweep so the suggested config can right-size the
    observation budget from where accuracy plateaus.
    """
    acceptance = acceptance or {"metric": "nrmse", "threshold": 0.05}
    data_source = "observed"
    if domain is not None and max_new_exact_calls > 0:
        data_source = "observed+sampled"

    # Forward the acceptance threshold as the output-compression target, so
    # compression never consumes more than its share of the error budget
    # the user actually cares about.
    acc = acceptance or {"metric": "nrmse", "threshold": 0.05}
    err_target = (
        acc.get("threshold") if acc.get("metric", "nrmse") == "nrmse" else None
    )

    report = fn.prepare(
        context=context,
        data_source=data_source,
        domain=domain,
        max_new_exact_calls=max_new_exact_calls,
        models=models,
        learning_curve=learning_curve,
        wall_time_budget_s=wall_time_budget_s,
        error_target=err_target,
        seed=seed,
    )

    if report.insufficient:
        return Diagnosis(
            verdict=Verdict.USE_EXACT,
            report=report,
            model_id=None,
            suggested_config=_suggest_config(fn, report, chosen=None),
            reason=report.message or "insufficient data to prepare a surrogate",
        )

    metric = acceptance.get("metric", "nrmse")
    accepted = report.accepted(**acceptance)
    best = report.best(metric=metric)
    repeat_rate = (
        fn.stats.cache_hits / fn.stats.calls if fn.stats.calls else 0.0
    )

    # Does the accepted best candidate actually pay off vs. memoization?
    pays_off = (
        best is not None
        and best.break_even is not None
        and best.break_even.pays_off_best_case
    )

    if accepted and pays_off:
        verdict = Verdict.USE_SURROGATE
        model_id = best.model_id
        be = best.break_even
        reason = (
            f"{best.model_name} meets the target "
            f"({metric}={getattr(best.metrics, metric):.3g}) and pays off "
            f"after ~{be.breakeven_calls_best:.0f} calls (best case)"
        )
    elif repeat_rate > 0.0:
        verdict = Verdict.USE_MEMOIZATION
        model_id = None
        why = "did not meet the target" if not accepted else "does not pay off"
        reason = (
            f"no surrogate recommended (best candidate {why}); observed "
            f"repeat rate {repeat_rate:.0%} makes memoization worthwhile"
        )
    else:
        verdict = Verdict.USE_EXACT
        model_id = None
        why = "did not meet the target" if not accepted else "does not pay off"
        reason = (
            f"no surrogate recommended (best candidate {why}) and repeats "
            "are rare, so memoization adds little; prefer exact execution"
        )

    chosen = best if verdict is Verdict.USE_SURROGATE else None
    return Diagnosis(
        verdict=verdict,
        report=report,
        model_id=model_id,
        suggested_config=_suggest_config(fn, report, chosen=chosen),
        reason=reason,
    )


def _suggest_config(fn, report, *, chosen) -> SuggestedConfig:
    """Derive operational settings from the measured run."""
    rationale: list[str] = []

    # Cache size: cover the distinct inputs actually seen, with headroom,
    # but never below a small floor or above the configured maximum.
    distinct = _distinct_seen(fn)
    max_entries = None
    if distinct is not None:
        suggested = max(16, int(distinct * 1.25))
        if suggested != fn.cache_info()["max_entries"]:
            max_entries = suggested
            rationale.append(
                f"cache max_entries -> {suggested} (seen ~{distinct} distinct "
                "inputs; sized with 25% headroom)"
            )

    # Observation budget: if accuracy has plateaued on the learning curve,
    # suggest not hoarding far more samples than needed.
    max_samples = None
    if chosen is not None and chosen.learning_curve is not None:
        lc = chosen.learning_curve
        if lc.fitted and lc.points:
            plateau_n = lc.points[-1].n
            suggested = max(plateau_n * 2, 64)
            current = fn.observation_info()["max_samples"]
            if suggested < current:
                max_samples = suggested
                rationale.append(
                    f"observation max_samples -> {suggested} (accuracy "
                    f"plateaus near {plateau_n} samples)"
                )

    # Model: pin the winner so future prepares skip the full bake-off.
    model = None
    if chosen is not None:
        model = chosen.model_name
        rationale.append(f'model -> "{model}" (bake-off winner)')

    return SuggestedConfig(
        max_entries=max_entries,
        max_samples=max_samples,
        model=model,
        rationale=rationale,
    )


def _distinct_seen(fn) -> int | None:
    """Best available estimate of distinct inputs seen.

    Uses the retained observation count as a lower bound on distinct
    inputs (each retained observation is a distinct call key). None when
    there are no observations.
    """
    retained = fn.observation_info()["retained"]
    return retained or None
