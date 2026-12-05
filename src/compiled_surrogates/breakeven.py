"""Break-even against the exact-with-memoization baseline (MVP item 6).

After paying to prepare a surrogate, how many future calls does it take
before total time beats exact execution *with memoization*? That is the
break-even. It depends on quantities we have measured:

* ``c_exact``   -- mean cost of one exact evaluation (s).
* ``c_pred``    -- mean cost of one surrogate prediction (s).
* ``prep_cost`` -- time already spent fitting this candidate (s).
* ``r``         -- observed repeat rate, ``cache_hits / calls``. Under
  memoization only the first occurrence of a distinct input costs
  ``c_exact``; repeats are cache hits, so the expected per-call baseline
  cost is ``(1 - r) * c_exact``. Using the whole-history repeat rate is
  the conservative choice.
* ``p_ood``     -- fraction of calls that fall outside the surrogate's
  eligibility region. Those are served exactly anyway, so the surrogate's
  real expected per-call cost is ``c_pred + p_ood * c_exact`` (the failed
  eligibility check still costs ``c_pred``). Ignoring OOD makes the
  forecast optimistic, so it is a first-class term here.

Per-call costs::

    baseline(r)          = (1 - r) * c_exact
    surrogate(p_ood)     = c_pred + p_ood * c_exact

Break-even call count::

    n* = prep_cost / (baseline - surrogate)      if baseline > surrogate
       = "does not pay off"                        otherwise

Because future drift cannot be measured, the break-even is reported as a
**range** over two OOD assumptions rather than a single over-confident
number:

* ``p_ood = 0``              -- best case, all future calls in-region.
* ``p_ood = p_ood_hist``     -- the measured historical OOD rate on
  held-out observations (the realistic, more conservative case).

Evidence labels follow the brief: the measured costs and rates are
``measured``; projecting them onto future calls is ``forecast``; the
future OOD rate specifically is the weakest forecast, and when there are
too few held-out observations to estimate it, it is ``unsupported``
("insufficient evidence").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["BreakEven", "compute_break_even", "MIN_OOD_SAMPLES"]

MIN_OOD_SAMPLES = 5
"""Below this many held-out observations, the historical OOD rate is
reported as unsupported rather than as a number."""


@dataclass
class BreakEven:
    # measured inputs
    c_exact: float
    c_pred: float
    prep_cost_s: float
    repeat_rate: float
    p_ood_hist: float | None
    """Measured historical OOD rate, or None when there is insufficient
    evidence (fewer than MIN_OOD_SAMPLES held-out observations)."""
    n_ood_eval: int
    """How many held-out observations the OOD rate was measured on."""

    # derived (forecast)
    baseline_per_call_s: float
    surrogate_best_per_call_s: float
    """Surrogate per-call cost at p_ood = 0."""
    surrogate_real_per_call_s: float | None
    """Surrogate per-call cost at the historical p_ood (None if OOD
    unsupported)."""
    breakeven_calls_best: float | None
    """Break-even call count in the best case (None = never pays off)."""
    breakeven_calls_real: float | None
    """Break-even call count at historical p_ood (None = never pays off,
    or OOD unsupported -- see ``ood_supported``)."""
    ood_supported: bool

    @property
    def pays_off_best_case(self) -> bool:
        return self.breakeven_calls_best is not None

    def for_prep(self, prep_cost_s: float) -> "BreakEven":
        """Break-even amortizing a specified (not-yet-spent) prep cost.

        Used by the cost-to-target forecast: reaching a tighter target
        needs a *second* preparation step (gather more samples, refit),
        and break-even should amortize only that incremental, not-yet-spent
        prep -- not the sunk prep of the current model. Per-call costs are
        unchanged (training size barely affects prediction cost).
        """
        return compute_break_even(
            c_exact=self.c_exact,
            c_pred=self.c_pred,
            prep_cost_s=max(0.0, prep_cost_s),
            repeat_rate=self.repeat_rate,
            p_ood_hist=self.p_ood_hist,
            n_ood_eval=self.n_ood_eval,
        )

    def forward_verdict(self) -> str:
        """Use-it-or-not verdict when the model is already built.

        Once a model exists, its preparation is a sunk cost and should not
        influence the go-forward decision: use the surrogate iff it is
        cheaper per call than exact execution. Reports ``immediate`` (worth
        using now) or ``not worth using`` (slower per call than exact, so
        it never helps regardless of prep). No call count -- with prep
        sunk, there is nothing left to amortize.
        """
        margin = self.baseline_per_call_s - self.surrogate_best_per_call_s
        return "immediate" if margin > 0.0 else "not worth using"

    def breakeven_phrase(self) -> str:
        """Compact break-even cell, leading with the conservative figure.

        Reads as "future surrogate-served calls, after activation, to
        repay preparation vs. exact+memoization":

        * "never"                 -- does not pay off even best-case;
        * "immediate"             -- repays almost at once (<= 1 call);
        * "~53-56 calls"          -- best and measured-OOD ends differ;
        * "~53 calls"             -- ends equal, or OOD rate unsupported;
        * "never (best case ~53)" -- pays off best-case but NOT at the
          measured out-of-distribution rate (the conservative answer is
          that it does not, with the best case shown for context).
        """
        if not self.pays_off_best_case:
            return "never"
        best = self.breakeven_calls_best
        real = self.breakeven_calls_real

        if self.ood_supported and real is None:
            return "immediate" if best <= 1 else f"never (best case ~{best:.0f})"
        if (
            self.ood_supported
            and real is not None
            and round(real) != round(best)
        ):
            lo, hi = sorted((best, real))
            return "immediate" if hi <= 1 else f"~{lo:.0f}-{hi:.0f} calls"
        return "immediate" if best <= 1 else f"~{best:.0f} calls"

    @property
    def recommendation(self) -> str:
        """Plain recommendation about whether the surrogate pays off."""
        if not self.pays_off_best_case:
            return (
                "surrogate does not pay off even in the best case; prefer "
                "exact execution with memoization"
            )
        if self.ood_supported and self.breakeven_calls_real is None:
            return (
                "surrogate pays off only if future calls stay in-region; "
                "at the measured out-of-distribution rate it does not pay "
                "off -- prefer memoization unless drift is expected to drop"
            )
        if self.ood_supported:
            return (
                f"surrogate pays off after ~{self.breakeven_calls_best:.0f}"
                f"-{self.breakeven_calls_real:.0f} future calls (best case "
                "to measured-OOD case)"
            )
        return (
            f"surrogate pays off after ~{self.breakeven_calls_best:.0f} "
            "future calls in the best case; out-of-distribution rate is "
            "unsupported (too few held-out samples) so the realistic case "
            "cannot be forecast"
        )

    def summary(self) -> str:
        def fmt_calls(n: float | None) -> str:
            return "never" if n is None else f"{n:.0f}"

        lines = [
            "  break-even vs. exact+memoization:",
            f"    measured: c_exact={self.c_exact:.3g}s "
            f"c_pred={self.c_pred:.3g}s prep={self.prep_cost_s:.3g}s "
            f"repeat_rate={self.repeat_rate:.3g}",
            f"    baseline/call={self.baseline_per_call_s:.3g}s",
            f"    forecast best-case (p_ood=0): "
            f"surrogate/call={self.surrogate_best_per_call_s:.3g}s "
            f"break-even={fmt_calls(self.breakeven_calls_best)} calls",
        ]
        if self.ood_supported:
            lines.append(
                f"    forecast measured-OOD (p_ood={self.p_ood_hist:.3g}, "
                f"n={self.n_ood_eval}): "
                f"surrogate/call={self.surrogate_real_per_call_s:.3g}s "
                f"break-even={fmt_calls(self.breakeven_calls_real)} calls"
            )
        else:
            lines.append(
                f"    forecast measured-OOD: unsupported (only "
                f"{self.n_ood_eval} held-out samples; need "
                f"{MIN_OOD_SAMPLES})"
            )
        lines.append(f"    -> {self.recommendation}")
        return "\n".join(lines)


def _breakeven_calls(
    prep_cost: float, baseline: float, surrogate: float
) -> float | None:
    """Future calls to amortize prep, or None if the surrogate is not
    cheaper per call (and so never pays off)."""
    margin = baseline - surrogate
    if margin <= 0.0 or not math.isfinite(margin):
        return None
    return prep_cost / margin


def compute_break_even(
    *,
    c_exact: float,
    c_pred: float,
    prep_cost_s: float,
    repeat_rate: float,
    p_ood_hist: float | None,
    n_ood_eval: int,
) -> BreakEven:
    baseline = (1.0 - repeat_rate) * c_exact
    surrogate_best = c_pred  # p_ood = 0
    be_best = _breakeven_calls(prep_cost_s, baseline, surrogate_best)

    ood_supported = p_ood_hist is not None and n_ood_eval >= MIN_OOD_SAMPLES
    if ood_supported:
        surrogate_real = c_pred + p_ood_hist * c_exact
        be_real = _breakeven_calls(prep_cost_s, baseline, surrogate_real)
    else:
        surrogate_real = None
        be_real = None

    return BreakEven(
        c_exact=c_exact,
        c_pred=c_pred,
        prep_cost_s=prep_cost_s,
        repeat_rate=repeat_rate,
        p_ood_hist=p_ood_hist,
        n_ood_eval=n_ood_eval,
        baseline_per_call_s=baseline,
        surrogate_best_per_call_s=surrogate_best,
        surrogate_real_per_call_s=surrogate_real,
        breakeven_calls_best=be_best,
        breakeven_calls_real=be_real,
        ood_supported=ood_supported,
    )
