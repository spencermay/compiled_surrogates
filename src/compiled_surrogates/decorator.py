"""The ``@surrogate`` decorator and the wrapped-function object.

Covers MVP items 1-2 (wrapping, identity, memoization, observation
recording) and item 3 (observed-only preparation with the model
portfolio and held-out validation).

Fixed context vs. varying inputs
--------------------------------
Context parameters are declared by name at decoration time
(``context_params=["data"]``). They are the extra, consistent data the
function needs to run (e.g. a dataset). They are held fixed across a
usage pattern: they fold into the artifact identity and are excluded from
the surrogate's feature matrix. Everything else is a varying input -- the
low-dimensional parameters the surrogate learns over.

Separating them matters for two reasons:

* The exact cache keys on varying inputs only, so repeated calls with the
  same parameters and the same fixed data hit the cache even though the
  (large) data object is passed each time.
* Preparation builds the feature matrix from varying inputs only; the
  high-dimensional context never enters ``X``.

Call routing (MVP item 4) now has all three stages:

1. return an exact memoization hit, else
2. if a surrogate is active and the input is eligible, return its
   prediction (not cached, not recorded as a training label), else
3. evaluate the exact function and record the observation.

Eligibility uses either the active surrogate's implicit region (a union
of balls around the training points) or, when the model was prepared
with a declared ``Box`` domain, an explicit box region (see
``eligibility.py`` and ``domain.py``). Membership is a necessary gate,
not an accuracy guarantee; ineligible inputs fall through to exact
execution.

``prepare`` can gather training data by active sampling: drawing points
from a declared domain and evaluating the exact function there, under a
call/time budget. This supports cold starts (``data_source="sampled"``)
with no prior usage, recording the new evaluations with
``provenance="sampled"``.

Prepared models are persisted to a registry (MVP item 5; see
``registry.py``) so a later process can ``activate`` one by id without
re-running ``prepare``.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from .breakeven import BreakEven, compute_break_even
from .cache import ExactCache
from .domain import Box
from .eligibility import BallRegion, BoxRegion
from .features import feature_row, flatten, input_shapes, stack_rows
from .keys import call_key, identity_digest
from .learning_curve import fit_learning_curve
from .compression import select_compressor
from .cross_val import choose_n_folds, cross_validate_model
from .models import (
    AUTO_COMPRESS_OUTPUTS_DIM,
    CompressedOutputModel,
    build_portfolio,
)
from .observations import Observation, ObservationStore
from .registry import DEFAULT_ROOT, Registry
from .report import CandidateResult, PreparationReport
from .snapshot import snapshot

if TYPE_CHECKING:
    from .diagnose import SuggestedConfig
from .validation import compute_metrics

__all__ = [
    "surrogate",
    "SurrogateFunction",
    "MemoizationPolicy",
    "ObservationPolicy",
    "AutoPolicy",
    "ReviewPolicy",
]


_NO_AUDIT = object()
"""Sentinel: this surrogate-served call was not audited."""


def _candidate_breakeven_cell(cand, target: float) -> str:
    """Break-even cell for the candidate table, gated on the error target.

    A candidate that meets the target shows its break-even (future calls
    after activation to repay prep). A candidate below the target cannot be
    activated as-is, so its break-even is not meaningful here; it points to
    the forecast table, which shows what reaching the target would take.
    """
    if cand.metrics is None:
        return "n/a"
    if cand.metrics.nrmse > target:
        return "see forecast (below target)"
    # Meets the target: the model is built, so its prep is sunk -> a
    # forward use-it-or-not verdict, not an amortization of sunk cost.
    be = cand.break_even
    return "n/a" if be is None else be.forward_verdict()


@dataclass
class MemoizationPolicy:
    max_entries: int = 256


@dataclass
class ObservationPolicy:
    max_samples: int = 2_000
    retention: str = "reservoir"
    seed: int | None = None


@dataclass
class AutoPolicy:
    """Opt-in live automation, driven synchronously from each call.

    All automation is off by default; a wrapped function behaves exactly
    as the manual API unless an ``AutoPolicy`` turns a piece on. The three
    pieces are independent switches, per the design brief:

    * ``prepare_every`` -- after this many *new exact observations*
      accumulate, re-run ``prepare`` inline (observed data only; it never
      generates new exact calls). None disables auto-preparation.
    * ``acceptance`` -- when set, auto-*activate* the best candidate after
      an auto-prep **only if** ``report.accepted(**acceptance)`` passes.
      None means never switch automatically, even when auto-prep runs.
      This is a separate switch from ``prepare_every``.
    * ``audit_every`` -- once a surrogate is active, every this-many
      surrogate-served calls, also evaluate the exact function to get a
      fresh error measurement (recorded with ``provenance="audit"``). Its
      cost is counted. None disables audits.

    ``prepare_budget_s`` caps each auto-prep's wall time. ``min_samples``
    is the floor below which auto-prep does nothing. Failures in any piece
    are caught and never propagate into the user's call (fail-closed).
    """

    prepare_every: int | None = None
    acceptance: dict[str, Any] | None = None
    audit_every: int | None = None
    prepare_budget_s: float | None = None
    min_samples: int = 8


@dataclass
class ReviewPolicy:
    """Opt-in human-in-the-loop review checkpoint.

    Every ``every`` calls (all calls, not just exact evaluations), the
    wrapped function pauses, runs ``prepare``, prints the report, and
    prompts the user to accept a model, decline, or ask for a
    learning-curve forecast. It is the manual counterpart to
    ``AutoPolicy``: a human gives the verdict instead of an acceptance
    policy.

    The prompt only appears on an interactive terminal; in a
    non-interactive context (batch job, test, no TTY) the checkpoint is
    skipped entirely and calls pass through untouched, so the mode is safe
    to leave on in a pipeline. Once the user accepts a model, prompting
    stops (the decision is made).
    """

    every: int = 100
    min_samples: int = 8
    prepare_budget_s: float | None = None
    models: list[Any] | None = None
    learning_curve: bool = False
    """Include learning-curve forecasts in the first report (the prompt
    can also compute them on demand)."""
    error_target: float = 0.05
    """Target normalized RMSE. The candidate table reports each model's
    break-even *to reach this target*, and marks models that do not yet
    meet it."""


@dataclass
class _ActiveSurrogate:
    """The currently activated surrogate and the evidence to route to it."""

    model_id: str
    model_name: str
    model: Any
    region: BallRegion
    candidate: CandidateResult
    output_shape: tuple[int, ...]
    """Shape of a single exact output, used to reshape a flat surrogate
    prediction back to the function's output form."""
    output_scalar: bool
    """True when the exact output was a Python/NumPy scalar, so predictions
    are returned as a float rather than a length-1 array."""


@dataclass
class _Stats:
    """Lightweight usage statistics gathered as calls flow through."""

    calls: int = 0
    exact_evals: int = 0
    cache_hits: int = 0
    surrogate_hits: int = 0
    """Calls served by the active surrogate (eligible, in-region)."""
    ood_fallbacks: int = 0
    """Calls that reached an active surrogate but fell outside its region
    and were served exactly. ``ood_fallbacks / (surrogate_hits +
    ood_fallbacks)`` is the live, measured out-of-distribution rate -- the
    real counterpart to the historical estimate in the break-even
    forecast, and a direct signal of input-distribution shift."""
    exact_cost_s: float = 0.0
    # -- automation counters --
    auto_preps: int = 0
    """Successful auto-preparations run."""
    auto_activations: int = 0
    """Times auto-activation switched the active model."""
    audits: int = 0
    """Post-activation exact audits performed."""
    audit_cost_s: float = 0.0
    """Total wall time spent on audit exact evaluations."""
    audit_error_sum: float = 0.0
    """Sum of absolute audit errors |surrogate_pred - exact|."""
    automation_failures: int = 0
    """Auto-prep/audit attempts that raised and were swallowed."""

    def mean_exact_cost_s(self) -> float:
        return self.exact_cost_s / self.exact_evals if self.exact_evals else 0.0

    def live_ood_rate(self) -> float | None:
        """Measured OOD rate since activation, or None if no surrogate
        call has been routed yet."""
        routed = self.surrogate_hits + self.ood_fallbacks
        return self.ood_fallbacks / routed if routed else None

    def mean_audit_error(self) -> float | None:
        """Mean absolute audit error, or None if no audits have run."""
        return self.audit_error_sum / self.audits if self.audits else None


class SurrogateFunction:
    def __init__(
        self,
        func: Callable[..., Any],
        *,
        version: str,
        deterministic: bool = True,
        context: dict[str, Any] | None = None,
        context_params: list[str] | None = None,
        immutable_io: bool = False,
        memoize: MemoizationPolicy | None = None,
        observe: ObservationPolicy | None = None,
        model: str = "auto",
        activation: str = "manual",
        automation: "AutoPolicy | None" = None,
        review: "ReviewPolicy | None" = None,
        cache_dir: str | Path = DEFAULT_ROOT,
    ) -> None:
        if not deterministic:
            raise ValueError(
                "the foundation only supports deterministic=True functions"
            )
        functools.update_wrapper(self, func)
        self._func = func
        self._signature = inspect.signature(func)
        self.version = version
        self.deterministic = deterministic
        self.context = dict(context) if context else {}
        self.context_params = list(context_params) if context_params else []
        self._validate_context_params()
        # Varying parameter names in feature-row order (signature order,
        # context parameters removed). For scalar varying inputs this is a
        # one-to-one map between parameter name and feature-row column,
        # which is what a declared Box domain needs to reconstruct calls
        # and to build a box eligibility region.
        self._varying_names = [
            name
            for name in self._signature.parameters
            if name not in self.context_params
        ]
        self.immutable_io = immutable_io
        self.model_choice = model
        self.activation_mode = activation

        memoize = memoize or MemoizationPolicy()
        observe = observe or ObservationPolicy()
        # Identity folds in only *semantic* configuration -- what an
        # artifact means -- so that operational tuning (cache size,
        # observation budget, retention) can change at runtime via
        # apply_config() without orphaning persisted models. The model
        # choice affects which surrogate is trained, so it is semantic;
        # cache/observation sizes are not.
        self._identity_config = {
            "context_params": sorted(self.context_params),
            "model": model,
        }
        self.identity = identity_digest(
            version=version,
            context=self.context,
            config=self._identity_config,
        )

        self._cache = ExactCache(max_entries=memoize.max_entries)
        self._observations = ObservationStore(
            max_samples=observe.max_samples,
            retention=observe.retention,
            seed=observe.seed,
        )
        self.stats = _Stats()
        # Active surrogate (set by activate()): the fitted model, the
        # eligibility region, and the candidate record it came from.
        self._active: _ActiveSurrogate | None = None
        self._prepare_counter = itertools.count()
        # model_id -> CandidateResult for every successfully prepared
        # candidate, so activate() can select one without refitting.
        self._prepared: dict[str, CandidateResult] = {}
        # Persistent store so prepared models survive this process.
        self.registry = Registry(cache_dir)

        # Live automation (all off unless an AutoPolicy enables a piece).
        self.automation = automation
        # New exact observations since the last auto-prep, and surrogate
        # hits since the last audit -- the call-driven trigger counters.
        self._obs_since_prep = 0
        self._hits_since_audit = 0
        # Reentrancy guard: audits and auto-preps call the exact function
        # and prepare(), which must not recursively trigger automation.
        self._in_automation = False

        # Human-in-the-loop review checkpoint (off unless a ReviewPolicy
        # is set). Counts all calls; stops once a model is accepted.
        self.review = review
        self._calls_since_review = 0
        self._review_done = False

    def _validate_context_params(self) -> None:
        params = set(self._signature.parameters)
        unknown = [p for p in self.context_params if p not in params]
        if unknown:
            raise ValueError(
                f"context_params {unknown} are not parameters of "
                f"{self._func.__name__!r}; its parameters are "
                f"{sorted(params)}"
            )

    # -- argument separation ---------------------------------------------

    def _split_args(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Return the varying inputs as signature-ordered positional args.

        Binds the call to the signature, drops any declared context
        parameters, and returns the remaining varying inputs as positional
        values in signature order (keyword part always empty). Canonical
        ordering is essential: it makes the cache key and the feature-row
        layout independent of how the call was written (positional vs.
        keyword) and of alphabetical kwarg ordering, so ``f(1, 2)``,
        ``f(x=1, y=2)``, and a sampled all-keyword call all key and
        featurize identically.
        """
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        ordered = [
            value
            for name, value in (
                (n, bound.arguments[n])
                for n in self._signature.parameters
                if n in bound.arguments
            )
            if name not in self.context_params
        ]
        return tuple(ordered), {}

    # -- call routing -----------------------------------------------------

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self._route(*args, **kwargs)
        # Human-in-the-loop review checkpoint, counting every call. Runs
        # after the call resolves, so the returned value is unaffected.
        self._maybe_review()
        return result

    def _route(self, *args: Any, **kwargs: Any) -> Any:
        self.stats.calls += 1
        self._calls_since_review += 1
        varying_args, varying_kwargs = self._split_args(args, kwargs)
        key = call_key(varying_args, varying_kwargs)

        # Stage 1: exact memoization hit.
        try:
            value = self._cache.get(key)
        except KeyError:
            pass
        else:
            self.stats.cache_hits += 1
            return value

        # Stage 2: active surrogate for an eligible input. Domain
        # membership alone does not guarantee accuracy, so eligibility is
        # a necessary gate, not a promise; outside-region inputs fall
        # through to exact execution.
        if self._active is not None:
            x = feature_row(varying_args, varying_kwargs)
            if self._active.region.contains_one(x):
                pred = self._active.model.predict(x.reshape(1, -1))
                self.stats.surrogate_hits += 1
                surrogate_value = self._unflatten_output(pred)
                # A surrogate value is not an exact result: it is neither
                # cached (the cache holds exact results) nor recorded as a
                # training label.
                audited = self._maybe_audit(
                    args, kwargs, varying_args, varying_kwargs, key,
                    surrogate_value,
                )
                # On an audit we computed the exact value; return it (it is
                # correct) rather than the approximation.
                return audited if audited is not _NO_AUDIT else surrogate_value
            # Active surrogate, but this input is outside its region: a
            # measured out-of-distribution event. It falls through to
            # exact execution below and is counted as drift.
            self.stats.ood_fallbacks += 1

        # Stage 3: exact evaluation + record.
        result = self._exact_and_record(
            args, kwargs, varying_args, varying_kwargs, key,
            provenance="observed",
        )
        self._maybe_auto_prepare()
        return result

    # -- exact evaluation + recording ------------------------------------

    def _exact_and_record(
        self, args, kwargs, varying_args, varying_kwargs, key, *, provenance
    ) -> Any:
        start = time.perf_counter()
        result = self._func(*args, **kwargs)
        cost_s = time.perf_counter() - start
        self.stats.exact_evals += 1
        self.stats.exact_cost_s += cost_s

        s_args, s_kwargs, s_result = self._maybe_snapshot(
            varying_args, varying_kwargs, result
        )
        self._cache.put(key, s_result)
        self._observations.add(
            Observation(
                key=key,
                args=s_args,
                kwargs=s_kwargs,
                output=s_result,
                cost_s=cost_s,
                provenance=provenance,
            )
        )
        # Every new exact label counts toward the next auto-prep trigger,
        # whether it came from ordinary use or an audit.
        self._obs_since_prep += 1
        return result

    # -- live automation --------------------------------------------------

    def _maybe_audit(
        self, args, kwargs, varying_args, varying_kwargs, key, surrogate_value
    ) -> Any:
        """Possibly run an exact audit of a surrogate-served call.

        Returns the fresh exact value when an audit ran (so the caller
        returns the truth), else ``_NO_AUDIT``. Fail-closed: any error is
        swallowed and the surrogate value stands. Never nests inside
        another automation action.
        """
        pol = self.automation
        if (
            pol is None
            or pol.audit_every is None
            or self._in_automation
        ):
            return _NO_AUDIT
        self._hits_since_audit += 1
        if self._hits_since_audit < pol.audit_every:
            return _NO_AUDIT

        self._hits_since_audit = 0
        self._in_automation = True
        try:
            t0 = time.perf_counter()
            exact = self._exact_and_record(
                args, kwargs, varying_args, varying_kwargs, key,
                provenance="audit",
            )
            self.stats.audits += 1
            self.stats.audit_cost_s += time.perf_counter() - t0
            # Record the discrepancy between what the surrogate predicted
            # and the fresh exact value (max abs over outputs).
            err = float(
                np.max(
                    np.abs(
                        np.asarray(exact, dtype=float)
                        - np.asarray(surrogate_value, dtype=float)
                    )
                )
            )
            self.stats.audit_error_sum += err
            # An audit adds a fresh exact label, which may trip auto-prep.
            self._maybe_auto_prepare()
            return exact
        except Exception:
            self.stats.automation_failures += 1
            return _NO_AUDIT
        finally:
            self._in_automation = False

    def _maybe_auto_prepare(self) -> None:
        """Possibly re-prepare (and maybe auto-activate) from new data.

        Triggered once enough new exact observations have accumulated.
        Fail-closed: errors are swallowed and the active model is left
        untouched. Never nests inside another automation action.
        """
        pol = self.automation
        if (
            pol is None
            or pol.prepare_every is None
            or self._in_automation
        ):
            return
        if self._obs_since_prep < pol.prepare_every:
            return
        if len(self._observations) < pol.min_samples:
            return

        self._obs_since_prep = 0
        self._in_automation = True
        try:
            report = self.prepare(
                wall_time_budget_s=pol.prepare_budget_s,
                persist=True,
            )
            if report.insufficient:
                return
            self.stats.auto_preps += 1
            # Auto-activation is a separate switch: only when an acceptance
            # policy is configured and passes.
            if pol.acceptance is not None and report.accepted(
                **pol.acceptance
            ):
                metric = pol.acceptance.get("metric", "rmse")
                best = report.best(metric=metric)
                if best is not None and best.model_id != self.active_model_id:
                    self.activate(best.model_id)
                    self.stats.auto_activations += 1
        except Exception:
            self.stats.automation_failures += 1
        finally:
            self._in_automation = False

    def automation_info(self) -> dict[str, Any]:
        """Snapshot of automation activity for inspection/reporting."""
        return {
            "enabled": self.automation is not None,
            "auto_preps": self.stats.auto_preps,
            "auto_activations": self.stats.auto_activations,
            "audits": self.stats.audits,
            "audit_cost_s": self.stats.audit_cost_s,
            "mean_audit_error": self.stats.mean_audit_error(),
            "automation_failures": self.stats.automation_failures,
            "obs_since_prep": self._obs_since_prep,
        }

    # -- human-in-the-loop review ----------------------------------------

    def _maybe_review(self) -> None:
        """Checkpoint: every ``every`` calls, prepare and prompt the user.

        Fires only on an interactive terminal; in any non-interactive
        context (no TTY -- batch, test, pipeline) it does nothing, so the
        mode is safe to leave on. Stops once a model has been accepted.
        """
        pol = self.review
        if (
            pol is None
            or self._review_done
            or self._in_automation
            or self._calls_since_review < pol.every
        ):
            return
        self._calls_since_review = 0
        if not self._stdin_is_interactive():
            return  # no TTY: never block on input()
        if len(self._observations) < pol.min_samples:
            return

        self._in_automation = True  # reuse the reentrancy guard
        try:
            report = self.prepare(
                models=pol.models,
                learning_curve=pol.learning_curve,
                wall_time_budget_s=pol.prepare_budget_s,
                persist=True,
            )
            if report.insufficient:
                return
            self._prompt_review(report)
        except Exception:
            # A review failure must never break the user's call.
            self.stats.automation_failures += 1
        finally:
            self._in_automation = False

    @staticmethod
    def _stdin_is_interactive() -> bool:
        import sys

        try:
            return bool(sys.stdin and sys.stdin.isatty())
        except Exception:
            return False

    def _prompt_review(
        self, report: "PreparationReport", *, _input=None, _print=None
    ) -> None:
        """Print the report and prompt for a decision.

        Options: a candidate number to accept and activate it, ``Y`` to
        accept the best, ``N`` to decline (continue using exactly / the
        current surrogate), or ``L`` to compute learning-curve forecasts
        and re-prompt. ``_input``/``_print`` are injectable for testing;
        resolved at call time so ``builtins.input`` can be mocked.
        """
        _input = _input or input
        _print = _print or print
        target = self.review.error_target if self.review else 0.05
        candidates = report.ranked(metric="nrmse")
        while True:
            _print("\n" + "=" * 70)
            _print(report.summary())
            _print("=" * 70)
            n_obs = report.n_observations
            _print(
                f"Candidates (best first), nrmse on {n_obs} observations "
                "so far:"
            )
            _print(
                f"  {'#':<4}{'model':<20}{'nrmse':<11}{'fit':<9}"
                f"{'predict':<10}{'break-even'}"
            )
            for i, c in enumerate(candidates, 1):
                _print(f"  {'[' + str(i) + ']':<4}{c.model_name:<20}"
                       f"{c.metrics.nrmse:<11.4g}{c.fit_time_s:<9.3g}"
                       f"{c.predict_time_s:<10.3g}"
                       f"{_candidate_breakeven_cell(c, target)}")
            _print(
                f"  break-even = future calls after activation to repay "
                f"prep, to reach nrmse<={target:g}"
            )
            _print(
                "  (models below the target: see the forecast table for "
                "what reaching it would take)"
            )
            has_lc = any(c.learning_curve is not None for c in candidates)
            lc_opt = "" if has_lc else " | L=learning-curve forecast"
            prompt = (
                f"Accept model [1-{len(candidates)}] | Y=accept best | "
                f"N=not now | M=use memoization only{lc_opt}: "
            )
            choice = str(_input(prompt)).strip().lower()

            if choice == "n":
                _print("Not now. Continuing unchanged; will ask again.")
                return
            if choice == "m":
                # Final decision: no surrogate, just exact+memoization.
                # Clear any active surrogate and stop prompting.
                self.deactivate()
                self._review_done = True
                _print("Using memoization only (no surrogate).")
                return
            if choice == "y":
                best = report.best(metric="nrmse")
                self.activate(best.model_id)
                self._review_done = True
                _print(f"Accepted and activated: {best.model_name}")
                return
            if choice == "l" and not has_lc:
                _print("Computing learning-curve forecasts...")
                pol = self.review
                report = self.prepare(
                    models=pol.models if pol else None,
                    learning_curve=True,
                    wall_time_budget_s=pol.prepare_budget_s if pol else None,
                    persist=True,
                )
                candidates = report.ranked(metric="nrmse")
                has_lc = True
                continue
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(candidates):
                    chosen = candidates[idx - 1]
                    self.activate(chosen.model_id)
                    self._review_done = True
                    _print(f"Accepted and activated: {chosen.model_name}")
                    return
            _print("Unrecognized choice; please try again.")

    def _maybe_snapshot(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], result: Any
    ) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
        if self.immutable_io:
            return args, kwargs, result
        return (
            tuple(snapshot(a) for a in args),
            {k: snapshot(v) for k, v in kwargs.items()},
            snapshot(result),
        )

    # -- introspection ----------------------------------------------------

    @property
    def observations(self) -> list[Observation]:
        return self._observations.all()

    def cache_info(self) -> dict[str, int]:
        return {
            "entries": len(self._cache),
            "max_entries": self._cache.max_entries,
            "hits": self._cache.hits,
            "misses": self._cache.misses,
        }

    def observation_info(self) -> dict[str, Any]:
        return {
            "retained": len(self._observations),
            "max_samples": self._observations.max_samples,
            "seen": self._observations.seen,
            "retention": self._observations.retention,
        }

    # -- preparation ------------------------------------------------------

    def prepare(
        self,
        *,
        context: dict[str, Any] | None = None,
        data_source: str = "observed",
        domain: "Box | None" = None,
        max_new_exact_calls: int = 0,
        models: list[str] | None = None,
        validation_fraction: float = 0.25,
        min_samples: int = 8,
        seed: int | None = 0,
        persist: bool = True,
        learning_curve: bool = True,
        learning_curve_repeats: int = 3,
        wall_time_budget_s: float | None = None,
        auto_compress_outputs: int | None = AUTO_COMPRESS_OUTPUTS_DIM,
        error_target: float | None = None,
        compression_alpha: float = 0.5,
        cross_validation: int | None = None,
    ) -> PreparationReport:
        """Fit the portfolio on training data and validate on a held-out set.

        ``data_source`` selects where training data comes from:

        * ``"observed"``  -- recorded observations only (no new calls).
        * ``"sampled"``   -- only points drawn from ``domain`` and
          evaluated now; this is the cold start, needing no prior usage.
        * ``"observed+sampled"`` -- recorded observations augmented with
          newly sampled points.

        Active sampling draws up to ``max_new_exact_calls`` points from the
        declared ``Box`` ``domain`` via a Latin hypercube design,
        evaluates the exact function at each (recording them with
        ``provenance="sampled"``), and stops early if ``wall_time_budget_s``
        is exceeded. Its wall-clock cost is reported. New exact evaluations
        thus require an explicit domain and budget, per the design brief;
        sampling is skipped when neither is given.

        When a ``domain`` is declared, validation error is reported as
        measured across the declared input domain (sampled points are
        drawn uniformly over it); otherwise it is measured on the observed
        usage distribution. The two are labeled distinctly.

        ``persist`` (default True) writes each successfully fitted
        candidate to the registry. ``learning_curve`` (default True) adds
        the cost-to-target forecast sweep (see ``learning_curve.py``).
        Preparation does not activate anything.

        ``context`` carries the live fixed-context objects for the declared
        ``context_params``; they are supplied to each sampled call and
        recorded for provenance.
        """
        if data_source not in ("observed", "sampled", "observed+sampled"):
            raise ValueError(
                "data_source must be 'observed', 'sampled', or "
                "'observed+sampled'"
            )
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")

        wants_sampling = data_source in ("sampled", "observed+sampled")
        sample_cost_s = 0.0
        n_sampled = 0
        if wants_sampling:
            if domain is None or max_new_exact_calls < 1:
                raise ValueError(
                    "sampled data requires a declared domain=Box(...) and "
                    "max_new_exact_calls >= 1"
                )
            self._validate_domain(domain)
            n_sampled, sample_cost_s = self._active_sample(
                domain=domain,
                context=context,
                max_new_exact_calls=max_new_exact_calls,
                wall_time_budget_s=wall_time_budget_s,
                seed=seed,
            )

        obs = self._observations.all()
        if data_source == "sampled":
            obs = [o for o in obs if o.provenance == "sampled"]
        n = len(obs)
        if n < min_samples:
            return PreparationReport(
                identity=self.identity,
                data_source=data_source,
                n_observations=n,
                n_train=0,
                n_validation=0,
                candidates=[],
                insufficient=True,
                message=(
                    f"have {n} usable observations, need at least "
                    f"{min_samples}; sample more (raise max_new_exact_calls) "
                    "or lower min_samples"
                ),
                meta={
                    "context_keys": sorted((context or {}).keys()),
                    "n_sampled": n_sampled,
                    "sample_cost_s": sample_cost_s,
                },
            )

        X, Y = self._build_xy(obs)
        out_shape, out_scalar = self._output_template(obs[0].output)
        # Native geometry of the varying inputs (feature-row order), for
        # structure-aware models; flat models ignore it.
        in_shapes = input_shapes(obs[0].args, obs[0].kwargs)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * validation_fraction)))
        n_val = min(n_val, n - 1)  # always keep at least one training row
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        Xtr, Ytr = X[train_idx], Y[train_idx]
        Xval, Yval = X[val_idx], Y[val_idx]

        # Break-even inputs shared across candidates: the eligibility
        # region is built from the same training split each candidate uses,
        # so the historical OOD rate is measured once on the held-out rows.
        c_exact = self.stats.mean_exact_cost_s()
        repeat_rate = (
            self.stats.cache_hits / self.stats.calls
            if self.stats.calls
            else 0.0
        )
        p_ood_hist, n_ood_eval = self._historical_ood(Xtr, Xval)

        deadline = (
            time.perf_counter() + wall_time_budget_s
            if wall_time_budget_s is not None
            else None
        )

        # Cross-validation is the default evaluation path (opt out with
        # cross_validation=None or 1). The portfolio gate uses the full
        # sample count under CV (every point trains in some fold).
        use_cv = cross_validation is not None and cross_validation > 1 and (
            n >= 2 * cross_validation
        )
        n_folds = (
            choose_n_folds(n, cross_validation) if use_cv else 0
        )
        gate_n = n if use_cv else int(len(Xtr))

        run = next(self._prepare_counter)
        portfolio, skipped = build_portfolio(
            models, n_features=int(X.shape[1]), n_samples=gate_n
        )
        # Auto-compress high-dimensional outputs: pick a compressor (PCA
        # or wavelet) and level *once*, model-free, against the error
        # target, so flat models train in a smaller target space. The
        # choice is empirical: the compressor meeting the target with the
        # fewest coefficients wins (an unordered output makes the wavelet
        # reconstruct poorly, so PCA wins by itself).
        compress_choice = None
        if (
            auto_compress_outputs is not None
            and int(Y.shape[1]) >= auto_compress_outputs
        ):
            # No explicit target -> a lenient default that still trims a
            # low-rank output (reconstruction <= ~10% nRMSE).
            budget = error_target if error_target is not None else 0.2
            out_geom = out_shape if out_shape else (int(Y.shape[1]),)
            compress_choice = select_compressor(
                Ytr, Yval,
                output_shape=out_geom,
                budget_nrmse=budget,
                alpha=compression_alpha,
            )

        candidates: list[CandidateResult] = []
        for mdl in portfolio:
            if mdl.needs_input_shapes:
                if n_sampled > 0:
                    raise ValueError(
                        f"model {mdl.name!r} is structure-aware and cannot "
                        "use sampled data; prepare it with "
                        "data_source='observed' from native-shaped inputs"
                    )
                mdl.set_input_shapes(in_shapes)
            base_mdl = mdl  # the uncompressed inner model
            make_compressed_factory = None
            if mdl.needs_input_shapes:
                pass
            elif compress_choice is not None and (
                compress_choice.compressor is not None
            ):
                # Structure-aware models manage their own output head, so
                # only flat models are wrapped. Each gets its own copy of
                # the chosen compressor (same basis config, refit per fit).
                import copy

                mdl = CompressedOutputModel(
                    base_mdl, copy.deepcopy(compress_choice.compressor)
                )

                def make_compressed_factory(k, _base=base_mdl, _choice=compress_choice):
                    # Build a fresh inner model wrapped at compression
                    # level k, for the learning curve's two-level sweep.
                    def factory():
                        import copy as _copy

                        comp = _copy.deepcopy(_choice.compressor)
                        comp.set_k(k)
                        return CompressedOutputModel(_base.fresh(), comp)

                    return factory

            model_id = f"{self.identity}:{mdl.name}:r{run}"
            if use_cv:
                cand = self._evaluate_candidate_cv(
                    model_id, mdl, X, Y, out_shape, out_scalar,
                    n_folds=n_folds, seed=seed, deadline=deadline,
                )
            else:
                cand = self._evaluate_candidate(
                    model_id, mdl, Xtr, Ytr, Xval, Yval, out_shape, out_scalar
                )
            if cand.ok:
                if domain is not None:
                    cand.domain_spec = {
                        k: list(v) for k, v in domain.specs.items()
                    }
                    cand.domain_vectors = tuple(sorted(domain.vectors))
                # Under CV, predict_time_s is a per-fold mean over ~n/folds
                # rows, so derive the per-row inference cost explicitly.
                cv_c_pred = None
                if use_cv and cand.cv_folds:
                    fold_rows = max(1, cand.n_validation // (cand.cv_folds or 1))
                    cv_c_pred = cand.predict_time_s / fold_rows
                cand.break_even = self._candidate_break_even(
                    cand, c_exact, repeat_rate, p_ood_hist, n_ood_eval,
                    c_pred=cv_c_pred,
                )
                if learning_curve:
                    cand.learning_curve = fit_learning_curve(
                        mdl.fresh,  # backend-agnostic unfitted-copy factory
                        Xtr,
                        Ytr,
                        Xval,
                        Yval,
                        metric="nrmse",
                        repeats=learning_curve_repeats,
                        seed=seed,
                        deadline=deadline,
                        compression=compress_choice,
                        make_compressed_factory=make_compressed_factory,
                    )
            candidates.append(cand)
            if cand.ok:
                self._prepared[model_id] = cand
                if persist:
                    self.registry.save(self.identity, cand)

        return PreparationReport(
            identity=self.identity,
            data_source=data_source,
            n_observations=n,
            n_train=len(train_idx),
            n_validation=len(val_idx),
            candidates=candidates,
            validation_distribution=(
                "declared input domain" if domain is not None
                else "observed usage"
            ),
            meta={
                "context_keys": sorted((context or {}).keys()),
                "n_features": int(X.shape[1]),
                "n_targets": int(Y.shape[1]),
                "mean_exact_cost_s": self.stats.mean_exact_cost_s(),
                "n_sampled": n_sampled,
                "sample_cost_s": sample_cost_s,
                "cross_validation": n_folds if use_cv else None,
                "skipped_models": [
                    {"name": s.name, "reason": s.reason} for s in skipped
                ],
                "compression": (
                    {
                        "compressor": (
                            compress_choice.compressor.name
                            if compress_choice.compressor is not None
                            else None
                        ),
                        "k": compress_choice.k,
                        "reconstruction_nrmse": (
                            compress_choice.reconstruction_nrmse
                        ),
                        "reason": compress_choice.reason,
                    }
                    if compress_choice is not None
                    else None
                ),
            },
        )

    def _build_xy(
        self, obs: list[Observation]
    ) -> tuple[np.ndarray, np.ndarray]:
        x_rows = [feature_row(o.args, o.kwargs) for o in obs]
        y_rows = [flatten(o.output) for o in obs]
        X = stack_rows(x_rows, what="varying inputs")
        Y = stack_rows(y_rows, what="outputs")
        return X, Y

    # -- active sampling --------------------------------------------------

    def _validate_domain(self, domain: "Box") -> None:
        """Check the Box names the varying parameters and covers them all.

        Each varying parameter (scalar or vector) must appear in the Box,
        and the Box must name nothing else, so a sampled point fully and
        unambiguously specifies a call. A vector parameter is declared as
        a list of per-component bounds; its component count is checked
        against the actual calls in ``_check_domain_dimension`` after the
        first sampled evaluation.
        """
        varying = set(self._varying_names)
        box_names = set(domain.names)
        unknown = box_names - varying
        if unknown:
            raise ValueError(
                f"domain names {sorted(unknown)} are not varying parameters "
                f"of {self._func.__name__!r}; varying parameters are "
                f"{self._varying_names}"
            )
        missing = varying - box_names
        if missing:
            raise ValueError(
                f"domain must bound every varying parameter; missing "
                f"{sorted(missing)}"
            )

    def _check_domain_dimension(
        self, domain: "Box", first_feature_width: int
    ) -> None:
        """Confirm the Box's total dimension matches the real feature row.

        The Box's declared dimension (sum of component counts) must equal
        the width of the feature row a real call produces. A mismatch means
        a vector parameter's declared component count is wrong (or a scalar
        was declared for a vector input, or vice versa).
        """
        if domain.ndim != first_feature_width:
            raise ValueError(
                f"domain declares {domain.ndim} total dimension(s) but calls "
                f"produce a feature row of width {first_feature_width}; check "
                "each vector parameter's component count"
            )

    def _active_sample(
        self,
        *,
        domain: "Box",
        context: dict[str, Any] | None,
        max_new_exact_calls: int,
        wall_time_budget_s: float | None,
        seed: int | None,
    ) -> tuple[int, float]:
        """Draw and evaluate points from the domain; record them.

        Returns ``(n_sampled, total_wall_time_s)``. Each sampled point is
        evaluated exactly, timed, and recorded with ``provenance="sampled"``
        (and memoized, since it is a genuine exact result). Sampling stops
        at the call budget or when the wall-time budget is exhausted,
        whichever comes first.
        """
        ctx = context or {}
        missing_ctx = [p for p in self.context_params if p not in ctx]
        if missing_ctx:
            raise ValueError(
                f"context must supply the fixed-context parameters "
                f"{missing_ctx} for sampled evaluation"
            )
        points = domain.sample(max_new_exact_calls, seed=seed)
        start = time.perf_counter()
        deadline = (
            start + wall_time_budget_s
            if wall_time_budget_s is not None
            else None
        )
        n_done = 0
        checked_dimension = False
        for pt in points:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            call_kwargs = {**pt, **{p: ctx[p] for p in self.context_params}}
            t0 = time.perf_counter()
            result = self._func(**call_kwargs)
            cost_s = time.perf_counter() - t0

            varying_args, varying_kwargs = self._split_args((), call_kwargs)
            if not checked_dimension:
                width = feature_row(varying_args, varying_kwargs).shape[0]
                self._check_domain_dimension(domain, width)
                checked_dimension = True
            key = call_key(varying_args, varying_kwargs)
            self.stats.exact_evals += 1
            self.stats.exact_cost_s += cost_s
            s_args, s_kwargs, s_result = self._maybe_snapshot(
                varying_args, varying_kwargs, result
            )
            self._cache.put(key, s_result)
            self._observations.add(
                Observation(
                    key=key,
                    args=s_args,
                    kwargs=s_kwargs,
                    output=s_result,
                    cost_s=cost_s,
                    provenance="sampled",
                )
            )
            n_done += 1
        return n_done, time.perf_counter() - start

    @staticmethod
    def _historical_ood(
        Xtr: np.ndarray, Xval: np.ndarray
    ) -> tuple[float | None, int]:
        """Fraction of held-out rows outside the training region.

        Builds the eligibility region from the training split (exactly the
        region ``activate`` would build) and measures how many held-out
        observations fall outside it. This estimates the rate at which the
        observed usage pattern already drifts out of the surrogate's
        trusted region -- the OOD term in the break-even cost model.
        Returns ``(None, n)`` when there are no held-out rows.
        """
        n_val = len(Xval)
        if n_val == 0:
            return None, 0
        region = BallRegion(Xtr)
        inside = region.contains(Xval)
        p_ood = float(1.0 - np.mean(inside))
        return p_ood, n_val

    @staticmethod
    def _candidate_break_even(
        cand: CandidateResult,
        c_exact: float,
        repeat_rate: float,
        p_ood_hist: float | None,
        n_ood_eval: int,
        c_pred: float | None = None,
    ) -> BreakEven | None:
        """Break-even for one candidate, or None if exact cost is unknown.

        ``c_pred`` is the measured per-prediction cost (per single input).
        When not given, it is derived from the candidate's validation
        predict time divided by its validation rows (the single-split
        case). Under cross-validation the caller passes it explicitly,
        since the recorded predict time is a per-fold mean.
        """
        if c_exact <= 0.0:
            # No exact evaluations were timed (e.g. all calls were cache
            # hits); a break-even against exact cost is not computable.
            return None
        if c_pred is None:
            c_pred = (
                cand.predict_time_s / cand.n_validation
                if cand.n_validation
                else 0.0
            )
        return compute_break_even(
            c_exact=c_exact,
            c_pred=c_pred,
            prep_cost_s=cand.fit_time_s,
            repeat_rate=repeat_rate,
            p_ood_hist=p_ood_hist,
            n_ood_eval=n_ood_eval,
        )

    @staticmethod
    def _output_template(sample_output: Any) -> tuple[tuple[int, ...], bool]:
        """Record a single output's shape and whether it was a scalar."""
        if isinstance(sample_output, (int, float, np.generic)) and not (
            isinstance(sample_output, np.ndarray)
        ):
            return (), True
        arr = np.asarray(sample_output, dtype=float)
        if arr.ndim == 0:
            return (), True
        return arr.shape, False

    def _evaluate_candidate(
        self, model_id, mdl, Xtr, Ytr, Xval, Yval, out_shape, out_scalar
    ) -> CandidateResult:
        try:
            t0 = time.perf_counter()
            mdl.fit(Xtr, Ytr)
            fit_time = time.perf_counter() - t0
            t1 = time.perf_counter()
            pred = mdl.predict(Xval)
            predict_time = time.perf_counter() - t1
            metrics = compute_metrics(Yval, pred)
            return CandidateResult(
                model_id=model_id,
                model_name=mdl.name,
                metrics=metrics,
                fit_time_s=fit_time,
                predict_time_s=predict_time,
                n_train=len(Xtr),
                n_validation=len(Xval),
                model=mdl,
                train_X=Xtr,
                output_shape=out_shape,
                output_scalar=out_scalar,
            )
        except Exception as exc:  # a candidate failing must not abort others
            return CandidateResult(
                model_id=model_id,
                model_name=mdl.name,
                metrics=None,
                fit_time_s=0.0,
                predict_time_s=0.0,
                n_train=len(Xtr),
                n_validation=len(Xval),
                error=f"{type(exc).__name__}: {exc}",
            )

    def _evaluate_candidate_cv(
        self, model_id, mdl, X, Y, out_shape, out_scalar, *,
        n_folds, seed, deadline,
    ) -> CandidateResult:
        """Evaluate a candidate by k-fold cross-validation.

        Metrics come from the out-of-fold predictions over all points
        (more held-out data than one split, nothing wasted); per-fold std
        is kept for tie-breaking. The deployed model is then fit on *all*
        the data, since CV has already estimated generalization.
        """
        try:
            cv = cross_validate_model(
                mdl.fresh, X, Y, n_folds=n_folds, metric="nrmse",
                seed=seed, deadline=deadline,
            )
            if not cv.ok:
                raise RuntimeError("cross-validation produced no folds")
            metrics = compute_metrics(cv.oof_true, cv.oof_pred)
            # Final model fit on ALL data for deployment/persistence.
            t0 = time.perf_counter()
            mdl.fit(X, Y)
            final_fit_time = time.perf_counter() - t0
            return CandidateResult(
                model_id=model_id,
                model_name=mdl.name,
                metrics=metrics,
                # prep cost = the real (full-data) fit; inference cost from
                # the per-fold mean, scaled to one row.
                fit_time_s=final_fit_time,
                predict_time_s=cv.mean_predict_time_s,
                n_train=len(X),
                n_validation=len(cv.oof_true),
                model=mdl,
                train_X=X,
                output_shape=out_shape,
                output_scalar=out_scalar,
                cv_std=cv.std_error,
                cv_folds=cv.n_folds,
            )
        except Exception as exc:
            return CandidateResult(
                model_id=model_id,
                model_name=mdl.name,
                metrics=None,
                fit_time_s=0.0,
                predict_time_s=0.0,
                n_train=len(X),
                n_validation=0,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _unflatten_output(self, pred: np.ndarray) -> Any:
        """Reshape one flat prediction row back to the output's form."""
        assert self._active is not None
        row = np.asarray(pred, dtype=float).reshape(-1)
        if self._active.output_scalar:
            return float(row[0])
        return row.reshape(self._active.output_shape)

    # -- activation -------------------------------------------------------

    def activate(self, model_id: str) -> None:
        """Route eligible calls to a prepared model, by its ``model_id``.

        The model must come from a ``prepare`` run on this same wrapped
        function (its ``model_id`` is namespaced by the function identity)
        and must have fitted successfully. The model is looked up first
        among candidates prepared in this process, then in the persistent
        registry, so a fresh process can activate a previously prepared
        model without re-running ``prepare``. Activation does not
        retrain: it reuses the fitted model and rebuilds the eligibility
        region from the training features the model was fit on. Raises
        ``KeyError`` for an unknown id and ``ValueError`` for a failed
        candidate.
        """
        cand = self._prepared.get(model_id)
        if cand is None and self.registry.has(self.identity, model_id):
            cand = self.registry.load(self.identity, model_id)
            self._prepared[model_id] = cand  # cache in-process
        if cand is None:
            raise KeyError(
                f"no prepared model {model_id!r} for this function; call "
                "prepare() and use a model_id from its report, or ensure "
                "it was persisted under this function's identity"
            )
        if not cand.ok or cand.model is None or cand.train_X is None:
            raise ValueError(
                f"model {model_id!r} did not fit successfully and cannot "
                "be activated"
            )
        region = self._region_for(cand)
        self._active = _ActiveSurrogate(
            model_id=cand.model_id,
            model_name=cand.model_name,
            model=cand.model,
            region=region,
            candidate=cand,
            output_shape=cand.output_shape,
            output_scalar=cand.output_scalar,
        )

    def _region_for(self, cand: CandidateResult):
        """Eligibility region for a candidate.

        A candidate prepared with a declared domain uses an explicit box
        region (membership in the declared bounds); otherwise it uses the
        implicit union-of-balls region around its training features. The
        box columns follow the varying-parameter feature-row order.
        """
        if cand.domain_spec:
            lo: list[float] = []
            hi: list[float] = []
            for name in self._varying_names:
                for (a, b) in cand.domain_spec[name]:
                    lo.append(a)
                    hi.append(b)
            return BoxRegion(np.array(lo), np.array(hi))
        return BallRegion(cand.train_X)

    def deactivate(self) -> None:
        """Clear the active surrogate; calls return to exact execution."""
        self._active = None

    # -- runtime reconfiguration -----------------------------------------

    def apply_config(self, config: "SuggestedConfig") -> dict[str, Any]:
        """Apply measured operational settings to this live function.

        Resizes the exact cache and observation budget and pins the model
        choice, all without changing artifact identity (these are
        operational knobs, so persisted models stay valid). Existing cache
        entries and observations are preserved where the new capacity
        allows. Returns a dict of what actually changed.

        This is the apply-in-place counterpart to a copy-pasted decorator
        string: it reconfigures the running wrapper from diagnosis
        evidence with no source edit.
        """
        changed: dict[str, Any] = {}

        if config.max_entries is not None and (
            config.max_entries != self._cache.max_entries
        ):
            old = self._cache
            new = ExactCache(max_entries=config.max_entries)
            # Re-insert most-recently-used last so LRU order is preserved;
            # the oldest spill out if the new cache is smaller.
            for key in list(old._data.keys()):
                new.put(key, old._data[key])
            new.hits, new.misses = old.hits, old.misses
            self._cache = new
            changed["max_entries"] = config.max_entries

        if config.max_samples is not None and (
            config.max_samples != self._observations.max_samples
        ):
            self._observations.resize(config.max_samples)
            changed["max_samples"] = config.max_samples

        if config.model is not None and config.model != self.model_choice:
            self.model_choice = config.model
            changed["model"] = config.model

        return changed

    def diagnose(self, **kwargs: Any):
        """Convenience wrapper for ``diagnose_surrogates(self, ...)``.

        Benchmarks this function and returns a ``Diagnosis`` (verdict,
        chosen model_id, and a ``SuggestedConfig`` you can feed to
        ``apply_config``). See ``diagnose_surrogates`` for the arguments.
        """
        from .diagnose import diagnose_surrogates

        return diagnose_surrogates(self, **kwargs)

    @property
    def active_model_id(self) -> str | None:
        return self._active.model_id if self._active else None

    def active_model_info(self) -> dict[str, Any] | None:
        if self._active is None:
            return None
        a = self._active
        region = a.region
        region_kind = "box" if isinstance(region, BoxRegion) else "balls"
        info = {
            "model_id": a.model_id,
            "model_name": a.model_name,
            "region_kind": region_kind,
            "rmse": a.candidate.metrics.rmse if a.candidate.metrics else None,
        }
        if region_kind == "balls":
            info["region_radius"] = region.radius
            info["region_points"] = region.n
        else:
            info["domain_spec"] = {
                k: list(v) for k, v in (a.candidate.domain_spec or {}).items()
            }
            info["domain_vectors"] = list(a.candidate.domain_vectors)
        return info


def surrogate(
    *,
    version: str,
    deterministic: bool = True,
    context: dict[str, Any] | None = None,
    context_params: list[str] | None = None,
    immutable_io: bool = False,
    memoize: MemoizationPolicy | None = None,
    observe: ObservationPolicy | None = None,
    model: str = "auto",
    activation: str = "manual",
    automation: AutoPolicy | None = None,
    review: ReviewPolicy | None = None,
    cache_dir: str | Path = DEFAULT_ROOT,
) -> Callable[[Callable[..., Any]], SurrogateFunction]:
    """Wrap a deterministic numerical function.

    ``context`` declares the fixed context's identity metadata (folded
    into the artifact identity). ``context_params`` names the function
    parameters that carry fixed context; those are excluded from the
    surrogate's feature matrix and from the per-call cache key.
    ``cache_dir`` is the root of the persistent model registry (default
    ``model_cache/``).
    """

    def decorate(func: Callable[..., Any]) -> SurrogateFunction:
        return SurrogateFunction(
            func,
            version=version,
            deterministic=deterministic,
            context=context,
            context_params=context_params,
            immutable_io=immutable_io,
            memoize=memoize,
            observe=observe,
            model=model,
            activation=activation,
            automation=automation,
            review=review,
            cache_dir=cache_dir,
        )

    return decorate
