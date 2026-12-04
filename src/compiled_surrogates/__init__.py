"""Compiled Surrogates: memoize expensive deterministic functions and
help decide whether a learned surrogate would pay off.

MVP items 1-4: function wrapping with versioning and context, exact LRU
memoization, bounded observation storage, observed-only preparation with
a small model portfolio and held-out validation, and explicit activation
with surrogate call routing (eligible inputs served by the surrogate,
others falling back to exact execution). Persistence and break-even
reporting arrive in later iterations.
"""

from __future__ import annotations

from .decorator import (
    MemoizationPolicy,
    ObservationPolicy,
    SurrogateFunction,
    surrogate,
)
from .observations import Observation
from .report import CandidateResult, PreparationReport

__version__ = "0.0.1"

__all__ = [
    "surrogate",
    "SurrogateFunction",
    "MemoizationPolicy",
    "ObservationPolicy",
    "Observation",
    "PreparationReport",
    "CandidateResult",
]
