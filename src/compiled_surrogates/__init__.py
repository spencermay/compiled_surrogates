"""Compiled Surrogates: memoize expensive deterministic functions and
help decide whether a learned surrogate would pay off.

This is the foundation layer (MVP items 1-2): function wrapping with
versioning and context, exact LRU memoization, and bounded observation
storage. Preparation, validation, activation, persistence, and
break-even reporting arrive in later iterations.
"""

from __future__ import annotations

from .decorator import (
    MemoizationPolicy,
    ObservationPolicy,
    SurrogateFunction,
    surrogate,
)
from .observations import Observation

__version__ = "0.0.1"

__all__ = [
    "surrogate",
    "SurrogateFunction",
    "MemoizationPolicy",
    "ObservationPolicy",
    "Observation",
]
