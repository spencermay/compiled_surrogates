"""Compiled Surrogates: memoize expensive deterministic functions and
help decide whether a learned surrogate would pay off.

The MVP is complete: function wrapping with versioning and context,
exact LRU memoization, bounded observation storage, observed-only
preparation with a small model portfolio and held-out validation,
explicit activation with surrogate call routing (eligible inputs served
by the surrogate, others falling back to exact execution), a persistent
model registry so prepared models survive the process that prepared
them, and a measured break-even forecast against the exact-with-
memoization baseline.
"""

from __future__ import annotations

from .breakeven import BreakEven
from .compression import (
    Compressor,
    PCACompressor,
    WaveletCompressor,
    select_compressor,
)
from .decorator import (
    AutoPolicy,
    MemoizationPolicy,
    ObservationPolicy,
    ReviewPolicy,
    SurrogateFunction,
    surrogate,
)
from .diagnose import (
    Diagnosis,
    SuggestedConfig,
    Verdict,
    diagnose_surrogates,
)
from .domain import Box
from .learning_curve import LearningCurve, TargetForecast
from .models import (
    CompressedOutputModel,
    ConvNetModel,
    SklearnModel,
    SurrogateModel,
    as_surrogate_model,
)
from .observations import Observation
from .registry import Registry
from .report import CandidateResult, PreparationReport

__version__ = "0.0.1"

__all__ = [
    "surrogate",
    "SurrogateFunction",
    "MemoizationPolicy",
    "ObservationPolicy",
    "AutoPolicy",
    "ReviewPolicy",
    "Observation",
    "PreparationReport",
    "CandidateResult",
    "Registry",
    "BreakEven",
    "LearningCurve",
    "TargetForecast",
    "Box",
    "SurrogateModel",
    "SklearnModel",
    "ConvNetModel",
    "CompressedOutputModel",
    "Compressor",
    "PCACompressor",
    "WaveletCompressor",
    "select_compressor",
    "as_surrogate_model",
    "diagnose_surrogates",
    "Diagnosis",
    "SuggestedConfig",
    "Verdict",
]
