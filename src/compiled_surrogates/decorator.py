"""The ``@surrogate`` decorator and the wrapped-function object.

This is the foundation layer (MVP items 1 and 2). It provides:

* wrapping with explicit version and fixed context,
* a cache/artifact identity derived from version + context + config,
* exact memoization with snapshotting of mutable inputs/outputs,
* observation recording with timing and provenance,
* exact fallback for every call.

Call routing currently has two of its three eventual stages:

1. return an exact memoization hit, else
2. (surrogate stage -- added in a later iteration), else
3. evaluate the exact function and record the observation.

``prepare`` and ``activate`` are declared so the API shape is visible but
raise ``NotImplementedError`` until the preparation iteration lands.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .cache import ExactCache
from .keys import call_key, identity_digest
from .observations import Observation, ObservationStore
from .snapshot import snapshot

__all__ = [
    "surrogate",
    "SurrogateFunction",
    "MemoizationPolicy",
    "ObservationPolicy",
]


@dataclass
class MemoizationPolicy:
    max_entries: int = 256


@dataclass
class ObservationPolicy:
    max_samples: int = 2_000
    retention: str = "reservoir"
    seed: int | None = None


@dataclass
class _Stats:
    """Lightweight usage statistics gathered as calls flow through.

    Cache hits count as repetitions (they are not new observations). Exact
    evaluations contribute to the measured exact-cost summary used later
    for break-even estimates.
    """

    calls: int = 0
    exact_evals: int = 0
    cache_hits: int = 0
    exact_cost_s: float = 0.0

    def mean_exact_cost_s(self) -> float:
        return self.exact_cost_s / self.exact_evals if self.exact_evals else 0.0


class SurrogateFunction:
    def __init__(
        self,
        func: Callable[..., Any],
        *,
        version: str,
        deterministic: bool = True,
        context: dict[str, Any] | None = None,
        immutable_io: bool = False,
        memoize: MemoizationPolicy | None = None,
        observe: ObservationPolicy | None = None,
        model: str = "auto",
        activation: str = "manual",
    ) -> None:
        if not deterministic:
            raise ValueError(
                "the foundation only supports deterministic=True functions"
            )
        functools.update_wrapper(self, func)
        self._func = func
        self.version = version
        self.deterministic = deterministic
        self.context = dict(context) if context else {}
        self.immutable_io = immutable_io
        self.model_choice = model
        self.activation_mode = activation

        memoize = memoize or MemoizationPolicy()
        observe = observe or ObservationPolicy()
        self._config = {
            "memoize": {"max_entries": memoize.max_entries},
            "observe": {
                "max_samples": observe.max_samples,
                "retention": observe.retention,
            },
            "model": model,
        }
        self.identity = identity_digest(
            version=version, context=self.context, config=self._config
        )

        self._cache = ExactCache(max_entries=memoize.max_entries)
        self._observations = ObservationStore(
            max_samples=observe.max_samples,
            retention=observe.retention,
            seed=observe.seed,
        )
        self.stats = _Stats()
        self._active_model = None  # set by activate() in a later iteration

    # -- call routing -----------------------------------------------------

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.stats.calls += 1
        key = call_key(args, kwargs)

        # Stage 1: exact memoization hit.
        try:
            value = self._cache.get(key)
        except KeyError:
            pass
        else:
            self.stats.cache_hits += 1
            return value

        # Stage 2 (surrogate) is added in a later iteration.

        # Stage 3: exact evaluation + record.
        start = time.perf_counter()
        result = self._func(*args, **kwargs)
        cost_s = time.perf_counter() - start
        self.stats.exact_evals += 1
        self.stats.exact_cost_s += cost_s

        stored_args, stored_kwargs, stored_result = self._maybe_snapshot(
            args, kwargs, result
        )
        self._cache.put(key, stored_result)
        self._observations.add(
            Observation(
                key=key,
                args=stored_args,
                kwargs=stored_kwargs,
                output=stored_result,
                cost_s=cost_s,
                provenance="observed",
            )
        )
        return result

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

    # -- preparation / activation (later iteration) -----------------------

    def prepare(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "prepare() lands in the preparation iteration; the foundation "
            "provides wrapping, memoization, and observation recording only."
        )

    def activate(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "activate() lands in the preparation iteration."
        )


def surrogate(
    *,
    version: str,
    deterministic: bool = True,
    context: dict[str, Any] | None = None,
    immutable_io: bool = False,
    memoize: MemoizationPolicy | None = None,
    observe: ObservationPolicy | None = None,
    model: str = "auto",
    activation: str = "manual",
) -> Callable[[Callable[..., Any]], SurrogateFunction]:
    """Wrap a deterministic numerical function.

    Note: ``context`` here declares the fixed context's *identity* (what
    distinguishes these artifacts). Passing the actual data object at call
    time is handled in the preparation iteration; for the foundation,
    context is metadata folded into the cache/artifact identity.
    """

    def decorate(func: Callable[..., Any]) -> SurrogateFunction:
        return SurrogateFunction(
            func,
            version=version,
            deterministic=deterministic,
            context=context,
            immutable_io=immutable_io,
            memoize=memoize,
            observe=observe,
            model=model,
            activation=activation,
        )

    return decorate
