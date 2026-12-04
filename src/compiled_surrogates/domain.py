"""Declared input domain and sampling over it.

A ``Box`` is an explicit, user-declared region of the varying inputs,
given as per-parameter lower/upper bounds by name:

    Box(theta=(-2.0, 2.0), phi=(0.0, 1.0))

It serves two purposes:

* **Where active sampling draws from.** ``prepare`` with a ``sampled``
  data source draws points inside the Box and evaluates the exact
  function there to build training data from scratch.
* **The eligibility region when a domain is declared.** "Outside-domain
  inputs default to exact execution" (design brief). A Box membership
  test is an explicit alternative to the implicit union-of-balls region
  used when no domain is given.

This first cut supports **scalar** varying parameters only (one bound
pair per parameter). Vector-valued varying inputs are a later extension;
a Box declared over them raises rather than guessing a layout.

Sampling uses a Latin hypercube design (``scipy.stats.qmc``), which
covers the Box more evenly than uniform random at the small sample counts
a cold start uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

__all__ = ["Box"]


@dataclass(frozen=True)
class Box:
    bounds: dict[str, tuple[float, float]]
    """Maps each varying parameter name to its ``(low, high)`` bounds."""

    def __init__(self, **bounds: tuple[float, float]) -> None:
        if not bounds:
            raise ValueError("Box needs at least one parameter bound")
        clean: dict[str, tuple[float, float]] = {}
        for name, pair in bounds.items():
            lo, hi = (float(pair[0]), float(pair[1]))
            if not lo < hi:
                raise ValueError(
                    f"bound for {name!r} must have low < high, got ({lo}, {hi})"
                )
            clean[name] = (lo, hi)
        object.__setattr__(self, "bounds", clean)

    @property
    def names(self) -> list[str]:
        """Parameter names in a stable (sorted) order."""
        return sorted(self.bounds)

    @property
    def ndim(self) -> int:
        return len(self.bounds)

    def contains_point(self, values: dict[str, float]) -> bool:
        """Is a named point inside the Box? Missing names are out."""
        for name, (lo, hi) in self.bounds.items():
            if name not in values:
                return False
            v = float(values[name])
            if v < lo or v > hi:
                return False
        return True

    def sample(self, n: int, *, seed: int | None = None) -> list[dict[str, float]]:
        """Draw ``n`` points via Latin hypercube, as named dicts.

        Points are returned in the Box's sorted name order so a caller can
        reconstruct calls deterministically.
        """
        if n < 1:
            return []
        names = self.names
        sampler = qmc.LatinHypercube(d=len(names), seed=seed)
        unit = sampler.random(n)  # n x d in [0, 1)
        lo = np.array([self.bounds[k][0] for k in names])
        hi = np.array([self.bounds[k][1] for k in names])
        scaled = qmc.scale(unit, lo, hi)
        return [
            {name: float(scaled[i, j]) for j, name in enumerate(names)}
            for i in range(n)
        ]
