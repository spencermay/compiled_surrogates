"""Declared input domain and sampling over it.

A ``Box`` is an explicit, user-declared region of the varying inputs,
given as per-parameter bounds by name. A parameter may be:

* **scalar** -- a single ``(low, high)`` pair::

      Box(t=(0.0, 10.0))

* **vector** -- a list of ``(low, high)`` pairs, one per component::

      Box(theta=[(-2.0, 2.0), (0.0, 1.0), (-5.0, 5.0)])  # length-3 vector

The two uses:

* **Where active sampling draws from.** ``prepare`` with a ``sampled``
  data source draws points inside the Box and evaluates the exact
  function there to build training data from scratch.
* **The eligibility region when a domain is declared.** "Outside-domain
  inputs default to exact execution" (design brief). A Box membership
  test is an explicit alternative to the implicit union-of-balls region
  used when no domain is given.

Sampling uses a Latin hypercube design (``scipy.stats.qmc``) over the
*total* dimension (the sum of component counts), which covers the Box
more evenly than uniform random at the small sample counts a cold start
uses. Each parameter's components occupy contiguous columns, laid out in
the parameter's declared component order; the caller lays parameters out
in the function's varying-signature order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc

__all__ = ["Box"]


def _normalize_spec(
    name: str, spec: Any
) -> tuple[list[tuple[float, float]], bool]:
    """Return (list of bound pairs, is_vector) for one parameter spec.

    A single ``(lo, hi)`` pair is a scalar; a list/tuple of such pairs is
    a vector with one component per pair.
    """

    def _pair(p: Any) -> tuple[float, float]:
        lo, hi = float(p[0]), float(p[1])
        if not lo < hi:
            raise ValueError(
                f"bound for {name!r} must have low < high, got ({lo}, {hi})"
            )
        return (lo, hi)

    # Scalar: a 2-element sequence of numbers.
    if (
        isinstance(spec, (tuple, list))
        and len(spec) == 2
        and all(isinstance(v, (int, float)) for v in spec)
    ):
        return [_pair(spec)], False

    # Vector: a sequence of (lo, hi) pairs.
    if isinstance(spec, (tuple, list)) and len(spec) >= 1 and all(
        isinstance(p, (tuple, list)) and len(p) == 2 for p in spec
    ):
        return [_pair(p) for p in spec], True

    raise ValueError(
        f"bound for {name!r} must be a (low, high) pair for a scalar, or a "
        f"list of (low, high) pairs for a vector; got {spec!r}"
    )


@dataclass(frozen=True)
class Box:
    specs: dict[str, list[tuple[float, float]]]
    """Each parameter name -> list of per-component ``(low, high)`` bounds
    (length 1 for a scalar)."""
    vectors: frozenset[str]
    """Names declared as vectors (so reconstruction passes an array)."""

    def __init__(self, **bounds: Any) -> None:
        if not bounds:
            raise ValueError("Box needs at least one parameter bound")
        specs: dict[str, list[tuple[float, float]]] = {}
        vectors: set[str] = set()
        for name, spec in bounds.items():
            pairs, is_vector = _normalize_spec(name, spec)
            specs[name] = pairs
            if is_vector:
                vectors.add(name)
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "vectors", frozenset(vectors))

    @property
    def names(self) -> list[str]:
        """Parameter names in a stable (sorted) order."""
        return sorted(self.specs)

    def is_vector(self, name: str) -> bool:
        return name in self.vectors

    def n_components(self, name: str) -> int:
        return len(self.specs[name])

    @property
    def ndim(self) -> int:
        """Total sampling dimension: the sum of all component counts."""
        return sum(len(p) for p in self.specs.values())

    def flat_bounds(self, order: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-column (low, high) arrays in a given parameter order.

        ``order`` lists parameter names (defaults to sorted); each
        parameter expands to its components in declared order. Used to
        build the box eligibility region, whose columns must match the
        feature-row layout.
        """
        order = order or self.names
        lo: list[float] = []
        hi: list[float] = []
        for name in order:
            for (a, b) in self.specs[name]:
                lo.append(a)
                hi.append(b)
        return np.array(lo, dtype=float), np.array(hi, dtype=float)

    def contains_point(self, values: dict[str, Any]) -> bool:
        """Is a named point inside the Box? Missing names are out.

        A scalar name expects a number; a vector name expects a sequence
        of the right length.
        """
        for name, pairs in self.specs.items():
            if name not in values:
                return False
            comps = np.atleast_1d(np.asarray(values[name], dtype=float))
            if comps.shape[0] != len(pairs):
                return False
            for v, (lo, hi) in zip(comps, pairs):
                if v < lo or v > hi:
                    return False
        return True

    def sample(self, n: int, *, seed: int | None = None) -> list[dict[str, Any]]:
        """Draw ``n`` points via Latin hypercube, as named dicts.

        A scalar parameter maps to a float; a vector parameter maps to a
        1-D ``numpy`` array of its components. Columns are drawn in sorted
        name order, each parameter's components contiguous.
        """
        if n < 1:
            return []
        names = self.names
        lo, hi = self.flat_bounds(names)
        sampler = qmc.LatinHypercube(d=self.ndim, seed=seed)
        unit = sampler.random(n)  # n x ndim in [0, 1)
        scaled = qmc.scale(unit, lo, hi)

        points: list[dict[str, Any]] = []
        for i in range(n):
            pt: dict[str, Any] = {}
            col = 0
            for name in names:
                k = len(self.specs[name])
                block = scaled[i, col : col + k]
                if name in self.vectors:
                    pt[name] = np.asarray(block, dtype=float)
                else:
                    pt[name] = float(block[0])
                col += k
            points.append(pt)
        return points
