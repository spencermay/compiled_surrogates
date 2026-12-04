"""Where a surrogate is trusted: an implicit eligibility region.

The design brief routes an eligible input to the active surrogate and
everything else to exact execution, and warns that membership in a region
does not by itself guarantee accuracy. Until a user declares an explicit
``Box`` domain (a later iteration tied to active sampling), eligibility is
inferred from the training observations themselves.

We use a **union of balls** around the training feature rows rather than a
convex hull. The hull is the natural "interpolation region", but it is
degenerate exactly where this project lives -- one or two scalar
parameters give collinear/coplanar points and an empty-interior hull, and
``n_features > n_samples`` breaks it outright. A union of balls is well
defined in any dimension, cheap to test (nearest-point distance), and
encodes the honest criterion directly: a surrogate is trustworthy *near*
where we have exact data.

Features are standardized per dimension before distances are taken, so no
single input scale dominates. The ball radius is data-driven: the
``radius_quantile`` quantile of each training point's nearest-neighbour
distance. This adapts to sampling density instead of hard-coding a
number. A multiplier lets callers widen or tighten the region.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["BallRegion"]


class BallRegion:
    def __init__(
        self,
        X: np.ndarray,
        *,
        radius_quantile: float = 0.5,
        radius_multiplier: float = 2.0,
    ) -> None:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2-D array")
        self.n, self.d = X.shape
        self.radius_quantile = radius_quantile
        self.radius_multiplier = radius_multiplier

        # Standardize per feature; zero-variance dims get unit scale so a
        # constant feature neither dominates nor divides by zero.
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0)
        self._std[self._std == 0.0] = 1.0
        Xs = (X - self._mean) / self._std

        self._tree = cKDTree(Xs)
        self.radius = self._compute_radius(Xs)

    def _compute_radius(self, Xs: np.ndarray) -> float:
        if self.n == 1:
            # A single point has no neighbour distance; fall back to a
            # small ball in standardized space.
            return float(self.radius_multiplier)
        # Distance from each point to its nearest *other* point (k=2 since
        # k=1 returns the point itself at distance 0).
        dists, _ = self._tree.query(Xs, k=2)
        nn = dists[:, 1]
        base = float(np.quantile(nn, self.radius_quantile))
        if base == 0.0:  # duplicate points collapsed nearest distance
            base = float(np.quantile(nn[nn > 0], self.radius_quantile)) if np.any(nn > 0) else 1.0
        return base * self.radius_multiplier

    def contains(self, X: np.ndarray) -> np.ndarray:
        """Boolean mask: is each row within radius of some training point?"""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Xs = (X - self._mean) / self._std
        nearest, _ = self._tree.query(Xs, k=1)
        return nearest <= self.radius

    def contains_one(self, x: np.ndarray) -> bool:
        return bool(self.contains(np.asarray(x, dtype=float).reshape(1, -1))[0])
