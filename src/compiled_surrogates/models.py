"""The MVP surrogate-model portfolio.

Three candidates, each wrapped behind a tiny common interface so the
preparation step can fit and evaluate them uniformly:

* ``PolynomialModel`` -- a linear/polynomial baseline (ridge regression on
  polynomial features). Cheap to fit and predict; a sensible floor.
* ``RBFModel`` -- a radial-basis-function interpolator/smoother
  (``scipy.interpolate.RBFInterpolator``). Flexible for smooth
  low-dimensional responses.
* ``TreeEnsembleModel`` -- a random forest. Handles non-smooth or
  piecewise responses and needs little tuning.

Each model maps a feature matrix ``X`` (n_samples x n_features) to a
target matrix ``Y`` (n_samples x n_targets). Multi-output targets are
supported so scalar and small-vector outputs both work.

The Gaussian process and small MLP named in the design brief are the
immediate next additions after the MVP; they are intentionally not here
yet.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

__all__ = [
    "SurrogateModel",
    "PolynomialModel",
    "RBFModel",
    "TreeEnsembleModel",
    "default_portfolio",
    "build_portfolio",
]


class SurrogateModel:
    """Common interface for a fittable, predictable surrogate.

    Subclasses set ``name`` and implement ``_fit`` and ``_predict``. ``Y``
    is always 2-D (n_samples x n_targets) internally; callers may pass a
    1-D target and get 1-D predictions back.
    """

    name: str = "base"

    def __init__(self) -> None:
        self._fitted = False
        self._n_targets: int | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "SurrogateModel":
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self._y_1d = Y.ndim == 1
        if self._y_1d:
            Y = Y.reshape(-1, 1)
        self._n_targets = Y.shape[1]
        self._fit(X, Y)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{self.name} model is not fitted")
        X = np.asarray(X, dtype=float)
        Y = self._predict(X)
        if self._y_1d:
            return Y.reshape(-1)
        return Y

    # subclass hooks
    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError

    def _predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class PolynomialModel(SurrogateModel):
    name = "polynomial"

    def __init__(self, degree: int = 2, alpha: float = 1e-6) -> None:
        super().__init__()
        self.degree = degree
        self.alpha = alpha

    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self._pipe = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=self.degree, include_bias=False),
            Ridge(alpha=self.alpha),
        )
        self._pipe.fit(X, Y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        pred = self._pipe.predict(X)
        return np.asarray(pred, dtype=float).reshape(X.shape[0], -1)


class RBFModel(SurrogateModel):
    name = "rbf"

    def __init__(self, kernel: str = "thin_plate_spline", smoothing: float = 0.0) -> None:
        super().__init__()
        self.kernel = kernel
        self.smoothing = smoothing

    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        # RBFInterpolator needs at least as many points as its polynomial
        # tail; standardizing inputs keeps distances well-scaled.
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0)
        self._std[self._std == 0.0] = 1.0
        Xs = (X - self._mean) / self._std
        self._rbf = RBFInterpolator(
            Xs, Y, kernel=self.kernel, smoothing=self.smoothing
        )

    def _predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self._mean) / self._std
        return np.asarray(self._rbf(Xs), dtype=float).reshape(X.shape[0], -1)


class TreeEnsembleModel(SurrogateModel):
    name = "tree_ensemble"

    def __init__(
        self, n_estimators: int = 200, random_state: int | None = 0
    ) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self._rf = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=self.random_state
        )
        # RandomForestRegressor accepts (n, 1) but warns; squeeze for the
        # single-target case and remember to reshape on predict.
        self._single = Y.shape[1] == 1
        self._rf.fit(X, Y.ravel() if self._single else Y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        pred = self._rf.predict(X)
        return np.asarray(pred, dtype=float).reshape(X.shape[0], -1)


# A factory per model keeps the registry free of fitted state and makes
# each preparation run build fresh instances.
_FACTORIES: dict[str, Callable[[], SurrogateModel]] = {
    "polynomial": PolynomialModel,
    "rbf": RBFModel,
    "tree_ensemble": TreeEnsembleModel,
}


def default_portfolio() -> list[str]:
    return ["polynomial", "rbf", "tree_ensemble"]


def build_portfolio(names: list[str] | None = None) -> list[SurrogateModel]:
    """Instantiate fresh models for the requested names (or the default)."""
    names = names or default_portfolio()
    unknown = [n for n in names if n not in _FACTORIES]
    if unknown:
        raise ValueError(
            f"unknown model(s) {unknown}; available: {sorted(_FACTORIES)}"
        )
    return [_FACTORIES[n]() for n in names]
