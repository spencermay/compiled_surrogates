"""The surrogate-model portfolio.

Each candidate wraps an existing library estimator behind one small common
interface (``fit`` / ``predict``), so preparation can treat them
uniformly and so swapping a backend later (e.g. a GPyTorch GP for online
rank-1 updates) is a change in one class, not in the pipeline:

* ``PolynomialModel`` -- linear/polynomial baseline (ridge on polynomial
  features). Cheap; a sensible floor.
* ``RBFModel`` -- radial-basis interpolator/smoother
  (``scipy.interpolate.RBFInterpolator``). Smooth low-dimensional fits.
* ``TreeEnsembleModel`` -- random forest. Non-smooth / piecewise
  responses, little tuning.
* ``GaussianProcessModel`` -- ``sklearn`` GP regression. Strong with few
  samples in low dimension, with calibrated smoothness. Gated to small
  input dimension and sample count (see ``build_portfolio``): GPs scale as
  O(n^3) in samples and their kernels weaken as dimension grows.
* ``MLPModel`` -- ``sklearn`` multilayer perceptron. A small neural
  baseline for flat parameter vectors.

Each model maps a feature matrix ``X`` (n_samples x n_features) to a
target matrix ``Y`` (n_samples x n_targets). Multi-output targets are
supported so scalar and small-vector outputs both work; large-output
compression (e.g. PCA / wavelets with reconstruction loss) is a later
concern.

A convolutional model is intentionally absent: a CNN needs structured
(grid/sequence) inputs to convolve over, which the current flat-vector
parameter inputs do not provide. It arrives when structured inputs do.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

__all__ = [
    "SurrogateModel",
    "PolynomialModel",
    "RBFModel",
    "TreeEnsembleModel",
    "GaussianProcessModel",
    "MLPModel",
    "default_portfolio",
    "build_portfolio",
    "GP_MAX_DIM",
    "GP_MAX_SAMPLES",
]

# Gates for the Gaussian process (both configurable via build_portfolio).
GP_MAX_DIM = 8
"""GP is offered only when the input feature dimension is <= this."""
GP_MAX_SAMPLES = 2000
"""GP is offered only when the training sample count is <= this (O(n^3))."""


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


class GaussianProcessModel(SurrogateModel):
    name = "gaussian_process"

    def __init__(self, random_state: int | None = 0, n_restarts: int = 2) -> None:
        super().__init__()
        self.random_state = random_state
        self.n_restarts = n_restarts

    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        # Standardize inputs so one anisotropic length scale per dimension
        # starts from a comparable footing; a constant * RBF captures the
        # signal and a white kernel absorbs residual noise. Bounds are
        # wide so the optimizer rarely pins against them on easy data.
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0)
        self._std[self._std == 0.0] = 1.0
        Xs = (X - self._mean) / self._std
        d = Xs.shape[1]
        kernel = ConstantKernel(1.0, (1e-3, 1e6)) * RBF(
            length_scale=np.ones(d), length_scale_bounds=(1e-3, 1e3)
        ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e1))
        self._gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=self.n_restarts,
            random_state=self.random_state,
        )
        # The GP hyperparameter optimizer may not fully converge on very
        # easy or tiny data; that is a benign warning (the fitted model is
        # still usable), so suppress it rather than spam the caller's logs.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            # sklearn's GP handles multi-output natively.
            self._gp.fit(Xs, Y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self._mean) / self._std
        pred = self._gp.predict(Xs)
        return np.asarray(pred, dtype=float).reshape(X.shape[0], -1)


class MLPModel(SurrogateModel):
    name = "mlp"

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 64),
        max_iter: int = 2000,
        random_state: int | None = 0,
    ) -> None:
        super().__init__()
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.random_state = random_state

    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        # Standardize inputs; MLP training is sensitive to input scale.
        # MLPRegressor supports multi-output directly.
        self._pipe = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=self.hidden_layer_sizes,
                max_iter=self.max_iter,
                random_state=self.random_state,
            ),
        )
        self._single = Y.shape[1] == 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            self._pipe.fit(X, Y.ravel() if self._single else Y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        pred = self._pipe.predict(X)
        return np.asarray(pred, dtype=float).reshape(X.shape[0], -1)


# A factory per model keeps the registry free of fitted state and makes
# each preparation run build fresh instances.
_FACTORIES: dict[str, Callable[[], SurrogateModel]] = {
    "polynomial": PolynomialModel,
    "rbf": RBFModel,
    "tree_ensemble": TreeEnsembleModel,
    "gaussian_process": GaussianProcessModel,
    "mlp": MLPModel,
}

# Models with eligibility gates on data shape. Each predicate returns a
# skip reason string when the model should NOT be offered, else None.
def _gp_gate(n_features: int | None, n_samples: int | None) -> str | None:
    if n_features is not None and n_features > GP_MAX_DIM:
        return f"input dimension {n_features} > GP_MAX_DIM={GP_MAX_DIM}"
    if n_samples is not None and n_samples > GP_MAX_SAMPLES:
        return f"training samples {n_samples} > GP_MAX_SAMPLES={GP_MAX_SAMPLES}"
    return None


_GATES: dict[str, Callable[[int | None, int | None], str | None]] = {
    "gaussian_process": _gp_gate,
}


@dataclass
class SkippedModel:
    name: str
    reason: str


def default_portfolio() -> list[str]:
    return ["polynomial", "rbf", "tree_ensemble", "gaussian_process", "mlp"]


def build_portfolio(
    names: list[str] | None = None,
    *,
    n_features: int | None = None,
    n_samples: int | None = None,
) -> tuple[list[SurrogateModel], list[SkippedModel]]:
    """Instantiate fresh models, applying data-shape gates.

    Returns ``(models, skipped)``. A gated model (currently only the GP)
    is omitted from ``models`` and listed in ``skipped`` with a reason
    when ``n_features`` / ``n_samples`` fall outside its range, so the
    report can say it was *skipped* rather than *failed*. When the gate
    inputs are None (unknown shape), no gating is applied.

    Explicitly requesting a model by name still applies its gate: a GP
    asked for at too high a dimension is skipped, not forced.
    """
    names = names or default_portfolio()
    unknown = [n for n in names if n not in _FACTORIES]
    if unknown:
        raise ValueError(
            f"unknown model(s) {unknown}; available: {sorted(_FACTORIES)}"
        )
    models: list[SurrogateModel] = []
    skipped: list[SkippedModel] = []
    for n in names:
        gate = _GATES.get(n)
        reason = gate(n_features, n_samples) if gate else None
        if reason is not None:
            skipped.append(SkippedModel(name=n, reason=reason))
        else:
            models.append(_FACTORIES[n]())
    return models, skipped
