"""Surrogate models and the backend-agnostic model protocol.

A *surrogate model*, to this project, is anything satisfying a small
protocol expressed in NumPy -- deliberately **not** the scikit-learn
estimator API, so that any backend (scikit-learn, xgboost, a PyTorch or
JAX model behind an adapter) can play:

* ``fit(X, Y) -> self``   -- X is (n, d), Y is (n, t); both NumPy arrays.
* ``predict(X) -> array`` -- returns (n, t).
* ``fresh() -> model``    -- an unfitted copy, so preparation and the
  learning-curve sweep can refit without leaking state between runs.
* ``name``                -- a stable identifier.

``SurrogateModel`` is the base implementing the NumPy-level Y-reshaping
(accept 1-D or 2-D targets, predict back in the same shape); backends
subclass it or are adapted into it. ``SklearnModel`` is the adapter for
scikit-learn-protocol estimators (anything that is a
``sklearn.base.BaseEstimator`` -- which includes xgboost, lightgbm, and
skorch, since they subclass it). A future ``TorchModel`` would be another
adapter, converting tensors at the boundary, with no change to the core.

Built-in portfolio (each wraps a library estimator through this protocol):

* ``PolynomialModel`` -- ridge on polynomial features. Cheap floor.
* ``RBFModel`` -- scipy radial-basis interpolator. Smooth low-dim fits.
* ``TreeEnsembleModel`` -- random forest. Non-smooth / piecewise.
* ``GaussianProcessModel`` -- scikit-learn GP. Strong with few samples in
  low dimension; gated to small input dimension and sample count.
* ``MLPModel`` -- scikit-learn multilayer perceptron. Small neural
  baseline for flat parameter vectors.

Multi-output targets are supported (scalar and small-vector outputs);
large-output compression (PCA / wavelets with reconstruction loss) is a
later concern. A convolutional model is intentionally absent: a CNN needs
structured (grid/sequence) inputs, which flat parameter vectors do not
provide.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.base import BaseEstimator, clone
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
    "SklearnModel",
    "PolynomialModel",
    "RBFModel",
    "TreeEnsembleModel",
    "GaussianProcessModel",
    "MLPModel",
    "as_surrogate_model",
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
    """Base for a fittable, predictable surrogate (the model protocol).

    Subclasses set ``name``, implement ``_fit`` / ``_predict`` on a 2-D
    ``Y``, and implement ``fresh`` to return an unfitted copy. The base
    handles the NumPy-level target reshaping so 1-D and 2-D targets both
    work and predictions come back in the caller's shape.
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

    def fresh(self) -> "SurrogateModel":
        """Return an unfitted copy of this model (for refitting).

        Default implementation reconstructs from the keyword arguments the
        subclass records in ``self._init_kwargs``; subclasses with simple
        ``__init__`` signatures get this for free by calling
        ``self._remember(...)`` in their ``__init__``.
        """
        return type(self)(**getattr(self, "_init_kwargs", {}))

    def _remember(self, **kwargs: Any) -> None:
        """Record constructor kwargs so ``fresh`` can rebuild the model."""
        self._init_kwargs = kwargs

    # subclass hooks
    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError

    def _predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class SklearnModel(SurrogateModel):
    """Adapter for a scikit-learn-protocol estimator.

    Wraps any estimator following the scikit-learn API (a
    ``BaseEstimator``, which includes xgboost / lightgbm / skorch).
    ``fresh`` uses ``sklearn.clone`` to get an unfitted copy with the same
    hyperparameters, falling back to ``deepcopy`` for estimators that are
    clonable in practice but not strictly API-conformant. The estimator
    may be given as an instance (cloned each ``fresh``) or a zero-arg
    factory (called each ``fresh``).

    This class is the *only* place the scikit-learn estimator API is
    assumed; the rest of the system speaks the NumPy model protocol.
    """

    def __init__(
        self,
        estimator: Any,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self._estimator_spec = estimator
        self.name = name or self._derive_name(estimator)

    @staticmethod
    def _derive_name(estimator: Any) -> str:
        if callable(estimator) and not isinstance(estimator, BaseEstimator):
            # a factory: name after what it builds, if cheap to introspect
            return getattr(estimator, "__name__", "sklearn_model")
        return type(estimator).__name__

    def _new_estimator(self) -> Any:
        spec = self._estimator_spec
        if isinstance(spec, BaseEstimator):
            try:
                return clone(spec)
            except Exception:
                return copy.deepcopy(spec)
        if callable(spec):  # zero-arg factory
            return spec()
        raise TypeError(
            "SklearnModel needs a scikit-learn estimator instance or a "
            f"zero-arg factory; got {type(spec).__name__}"
        )

    def fresh(self) -> "SklearnModel":
        return SklearnModel(self._estimator_spec, name=self.name)

    def _fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self._est = self._new_estimator()
        # Single-target: pass 1-D y, which every regressor accepts; keep
        # 2-D for multi-target and let the estimator raise if it cannot do
        # multi-output (that surfaces as a graceful candidate failure).
        self._single = Y.shape[1] == 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            self._est.fit(X, Y.ravel() if self._single else Y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        pred = self._est.predict(X)
        return np.asarray(pred, dtype=float).reshape(X.shape[0], -1)


class PolynomialModel(SurrogateModel):
    name = "polynomial"

    def __init__(self, degree: int = 2, alpha: float = 1e-6) -> None:
        super().__init__()
        self._remember(degree=degree, alpha=alpha)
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
        self._remember(kernel=kernel, smoothing=smoothing)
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
        self._remember(n_estimators=n_estimators, random_state=random_state)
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
        self._remember(random_state=random_state, n_restarts=n_restarts)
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
        self._remember(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=random_state,
        )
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


# A factory per built-in name. Fresh instances keep fitted state out of
# the portfolio registry.
_FACTORIES: dict[str, Callable[[], SurrogateModel]] = {
    "polynomial": PolynomialModel,
    "rbf": RBFModel,
    "tree_ensemble": TreeEnsembleModel,
    "gaussian_process": GaussianProcessModel,
    "mlp": MLPModel,
}

# Data-shape gates keyed by built-in name. Each predicate returns a skip
# reason string when the model should NOT be offered, else None.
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


def as_surrogate_model(spec: Any) -> SurrogateModel:
    """Resolve one model spec to a ``SurrogateModel``, dispatching by type.

    * a ``SurrogateModel`` (ours, or a custom backend adapter) -> used as
      is, so any backend drops straight in;
    * a built-in name string -> the registry factory;
    * a scikit-learn-protocol estimator (``BaseEstimator`` -- includes
      xgboost / lightgbm / skorch) -> wrapped in ``SklearnModel``;
    * anything else -> an error asking for an explicit adapter, rather
      than guessing how to rebuild or refit an unknown object.

    The type test (not duck typing) is deliberate: a non-scikit-learn
    object that merely happens to have ``fit`` / ``predict`` (e.g. a raw
    PyTorch module) is *not* auto-wrapped, because the scikit-learn
    ``fresh`` path would not work for it; it must come as a
    ``SurrogateModel`` adapter.
    """
    if isinstance(spec, SurrogateModel):
        return spec
    if isinstance(spec, str):
        if spec not in _FACTORIES:
            raise ValueError(
                f"unknown model name {spec!r}; built-ins: {sorted(_FACTORIES)}"
            )
        return _FACTORIES[spec]()
    if isinstance(spec, BaseEstimator):
        return SklearnModel(spec)
    raise TypeError(
        f"cannot use {type(spec).__name__} as a surrogate model; pass a "
        "built-in name, a scikit-learn-protocol estimator, or a "
        "SurrogateModel adapter (e.g. for a PyTorch backend)"
    )


def default_portfolio() -> list[str]:
    return ["polynomial", "rbf", "tree_ensemble", "gaussian_process", "mlp"]


def build_portfolio(
    specs: list[Any] | None = None,
    *,
    n_features: int | None = None,
    n_samples: int | None = None,
) -> tuple[list[SurrogateModel], list[SkippedModel]]:
    """Resolve a mixed list of model specs to fresh models, applying gates.

    ``specs`` may mix built-in name strings, scikit-learn-protocol
    estimators, and ``SurrogateModel`` adapters (see ``as_surrogate_model``).
    Defaults to the built-in portfolio.

    Returns ``(models, skipped)``. A gated built-in (currently only the
    GP, by name) is omitted and listed in ``skipped`` with a reason when
    ``n_features`` / ``n_samples`` fall outside its range, so the report
    can say it was *skipped* rather than *failed*. Gates key on built-in
    names only; a user-supplied estimator is never silently dropped (if it
    is a poor fit for the data shape, that surfaces as a candidate
    failure, not a skip).
    """
    specs = specs if specs is not None else default_portfolio()
    models: list[SurrogateModel] = []
    skipped: list[SkippedModel] = []
    for spec in specs:
        gate = _GATES.get(spec) if isinstance(spec, str) else None
        reason = gate(n_features, n_samples) if gate else None
        if reason is not None:
            skipped.append(SkippedModel(name=spec, reason=reason))
        else:
            models.append(as_surrogate_model(spec))
    return models, skipped
