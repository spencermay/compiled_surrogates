# Bring Your Own Estimator

The package is not tied to its built-in models or to scikit-learn. Its
core speaks a small, backend-agnostic contract expressed in NumPy, so you
can plug in any model — a scikit-learn estimator, an xgboost/lightgbm
model, or a completely custom backend (PyTorch, JAX, your own code) — and
it gets the full lifecycle (validation, break-even, eligibility,
persistence) for free.

You pass models to `prepare`/`diagnose` via the `models=[...]` list, which
accepts a mix of:

- built-in names: `"polynomial"`, `"rbf"`, `"tree_ensemble"`,
  `"gaussian_process"`, `"mlp"`, `"cnn"`;
- any scikit-learn-protocol estimator (auto-wrapped);
- any object satisfying the `SurrogateModel` contract (used as-is).

## Case 1 — a scikit-learn estimator (zero extra work)

Anything that follows the scikit-learn estimator API — including a
`Pipeline`, and third-party estimators like xgboost/lightgbm/skorch that
subclass `BaseEstimator` — is detected by type and wrapped automatically.

```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

report = expensive.prepare(models=[
    "gaussian_process",                                   # a built-in
    KNeighborsRegressor(n_neighbors=5),                   # a bare estimator
    make_pipeline(StandardScaler(), KNeighborsRegressor(5)),  # a Pipeline
])
```

No wrapper needed. The estimator's class name becomes the candidate name
(`KNeighborsRegressor`, `Pipeline`). It is cloned per fit, so repeated
fits (cross-validation, learning curves) never leak state, and it
persists to disk via joblib like any other model.

The auto-wrap is decided by **type**, not duck typing: an object is
wrapped only if it is a scikit-learn `BaseEstimator`. A non-scikit-learn
object that merely happens to have `fit`/`predict` is *not* guessed at —
it must come as an explicit adapter (Case 2), because the package cannot
know how to copy or refit an arbitrary object safely.

## Case 2 — a non-scikit-learn backend (the minimum contract)

For any other backend, subclass `SurrogateModel` and implement four
things. The base class handles target reshaping (1-D or 2-D `Y`), so you
work with plain NumPy arrays.

**The required contract:**

| member | what it must do |
|---|---|
| `name` | a stable string identifier (class attribute) |
| `_fit(self, X, Y)` | fit on `X` (n×d) and `Y` (n×t), both 2-D float arrays |
| `_predict(self, X)` | return predictions as an (n×t) float array |
| `fresh(self)` | return a new, **unfitted** instance of this model |

`fresh` is what lets the package refit cleanly during cross-validation
and learning-curve sweeps, so it must not carry fitted state.

```python
import numpy as np
from compiled_surrogates import surrogate, SurrogateModel

class MeanModel(SurrogateModel):
    """A trivial baseline: predict the training mean. (Replace the body
    with your real backend — a torch module, a JAX function, etc.)"""
    name = "mean_baseline"

    def _fit(self, X, Y):          # X: (n, d), Y: (n, t) float arrays
        self._mean = Y.mean(axis=0)

    def _predict(self, X):         # return (n, t)
        return np.tile(self._mean, (X.shape[0], 1))

    def fresh(self):               # a fresh, unfitted copy
        return MeanModel()

report = expensive.prepare(models=[MeanModel()])
```

That is all a new backend needs. The package will validate it, cost it,
forecast its break-even, build its eligibility region, persist it, and
let you `activate` it — identically to a built-in.

### A real backend (PyTorch sketch)

A PyTorch model follows the same four-method shape; convert tensors at
the boundary and keep torch imports lazy so the package never requires it:

```python
class TorchModel(SurrogateModel):
    name = "my_torch_net"

    def __init__(self, hidden=64, epochs=200):
        super().__init__()
        self._remember(hidden=hidden, epochs=epochs)  # so fresh() can rebuild
        self.hidden, self.epochs = hidden, epochs

    def _fit(self, X, Y):
        import torch, torch.nn as nn            # lazy import
        self._net = nn.Sequential(
            nn.Linear(X.shape[1], self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, Y.shape[1]),
        )
        # ... training loop on torch.as_tensor(X), torch.as_tensor(Y) ...

    def _predict(self, X):
        import torch
        with torch.no_grad():
            return self._net(torch.as_tensor(X, dtype=torch.float32)).numpy()

    def fresh(self):
        return TorchModel(hidden=self.hidden, epochs=self.epochs)
```

(The package's built-in `ConvNetModel` is exactly this pattern; see it for
a complete example.)

## Optional hooks (only if you need them)

These default to sensible no-ops; override only when relevant.

- **`save_to(self, directory) -> bool` / `load_from(self, directory)`** —
  custom persistence. Return `True` from `save_to` after writing your own
  artifacts (e.g. a torch `state_dict`); the registry then uses your
  `load_from` to rebuild. Return the default `False` and the model is
  joblib-pickled whole (fine for scikit-learn objects and small models).

- **`needs_input_shapes = True` + `set_input_shapes(self, shapes)`** — for
  structure-aware models (e.g. a CNN) that need the native geometry of the
  inputs (a 20×20 grid, not 400 flat features). The package records each
  input's shape and passes it in before fitting; flat models ignore this.

## Summary

- A scikit-learn-style estimator: pass it directly, nothing else to do.
- Any other backend: subclass `SurrogateModel`, implement `name`, `_fit`,
  `_predict`, `fresh`. Add `save_to`/`load_from` or `set_input_shapes`
  only if your model needs custom persistence or input geometry.

Either way, your model receives the whole approximation lifecycle — the
package's job is everything *around* the model, not the model itself.
