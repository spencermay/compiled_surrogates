"""Held-out validation metrics.

All metrics are computed on predictions for samples the model did not see
during fitting. Each ``CandidateResult`` keeps the raw held-out
predictions and truths so threshold summaries can be recomputed for a new
target without refitting (as the design brief requires).

Metrics:

* ``rmse`` -- root mean squared error over all targets and samples.
* ``nrmse`` -- RMSE normalized by an output scale. The scale is the
  standard deviation of the held-out truths; when that is near zero (a
  near-constant output) it falls back to the mean absolute level, and if
  that is also near zero the normalized value is reported as ``inf`` with
  a flag rather than dividing by zero.
* ``max_error`` -- largest absolute error on any held-out sample/target.
* ``exceedance(threshold)`` -- fraction of held-out absolute errors above
  a user-defined threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Metrics", "compute_metrics"]

_EPS = 1e-12


@dataclass
class Metrics:
    n: int
    rmse: float
    nrmse: float
    nrmse_degenerate: bool
    max_error: float
    output_scale: float
    y_true: np.ndarray
    y_pred: np.ndarray

    def exceedance(self, threshold: float) -> float:
        """Fraction of held-out absolute errors exceeding ``threshold``."""
        if self.n == 0:
            return float("nan")
        err = np.abs(self.y_pred - self.y_true)
        return float(np.mean(err > threshold))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    y_true = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(len(y_pred), -1)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )
    n = y_true.shape[0]
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2))) if n else float("nan")
    max_error = float(np.max(np.abs(err))) if n else float("nan")

    scale = float(np.std(y_true)) if n else 0.0
    degenerate = False
    if scale < _EPS:
        scale = float(np.mean(np.abs(y_true))) if n else 0.0
        degenerate = True
    if scale < _EPS:
        nrmse = float("inf")
    else:
        nrmse = rmse / scale
    return Metrics(
        n=n,
        rmse=rmse,
        nrmse=nrmse,
        nrmse_degenerate=degenerate,
        max_error=max_error,
        output_scale=scale,
        y_true=y_true,
        y_pred=y_pred,
    )
