"""Persistent model registry.

A prepared surrogate should survive the process that prepared it: a later
run must be able to ``activate`` a model by id without re-running
``prepare``. This module is the on-disk store behind that.

Layout, rooted at the registry directory (default ``model_cache/``)::

    <root>/<identity>/<model_id_safe>/
        bundle.joblib   fitted model + training features (binary)
        meta.json       ids, output template, validation results, timings

The split is deliberate. The fitted sklearn/scipy object and the training
feature matrix are binary and go through joblib. Everything a human or a
report wants to read -- ids, metrics, held-out predictions, timings -- is
plain JSON, so artifacts are inspectable without loading the model.

Held-out predictions are stored so threshold summaries can be recomputed
for a new error target without retraining, as the design brief requires.

The artifact identity already distinguishes functions and versions (it is
the first path component and the ``model_id`` prefix), so models from
different functions or versions never collide on disk.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .breakeven import BreakEven
from .report import CandidateResult
from .validation import Metrics

__all__ = ["Registry", "DEFAULT_ROOT"]

DEFAULT_ROOT = "model_cache"


def _safe(model_id: str) -> str:
    """Filesystem-safe directory name for a model id."""
    return model_id.replace(":", "__").replace("/", "_")


class Registry:
    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)

    # -- paths ------------------------------------------------------------

    def _dir(self, identity: str, model_id: str) -> Path:
        return self.root / identity / _safe(model_id)

    # -- write ------------------------------------------------------------

    def save(self, identity: str, cand: CandidateResult) -> Path:
        """Persist one successful candidate; return its directory.

        Raises ``ValueError`` for a failed candidate (nothing to save) or
        one missing its fitted model / training features.
        """
        if not cand.ok or cand.model is None or cand.train_X is None:
            raise ValueError(
                f"candidate {cand.model_id!r} is not a saveable fitted model"
            )
        d = self._dir(identity, cand.model_id)
        d.mkdir(parents=True, exist_ok=True)

        # Training features are always joblib-saved (numpy, cheap). The
        # model itself uses its own save_to hook when it has one (e.g. a
        # torch module writing a state_dict), else joblib pickles it.
        joblib.dump(np.asarray(cand.train_X), d / "train_X.joblib")
        custom_persist = bool(cand.model.save_to(d))
        if not custom_persist:
            joblib.dump(cand.model, d / "model.joblib")

        meta = {
            "model_id": cand.model_id,
            "model_name": cand.model_name,
            "identity": identity,
            "custom_persist": custom_persist,
            "output_shape": list(cand.output_shape),
            "output_scalar": bool(cand.output_scalar),
            "n_train": cand.n_train,
            "n_validation": cand.n_validation,
            "fit_time_s": cand.fit_time_s,
            "predict_time_s": cand.predict_time_s,
            "metrics": _metrics_to_json(cand.metrics),
            "break_even": _break_even_to_json(cand.break_even),
            "domain_spec": (
                {k: [list(p) for p in v] for k, v in cand.domain_spec.items()}
                if cand.domain_spec
                else None
            ),
            "domain_vectors": list(cand.domain_vectors),
        }
        tmp = d / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(d / "meta.json")  # atomic-ish: never a half-written meta
        return d

    # -- read -------------------------------------------------------------

    def has(self, identity: str, model_id: str) -> bool:
        d = self._dir(identity, model_id)
        return (d / "meta.json").exists()

    def list_ids(self, identity: str) -> list[str]:
        """Model ids persisted for one function identity."""
        base = self.root / identity
        if not base.is_dir():
            return []
        ids = []
        for child in base.iterdir():
            meta = child / "meta.json"
            if meta.exists():
                ids.append(json.loads(meta.read_text())["model_id"])
        return sorted(ids)

    def load(self, identity: str, model_id: str) -> CandidateResult:
        """Reconstruct a ``CandidateResult`` from disk.

        Raises ``KeyError`` if the model is not present.
        """
        d = self._dir(identity, model_id)
        if not self.has(identity, model_id):
            raise KeyError(
                f"no persisted model {model_id!r} under identity {identity!r}"
            )
        meta = json.loads((d / "meta.json").read_text())
        train_X = joblib.load(d / "train_X.joblib")
        if meta.get("custom_persist"):
            # Rebuild a fresh instance of the right model type and let it
            # reconstruct itself from its own artifacts.
            from .models import build_portfolio

            model = build_portfolio([meta["model_name"]])[0][0]
            model.load_from(d)
        else:
            model = joblib.load(d / "model.joblib")
        return CandidateResult(
            model_id=meta["model_id"],
            model_name=meta["model_name"],
            metrics=_metrics_from_json(meta["metrics"]),
            fit_time_s=meta["fit_time_s"],
            predict_time_s=meta["predict_time_s"],
            n_train=meta["n_train"],
            n_validation=meta["n_validation"],
            model=model,
            train_X=train_X,
            output_shape=tuple(meta["output_shape"]),
            output_scalar=meta["output_scalar"],
            break_even=_break_even_from_json(meta.get("break_even")),
            domain_spec=(
                {
                    k: [tuple(p) for p in v]
                    for k, v in meta["domain_spec"].items()
                }
                if meta.get("domain_spec")
                else None
            ),
            domain_vectors=tuple(meta.get("domain_vectors", [])),
        )

    # -- delete -----------------------------------------------------------

    def delete(self, identity: str, model_id: str) -> bool:
        """Remove a persisted model; return whether it existed."""
        d = self._dir(identity, model_id)
        if d.is_dir():
            shutil.rmtree(d)
            return True
        return False


def _metrics_to_json(m: Metrics | None) -> dict[str, Any] | None:
    if m is None:
        return None
    return {
        "n": m.n,
        "rmse": m.rmse,
        "nrmse": m.nrmse,
        "nrmse_degenerate": m.nrmse_degenerate,
        "max_error": m.max_error,
        "output_scale": m.output_scale,
        # Held-out predictions and truths, so exceedance() at a new
        # threshold is recomputable without refitting.
        "y_true": np.asarray(m.y_true).tolist(),
        "y_pred": np.asarray(m.y_pred).tolist(),
    }


def _metrics_from_json(d: dict[str, Any] | None) -> Metrics | None:
    if d is None:
        return None
    return Metrics(
        n=d["n"],
        rmse=d["rmse"],
        nrmse=d["nrmse"],
        nrmse_degenerate=d["nrmse_degenerate"],
        max_error=d["max_error"],
        output_scale=d["output_scale"],
        y_true=np.asarray(d["y_true"], dtype=float),
        y_pred=np.asarray(d["y_pred"], dtype=float),
    )


def _break_even_to_json(b: BreakEven | None) -> dict[str, Any] | None:
    if b is None:
        return None
    return {
        "c_exact": b.c_exact,
        "c_pred": b.c_pred,
        "prep_cost_s": b.prep_cost_s,
        "repeat_rate": b.repeat_rate,
        "p_ood_hist": b.p_ood_hist,
        "n_ood_eval": b.n_ood_eval,
        "baseline_per_call_s": b.baseline_per_call_s,
        "surrogate_best_per_call_s": b.surrogate_best_per_call_s,
        "surrogate_real_per_call_s": b.surrogate_real_per_call_s,
        "breakeven_calls_best": b.breakeven_calls_best,
        "breakeven_calls_real": b.breakeven_calls_real,
        "ood_supported": b.ood_supported,
    }


def _break_even_from_json(d: dict[str, Any] | None) -> BreakEven | None:
    if d is None:
        return None
    return BreakEven(**d)
