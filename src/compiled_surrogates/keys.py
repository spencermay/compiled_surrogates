"""Cache and artifact identity.

Two concerns live here:

* ``call_key`` turns the varying inputs of a single call into a stable,
  hashable key for the exact-result cache. Two calls with equal varying
  inputs (and equal fixed context, which is folded into the surrogate
  identity rather than the per-call key) must produce the same key.
* ``identity_digest`` turns the pieces that distinguish one wrapped
  function's artifacts from another's -- function version, fixed context,
  and relevant configuration -- into a short hex digest. Artifacts
  (caches, observation stores, models) are namespaced by this digest so
  that two functions, or two versions of one function, never collide.

Both rely on ``canonical`` to render arbitrary Python values into a
deterministic, JSON-like structure of primitives. NumPy arrays are
rendered by shape, dtype, and content so that equal arrays hash equally
regardless of identity.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

__all__ = ["canonical", "call_key", "identity_digest"]


def canonical(value: Any) -> Any:
    """Render ``value`` as a deterministic structure of primitives.

    The result contains only ``None``, ``bool``, ``int``, ``float``,
    ``str``, ``list``, and ``dict`` with string keys, so it can be fed to
    ``json.dumps(..., sort_keys=True)`` and produce byte-identical output
    for equal inputs. Types that are not JSON-native (NumPy arrays and
    scalars, tuples, sets, bytes) are converted explicitly, and the
    converted form is tagged so that, for example, a list and a tuple with
    the same elements do not collide.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        # Normalize -0.0 to 0.0 and NaN to a stable token so equal floats
        # (and equal NaNs, which compare unequal under ``==``) key alike.
        if value != value:  # NaN
            return {"__float__": "nan"}
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, np.generic):
        return canonical(value.item())
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "data": value.tolist(),
            }
        }
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    if isinstance(value, dict):
        # Keys are coerced to strings; non-string keys are rare in this
        # setting and a stable repr keeps them distinguishable.
        return {
            "__dict__": [
                [canonical(k), canonical(v)]
                for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))
            ]
        }
    if isinstance(value, (list, tuple)):
        tag = "__list__" if isinstance(value, list) else "__tuple__"
        return {tag: [canonical(v) for v in value]}
    if isinstance(value, (set, frozenset)):
        return {"__set__": sorted(repr(canonical(v)) for v in value)}
    raise TypeError(
        f"cannot canonicalize value of type {type(value).__name__!r}; "
        "supported types are primitives, numpy arrays, and nested "
        "lists/tuples/dicts/sets of those"
    )


def _digest(obj: Any) -> str:
    payload = json.dumps(canonical(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def call_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Stable key for one call's varying inputs.

    ``args`` and ``kwargs`` are the already-separated varying inputs for a
    call (fixed context must be removed before calling this). The key is a
    hex digest so it is hashable, compact, and safe as a filename
    component.
    """
    return _digest({"args": list(args), "kwargs": kwargs})


def identity_digest(
    *,
    version: str,
    context: dict[str, Any] | None,
    config: dict[str, Any] | None = None,
) -> str:
    """Short digest distinguishing one wrapped function's artifacts.

    Includes the function version, the fixed context, and any
    configuration that changes what an artifact means. The domain and
    preprocessing are added by later components as they are introduced;
    they thread through ``config``.
    """
    return _digest(
        {
            "version": version,
            "context": context or {},
            "config": config or {},
        }
    )[:16]
