"""Snapshotting of mutable values before storage.

The decorator stores inputs and outputs in the exact cache and the
observation store. If those values are mutable and the caller later
mutates them, a stored copy would silently change, corrupting both the
cache (wrong key/value association) and the training labels. To prevent
that, mutable values are snapshotted (deep-copied) on the way in.

A caller who guarantees immutability can opt out per wrapped function;
that contract is enforced by the decorator, which simply skips the
snapshot. This module only provides the copy.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

__all__ = ["snapshot"]

# Types we treat as immutable and therefore safe to store by reference.
_IMMUTABLE = (type(None), bool, int, float, complex, str, bytes, frozenset)


def snapshot(value: Any) -> Any:
    """Return a value safe to store without aliasing the caller's data.

    Immutable primitives are returned as-is. NumPy arrays are copied (and
    marked read-only to catch accidental in-place writes to the stored
    copy). Everything else is deep-copied.
    """
    if isinstance(value, _IMMUTABLE):
        return value
    if isinstance(value, np.ndarray):
        out = value.copy()
        out.setflags(write=False)
        return out
    if isinstance(value, np.generic):
        return value  # numpy scalars are immutable
    if isinstance(value, tuple):
        return tuple(snapshot(v) for v in value)
    return copy.deepcopy(value)
