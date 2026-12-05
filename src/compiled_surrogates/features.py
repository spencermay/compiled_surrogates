"""Flattening of varying inputs and outputs into fixed-length rows.

A surrogate learns a map from the varying inputs (the low-dimensional
parameters) to the output. To fit a model we need each observation's
varying inputs as a fixed-length numeric feature row, and each output as
a fixed-length numeric target row.

Fixed context is *not* part of the feature row: it is held constant
across a usage pattern and distinguishes artifacts rather than varying
within them, so it never enters ``X``. The decorator removes context
before these functions see anything.

``flatten`` turns one value (scalar, sequence, or array) into a 1-D
float vector. ``feature_row`` concatenates the flattened positional and
keyword varying inputs into a single row, with keyword inputs ordered by
name so the layout is stable across calls. Rows must have a consistent
length across observations; ``stack_rows`` enforces that and raises an
informative error otherwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["flatten", "feature_row", "stack_rows", "input_shapes"]


def input_shapes(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[int, ...], ...]:
    """Native shapes of a call's varying inputs, in feature-row order.

    Flattening discards the geometry of a structured input (a 20x20 grid
    becomes 400 flat features). Structure-aware models (e.g. a CNN) need
    that geometry back, so we record each varying input's native array
    shape alongside the flat row. Positional inputs first, then keyword
    inputs sorted by name -- the same order ``feature_row`` uses.
    """
    shapes: list[tuple[int, ...]] = []
    for a in args:
        shapes.append(tuple(np.asarray(a, dtype=float).shape))
    for name in sorted(kwargs):
        shapes.append(tuple(np.asarray(kwargs[name], dtype=float).shape))
    return tuple(shapes)


def flatten(value: Any) -> np.ndarray:
    """Return ``value`` as a 1-D float array.

    Scalars become length-1 vectors; arrays and sequences are raveled.
    Non-numeric content raises ``TypeError`` via NumPy's conversion.
    """
    arr = np.asarray(value, dtype=float)
    return arr.reshape(-1)


def feature_row(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> np.ndarray:
    """Build one fixed-length feature row from a call's varying inputs.

    Positional inputs are laid out in order, then keyword inputs sorted by
    name. The decorator has already stripped fixed-context arguments, so
    everything here is a varying input.
    """
    parts: list[np.ndarray] = [flatten(a) for a in args]
    for name in sorted(kwargs):
        parts.append(flatten(kwargs[name]))
    if not parts:
        return np.empty(0, dtype=float)
    return np.concatenate(parts)


def stack_rows(rows: list[np.ndarray], *, what: str) -> np.ndarray:
    """Stack equal-length rows into a 2-D array.

    Raises ``ValueError`` with a clear message if the rows disagree in
    length, which signals that the varying-input or output shape was not
    fixed across observations (outside the supported scope).
    """
    if not rows:
        return np.empty((0, 0), dtype=float)
    lengths = {r.shape[0] for r in rows}
    if len(lengths) != 1:
        raise ValueError(
            f"{what} have inconsistent lengths {sorted(lengths)}; the "
            "surrogate requires a fixed-dimensional {what} across all "
            "observations"
        )
    return np.vstack(rows)
