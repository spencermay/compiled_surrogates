"""Bounded observation store.

Each observation records the varying inputs of a call, the exact output,
the wall-clock cost of producing it, and provenance. Observations are the
only default source of training labels, so this store is retained
independently of the exact cache: evicting a cached result never removes
its observation.

Capacity is bounded. Two retention strategies are offered:

* ``"reservoir"`` -- uniform random sample of the full stream (Algorithm
  R). Once full, a new observation replaces a uniformly chosen existing
  one with probability ``capacity / seen``. This keeps the retained set
  representative of the whole usage history, not just the recent tail.
* ``"fifo"`` -- keep the most recent ``capacity`` observations.

``seen`` counts every observation offered, including those not retained,
so usage statistics and reservoir probabilities remain correct after
eviction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Observation", "ObservationStore"]


@dataclass(frozen=True)
class Observation:
    key: str
    """The per-call key (ties an observation back to a specific input)."""
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    output: Any
    cost_s: float
    """Wall-clock seconds to compute the exact output."""
    provenance: str = "observed"
    """How the evaluation arose: ``"observed"`` (real usage) or
    ``"sampled"`` (generated during preparation)."""
    meta: dict[str, Any] = field(default_factory=dict)


class ObservationStore:
    def __init__(
        self,
        max_samples: int = 2_000,
        retention: str = "reservoir",
        *,
        seed: int | None = None,
    ) -> None:
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        if retention not in ("reservoir", "fifo"):
            raise ValueError("retention must be 'reservoir' or 'fifo'")
        self.max_samples = max_samples
        self.retention = retention
        self._items: list[Observation] = []
        self._rng = np.random.default_rng(seed)
        self.seen = 0
        """Total observations offered, including evicted/skipped ones."""

    def add(self, obs: Observation) -> None:
        self.seen += 1
        if len(self._items) < self.max_samples:
            self._items.append(obs)
            return
        if self.retention == "fifo":
            self._items.pop(0)
            self._items.append(obs)
            return
        # reservoir (Algorithm R): replace a random slot with prob cap/seen
        j = int(self._rng.integers(0, self.seen))
        if j < self.max_samples:
            self._items[j] = obs

    def all(self) -> list[Observation]:
        """Snapshot of currently retained observations."""
        return list(self._items)

    def resize(self, max_samples: int) -> None:
        """Change the retained-sample capacity in place.

        Growing keeps everything. Shrinking trims to the most recent
        ``max_samples`` observations (a deterministic, information-cheap
        choice; ``seen`` is unchanged so the reservoir probability stays
        correct for future additions).
        """
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        self.max_samples = max_samples
        if len(self._items) > max_samples:
            self._items = self._items[-max_samples:]

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self.seen = 0
