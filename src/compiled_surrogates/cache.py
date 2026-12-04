"""Bounded exact-result cache (LRU memoization).

Holds exact results keyed by the per-call key from ``keys.call_key``.
Eviction is least-recently-used once ``max_entries`` is exceeded. This
store exists only to avoid recomputing identical calls; it is not a
source of training labels, and its eviction does not affect the
observation store.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

__all__ = ["ExactCache"]

_MISS = object()


class ExactCache:
    def __init__(self, max_entries: int = 256) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._data: "OrderedDict[str, Any]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any:
        """Return the cached value for ``key``, or raise ``KeyError``.

        A hit moves the entry to the most-recently-used position.
        """
        value = self._data.get(key, _MISS)
        if value is _MISS:
            self.misses += 1
            raise KeyError(key)
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: str, value: Any) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)  # evict least-recently-used

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        self._data.clear()
        self.hits = 0
        self.misses = 0
