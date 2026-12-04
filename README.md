# Compiled Surrogates

A Python decorator that helps
decide whether a learned surrogate model would reduce total computation
time at an explicitly accepted approximation quality.

See `planning/design_brief.md` for the full design and scope.

## Status

Foundation layer (MVP items 1–2):

- `@surrogate` wrapping with explicit `version` and fixed `context`.
- Cache/artifact identity derived from version + context + config.
- Exact LRU memoization with snapshotting of mutable inputs/outputs.
- Bounded observation storage with reservoir or FIFO retention.
- Exact fallback and lightweight usage statistics.

Not yet implemented (next iterations): `prepare`, held-out validation,
`activate`, the model portfolio, persistence, and break-even reporting.

## Setup

```sh
make setup   # creates .venv and installs the package + dev deps
make test      # runs the test suite
```

## Example

```python
import numpy as np
from compiled_surrogates import surrogate, MemoizationPolicy, ObservationPolicy

@surrogate(
    version="v1",
    memoize=MemoizationPolicy(max_entries=256),
    observe=ObservationPolicy(max_samples=2_000, retention="reservoir"),
)
def expensive(theta):
    return float(np.sum(theta ** 2))

value = expensive(np.array([1.0, 2.0]))   # exact, recorded
value = expensive(np.array([1.0, 2.0]))   # served from cache

expensive.cache_info()        # hits/misses/entries
expensive.observation_info()  # retained/seen/retention
expensive.observations        # recorded (inputs, output, cost, provenance)
```
