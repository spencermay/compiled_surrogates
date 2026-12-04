# Compiled Surrogates

A Python decorator that helps
decide whether a learned surrogate model would reduce total computation
time at an explicitly accepted approximation quality.

See `planning/design_brief.md` for the full design and scope.

## Status

MVP items 1–5:

- `@surrogate` wrapping with explicit `version` and fixed `context`.
- Cache/artifact identity derived from version + context + config.
- `context_params`: fixed-context arguments excluded from the cache key
  and the surrogate's feature matrix.
- Exact LRU memoization with snapshotting of mutable inputs/outputs.
- Bounded observation storage with reservoir or FIFO retention.
- `prepare`: observed-only fitting of a three-model portfolio
  (polynomial, RBF, tree ensemble) with held-out validation and an
  inspectable report (`accepted`, `ranked`, `best`, `summary`).
- `activate(model_id)` / `deactivate()`: route eligible inputs to a
  prepared surrogate; ineligible inputs fall back to exact execution.
  Eligibility is an implicit union-of-balls region around the training
  points. Surrogate predictions are not cached or recorded as labels.
- Persistent model registry (`cache_dir`, default `model_cache/`):
  `prepare` saves each fitted candidate (model, training features,
  validation results including held-out predictions); `activate` loads a
  model by id from disk when it was not prepared in the current process.

Not yet implemented (next iterations): break-even reporting, and the
Gaussian-process / MLP / neural models.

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
