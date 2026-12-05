# Minimal Use Case

The shortest path to using Compiled Surrogates in an analysis pipeline:
**wrap, use normally, diagnose, activate.**

```python
import numpy as np
from compiled_surrogates import surrogate

# 1. Wrap your expensive, deterministic function.
@surrogate(version="v1")
def expensive(theta):
    ...                      # your real computation
    return result            # a scalar or a fixed-length numeric vector

# 2. Use it exactly as before, throughout your analysis.
#    Calls return exact results and are recorded as training data.
for theta in parameter_values:
    y = expensive(theta)

# 3. Ask whether a surrogate is worth it.
report = expensive.diagnose(acceptance={"metric": "nrmse", "threshold": 0.05})
print(report.summary())      # verdict + reasoning + suggested settings

# 4. If recommended, switch it on. Future in-region calls are approximated;
#    everything else still runs exactly.
if report.verdict.value == "use_surrogate":
    expensive.activate(report.model_id)
```

That is the whole loop. Steps 1–2 are all you need to start; steps 3–4
are the payoff once enough data has accumulated. If the verdict is
`use_memoization` or `use_exact`, you do nothing — the package is telling
you a surrogate would not help, and ordinary calls already benefit from
caching.

---

## Options you can set (all optional)

### On the decorator — how the function is wrapped

```python
from compiled_surrogates import (
    surrogate, MemoizationPolicy, ObservationPolicy, AutoPolicy,
)

@surrogate(
    version="v1",              # REQUIRED. bump when the function changes,
                               #   so old cached/learned artifacts don't apply
    context_params=["data"],   # names of fixed-context args (e.g. a dataset):
                               #   excluded from the surrogate's inputs
    memoize=MemoizationPolicy(
        max_entries=256,       # exact-result cache size
    ),
    observe=ObservationPolicy(
        max_samples=2_000,     # how many training observations to retain
        retention="reservoir", # "reservoir" (uniform sample) or "fifo"
    ),
    cache_dir="model_cache",   # where prepared models are persisted
    automation=None,           # opt-in live automation (see below)
)
def expensive(theta, data):
    ...
```

### On `diagnose` / `prepare` — how candidates are evaluated

```python
report = expensive.diagnose(
    acceptance={"metric": "nrmse",  # "rmse", "nrmse", or "max_error"
                "threshold": 0.05}, # accept a surrogate only below this
    models=None,                    # None = default portfolio; or a list
                                    #   of names / estimators / your models
    learning_curve=True,           # also forecast "how much more data?"
)
```

`prepare` exposes the fuller controls (`diagnose` wraps it):

```python
report = expensive.prepare(
    models=["polynomial", "gaussian_process"],  # pick the portfolio
    cross_validation=5,         # k-fold selection (default None = 1 split)
    error_target=0.05,          # drives output compression level
    learning_curve=True,        # cost-to-target forecast
    # --- active sampling: gather NEW exact evaluations from a domain ---
    data_source="observed",     # or "sampled" / "observed+sampled"
    domain=None,                # a Box over the inputs (required to sample)
    max_new_exact_calls=0,      # budget of new exact calls
    wall_time_budget_s=None,    # wall-clock budget for the whole prepare
)
```

### Reading the report

```python
report.verdict.value          # "use_surrogate" / "use_memoization" / "use_exact"
report.best()                 # the best candidate (cost-aware tie-break)
report.accepted(metric="nrmse", threshold=0.02)   # meets this bar?
report.summary()              # human-readable candidates + break-even
report.forecast_table()       # cost-to-target table (if learning_curve=True)
```

### Applying the suggested configuration

`diagnose` also returns measured settings (cache size, model to pin) you
can apply to the live function without editing the decorator:

```python
expensive.apply_config(report.suggested_config)
```

### Opt-in live automation

```python
@surrogate(version="v1", automation=AutoPolicy(
    prepare_every=200,         # re-prepare after 200 new exact observations
    acceptance={"metric": "nrmse", "threshold": 0.05},  # auto-activate
                               #   only when this passes (None = never)
    audit_every=100,           # re-check against the exact function
))
def expensive(theta):
    ...
```

With automation on, you never call `diagnose`/`activate` yourself — the
function prepares, switches, and audits itself as data accumulates, all
budgeted and fail-safe.

### Human-in-the-loop review

If you'd rather decide yourself at intervals, use a `ReviewPolicy`: every
`every` calls the function pauses, prints the report, and prompts you to
accept a model, decline, or compute a learning-curve forecast.

```python
from compiled_surrogates import surrogate, ReviewPolicy

@surrogate(version="v1", review=ReviewPolicy(
    every=100,          # checkpoint every 100 calls (all calls counted)
    min_samples=20,     # don't prompt until enough data has accumulated
    learning_curve=False,  # include forecasts in the first report?
))
def expensive(theta):
    ...

for theta in parameter_values:
    expensive(theta)    # pauses at call 100, 200, ... to ask you
```

At the prompt you can pick a candidate by number, `Y` to accept the best,
`N` for "not now" (keep going, ask again at the next checkpoint), `M` to
use memoization only (no surrogate — deactivates any active one and stops
prompting), or `L` to compute learning-curve forecasts and re-prompt.
Accepting a model or choosing memoization-only ends the review; `N` does
not. The checkpoint only appears on
an interactive terminal — in a batch job or test (no TTY) it is skipped
entirely, so the policy is safe to leave on.
