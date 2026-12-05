# Compiled Surrogates

A Python decorator that helps
decide whether a learned surrogate model would reduce total computation
time at an explicitly accepted approximation quality.

See `planning/design_brief.md` for the full design and scope.

## Status

MVP complete (items 1–6):

- `@surrogate` wrapping with explicit `version` and fixed `context`.
- Cache/artifact identity derived from version + context + config.
- `context_params`: fixed-context arguments excluded from the cache key
  and the surrogate's feature matrix.
- Exact LRU memoization with snapshotting of mutable inputs/outputs.
- Bounded observation storage with reservoir or FIFO retention.
- `prepare`: fits a model portfolio with held-out validation and an
  inspectable report (`accepted`, `ranked`, `best`, `summary`). The
  Gaussian process is gated to low input dimension (≤ 8) and sample count
  (≤ 2000) and reported as *skipped* with a reason when outside them.
- **Bring your own model.** The core speaks a small NumPy protocol
  (`fit` / `predict` / `fresh` / `name`, plus optional `set_input_shapes`
  and `save_to`/`load_from`), not the scikit-learn API, so any backend
  works. `prepare(models=[...])` accepts a mix of built-in names
  (`"polynomial"`, `"rbf"`, `"tree_ensemble"`, `"gaussian_process"`,
  `"mlp"`, `"cnn"`), any scikit-learn-protocol estimator or `Pipeline`
  (also xgboost / lightgbm / skorch), and any `SurrogateModel` adapter. A
  scikit-learn estimator is auto-wrapped; a non-scikit-learn backend is a
  `SurrogateModel` adapter rather than guessed at. Custom models get the
  whole lifecycle — cost, eligibility, break-even, persistence — for free.
- **Structured inputs and the CNN.** Each varying input's native geometry
  is recorded (a `(20,20)` grid stays a grid, not 400 flat features) and
  passed to structure-aware models via `set_input_shapes`; flat models
  ignore it. `ConvNetModel` (`models=["cnn"]`) is a small convolutional
  net over 1-D (sequence) or 2-D (grid) inputs, with PyTorch as an
  **optional** dependency (`pip install 'compiled_surrogates[torch]'`)
  imported lazily — requesting it without torch raises an actionable
  error. It persists via `state_dict` (not joblib) and is **observed-data
  only** (no active sampling of structured inputs).
- **Automatic output compression (PCA or wavelet, target-driven).** When
  a function's output is high-dimensional (≥ `auto_compress_outputs`,
  default 50), `prepare` compresses the target space so flat models train
  faster, reconstructing full-dimensional predictions on predict (all
  metrics measured in the original space). The compressor is chosen
  **empirically**: PCA (optimal data-learned linear basis) and a wavelet
  transform (fixed multiresolution basis, using the output's native
  geometry) are both measured model-free on held-out outputs, and the one
  reaching the target with the fewest coefficients wins — an unordered
  output selects PCA, a scarce-sample or sparsely-structured one may
  select wavelet. The retained level is **tied to the error target**:
  compression may consume at most `compression_alpha` (default 0.5) of the
  error budget, so reconstruction error stays well under the surrogate's
  own error; the level is found by binary search over coefficient count.
  `diagnose_surrogates` forwards its acceptance threshold as this target
  automatically. Training a low-rank high-dimensional output speeds up
  sharply (e.g. ~11× for a per-target GP). Disable with
  `auto_compress_outputs=None`.
- `activate(model_id)` / `deactivate()`: route eligible inputs to a
  prepared surrogate; ineligible inputs fall back to exact execution.
  Eligibility is an implicit union-of-balls region around the training
  points. Surrogate predictions are not cached or recorded as labels.
- Persistent model registry (`cache_dir`, default `model_cache/`):
  `prepare` saves each fitted candidate (model, training features,
  validation results including held-out predictions); `activate` loads a
  model by id from disk when it was not prepared in the current process.
- Measured break-even vs. exact-with-memoization, per candidate in the
  report: uses measured exact/prediction/prep costs and the observed
  repeat rate, and reports the break-even call count as a range over the
  out-of-distribution rate (best case `p_ood=0` to the measured
  historical rate). Recommends memoization/exact when a surrogate does
  not pay off. A live `ood_fallbacks` counter tracks post-activation
  drift.
- Learning-curve cost-to-target forecast (`prepare(learning_curve=True)`,
  bounded by `wall_time_budget_s`): fits each candidate on increasing
  subsets of the *existing* observations, fits a power law
  `E(n) = E∞ + a·n^(−b)` when the trend supports it, and classifies each
  error target as **measured** (already met), **forecast** (a ranged
  count of additional samples), or **unsupported** (below the floor, too
  far to extrapolate, or no trend). `report.forecast_table()` /
  `forecast_summary()`. Generates no new exact calls. The report labels
  which distribution the errors were validated on ("observed usage";
  the declared-domain case awaits active sampling).
  When output compression is active, the forecast is **compression-aware**:
  it separates the two error sources — model error (shrinks with data) and
  the compression floor (shrinks only by keeping more coefficients) —
  combining them in quadrature, `E(n,k)² = m(n,k)² + c(k)²`, with `c(k)`
  measured (not fitted, reusing the compressor's own reconstruction
  curve). The forecast is tiered: when the compression floor is under
  budget it forecasts samples at the current level; when compression is
  the binding constraint it forecasts the **joint** tradeoff ("keep k′
  coefficients AND n′ samples"), with the model error's k-dependence
  measured by sweeping two compression levels.

- Active sampling (`prepare(data_source="sampled" | "observed+sampled",
  domain=Box(...), max_new_exact_calls=N, wall_time_budget_s=...)`):
  draws points from a declared `Box` domain via a Latin hypercube design,
  evaluates the exact function there (recording them with
  `provenance="sampled"`) under a call/time budget, and reports the
  sampling cost. Enables cold starts with no prior usage. A declared
  domain also becomes the explicit (box) eligibility region at
  activation, and validation is then labeled "declared input domain".
  Scalar and vector varying parameters are both supported: a scalar bound
  is a `(low, high)` pair, a vector bound is a list of per-component pairs
  (`Box(theta=[(-2,2),(0,1),(-5,5)], t=(0,10))`).

- Live automation (`@surrogate(automation=AutoPolicy(...))`, off by
  default), driven synchronously from each call — no background threads:
  - **auto-preparation** re-runs `prepare` after `prepare_every` new exact
    observations (observed data only; generates no new exact calls);
  - **auto-activation** is a *separate* switch — it activates the best
    candidate only when a configured `acceptance` policy passes;
  - **post-activation audits** re-evaluate the exact function every
    `audit_every` surrogate-served calls, record a fresh observation
    (`provenance="audit"`), track the discrepancy, and return the exact
    value for that call; audit cost counts toward break-even.
  Every piece is opt-in, budgeted (`prepare_budget_s`), and fail-closed:
  an automation error is counted and swallowed, never breaking the user's
  call. `fn.automation_info()` reports activity.
- One-shot diagnosis (`diagnose_surrogates(fn, ...)` or `fn.diagnose(...)`):
  orchestrates prepare → validation → break-even into a single **verdict**
  — `use_surrogate` (meets the target *and* pays off), `use_memoization`
  (no surrogate pays off but repeats make the cache worthwhile), or
  `use_exact` (neither helps) — plus the chosen `model_id` and a measured
  `SuggestedConfig` (cache size, observation budget, model to pin). The
  config applies to the live function in place via `fn.apply_config(cfg)`
  (a `source_snippet()` is offered as a secondary convenience for fresh
  deployments). Recommendations come from measured behavior, not source
  inspection, and the "recommend against a surrogate" verdicts are
  first-class.

Varying inputs are canonicalized to signature order, so a call's cache
key and feature-row layout are independent of whether arguments are
passed positionally or by keyword. Artifact identity folds in only
*semantic* configuration (version, context, context parameters, model
choice), so operational tuning (cache size, observation budget) can be
changed at runtime without orphaning persisted models.

- Cross-validated model selection (`prepare(cross_validation=k)`, opt-in,
  off by default): k-fold CV (scikit-learn `KFold` for splitting, our
  fit/predict loop per fold so any backend works) replaces the single
  split — metrics come from out-of-fold predictions over all points, the
  deployed model is fit on all data, and the per-fold spread (`cv_std`)
  lets `best()` break statistical ties toward the cheaper model (fit +
  inference cost), per "select on validation quality, preparation cost,
  inference cost — not accuracy alone." Budget-aware (folds clamp to the
  data).

Not yet implemented (next iterations): online GP updates (rank-1 /
fantasization, via a GPyTorch/BoTorch backend).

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
