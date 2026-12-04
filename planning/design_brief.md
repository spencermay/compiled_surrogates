# Compiled Surrogates: Design Brief

## Purpose

**Compiled Surrogates** makes expensive statistical computations easier to reuse and approximate through a lightweight Python decorator.

Unlike just-in-time compilation, surrogate modeling does not preserve exact function semantics. The project therefore treats approximation as an **explicit, validated, budgeted optimization**, rather than a transparent replacement.

**Core promise:** Use a function normally; the decorator memoizes exact results, gathers training examples, and helps determine whether a surrogate would improve the workflow.

## Initial scope

Support deterministic, side-effect-free numerical functions with:

- A small, fixed-dimensional set of varying numerical inputs.
- Scalar or small fixed-length vector outputs.
- Optional fixed context, such as a dataset.
- Repeated evaluations under a reasonably stable usage pattern.

Arbitrary datasets as varying inputs, stochastic functions, and claims of preserved inferential validity are outside the initial scope.

## User interface

*Proposed API:*

```python
@surrogate(
    version="v1",
    deterministic=True,
    memoize=MemoizationPolicy(max_entries=256),
    observe=ObservationPolicy(
        max_samples=2_000,
        retention="reservoir",
    ),
    model="auto",
    activation="manual",
)
def expensive_function(theta, data):
    ...
```

Ordinary calls initially use exact computation or exact memoization:

```python
value = expensive_function(theta, data)
```

Preparation is explicit and reuses collected observations:

```python
report = expensive_function.prepare(
    context={"data": data},
    data_source="observed",
    wall_time_budget_s=30,
)

if report.accepted(metric="rmse", threshold=0.01):
    expensive_function.activate(report.model_id)
```

`report.accepted(...)` inspects validation results; it does not activate a model or retrain it.

New exact evaluations require explicit permission, an input domain, and a budget:

```python
report = expensive_function.prepare(
    context={"data": data},
    data_source="observed+sampled",
    domain=Box(...),
    max_new_exact_calls=100,
    wall_time_budget_s=60,
)
```

Incomplete observations produce an informative report rather than forcing training or generating unrequested evaluations.

## Architecture

Maintain four separate components:

1. **Exact-result cache:** bounded memoization, typically least-recently-used.
2. **Observation store:** actual inputs, exact outputs, timings, and provenance; retained independently of cache eviction.
3. **Usage statistics:** repetition rates, execution costs, and input-distribution summaries.
4. **Model registry:** persistent, versioned models, preprocessing, validation results, and reports.

Only exact results become training labels by default. Repeated cache hits contribute usage statistics, not independent validation examples.

Cache and artifact identity must include the function version, fixed context, input domain, preprocessing, and relevant configuration. Mutable inputs and outputs require snapshotting or an explicit immutability contract.

### Call routing

1. Return an exact memoization hit.
2. Use an accepted surrogate for an eligible input.
3. Otherwise evaluate the exact function and record the observation.

Outside-domain inputs default to exact execution. Domain membership alone does not guarantee prediction accuracy.

## Model selection

Use a small, budgeted portfolio:

- Linear or polynomial baseline.
- Radial basis surrogate.
- Tree ensemble.
- Gaussian process.
- Small multilayer perceptron.
- Neural network

Start with a subset and expand based on benchmarks. Select using validation quality, preparation cost, inference cost, and expected future usage—not accuracy alone.

Candidate implementation foundations include NumPy, SciPy, and scikit-learn, with a neural backend added as needed. Current library versions and APIs should be verified before implementation.

## Validation and acceptance

Acceptance criteria are explicit and empirical:

- Root mean squared error, optionally normalized by output variation.
- Maximum **held-out** error.
- Fraction of held-out errors exceeding a user-defined threshold.
- Minimum validation sample requirements.

Reports must distinguish validation on **observed usage** from validation across a **declared domain**. Preserve separate model-selection and acceptance evidence to limit repeated-test optimism.

Approximation accuracy does not establish confidence-interval coverage, posterior accuracy, or other downstream statistical guarantees.

## Reports and cost forecasts

Each report should provide:

- Available training and validation samples.
- Candidate models and measured errors.
- Preparation and inference timings.
- Acceptance status and limitations.
- Estimated break-even against **exact execution with memoization**.
- A compact comparison for user-selected error targets.

For each target, show the best candidate—or two candidates when preparation and inference costs trade off—with:

- Additional exact samples required.
- Additional preparation time.
- Future calls needed to amortize preparation.
- Evidence labeled **measured**, **forecast**, or **unsupported**.

Learning-curve forecasts should use uncertainty ranges and permit “insufficient evidence.” They are not promises that a target is attainable.

Default normalized metrics must identify their output scale and handle near-constant outputs safely. Retained validation predictions allow threshold summaries to be recomputed without retraining.

## Automation and diagnostics

Optional automation should separate:

- **Automatic preparation:** periodically fit candidates using newly accumulated exact observations.
- **Automatic activation:** switch only when an explicitly configured acceptance policy passes.

After activation, optional exact audits can supply fresh evidence; their costs must be included in reports.

A later `diagnose_surrogates` command can run budgeted empirical comparisons and produce a report, reusable model artifact, and suggested decorator configuration. Architecture recommendations should come from measured behavior, not source-code inspection alone.

## Minimum viable product

1. Deterministic-function wrapper with explicit versioning and context.
2. Exact memoization and bounded observation storage.
3. Observed-only preparation with a small model portfolio.
4. Held-out validation, report inspection, and explicit activation.
5. Persistent artifacts and exact fallback.
6. Measured break-even against the memoized baseline.

Add active sampling, learning-curve forecasts, background preparation, and automatic activation after the core workflow is reliable.

## Success criteria

Evaluate end-to-end performance against exact execution, memoization, and simple surrogate baselines. Include preparation, wrapper overhead, fallback, and auditing costs.

**Success means reducing total time to useful repeated computation at an explicitly accepted approximation quality---including correctly recommending memoization or exact execution when a surrogate would not pay off.**