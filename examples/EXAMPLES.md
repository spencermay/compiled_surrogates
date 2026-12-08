# Examples

Three worked applications that exercise `compiled_surrogates` end to end.
Each wraps a real, deterministic numerical function, actively samples a
declared parameter domain, runs `diagnose_surrogates`, and acts on the
verdict. Together they cover both sides of the decision the package
exists to make: the first two reach `use_surrogate`, and the third
reaches `use_exact` — the deliberate counterexample showing the package
decline a surrogate when it would not pay off (a first-class outcome in
the design brief, not a failure).

The examples were suggested by Gemini as situations that "could benefit from neural or gaussian process surrogates". This package allows us to test that hypothesis, and we find the first two are great for a surrogate, while the third not so much.

| Example | Input → output | Verdict | What it exercises |
|---|---|---|---|
| [`matern_gp_loglik.py`](matern_gp_loglik.py) | 4-D hyperparameters → scalar log-likelihood | **`use_surrogate`** | Gaussian-process surrogate on a smooth, expensive scalar; a decisive win |
| [`elliptic_pde_field.py`](elliptic_pde_field.py) | 8-D diffusivities → 32×32 solution field | **`use_surrogate`** | High-dimensional structured output, automatic PCA/wavelet compression, a real FE solve |
| [`rainfall_runoff_calibration.py`](rainfall_runoff_calibration.py) | 6-D catchment params → 10 flow signatures | **`use_exact`** | A cheap exact function + a hard target → the package correctly recommends against a surrogate |

## Running

```sh
python examples/matern_gp_loglik.py
python examples/elliptic_pde_field.py            # needs scikit-fem
python examples/rainfall_runoff_calibration.py
```

The PDE example needs the optional `examples` extra:

```sh
pip install 'compiled_surrogates[examples]'   # adds scikit-fem
```

Numbers below are from a representative run; exact timings vary by
machine, and sampling/fitting costs shift the break-even figures.

---

## 1. Matérn GP marginal log-likelihood → `use_surrogate`

Maps a 4-D Matérn hyperparameter vector `(log σ², log ρ, log ν, log τ²)`
to the exact Gaussian marginal log-likelihood of a fixed synthetic
spatial field. Each exact call is an `O(N³)` dense Cholesky, so the map
is genuinely expensive, smooth, and low-dimensional — the Gaussian
process surrogate's ideal regime. The spatial locations and values are
the fixed `context`. The field size `N` is a parameter
(`main(n_field=...)`); the default `N=800` makes one exact call ~0.4 s,
and the O(N³) cost grows sharply from there (N=1500 ≈ 1.4 s, N=2500 ≈ 4 s),
so the payoff below only gets more decisive as N rises.

The example frames break-even as the decision a user actually faces: a
hyperparameter analysis (Bayesian inference, a profile-likelihood grid)
makes thousands of these calls, so the question is whether a one-off
sampling cost repays itself over that run.

```
One exact evaluation took ~406 ms (N=800 dense Cholesky)
A typical hyperparameter analysis makes ~5000 such calls:
  exact-only:        ~5 min (5000 x 61 ms)
  surrogate upfront: ~0.3 min to draw 312 exact samples, then <1 ms/call
...
  model             nrmse     max_err   fit      predict   target?  break-even
  gaussian_process  0.02433   95.61     0.292    0.000355  yes      immediate
  rbf               0.1297    844       0.00107  0.000251  no       —
  ...
Estimated additional cost to meet an error target (validated on declared input domain distribution):
  target        candidate           add.samples   add.prep    break-even          evidence
  nrmse<=0.05   gaussian_process    0             0s          immediate           measured
  nrmse<=0.02   gaussian_process    492-1115      0.61-1.4s   ~4 calls            forecast
  nrmse<=0.01   gaussian_process    1253-2529     1.6-3.1s    ~8 calls            forecast
Diagnosis: use_surrogate
  gaussian_process meets the target (nrmse=0.0243) and pays off after ~1 calls (best case)
  model_id: 136fb3ec6d6301dc:gaussian_process:r0
--- surrogate vs. exact at a fresh hyperparameter point ---
surrogate: 195.928  (0.32 ms)
exact:     198.065  (405.78 ms)
abs error: 2.14
```

The GP meets the 0.05 target (nrmse 0.024); a surrogate call runs in
~0.3 ms against ~0.4 s exact, so the ~0.3 min of upfront sampling repays
itself almost immediately against a 5-minute exact-only run. The nuance
the report surfaces: the surrogate wins *now* at the 0.05 bar, but
tightening to nrmse 0.01 would cost ~1250 more exact samples — and the
fresh-point check shows the honest price of approximation (abs error
2.14 on a log-likelihood near 198). The accuracy you accept is explicit,
not hidden.

## 2. Elliptic "Cookies" PDE solution field → `use_surrogate`

Solves `-div(a(x;θ)∇u) = f` on the unit square with eight circular
inclusions, each diffusivity set by one entry of an 8-D `θ`. The forward
solve is a real finite-element computation (via 
[scikit-fem](https://github.com/kinnala/scikit-fem)); the output is the
solution interpolated onto a 32×32 grid. At 1024 output values the
automatic output-compression path fires (every candidate below is
`+pca`), and the output's native 2-D geometry is recorded.

```
FE mesh: 1089 nodes. Output field: (32, 32) (1024 values, >> 50 -> auto-compressed).
One exact solve took ~13.6 ms (peak u = 0.0520).
...
Estimated additional cost to meet an error target (validated on declared input domain distribution):
  target        candidate           add.samples   add.prep    break-even          evidence
  nrmse<=0.05   polynomial+pca      0             0s          immediate           measured
  nrmse<=0.02   polynomial+pca      0-0           0s          immediate           forecast
  nrmse<=0.01   polynomial+pca      0-0           0s          immediate           forecast
Diagnosis: use_surrogate
  gaussian_process+pca meets the target (nrmse=0.0246) and pays off after ~158 calls (best case)
  model_id: 03f68cb720d4c9fe:gaussian_process+pca:r0
  suggested config:
    - cache max_entries -> 313 (seen ~251 distinct inputs; sized with 25% headroom)
    - observation max_samples -> 376 (accuracy plateaus near 188 samples)
    - model -> "gaussian_process+pca" (bake-off winner)
--- surrogate vs. exact field at a fresh parameter set ---
surrogate: 0.43 ms   exact: 5.66 ms   (~13x faster)
field RMSE: 0.000435  (normalized 0.0272); peak exact 0.0514, peak surrogate 0.0520
```

PCA won the compressor bake-off because these diffusion fields are smooth
and low-rank; the grid-aware wavelet transform competes and is measured,
but doesn't win here. The chosen GP+PCA has a higher break-even (~158
calls) than the near-tied `polynomial+pca`/`rbf+pca` (~4 calls) because
the verdict selects on accuracy first — worth knowing the named winner
isn't the cheapest to amortize.

## 3. Rainfall-runoff signatures → `use_exact` (the counterexample)

A conceptual two-bucket rainfall-runoff model (snow/rain temperature
threshold, saturation-excess runoff) maps 6 catchment parameters to 10
hydrological signatures over a 3-year daily simulation. This is the case
where the tradeoff goes the *other* way: the exact function is cheap
(~2 ms) and the threshold-driven signatures are hard to fit cheaply, so
no surrogate clears a tight accuracy bar at a cost worth paying.

```
Simulated 1095 days of discharge (mean 0.61 mm/day, peak 14.69); summarized into 10 signatures.
One exact evaluation (simulate + summarize) took ~1.8 ms -- cheap, which is the point.
...
Estimated additional cost to meet an error target (validated on declared input domain distribution):
  target        candidate           add.samples   add.prep    break-even          evidence
  nrmse<=0.05   polynomial          unknown       -           -                   unsupported
  nrmse<=0.02   polynomial          unknown       -           -                   unsupported
  nrmse<=0.01   polynomial          unknown       -           -                   unsupported
Diagnosis: use_exact
  no surrogate recommended (best candidate did not meet the target) and repeats are rare, so memoization adds little; prefer exact execution
  suggested config:
    - cache max_entries -> 501 (seen ~401 distinct inputs; sized with 25% headroom)
```

The best candidate reaches nrmse ≈ 0.13 — close, but above the 0.05 bar —
and with a 2 ms exact call there is little per-call time to win back.
`diagnose_surrogates` returns `use_exact`, and recommends only a modest
cache size. That negative result is the lesson of the example: the
package is a decision tool, not a surrogate cheerleader.
