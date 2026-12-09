"""Surrogate over an exact Matern GP marginal log-likelihood.

Spatial-statistics workflows (Bayesian inference, profiling, grid search
over covariance hyperparameters) evaluate the *exact* marginal
log-likelihood of a Gaussian process many thousands of times. Each
evaluation costs an O(N^3) Cholesky factorization of the N-by-N Matern
covariance, so the hyperparameter-to-log-likelihood map is expensive,
deterministic, smooth, and low-dimensional -- exactly the regime
``compiled_surrogates`` targets.

The expensive function here maps a 4-D hyperparameter vector

    theta = (log sigma^2, log rho, log nu, log tau^2)

(variance, range, smoothness, nugget, on the log scale so the Box is a
clean unconstrained box) to the scalar exact log-likelihood of a fixed
synthetic spatial field. The spatial locations and observed values are
the *fixed context* -- a dataset the function needs but that does not
vary across the usage pattern -- so they are declared as
``context_params`` and kept out of the surrogate's feature matrix and the
cache key.

What this example demonstrates:

* ``@surrogate`` with a fixed-context dataset (``context_params``).
* A genuinely expensive exact call (dense Cholesky), so break-even is
  real rather than a toy.
* Active sampling over a declared ``Box`` of hyperparameters (Latin
  hypercube), which also becomes the eligibility region.
* The Gaussian-process surrogate, eligible here because the input is
  4-D (<= 8) -- the headline case for mapping a smooth likelihood
  surface in tens of exact evaluations instead of thousands.
* A one-shot ``diagnose_surrogates`` verdict: surrogate, memoization, or
  exact, with a measured break-even.

Run it:

    python examples/matern_gp_loglik.py
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import gamma, kv

from compiled_surrogates import Box, surrogate, diagnose_surrogates


# --------------------------------------------------------------------------
# A fixed synthetic spatial dataset (the "context").
# --------------------------------------------------------------------------

def make_spatial_dataset(n: int = 400, seed: int = 0):
    """Return (locations, values) for n points in the unit square.

    The values are a single draw from a Matern GP with known true
    hyperparameters plus a small nugget, so the likelihood surface has a
    well-defined interior maximum to map.
    """
    rng = np.random.default_rng(seed)
    locations = rng.random((n, 2))
    true = dict(sigma2=1.0, rho=0.2, nu=1.5, tau2=0.01)
    cov = matern_covariance(
        locations, true["sigma2"], true["rho"], true["nu"], true["tau2"]
    )
    L = np.linalg.cholesky(cov)
    values = L @ rng.standard_normal(n)
    return locations, values


def matern_covariance(
    locations: np.ndarray,
    sigma2: float,
    rho: float,
    nu: float,
    tau2: float,
) -> np.ndarray:
    """Dense Matern covariance with a nugget, for the given points.

    Uses the standard modified-Bessel form; the r=0 diagonal is the
    variance, and the nugget tau2 is added to the diagonal for numerical
    conditioning (and to model measurement noise).
    """
    r = cdist(locations, locations)
    n = r.shape[0]
    # Matern correlation; handle r = 0 (limit is 1) explicitly.
    scaled = np.sqrt(2.0 * nu) * r / rho
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (
            (2.0 ** (1.0 - nu) / gamma(nu))
            * (scaled ** nu)
            * kv(nu, scaled)
        )
    corr[r == 0.0] = 1.0
    cov = sigma2 * corr
    cov[np.diag_indices(n)] += tau2
    return cov


# --------------------------------------------------------------------------
# The expensive exact function: hyperparameters -> marginal log-likelihood.
# --------------------------------------------------------------------------

@surrogate(
    version="v1",
    context_params=["locations", "values"],
    cache_dir="tmp_model_cache",
)
def gp_log_likelihood(theta, locations, values):
    """Exact Gaussian marginal log-likelihood at log-scale hyperparameters.

    ``theta`` is the length-4 varying input the surrogate learns over;
    ``locations`` and ``values`` are the fixed context (excluded from the
    feature matrix and the cache key).
    """
    log_sigma2, log_rho, log_nu, log_tau2 = (float(v) for v in theta)
    sigma2 = np.exp(log_sigma2)
    rho = np.exp(log_rho)
    nu = np.exp(log_nu)
    tau2 = np.exp(log_tau2)

    cov = matern_covariance(locations, sigma2, rho, nu, tau2)
    n = cov.shape[0]
    # Exact Gaussian log-likelihood via Cholesky (the O(N^3) cost):
    #   -0.5 [ y^T K^-1 y + log|K| + n log(2 pi) ].
    c, lower = cho_factor(cov, lower=True)
    alpha = cho_solve((c, lower), values)
    log_det = 2.0 * np.sum(np.log(np.diag(c)))
    quad = float(values @ alpha)
    return -0.5 * (quad + log_det + n * np.log(2.0 * np.pi))


# --------------------------------------------------------------------------
# Walkthrough.
# --------------------------------------------------------------------------

def main(n_field: int = 800, n_samples: int | None = None) -> None:
    """Run the walkthrough on an ``n_field``-point spatial field.

    ``n_field`` is the GP size N: each exact call is an O(N^3) dense
    Cholesky, so the per-call cost (and the payoff) scale sharply with it.
    The default N=800 (~0.4 s/call) runs the whole demo in a couple of
    minutes while being unmistakably expensive; raise it to make the win
    more dramatic at the cost of a longer run. ``n_samples`` defaults to a
    budget that keeps the active-sampling phase bounded as N grows.
    """
    if n_samples is None:
        # Keep the sampling phase to a couple of minutes: fewer exact draws
        # as each one gets more expensive. At N=800 this is ~300 samples.
        n_samples = max(150, min(400, int(250_000 / n_field)))

    locations, values = make_spatial_dataset(n=n_field, seed=0)
    context = {"locations": locations, "values": values}

    # Cost of a single exact evaluation, so the payoff below is concrete.
    t0 = time.perf_counter()
    ll_true = gp_log_likelihood(
        np.log([1.0, 0.2, 1.5, 0.01]), **context
    )
    exact_s = time.perf_counter() - t0
    print(f"Exact log-likelihood at the true hyperparameters: {ll_true:.2f}")
    print(f"One exact evaluation took ~{exact_s * 1e3:.0f} ms "
          f"(N={len(values)} dense Cholesky)")

    # Reframe break-even as the decision the user actually faces: an
    # exact-only workflow (e.g. Bayesian hyperparameter inference or a
    # profile-likelihood grid) spends this many calls; the surrogate pays a
    # one-off sampling cost, then predicts in well under a millisecond.
    typical_calls = 5000
    exact_workflow_s = typical_calls * exact_s
    sampling_s = n_samples * exact_s
    print(
        f"A typical hyperparameter analysis makes ~{typical_calls} such "
        f"calls:\n"
        f"  exact-only:        ~{exact_workflow_s / 60:.0f} min "
        f"({typical_calls} x {exact_s * 1e3:.0f} ms)\n"
        f"  surrogate upfront: ~{sampling_s / 60:.1f} min to draw "
        f"{n_samples} exact samples, then <1 ms/call\n"
        f"The diagnosis below measures whether that trade actually pays "
        f"off, and after how many calls.\n"
    )

    # The declared hyperparameter domain, on the log scale. 4-D, so the
    # Gaussian-process surrogate is eligible. These bounds bracket the
    # true values; the Box is both where we sample and the eligibility
    # region after activation.
    domain = Box(
        theta=[
            (np.log(0.3), np.log(3.0)),    # log sigma^2
            (np.log(0.05), np.log(0.6)),   # log rho
            (np.log(0.5), np.log(3.5)),    # log nu
            (np.log(0.001), np.log(0.1)),  # log tau^2
        ]
    )

    # One-shot verdict: actively sample the likelihood surface over the
    # Box, fit the portfolio, and decide surrogate vs. memoization vs.
    # exact -- with a measured break-even. The surrogate is validated
    # across the declared input domain (not just observed usage) because a
    # domain was supplied.
    print(f"Running diagnose_surrogates (this draws ~{n_samples} exact "
          f"samples over the Box; ~{sampling_s / 60:.1f} min at this N)...\n")
    diagnosis = diagnose_surrogates(
        gp_log_likelihood,
        context=context,
        domain=domain,
        max_new_exact_calls=n_samples,
        acceptance={"metric": "nrmse", "threshold": 0.05},
        # Budget must cover sampling (n_samples exact calls) plus portfolio
        # fitting; scale it with the per-call cost so larger N is not
        # truncated mid-sweep.
        wall_time_budget_s=max(180.0, 3.0 * sampling_s + 120.0),
        seed=0,
    )

    print(diagnosis.report.summary())
    print()
    print(diagnosis.summary())

    # Act on the verdict: if a surrogate pays off, activate it and compare
    # a surrogate-served call against a fresh exact one.
    if diagnosis.model_id is not None:
        gp_log_likelihood.activate(diagnosis.model_id)
        probe = np.log([1.1, 0.22, 1.4, 0.02])

        t0 = time.perf_counter()
        approx = gp_log_likelihood(probe, **context)
        approx_s = time.perf_counter() - t0

        gp_log_likelihood.deactivate()
        t0 = time.perf_counter()
        exact = gp_log_likelihood(probe, **context)
        exact_probe_s = time.perf_counter() - t0

        print("\n--- surrogate vs. exact at a fresh hyperparameter point ---")
        print(f"surrogate: {approx:.3f}  ({approx_s * 1e3:.2f} ms)")
        print(f"exact:     {exact:.3f}  ({exact_probe_s * 1e3:.2f} ms)")
        print(f"abs error: {abs(approx - exact):.3g}")
    else:
        print(f"\nVerdict is {diagnosis.verdict.value}; no surrogate "
              "activated (see the reason above).")


if __name__ == "__main__":
    main()
