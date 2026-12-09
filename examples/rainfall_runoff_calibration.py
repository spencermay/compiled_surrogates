"""When a surrogate does NOT pay off: a cheap rainfall-runoff model.

The MODIS and elliptic-PDE examples both end in a ``use_surrogate``
verdict. This one is the deliberate counterexample -- a case where the
package, correctly, recommends **against** a surrogate. Recommending
memoization or exact execution when a surrogate would not pay off is a
first-class outcome in the design brief, not a failure, and it is worth
seeing the machinery arrive at that answer honestly.

The setting is hydrological calibration (SPOTPY + a catchment model such
as SWAT or CMF): a parameter-to-discharge simulation is run tens of
thousands of times, and its **hydrological signatures** (mean flow,
variability, peaks, baseflow, flow-duration quantiles) are compared
against observations. Those signatures are smooth functions of the
parameters -- a far better-posed surrogate target than the raw spiky
daily series, which mixes timing and magnitude error that no finite
sample can fit from six parameters. The problem statement allows either
("discharge or hydrological signatures"); this example targets the
signatures, as real signature-based calibration does.

Rather than depend on a large external simulator, this example ships a
small *conceptual* rainfall-runoff model in-repo: a two-bucket
(soil + routing) model with the **threshold nonlinearities** that make
hydrological calibration hard -- saturation-excess runoff once the soil
store fills, and a temperature threshold splitting precipitation into
snow (stored) and rain (immediate). It is deterministic and
self-contained (numpy only).

Why the tradeoff goes the other way here:

* **The exact function is cheap.** A few-millisecond pure-Python bucket
  model is close in cost to the surrogate's own prediction + fallback
  overhead, so there is little per-call time to win back.
* **The target is hard to fit cheaply.** Threshold-driven signatures
  (low-flow quantiles, dry-day fraction) are noisy functions of the
  parameters, so the held-out error stays above a tight acceptance bar
  even with hundreds of samples.

Put together, ``diagnose_surrogates`` returns ``use_exact``: the best
candidate misses the accuracy target, and repeats are too rare for
memoization to help either. That is the correct call -- and the point of
the example.

Contrast with the elliptic-PDE example, where a genuinely expensive FE
solve and a smooth, low-rank field output flip the same machinery to
``use_surrogate``.

Run it:

    python examples/rainfall_runoff_calibration.py
"""

from __future__ import annotations

import time

import numpy as np

from compiled_surrogates import Box, surrogate, diagnose_surrogates


# --------------------------------------------------------------------------
# A fixed synthetic forcing dataset (the "context"): daily precipitation
# and temperature over the simulation period.
# --------------------------------------------------------------------------

def make_forcing(n_days: int = 1095, seed: int = 0):
    """Return (precip_mm, temp_c), each a length-n_days array.

    Precipitation is intermittent (many dry days, occasional storms);
    temperature follows an annual cycle crossing freezing each winter, so
    the snow/rain threshold actually bites.
    """
    rng = np.random.default_rng(seed)
    # Intermittent rainfall: ~35% wet days, exponential depths.
    wet = rng.random(n_days) < 0.35
    precip = np.where(wet, rng.exponential(8.0, n_days), 0.0)
    # Annual temperature cycle crossing freezing each winter (so the
    # snow/rain threshold bites every year), plus day-to-day noise.
    day = np.arange(n_days)
    temp = 6.0 - 11.0 * np.cos(2.0 * np.pi * day / 365.0) \
        + rng.normal(0.0, 1.5, n_days)
    return precip.astype(float), temp.astype(float)


# --------------------------------------------------------------------------
# The expensive exact function: parameters -> hydrological signatures.
# --------------------------------------------------------------------------

SIGNATURE_NAMES = (
    "mean_flow",       # long-term water balance
    "log_std_flow",    # overall flow variability (log scale)
    "q05",             # low-flow quantile (5th percentile)
    "q50",             # median flow
    "q95",             # high-flow quantile (95th percentile)
    "peak_flow",       # annual-maximum mean (flood behavior)
    "baseflow_index",  # slow- vs. fast-flow partition
    "zero_flow_frac",  # fraction of (near-)dry days
    "rising_frac",     # fraction of days with rising flow (flashiness)
    "autocorr_1",      # day-to-day persistence
)


def _run_model(theta, precip, temp):
    """Conceptual two-bucket rainfall-runoff model -> daily discharge.

    State: a soil-moisture store and a snowpack store. Each day:

    * precipitation falls as snow when temp < snow_temp, else as rain;
    * snow melts at snow_melt mm per degree-day above snow_temp;
    * rain + melt enters the soil store; a fast fraction runs off
      immediately, and any excess above soil_capacity is
      saturation-excess runoff (the key threshold nonlinearity);
    * evapotranspiration drains the soil store at et_rate;
    * a linear routing store with time constant routing_k smooths the
      runoff into the observed discharge.

    Deterministic; returns a numpy array of daily discharge (mm/day).
    """
    (soil_capacity, et_rate, fast_frac, routing_k,
     snow_melt, snow_temp) = (float(v) for v in theta)

    n = precip.shape[0]
    soil = 0.5 * soil_capacity
    snow = 0.0
    route = 0.0
    discharge = np.empty(n, dtype=float)

    for t in range(n):
        p, tc = precip[t], temp[t]
        # Partition precip into snow vs. rain at the temperature threshold.
        if tc < snow_temp:
            snow += p
            rain = 0.0
        else:
            rain = p
            # Degree-day snowmelt above the threshold.
            melt = min(snow, snow_melt * max(0.0, tc - snow_temp))
            snow -= melt
            rain += melt

        # Fast (impervious) response plus the slow soil pathway.
        fast = fast_frac * rain
        soil += rain - fast

        # Saturation-excess: everything above capacity spills immediately.
        excess = max(0.0, soil - soil_capacity)
        soil -= excess

        # Evapotranspiration drains the soil store (bounded by what's there).
        et = min(soil, et_rate)
        soil -= et

        # Linear routing store smooths total runoff into discharge.
        inflow = fast + excess
        route += inflow
        out = route / routing_k
        route -= out
        discharge[t] = out

    return discharge


def _signatures(discharge):
    """Hydrological signatures of a daily discharge series.

    A length-10 vector (see SIGNATURE_NAMES). These are the quantities a
    signature-based calibration compares against observations: smoother
    functions of the parameters than the spiky daily series itself,
    though the threshold-driven ones remain noisy.
    """
    q = np.asarray(discharge, dtype=float)
    n = q.shape[0]
    mean_flow = float(q.mean())
    log_std = float(np.log1p(q.std()))
    q05, q50, q95 = (float(v) for v in np.percentile(q, [5, 50, 95]))

    # Annual-maximum mean: average of each 365-day block's peak.
    blocks = [q[i:i + 365] for i in range(0, n, 365) if len(q[i:i + 365])]
    peak_flow = float(np.mean([b.max() for b in blocks]))

    # Baseflow index: a one-parameter digital filter's slow-flow share.
    base = np.empty(n)
    base[0] = q[0]
    a = 0.925
    for t in range(1, n):
        f = a * base[t - 1] + 0.5 * (1.0 - a) * (q[t] + q[t - 1])
        base[t] = min(f, q[t])
    total = q.sum()
    baseflow_index = float(base.sum() / total) if total > 0 else 0.0

    zero_flow_frac = float(np.mean(q < 0.01))
    rising_frac = float(np.mean(np.diff(q) > 0.0)) if n > 1 else 0.0

    if n > 1 and q.std() > 0:
        autocorr_1 = float(np.corrcoef(q[:-1], q[1:])[0, 1])
    else:
        autocorr_1 = 0.0

    return np.array([
        mean_flow, log_std, q05, q50, q95, peak_flow,
        baseflow_index, zero_flow_frac, rising_frac, autocorr_1,
    ], dtype=float)


@surrogate(
    version="v1",
    context_params=["precip", "temp"],
    cache_dir="tmp_model_cache",
)
def flow_signatures(theta, precip, temp):
    """Hydrological signatures from a conceptual rainfall-runoff run.

    ``theta`` is the length-6 varying input the surrogate learns over;
    ``precip`` and ``temp`` are the fixed forcing context. Runs the
    bucket model and summarizes the daily discharge into the length-10
    signature vector calibration actually targets.
    """
    discharge = _run_model(theta, precip, temp)
    return _signatures(discharge)


# --------------------------------------------------------------------------
# Walkthrough.
# --------------------------------------------------------------------------

def main() -> None:
    precip, temp = make_forcing(n_days=1095, seed=0)
    context = {"precip": precip, "temp": temp}

    # A plausible "true" parameter set, and the cost of one exact run.
    true_theta = np.array([120.0, 2.0, 0.15, 3.0, 2.5, 0.0])
    series = _run_model(true_theta, precip, temp)
    t0 = time.perf_counter()
    sig = flow_signatures(true_theta, **context)
    exact_s = time.perf_counter() - t0
    print(f"Simulated {len(series)} days of discharge "
          f"(mean {series.mean():.2f} mm/day, peak {series.max():.2f}); "
          f"summarized into {len(sig)} signatures.")
    print(f"One exact evaluation (simulate + summarize) took "
          f"~{exact_s * 1e3:.1f} ms -- cheap, which is the point.\n")

    # The declared 6-D parameter domain. These bounds bracket the true
    # values and define both where we sample and the eligibility region.
    domain = Box(
        theta=[
            (50.0, 250.0),   # soil_capacity (mm)
            (0.5, 5.0),      # et_rate (mm/day)
            (0.02, 0.40),    # fast_frac (-)
            (1.5, 8.0),      # routing_k (days)
            (1.0, 6.0),      # snow_melt (mm/degree-day)
            (-2.0, 2.0),     # snow_temp (degC)
        ]
    )

    n_samples = 400
    print(f"Running diagnose_surrogates (this draws ~{n_samples} exact "
          "simulations)...\n")
    diagnosis = diagnose_surrogates(
        flow_signatures,
        context=context,
        domain=domain,
        max_new_exact_calls=n_samples,
        acceptance={"metric": "nrmse", "threshold": 0.05},
        wall_time_budget_s=180.0,
        seed=0,
    )

    print(diagnosis.report.summary())
    print()
    print(diagnosis.summary())
    print()

    # The expected outcome is use_exact: read the verdict rather than
    # assume a surrogate was activated.
    if diagnosis.model_id is not None:
        print(f"Verdict: {diagnosis.verdict.value} -- a surrogate was "
              "accepted after all (try tightening the acceptance threshold "
              "to see the tradeoff flip).")
    else:
        print(f"Verdict: {diagnosis.verdict.value}. The best candidate did "
              "not meet the accuracy target, and a cheap exact function "
              "leaves little time for a surrogate to win back -- so the "
              "package correctly recommends against one. That negative "
              "result is the lesson of this example.")


if __name__ == "__main__":
    main()
