"""Surrogate over an elliptic PDE's solution field (the "Cookies" problem).

UQ benchmark suites (e.g. UM-Bridge) expose parametric PDE forward
operators: a low-dimensional parameter vector drives a finite-element
solve whose output is a whole discretized field. Inference, sensitivity
analysis, and failure-probability estimation call that operator thousands
of times, so a surrogate over the parameter-to-field map is the standard
acceleration target.

This example is the elliptic "Cookies" benchmark: on the unit square,
solve

    -div( a(x; theta) grad u ) = f,   u = 0 on the boundary,

where the diffusion coefficient a(x; theta) is 1 in the background and
raised inside eight fixed circular inclusions ("cookies"), each by one
entry of the 8-D parameter vector theta. The forward solve is a real
finite-element computation done by **scikit-fem** (a BSD-licensed,
pure-NumPy/SciPy FEM library) -- not a hand-rolled discretization. The
expensive function returns the solution interpolated onto a regular
32x32 grid: a structured, high-dimensional field output.

Why a *field* output (vs. the scalar MODIS example): a 1024-dim output
over a 2-D grid exercises the parts of the package the scalar example
does not --

* **automatic output compression.** With output dimension >> 50,
  ``prepare`` compresses the target space before fitting flat models and
  reconstructs full fields on predict. PCA and a grid-aware 2-D wavelet
  transform both compete; the one reaching the error target with the
  fewest coefficients wins.
* **structured inputs/outputs.** The output's native (32, 32) geometry
  is recorded, so the wavelet compressor uses a genuine 2-D transform and
  a convolutional surrogate (``models=["cnn"]``) could consume the grid
  directly.

What this example demonstrates:

* ``@surrogate`` over a 2-D field output with a fixed-context mesh/basis
  as ``context_params``.
* A genuinely expensive exact call (a sparse FE solve), so break-even is
  real.
* Active sampling over a declared 8-D ``Box`` of cookie diffusivities.
* Automatic PCA/wavelet output compression on the high-dimensional field.
* A one-shot ``diagnose_surrogates`` verdict with a measured break-even.

Requires scikit-fem (``pip install scikit-fem``). Run it:

    python examples/elliptic_pde_field.py
"""

from __future__ import annotations

import time

import numpy as np
from skfem import (
    Basis,
    BilinearForm,
    ElementTriP1,
    LinearForm,
    MeshTri,
    condense,
    solve,
)
from skfem.helpers import dot, grad

from compiled_surrogates import Box, surrogate, diagnose_surrogates


# --------------------------------------------------------------------------
# Fixed geometry: the eight cookie centers and their radius. These define
# a(x; theta) together with theta and do not vary across the usage pattern.
# --------------------------------------------------------------------------

COOKIE_CENTERS = np.array([
    [0.25, 0.25], [0.50, 0.25], [0.75, 0.25],
    [0.25, 0.50],               [0.75, 0.50],
    [0.25, 0.75], [0.50, 0.75], [0.75, 0.75],
])  # eight inclusions (a 3x3 grid with the center omitted)
COOKIE_RADIUS = 0.10
GRID_N = 32  # output field is GRID_N x GRID_N (power of two -> wavelet-friendly)


def build_context(refine: int = 5):
    """Build the fixed FE mesh, basis, and grid-probe operator.

    ``refine`` controls mesh resolution (and thus the per-call solve
    cost). The returned objects are the fixed context: they are the same
    for every parameter vector, so they fold into artifact identity and
    stay out of the surrogate's feature matrix.
    """
    mesh = MeshTri().refined(refine)
    basis = Basis(mesh, ElementTriP1())
    boundary_dofs = basis.get_dofs()  # all boundary nodes (Dirichlet u=0)

    # A sparse operator that interpolates a nodal solution onto a regular
    # GRID_N x GRID_N grid, so every call returns the same fixed shape.
    gx = np.linspace(0.0, 1.0, GRID_N)
    grid_x, grid_y = np.meshgrid(gx, gx)
    probe = basis.probes(np.vstack([grid_x.ravel(), grid_y.ravel()]))
    return basis, boundary_dofs, probe


# --------------------------------------------------------------------------
# The expensive exact function: cookie diffusivities -> solution field.
# --------------------------------------------------------------------------

@surrogate(
    version="v1",
    context_params=["basis", "boundary_dofs", "probe"],
    cache_dir="tmp_model_cache",
)
def solve_field(theta, basis, boundary_dofs, probe):
    """Solve the Cookies elliptic PDE and return the field on a grid.

    ``theta`` is the length-8 varying input (the diffusivity bump in each
    cookie); ``basis``/``boundary_dofs``/``probe`` are the fixed FE
    context. Returns the solution interpolated onto the GRID_N x GRID_N
    grid as a 2-D array, so the output keeps its native geometry.
    """
    theta = np.asarray(theta, dtype=float)

    def a_field(x):
        # x has shape (2, n_elements, n_quadrature_points).
        a = np.ones_like(x[0])
        for (cx, cy), tj in zip(COOKIE_CENTERS, theta):
            inside = (x[0] - cx) ** 2 + (x[1] - cy) ** 2 <= COOKIE_RADIUS ** 2
            a = a + tj * inside
        return a

    @BilinearForm
    def stiffness(u, v, w):
        return a_field(w.x) * dot(grad(u), grad(v))

    @LinearForm
    def load(v, w):
        return 1.0 * v  # constant unit source

    A = stiffness.assemble(basis)
    b = load.assemble(basis)
    u = solve(*condense(A, b, D=boundary_dofs))  # the O(N) sparse solve
    return (probe @ u).reshape(GRID_N, GRID_N)


# --------------------------------------------------------------------------
# Walkthrough.
# --------------------------------------------------------------------------

def main() -> None:
    basis, boundary_dofs, probe = build_context(refine=5)
    context = {"basis": basis, "boundary_dofs": boundary_dofs, "probe": probe}

    # One exact solve, to show the cost and the output shape.
    theta0 = np.full(8, 4.0)
    t0 = time.perf_counter()
    field = solve_field(theta0, **context)
    exact_s = time.perf_counter() - t0
    print(f"FE mesh: {basis.N} nodes. Output field: {field.shape} "
          f"({field.size} values, >> 50 -> auto-compressed).")
    print(f"One exact solve took ~{exact_s * 1e3:.1f} ms "
          f"(peak u = {field.max():.4f}).\n")

    # The declared 8-D domain of cookie diffusivities. 8-D sits at the
    # Gaussian-process input gate; with a high-dim output the compressed
    # flat models and the GP all compete. This Box is both where we sample
    # and the eligibility region after activation.
    domain = Box(theta=[(1.0, 9.0)] * 8)

    n_samples = 250
    print(f"Running diagnose_surrogates (this draws ~{n_samples} exact "
          "solves)...\n")
    diagnosis = diagnose_surrogates(
        solve_field,
        context=context,
        domain=domain,
        max_new_exact_calls=n_samples,
        acceptance={"metric": "nrmse", "threshold": 0.05},
        wall_time_budget_s=300.0,
        seed=0,
    )

    print(diagnosis.report.summary())
    print()
    print(diagnosis.summary())

    # Act on the verdict: if a surrogate pays off, activate it and compare
    # a surrogate-predicted field against a fresh exact one.
    if diagnosis.model_id is not None:
        solve_field.activate(diagnosis.model_id)
        probe_theta = np.array([2.0, 6.0, 3.0, 7.0, 4.0, 5.0, 8.0, 2.5])

        t0 = time.perf_counter()
        approx = solve_field(probe_theta, **context)
        approx_s = time.perf_counter() - t0

        solve_field.deactivate()
        t0 = time.perf_counter()
        exact = solve_field(probe_theta, **context)
        exact_probe_s = time.perf_counter() - t0

        rmse = float(np.sqrt(np.mean((approx - exact) ** 2)))
        rel = rmse / float(exact.std())
        print("\n--- surrogate vs. exact field at a fresh parameter set ---")
        print(f"surrogate: {approx_s * 1e3:.2f} ms   "
              f"exact: {exact_probe_s * 1e3:.2f} ms   "
              f"(~{exact_probe_s / max(approx_s, 1e-9):.0f}x faster)")
        print(f"field RMSE: {rmse:.3g}  (normalized {rel:.3g}); "
              f"peak exact {exact.max():.4f}, peak surrogate {approx.max():.4f}")
    else:
        print(f"\nVerdict is {diagnosis.verdict.value}; no surrogate "
              "activated (see the reason above).")


if __name__ == "__main__":
    main()
