# The Modeling Lifecycle

Compiled Surrogates helps you decide *whether* to approximate an
expensive, deterministic function with a learned model — and if so, do it
safely — rather than swapping in an approximation and hoping. It treats
approximation as an explicit, validated, budgeted choice.

A plain modeling library answers "which model fits this data best?" This
package answers a different question: **"is it worth approximating this
function at all, and if so, can I do it accurately and cheaply enough to
pay off?"** — including the honest answer "no, keep running it exactly."

The work moves through five stages. Nothing becomes an approximation
until you explicitly decide it should.

## Stage 0 — Declaration

You wrap your function with the `@surrogate` decorator. The wrapped
function behaves *exactly* like the original — same inputs, same exact
outputs. Behind it, the package sets up four independent stores: an exact
result cache, an observation store (training data), usage statistics, and
a persistent model registry. No approximation happens yet.

## Stage 1 — Ordinary use (data gathering)

You just call the function as normal in your analysis. Each call is
routed in three stages:

1. if the exact result is cached, return it;
2. if an accepted surrogate is active *and* the input is in the region
   where that surrogate is trusted, return its prediction;
3. otherwise run the real function, record the result (inputs, output,
   timing), and cache it.

Early on, stage 2 never fires (no surrogate yet), so you are simply
building up training examples and cost/repetition statistics as a side
effect of normal use. No extra work on your part.

## Stage 2 — Preparation

When you have enough data, you ask the package to *prepare* candidate
surrogates. This fits a small portfolio of models (polynomial, radial
basis, tree ensemble, Gaussian process, neural nets, or your own), each
validated on held-out data, and reports for each:

- its held-out error,
- how long it takes to fit and to predict,
- a **break-even forecast**: how many future calls it would take for the
  surrogate to pay off versus just running the exact function with
  caching — and a clear "this won't pay off" when it won't,
- optionally, a **cost-to-target forecast**: how much more data a tighter
  accuracy target would need.

Preparation only *measures and reports*. It never silently switches your
function to an approximation.

Preparation can also work from scratch: if you declare an input domain
and a budget, it can call the real function at chosen points to build
training data, rather than waiting for ordinary use to accumulate it.

## Stage 3 — Decision

You inspect the report and decide. Either by hand
(`report.accepted(...)`), or in one step with `diagnose_surrogates(...)`,
which returns a plain verdict:

- **use a surrogate** (it meets your accuracy bar and pays off) — plus the
  model to activate;
- **use memoization** (no surrogate pays off, but your calls repeat
  enough that caching alone helps);
- **use exact execution** (neither helps; just run the function).

If the verdict is to use a surrogate, you **activate** it explicitly. Only
now does the function start returning approximations — and only for inputs
inside the region where the surrogate was validated.

## Stage 4 — Operation (and optional automation)

With a surrogate active, calls flow through the same three-stage routing,
now with stage 2 live: trusted inputs get fast predictions, everything
else falls back to the exact function. The package tracks how often inputs
drift outside the trusted region, so you can see when the workload has
changed.

Optionally, you can turn on automation that re-prepares as new data
arrives, switches models only when an acceptance policy passes, and
periodically audits the surrogate against fresh exact evaluations. All of
it is opt-in, budgeted, and fails safe — an automation error never breaks
your call.

## The throughline

**use → observe → prepare → decide → operate**, with the exact function
always available as a fallback. The value is in the stages around the
modeling: gathering the data, costing the approximation honestly, gating
where it is trusted, and being willing to recommend *against* a surrogate.

Next: see `minimal_use_case.md` for the shortest working example, and
`bring_your_own_estimator.md` to plug in your own model.
