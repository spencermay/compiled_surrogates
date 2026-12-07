import numpy as np
import pytest

from compiled_surrogates import ReviewPolicy, surrogate


def _quad(f, n=60, seed=0):
    rng = np.random.default_rng(seed)
    for a, b in rng.uniform(-2, 2, size=(n, 2)):
        f(float(a), float(b))


def _report(f):
    return f.prepare(seed=0)


# -- prompt logic (inputs/prints injected; no TTY needed) ------------------


def test_accept_by_number_activates():
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def f(x, y):
        return x * x + y * y

    _quad(f)
    rep = _report(f)
    f._prompt_review(rep, _input=lambda p: "1", _print=lambda *a: None)
    assert f.active_model_id is not None
    assert f._review_done is True


def test_accept_best_with_Y():
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def f(x, y):
        return x * x + y * y

    _quad(f)
    rep = _report(f)
    best = rep.best(metric="nrmse")
    f._prompt_review(rep, _input=lambda p: "Y", _print=lambda *a: None)
    assert f.active_model_id == best.model_id
    assert f._review_done is True


def test_decline_with_N_changes_nothing():
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def f(x, y):
        return x + y

    _quad(f)
    rep = _report(f)
    f._prompt_review(rep, _input=lambda p: "N", _print=lambda *a: None)
    assert f.active_model_id is None
    assert f._review_done is False  # declining does not end review


def test_memoization_only_with_M_deactivates_and_ends_review():
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def f(x, y):
        return x * x + y * y

    _quad(f)
    rep = _report(f)
    # a surrogate is active before the user chooses memoization-only
    f.activate(rep.best().model_id)
    assert f.active_model_id is not None

    f._prompt_review(rep, _input=lambda p: "M", _print=lambda *a: None)
    assert f.active_model_id is None  # surrogate deactivated
    assert f._review_done is True  # final decision -> stop prompting


def test_M_differs_from_N(monkeypatch):
    # N keeps prompting; M stops. Drive two checkpoints and count prompts.
    @surrogate(version="v1", review=ReviewPolicy(every=40, min_samples=20))
    def g(x, y):
        return x + y

    prompts = {"n": 0}

    def ans(p=""):
        prompts["n"] += 1
        return "N" if prompts["n"] == 1 else "M"

    monkeypatch.setattr(
        type(g), "_stdin_is_interactive", staticmethod(lambda: True)
    )
    monkeypatch.setattr("builtins.input", ans)
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(120, 2)):
        g(float(a), float(b))
    # first checkpoint: N (keeps going); second: M (stops). Third never fires.
    assert prompts["n"] == 2
    assert g._review_done is True


def test_L_computes_learning_curve_then_accepts():
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def f(x, y):
        return x * x + y * y

    _quad(f)
    rep = _report(f)  # default prepare -> no learning curves
    assert not any(c.learning_curve is not None for c in rep.candidates)
    answers = iter(["L", "1"])
    printed = []
    f._prompt_review(
        rep, _input=lambda p: next(answers),
        _print=lambda *a: printed.append(" ".join(str(x) for x in a)),
    )
    assert f.active_model_id is not None
    assert any("learning-curve" in line.lower() for line in printed)


def test_unrecognized_then_valid():
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def f(x, y):
        return x + y

    _quad(f)
    rep = _report(f)
    answers = iter(["banana", "99", "1"])  # junk, out-of-range, then valid
    f._prompt_review(
        rep, _input=lambda p: next(answers), _print=lambda *a: None
    )
    assert f.active_model_id is not None


# -- trigger & lifecycle ---------------------------------------------------


def test_checkpoint_fires_and_stops_after_accept(monkeypatch):
    @surrogate(version="v1", review=ReviewPolicy(every=50, min_samples=20))
    def g(x, y):
        return x + y

    prompts = {"n": 0}

    def ans(p=""):
        prompts["n"] += 1
        return "Y"

    monkeypatch.setattr(
        type(g), "_stdin_is_interactive", staticmethod(lambda: True)
    )
    monkeypatch.setattr("builtins.input", ans)
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-2, 2, size=(120, 2)):  # would trigger twice
        g(float(a), float(b))

    assert prompts["n"] == 1  # one prompt, then review stops
    assert g.active_model_id is not None


def test_no_prompt_without_tty(monkeypatch):
    @surrogate(version="v1", review=ReviewPolicy(every=10, min_samples=5))
    def h(x):
        return x * x

    prompts = {"n": 0}
    monkeypatch.setattr(
        type(h), "_stdin_is_interactive", staticmethod(lambda: False)
    )
    monkeypatch.setattr(
        "builtins.input",
        lambda p="": prompts.__setitem__("n", prompts["n"] + 1) or "Y",
    )
    rng = np.random.default_rng(0)
    for v in rng.uniform(-2, 2, size=(30,)):
        h(float(v))
    assert prompts["n"] == 0  # non-interactive: never blocks on input


def test_review_counts_all_calls_including_cache_hits(monkeypatch):
    @surrogate(version="v1", review=ReviewPolicy(every=20, min_samples=5))
    def g(x):
        return x * x

    fired = {"n": 0}

    def ans(p=""):
        fired["n"] += 1
        return "N"  # decline so it keeps counting

    monkeypatch.setattr(
        type(g), "_stdin_is_interactive", staticmethod(lambda: True)
    )
    monkeypatch.setattr("builtins.input", ans)
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    # 10 distinct inputs, each called twice -> 20 calls, 10 cache hits.
    # Counting ALL calls, the checkpoint fires at call 20.
    for _ in range(2):
        for v in range(10):
            g(float(v))
    assert fired["n"] == 1  # fired on the 20th call (hits count)


def test_candidate_cell_gates_on_target():
    from compiled_surrogates.decorator import _candidate_breakeven_cell

    @surrogate(version="v1")
    def f(x, y):
        import time

        time.sleep(0.002)
        return np.sin(1.5 * x) * np.cos(1.2 * y)

    rng = np.random.default_rng(0)
    for a, b in rng.uniform(-3, 3, size=(160, 2)):
        f(float(a), float(b))
    rep = f.prepare(seed=0, learning_curve=False)
    for c in rep.ranked(metric="nrmse"):
        cell = _candidate_breakeven_cell(c, target=0.05)
        if c.metrics.nrmse > 0.05:
            # below target -> dash, not a misleading break-even number
            assert cell == "—"
        else:
            # meets target -> a real break-even phrase, not a dash
            assert cell != "—"


def test_for_prep_amortizes_only_given_prep():
    from compiled_surrogates.breakeven import compute_break_even

    be = compute_break_even(
        c_exact=1.0, c_pred=0.1, prep_cost_s=1.0,
        repeat_rate=0.0, p_ood_hist=0.0, n_ood_eval=50,
    )
    # baseline 1.0, surrogate 0.1 -> margin 0.9 per call.
    # for_prep(9.0) amortizes ONLY 9.0s (not the sunk 1.0) -> 9/0.9 = 10
    calls = be.for_prep(9.0).breakeven_calls_best
    assert np.isclose(calls, 10.0, rtol=1e-6)


def test_forward_verdict_ignores_sunk_prep():
    from compiled_surrogates.breakeven import compute_break_even

    # cheaper per call -> immediate, regardless of (sunk) prep
    cheap = compute_break_even(
        c_exact=1.0, c_pred=0.1, prep_cost_s=100.0,
        repeat_rate=0.0, p_ood_hist=0.0, n_ood_eval=50,
    )
    assert cheap.forward_verdict() == "immediate"
    # more expensive per call than exact -> never worth using
    pricey = compute_break_even(
        c_exact=0.1, c_pred=1.0, prep_cost_s=0.0,
        repeat_rate=0.0, p_ood_hist=0.0, n_ood_eval=50,
    )
    assert pricey.forward_verdict() == "not worth using"


def test_no_review_by_default():
    @surrogate(version="v1")
    def f(x):
        return x

    assert f.review is None
    for v in range(50):
        f(float(v))  # never prompts, no review policy
