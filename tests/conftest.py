import pytest

from compiled_surrogates import diagnose as _diag_mod
from compiled_surrogates.decorator import SurrogateFunction


@pytest.fixture(autouse=True)
def _isolate_model_cache(tmp_path, monkeypatch):
    """Run every test in its own temp dir.

    The registry's default root is ``model_cache`` relative to the current
    working directory. Changing into a fresh temp dir per test keeps
    persisted artifacts out of the repo and prevents one test's cache from
    leaking into another's.
    """
    monkeypatch.chdir(tmp_path)
    yield


@pytest.fixture(autouse=True)
def _fast_prepare_default(monkeypatch):
    """Keep the test suite fast by defaulting ``learning_curve`` to False.

    The library default is True (users want the cost-to-target forecast),
    but the learning-curve sweep refits models many times, which would
    multiply the suite's runtime for tests that are not checking the
    forecast. This flips only the *default*; tests that pass
    ``learning_curve=True`` explicitly still exercise the sweep.
    """
    prep = SurrogateFunction.prepare
    if prep.__kwdefaults__ and "learning_curve" in prep.__kwdefaults__:
        monkeypatch.setitem(prep.__kwdefaults__, "learning_curve", False)
    diag = _diag_mod.diagnose_surrogates
    if diag.__kwdefaults__ and "learning_curve" in diag.__kwdefaults__:
        monkeypatch.setitem(diag.__kwdefaults__, "learning_curve", False)
    yield
