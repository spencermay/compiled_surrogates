import os

import pytest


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
