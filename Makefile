VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest

.PHONY: venv setup test clean demo

venv:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

setup: venv
	$(PIP) install -e ".[dev]"

test:
	$(PYTEST) -q

# Reproduce the examples/EXAMPLES.md results. Installs the examples extra
# (scikit-fem, needed by the PDE example), then runs all three demos in
# the order EXAMPLES.md documents them.
demo:
	echo "Installing extra examples dependencies"
	$(PIP) install -e ".[examples]"
	echo "Clearing the throwaway example registry for a clean, reproducible run"
	rm -rf tmp_model_cache
	echo "Running Matern GP problem example"
	$(PY) examples/matern_gp_loglik.py
	echo "Running Elliptic PDE solver example"
	$(PY) examples/elliptic_pde_field.py
	echo "Running rainfall-runoff counterexample"
	$(PY) examples/rainfall_runoff_calibration.py

clean:
	rm -rf src/*.egg-info .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf model_cache tmp_model_cache .venv
