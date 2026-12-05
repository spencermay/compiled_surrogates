VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest

.PHONY: venv setup test clean

venv:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

setup: venv
	$(PIP) install -e ".[dev]"

test:
	$(PYTEST) -q

clean:
	rm -rf src/*.egg-info .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf model_cache
