PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest

.PHONY: help install test build clean

help:
	@echo "QuantServe v1 Command Suite:"
	@echo "  make install          Install editable package with dev dependencies"
	@echo "  make test             Run full unit + live-HTTP integration test suite"
	@echo "  make build            Build sdist and wheel distributions"
	@echo "  make clean            Remove build and cache artifacts"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	PYTHONPATH=. $(PYTEST) -v tests/

build:
	$(PYTHON) -m build --sdist --wheel

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
