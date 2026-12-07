PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help install build-cpp test lint check reproduce-fast reproduce benchmark-cpp
.DEFAULT_GOAL := help

help:
	@printf '%s\n' \
		'make install          Install package and development dependencies in editable mode' \
		'make build-cpp        Compile the C++17 L2 order-book shared library and CLI binary' \
		'make lint             Run ruff (E,F,B,I,UP,SIM) and strict mypy checks' \
		'make test             Run the full pytest suite' \
		'make check            Run repository hygiene, lint, mypy, C++ build, and full tests' \
		'make reproduce-fast   Run the bounded fast real-market microstructure study (--fast)' \
		'make reproduce        Run the full multi-day real-market microstructure study' \
		'make benchmark-cpp    Compile and run the C++17 vs Python L2 replay benchmark'

install:
	$(PYTHON) -m pip install -e ".[dev]"

build-cpp:
	bash scripts/build_cpp_l2_replay.sh

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src/lob_forge

test:
	$(PYTHON) -m pytest -q

check: build-cpp
	$(PYTHON) scripts/check_repository.py
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src/lob_forge
	$(PYTHON) -m pytest -q

reproduce-fast: build-cpp
	$(PYTHON) scripts/run_market_study.py --fast

reproduce: build-cpp
	$(PYTHON) scripts/run_market_study.py

benchmark-cpp: build-cpp
	$(PYTHON) -m lob_forge.cli benchmark-cpp
