.PHONY: help setup install install-hooks lint format format-check compile import-check test check-hygiene check leaderboard clean

VENV_BIN := .venv/bin
PYTHON := $(if $(wildcard $(VENV_BIN)/python),$(VENV_BIN)/python,python3)
RUFF := $(if $(wildcard $(VENV_BIN)/ruff),$(VENV_BIN)/ruff,ruff)
PYTEST := $(if $(wildcard $(VENV_BIN)/pytest),$(VENV_BIN)/pytest,pytest)
AVBENCH := $(if $(wildcard $(VENV_BIN)/avbench),$(VENV_BIN)/avbench,avbench)

help:
	@echo "avbench — Available Makefile targets:"
	@echo "  make setup          Install locked dev environment and configure .githooks"
	@echo "  make lint           Run ruff linter on src, tests, scripts, and benchmarks"
	@echo "  make format         Format code with ruff"
	@echo "  make format-check   Verify code formatting with ruff"
	@echo "  make compile        Byte-compile all tracked Python files"
	@echo "  make import-check   Verify CPU-only import isolation for avbench"
	@echo "  make test           Run pytest unit test suite"
	@echo "  make check-hygiene  Run automated repository hygiene gate"
	@echo "  make check          Run full verification suite"
	@echo "  make leaderboard    Print verified leaderboard from results/"
	@echo "  make clean          Remove caches and build artifacts"

setup: install install-hooks

install:
	uv sync --frozen --extra dev

install-hooks:
	git config core.hooksPath .githooks
	chmod +x .githooks/pre-commit
	@echo "Configured git core.hooksPath -> .githooks"

lint:
	$(RUFF) check src tests scripts benchmarks/phase2
	$(RUFF) check --select E9,F63,F7,F82 benchmarks/phase1

format:
	$(RUFF) format src tests scripts benchmarks/phase2

format-check:
	$(RUFF) format --check src tests scripts benchmarks/phase2

compile:
	$(PYTHON) -c 'import py_compile, subprocess; files=sorted({f for f in subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","*.py"], text=True).splitlines() if f}); [py_compile.compile(f, doraise=True) for f in files]; print(f"[PASS] py_compile succeeded on {len(files)} Python files.")'

import-check:
	$(PYTHON) -c 'import sys, avbench; banned={"torch","transformers","timm","pynvml"} & set(sys.modules); assert not banned, f"GPU modules imported by avbench: {banned}"; print("[PASS] avbench CPU-only import isolation verified.")'

test:
	$(PYTEST) -v

check-hygiene:
	$(PYTHON) scripts/check_repo_hygiene.py
	@test -z "$$(git ls-files -ci --exclude-standard)" || (echo "[FAIL] Tracked files match .gitignore:" >&2; git ls-files -ci --exclude-standard >&2; exit 1)

check: lint format-check compile import-check test check-hygiene
	$(AVBENCH) check

leaderboard:
	$(AVBENCH) leaderboard

clean:
	find . -maxdepth 4 -type d -name "__pycache__" -not -path "./.venv/*" -not -path "./.local/*" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
