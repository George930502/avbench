.PHONY: help install install-hooks lint format format-check test check-hygiene check leaderboard clean

VENV_BIN := .venv/bin
PYTHON := $(if $(wildcard $(VENV_BIN)/python),$(VENV_BIN)/python,python3)
RUFF := $(if $(wildcard $(VENV_BIN)/ruff),$(VENV_BIN)/ruff,ruff)
PYTEST := $(if $(wildcard $(VENV_BIN)/pytest),$(VENV_BIN)/pytest,pytest)
AVBENCH := $(if $(wildcard $(VENV_BIN)/avbench),$(VENV_BIN)/avbench,avbench)

help:
	@echo "avbench — Available Makefile targets:"
	@echo "  make install        Install package and dev dependencies via uv"
	@echo "  make install-hooks  Install Git pre-commit hook from scripts/hooks/git_pre_commit.sh"
	@echo "  make lint           Run ruff linter on src, tests, and scripts"
	@echo "  make format         Format code with ruff"
	@echo "  make format-check   Verify code formatting with ruff"
	@echo "  make test           Run pytest unit test suite"
	@echo "  make check-hygiene  Run automated repository hygiene gate"
	@echo "  make check          Run full verification (lint + format-check + test + check-hygiene)"
	@echo "  make leaderboard    Print Phase 1 verified leaderboard from results/"
	@echo "  make clean          Remove caches and build artifacts"

install:
	uv sync --extra dev

install-hooks:
	cp scripts/hooks/git_pre_commit.sh .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
	@echo "Installed Git pre-commit hook to .git/hooks/pre-commit"

lint:
	$(RUFF) check src tests scripts

format:
	$(RUFF) format src tests scripts

format-check:
	$(RUFF) format --check src tests scripts

test:
	$(PYTEST) -v

check-hygiene:
	$(PYTHON) scripts/check_repo_hygiene.py

check: lint format-check test check-hygiene

leaderboard:
	$(AVBENCH) leaderboard

clean:
	find . -maxdepth 4 -type d -name "__pycache__" -not -path "./.venv/*" -not -path "./.local/*" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
