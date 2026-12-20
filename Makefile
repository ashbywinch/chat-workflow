# Makefile for chat-workflow — single dev entry point.
#
# DO NOT CHANGE:
# - SHELL + .SHELLFLAGS (the shell pin): make's default /bin/sh is dash on
#   Debian/Ubuntu — including the CI runners — and dash has no `pipefail`.
#   Without the pin, a bash-ism passes locally and dies in CI with
#   "Illegal option -o pipefail".
# - `deps` never depends on `install-hooks`: a hook that calls `make check`
#   would re-copy/refuse the very hook file (the pre-push deadlock).
# - `check` = lint-check + typecheck + lucidlint + merge markers + docs — the
#   single gate CI and pre-push both run. Lucidlint scans per file: its `--repo`
#   mode does not walk this tree.
# - `clean` never touches user data (only .venv + generated reports).

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

.PHONY: help install setup deps uv-sync install-hooks run test test-unit test-verbose test-all check lint lint-check lint-github lucidlint merge-markers-check typecheck typecheck-update-baseline format coverage docs-check fixtures-check dist actionlint gitleaks evals evals-parallel evals-test evals-verbose evals-smoke evals-incremental clean

# Variables
PYTHON := .venv/bin/python
UV := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
OUT := .venv/bin/chat-workflow
RUFF := .venv/bin/ruff
LUCIDLINT := .venv/bin/lucidlint
TOOLS := .tools
ACTIONLINT := $(TOOLS)/actionlint
GITLEAKS := $(TOOLS)/gitleaks
UNITTEST := $(PYTHON) -m unittest
UNITTEST_PARALLEL := $(PYTHON) -m unittest_parallel
# Unit tests never call a model: the LLM judge is explicitly off. Evals are the
# real-model suite and fail loudly when credentials are absent.
UNIT_TEST_ENV := CHAT_WORKFLOW_SKIP_LLM_VALIDATION=1
COVERAGE := .venv/bin/coverage
EVAL_TIMEOUT ?= 14400
EVAL_JOBS ?= 4

# Colors for output
GREEN := \033[0;32m
YELLOW := \033[1;33m
RED := \033[0;31m
NC := \033[0m # No Color

help:
	@echo "Available commands:"
	@echo "  ${GREEN}make install${NC}            Create venv, install deps + hooks, ensure .env exists"
	@echo "  ${GREEN}make setup${NC}              Alias for install"
	@echo "  ${GREEN}make check${NC}              Lint + typecheck + lucidlint — the pre-push gate"
	@echo "  ${GREEN}make test${NC}               Run unit tests (no API key required)"
	@echo "  ${GREEN}make test-verbose${NC}       Run unit tests with verbose output"
	@echo "  ${GREEN}make test-all${NC}           Run unit tests + evals"
	@echo "  ${GREEN}make evals${NC}              Run evaluation tests with real API (requires gateway token)"
	@echo "  ${GREEN}make evals-parallel${NC}     Run evals in parallel worker processes (EVAL_JOBS=4)"
	@echo "  ${GREEN}make evals-test TEST=...${NC} Run one targeted eval (module/class/test path)"
	@echo "  ${GREEN}make evals-smoke${NC}        Quick eval subset (test_real_api + debug_streaming, ~5 min)"
	@echo "  ${GREEN}make evals-incremental${NC}  Change-aware eval subset (auto-detects affected evals)"
	@echo "  ${GREEN}make coverage${NC}           Run tests with coverage report (coverage.xml for CI)"
	@echo "  ${GREEN}make docs-check${NC}         Every relative markdown link resolves"
	@echo "  ${GREEN}make lint${NC}               Check code quality with ruff"
	@echo "  ${GREEN}make format${NC}             Auto-fix linting issues"
	@echo "  ${GREEN}make lucidlint${NC}          Code-health gate over every Python file"
	@echo "  ${GREEN}make merge-markers-check${NC} No tracked file has a conflict marker"
	@echo "  ${GREEN}make actionlint${NC}         Validate the GitHub workflow files"
	@echo "  ${GREEN}make gitleaks${NC}           Scan every committed object for secrets"
	@echo "  ${GREEN}make dist${NC}               Build the sdist and wheel"
	@echo "  ${GREEN}make typecheck${NC}          Pyrefly, gated on the committed baseline"
	@echo "  ${GREEN}make clean${NC}              Clean up generated files (removes .venv)"

install: setup

setup: deps install-hooks
	@[ -f .env ] || cp .env.example .env
	@echo "${GREEN}✓ Setup complete${NC}"

# What CHECK targets actually need — no hook machinery. A check must never
# depend on install-hooks (see the deadlock note at the top).
deps: uv-sync

uv-sync:
	@$(UV) --version >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	@$(UV) sync --all-extras

install-hooks:
	@HOOKS_DIR=$$(git rev-parse --git-path hooks); \
	mkdir -p "$$HOOKS_DIR"; \
	for hook in pre-commit pre-push; do \
		if [ -f "$$HOOKS_DIR/$$hook" ] && ! cmp -s scripts/$$hook "$$HOOKS_DIR/$$hook"; then \
			echo "${YELLOW}Overwriting an existing $$hook hook (scripts/ is the single source of truth — re-run after pulling updates)${NC}"; \
		fi; \
		cp scripts/$$hook "$$HOOKS_DIR/$$hook"; \
		chmod +x "$$HOOKS_DIR/$$hook"; \
	done
	@echo "${GREEN}✓ Hooks installed (pre-commit: lint + gitleaks; pre-push: make check)${NC}"

run: setup
	@$(OUT) evaluation-criteria generate-reviewed-criteria --context "A birthday present"

# The exact gate a push must pass — run identically by CI and the pre-push
# hook (single source of truth; no test run — too slow for a hook, and CI's
# `make test` already includes these).
check: deps lint-check typecheck lucidlint merge-markers-check docs-check

test: deps lint-check typecheck merge-markers-check
	@$(UNIT_TEST_ENV) $(UNITTEST) discover tests/unit/

test-unit: test

test-verbose: deps lint-check typecheck
	@$(UNIT_TEST_ENV) $(UNITTEST) discover tests/unit/ -v

test-all: test evals

dist: deps
	@$(UV) build

coverage: deps
	@$(UNIT_TEST_ENV) $(COVERAGE) run -m unittest discover tests/unit/
	@$(COVERAGE) report -m
	@$(COVERAGE) xml
	@$(COVERAGE) html
	@echo "${GREEN}Coverage report generated: htmlcov/index.html${NC}"

fixtures-check: deps
	@$(UNIT_TEST_ENV) $(PYTHON) scripts/check_eval_fixtures.py

docs-check: deps  # every relative markdown link resolves (house standard)
	@$(UNIT_TEST_ENV) $(UNITTEST) tests.unit.test_docs_links

lint: deps lint-check

lint-check: deps  # Shared with the pre-commit hook — single source of truth for the lint scope
	@$(RUFF) check chat_workflow/ workflows/ tests/ chat_workflow_cli/

lint-github: deps  # CI only: findings surface as PR annotations
	@$(RUFF) check chat_workflow/ workflows/ tests/ chat_workflow_cli/ --output-format=github

lucidlint: deps  # per-file: the CLI --repo mode does not walk this tree
	@$(PYTHON) scripts/lucidlint_all.py $(LUCIDLINT)

merge-markers-check: deps  # a committed marker is a merge someone stopped halfway
	@$(PYTHON) scripts/check_merge_markers.py

# System binaries live in .tools/, installed by their own target — never
# assumed preinstalled and never downloaded by a workflow step.
$(ACTIONLINT):
	@mkdir -p $(TOOLS)
	@curl -sSfL https://github.com/rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_linux_amd64.tar.gz -o $(TOOLS)/actionlint.tgz
	@echo "8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8  $(TOOLS)/actionlint.tgz" | sha256sum -c -
	@tar -xzf $(TOOLS)/actionlint.tgz -C $(TOOLS) actionlint
	@rm $(TOOLS)/actionlint.tgz

actionlint: $(ACTIONLINT)
	@$(ACTIONLINT) -color .github/workflows/*.yml

$(GITLEAKS):
	@mkdir -p $(TOOLS)
	@curl -sSfL https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz -o $(TOOLS)/gitleaks.tgz
	@echo "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb  $(TOOLS)/gitleaks.tgz" | sha256sum -c -
	@tar -xzf $(TOOLS)/gitleaks.tgz -C $(TOOLS) gitleaks
	@rm $(TOOLS)/gitleaks.tgz

gitleaks: $(GITLEAKS)
	@$(GITLEAKS) git --no-banner -v

# pyrefly + BOTH-direction baseline lock (new errors AND stale entries fail)
typecheck: deps
	@$(PYTHON) scripts/pyrefly-lock.py check --pyrefly-config pyrefly.toml

# After a deliberate diagnostic change, commit the refresh
typecheck-update-baseline: deps
	@$(PYTHON) scripts/pyrefly-lock.py update-baseline --pyrefly-config pyrefly.toml

# Auto-fix linting issues
format: setup
	@$(RUFF) check --fix chat_workflow/ workflows/ tests/ chat_workflow_cli/
	@$(RUFF) format chat_workflow/ workflows/ tests/ chat_workflow_cli/

# Evals call the real LLM through Cloudflare AI Gateway. `load_dotenv()` in
# the library reads .env (created by `make setup`); real env vars win.
evals: deps lint-check typecheck
	@rm -f test-results/eval-report*.txt
	@CHAT_WORKFLOW_EVAL_REPORT=1 $(PYTHON) scripts/run_with_timeout.py --timeout $(EVAL_TIMEOUT) -- $(UNITTEST) discover tests/evals/

evals-parallel: deps lint-check typecheck merge-markers-check
	@rm -f test-results/eval-report*.txt
	@CHAT_WORKFLOW_EVAL_REPORT=1 $(PYTHON) scripts/run_with_timeout.py --timeout $(EVAL_TIMEOUT) -- $(UNITTEST_PARALLEL) -s tests/evals -t . --level test -j $(EVAL_JOBS) --disable-process-pooling

evals-verbose: deps lint-check typecheck
	@rm -f test-results/eval-report*.txt
	@CHAT_WORKFLOW_EVAL_REPORT=1 $(PYTHON) scripts/run_with_timeout.py --timeout $(EVAL_TIMEOUT) -- $(UNITTEST) discover tests/evals/ -v

evals-test: deps lint-check typecheck merge-markers-check
	@test -n "$(TEST)" || { echo "${RED}Usage: make evals-test TEST=tests.evals.single...${NC}"; exit 1; }
	@rm -f test-results/eval-report*.txt
	@CHAT_WORKFLOW_EVAL_REPORT=1 $(PYTHON) scripts/run_with_timeout.py --timeout $(EVAL_TIMEOUT) -- $(UNITTEST) $(TEST)

evals-smoke: deps lint-check typecheck
	@$(PYTHON) scripts/run_with_timeout.py --timeout 600 -- $(UNITTEST) tests.evals.test_real_api tests.evals.test_debug_streaming -v

evals-incremental: deps lint-check typecheck
	@echo "${YELLOW}Updating dependency graph...${NC}"
	@$(PYTHON) -m code_review_graph update 2>&1 | grep -v "^$$" || true
	@FILES=$$($(PYTHON) scripts/affected_evals.py --git-base origin/main); \
	COUNT=$$(echo $$FILES | wc -w); \
	TOTAL=$$($(PYTHON) -c "import glob; print(len(glob.glob('tests/evals/**/test_*.py', recursive=True)))"); \
	if [ -z "$$FILES" ]; then \
		echo "${GREEN}No evals affected by current changes.${NC}"; \
	else \
		echo "${YELLOW}Running $$COUNT of $$TOTAL evals...${NC}"; \
		$(PYTHON) scripts/run_with_timeout.py --timeout 1800 -- $(UNITTEST) $$FILES; \
	fi

clean:
	@rm -rf .venv htmlcov/
	@rm -f .coverage coverage.xml
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
