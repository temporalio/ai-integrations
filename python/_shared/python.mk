# Shared make targets for every Python plugin in this repository.
#
# A plugin's Makefile is exactly two lines:
#     DIST := temporalio-<name>
#     include ../_shared/python.mk
#
# Every target is a plain `uv` command. CI runs these same targets
# (.github/workflows/_python-plugin.yml), so there is one definition of "lint" and "test".
# See AGENTS.md ("Python conventions") for the reasoning behind each target.

ifndef DIST
$(error DIST must be set to the plugin's distribution name (e.g. temporalio-openai-agents) before including python.mk)
endif

# `temporalio` is a regular package owned by the SDK wheel, so an editable install of this
# plugin cannot reliably extend it with another package root. Every uv command below runs non-editable.
export UV_NO_EDITABLE := 1

TEST_ARGS ?=
# Keep the dependency versions selected by sync, sync-latest or sync-lowest through all tool runs.
UV_RUN := uv run --locked
PYTEST := pytest -n auto --dist=worksteal
# uv records sync-lowest's resolution mode in uv.lock, and `uv run --locked` rejects a lock
# made another way, so every target keeps that mode while the lock has it.
ifneq ($(shell grep -s 'resolution-mode = "lowest-direct"' uv.lock),)
export UV_RESOLUTION := lowest-direct
endif

.PHONY: help sync sync-latest sync-lowest check-deps format lint test build clean

help: ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

# Install the plugin as a non-editable wheel.
sync: ## Install locked dependencies and this plugin (non-editable); creates uv.lock on first run
	@test -f uv.lock || uv lock
	uv sync --locked

sync-latest: export UV_RESOLUTION := highest
sync-latest: ## Re-lock to the newest allowed versions and install (nightly lane; lock not committed)
	uv lock --upgrade
	uv sync --locked

sync-lowest: export UV_RESOLUTION := lowest-direct
sync-lowest: ## Re-lock to the lowest allowed versions of direct dependencies and install (nightly lane; lock not committed)
	uv lock --upgrade
	uv sync --locked

check-deps: ## Check fresh resolution under the dependency cooldown without changing uv.lock
	uv lock --upgrade --dry-run

format: ## Fix import order and formatting
	$(UV_RUN) ruff check --select I --fix
	$(UV_RUN) ruff format

lint: ## Import order, formatting, pyright, mypy, basedpyright, docstrings
	$(UV_RUN) ruff check --select I
	$(UV_RUN) ruff format --check
	$(UV_RUN) pyright
	$(UV_RUN) mypy
	$(UV_RUN) basedpyright
	$(UV_RUN) pydocstyle --ignore-decorators=overload src

test: ## Run the suite against a local dev server
	$(UV_RUN) python ../../scripts/dev/run_temporal_tests.py -- $(PYTEST) $(TEST_ARGS)

build: ## Build sdist and wheel into dist/
	rm -rf dist
	uv build --no-sources --out-dir dist

clean: ## Remove build and test artifacts and the virtualenv
	rm -rf dist .venv junit
