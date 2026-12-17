# Each plugin installs and locks its own published dependencies.
PNPM ?= pnpm
TEST_ARGS ?=
TEST_SERVER_ARGS ?=
TEST_COMMAND = "$(MAKE)" run-tests

include $(dir $(lastword $(MAKEFILE_LIST)))../../scripts/dev/temporal-test.mk

.PHONY: sync sync-latest check-deps lint test run-tests build clean help
sync:
	$(PNPM) install --frozen-lockfile

sync-latest:
	$(PNPM) update --latest=false --config.minimum-release-age=0

# Resolve without the committed lock, preserving the manifest and node_modules.
check-deps:
	@set -eu; \
	lock_dir=$$(mktemp -d); \
	trap 'rm -rf "$$lock_dir"' EXIT; \
	$(PNPM) install --lockfile-only --ignore-scripts --no-frozen-lockfile --lockfile-dir "$$lock_dir"

lint:
	$(PNPM) run lint

test:
	$(PNPM) run build
	$(TEMPORAL_TEST) $(TEST_SERVER_ARGS) -- $(TEST_COMMAND)

run-tests:
	$(PNPM) run test $(TEST_ARGS)

build:
	$(PNPM) run build
	$(PNPM) run pack

clean:
	$(PNPM) exec tsc --build --clean tsconfig.json tsconfig.esm.json
	node -e "for (const path of ['lib', 'esm', 'dist', 'tests/helpers/lib']) require('node:fs').rmSync(path, {recursive: true, force: true})"

help:
	@echo "sync sync-latest check-deps lint test build clean"
