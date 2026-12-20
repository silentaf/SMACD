# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0

# Python interpreter of the model environment
# Override with: make <target> PYTHON=<python>
PYTHON ?= ../../.venv-deltawake/bin/python

.DEFAULT_GOAL := help

help: ## Show this help message
	@grep -hE '^[a-zA-Z0-9_.-]+:.*## .*$$' Makefile | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'
.PHONY: help

test: ## Run the golden-model unit tests
	$(PYTHON) -m pytest -q tests
.PHONY: test

clean: ## Delete the compiled modulator and Python caches
	rm -rf build .pytest_cache tests/__pycache__ dwmodel/__pycache__
.PHONY: clean
