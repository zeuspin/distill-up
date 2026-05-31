PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/python -m pip
DISTILL_UP := $(VENV)/bin/python -m distill_up.cli
DISTILL_UP_HOME ?= ./data
HOST ?= 127.0.0.1
PORT ?= 8765

.PHONY: help doctor venv install install-browser install-transcribe setup web web-open test clean clean-venv freeze

help:
	@echo "distill-up local commands"
	@echo ""
	@echo "First-time setup:"
	@echo "  make setup              Create .venv, install app + browser/dev deps"
	@echo "  cp .env.example .env    Fill DeepSeek/DashScope keys in .env"
	@echo "  make web                Start local Web console at http://$(HOST):$(PORT)"
	@echo ""
	@echo "Common:"
	@echo "  make web                Start without opening browser"
	@echo "  make web-open           Start and open browser"
	@echo "  make test               Run tests"
	@echo "  make doctor             Check Python version"
	@echo ""
	@echo "Optional:"
	@echo "  make install-transcribe Install local transcription dependencies"
	@echo "  make clean              Remove caches"
	@echo "  make clean-venv         Remove .venv completely"
	@echo ""
	@echo "Variables:"
	@echo "  PYTHON=python3.11       Python executable to create venv"
	@echo "  DISTILL_UP_HOME=./data  Local data directory"
	@echo "  HOST=127.0.0.1 PORT=8765 Web listen address"

doctor:
	@if [ -x "$(VENV)/bin/python" ]; then \
		"$(VENV)/bin/python" -c 'import sys; v=sys.version_info; print(f"$(VENV) Python {v.major}.{v.minor}.{v.micro}"); raise SystemExit(0 if v >= (3, 11) else "$(VENV) uses Python < 3.11. Run: make clean-venv && make setup PYTHON=/path/to/python3.11")'; \
	else \
		$(PYTHON) -c 'import sys; v=sys.version_info; print(f"Python {v.major}.{v.minor}.{v.micro}"); raise SystemExit(0 if v >= (3, 11) else "Python 3.11+ is required. Install Python 3.11 or run: make setup PYTHON=/path/to/python3.11")'; \
	fi

venv: doctor
	@if [ -x "$(VENV)/bin/python" ]; then \
		echo "Using existing $(VENV)"; \
	else \
		$(PYTHON) -m venv $(VENV); \
		$(VENV)/bin/python -m ensurepip --upgrade; \
		$(PIP) install --upgrade pip setuptools wheel; \
	fi

install: venv
	$(PIP) install -e ".[browser,dev]"

install-browser: install
	$(VENV)/bin/python -m playwright install chromium

install-transcribe: install
	$(PIP) install -e ".[transcribe]"

setup: install-browser
	@mkdir -p "$(DISTILL_UP_HOME)"
	@if [ ! -f .env ]; then cp .env.example .env; echo "Created .env from .env.example. Fill API keys before using LLM features."; fi
	@echo "Setup complete. Start with: make web"

web:
	DISTILL_UP_HOME="$(DISTILL_UP_HOME)" $(DISTILL_UP) web --host "$(HOST)" --port "$(PORT)" --no-open

web-open:
	DISTILL_UP_HOME="$(DISTILL_UP_HOME)" $(DISTILL_UP) web --host "$(HOST)" --port "$(PORT)" --open

test: install
	$(VENV)/bin/python -m compileall -q src tests
	$(VENV)/bin/python -m pytest

freeze: install
	$(PIP) freeze

clean:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" -o -name ".mypy_cache" \) -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name ".DS_Store" \) -delete

clean-venv:
	rm -rf "$(VENV)"
