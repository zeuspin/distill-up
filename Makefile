# distill-up local product helper.
# Run `make help` to see the human-readable guide.

# Python used to create .venv on a new machine.
PYTHON ?= python3

# Local virtual environment. Do not copy it between machines; recreate with `make setup`.
VENV ?= .venv

# Internal command shortcuts.
PIP := $(VENV)/bin/python -m pip
DISTILL_UP := $(VENV)/bin/python -m distill_up.cli

# Local app data. Started through `make web`, data lives in ./data by default.
DISTILL_UP_HOME ?= ./data

# Web console address.
HOST ?= 127.0.0.1
PORT ?= 8765

.PHONY: help doctor venv install install-browser install-transcribe setup web web-open test clean clean-venv freeze

help:
	@echo "distill-up 本地运行指南"
	@echo ""
	@echo "第一次在一台电脑上使用，按这个顺序："
	@echo "  1. make setup"
	@echo "     初始化运行环境：创建 .venv，安装 distill-up、Web 依赖、Playwright 浏览器。"
	@echo "     需要联网下载 Python 依赖；通常只需要执行一次。"
	@echo ""
	@echo "  2. cp .env.example .env"
	@echo "     生成本地配置文件，然后把 DeepSeek / DashScope 等 API Key 填进去。"
	@echo "     .env 不会提交到 GitHub。"
	@echo ""
	@echo "  3. make web"
	@echo "     启动本地 Web 控制台，浏览器打开：http://$(HOST):$(PORT)"
	@echo "     这是日常使用入口：选择 UP 主、资料库、Agent 生产台都在这里。"
	@echo ""
	@echo "日常常用命令："
	@echo "  make help"
	@echo "     显示这份说明。忘记命令时先运行它。"
	@echo ""
	@echo "  make web"
	@echo "     启动 Web 服务，但不主动弹出浏览器。适合你自己打开或刷新已有页面。"
	@echo ""
	@echo "  make web-open"
	@echo "     启动 Web 服务，并尝试自动打开浏览器。"
	@echo ""
	@echo "检查和维护命令："
	@echo "  make doctor"
	@echo "     检查当前 Python 环境是否满足要求。distill-up 需要 Python 3.11+。"
	@echo ""
	@echo "  make test"
	@echo "     给开发者用：运行自动化测试，确认代码没有被改坏。普通使用不需要每天跑。"
	@echo ""
	@echo "  make install-transcribe"
	@echo "     安装本地转写依赖 faster-whisper。体积较大；如果只用 Qwen/云端转写，可以先不装。"
	@echo ""
	@echo "  make clean"
	@echo "     清理 Python 缓存、测试缓存、.DS_Store。不会删除视频、数据库、配置。"
	@echo ""
	@echo "  make clean-venv"
	@echo "     删除 .venv 运行环境。环境坏了或 Python 版本不对时才用；之后需要重新 make setup。"
	@echo ""
	@echo "可选参数示例："
	@echo "  make setup PYTHON=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"
	@echo "     当系统 python3 不是 3.11+ 时，用指定 Python 创建环境。"
	@echo ""
	@echo "  make web DISTILL_UP_HOME=/Volumes/External/distill-data"
	@echo "     使用外部硬盘或其他目录作为数据目录。"
	@echo ""
	@echo "  make web HOST=0.0.0.0 PORT=8765"
	@echo "     允许局域网其他设备访问。本机单人使用时保持默认 127.0.0.1 更稳。"

doctor:
	@echo "检查 Python 版本..."
	@if [ -x "$(VENV)/bin/python" ]; then \
		"$(VENV)/bin/python" -c 'import sys; v=sys.version_info; print(f"$(VENV) Python {v.major}.{v.minor}.{v.micro}"); raise SystemExit(0 if v >= (3, 11) else "$(VENV) uses Python < 3.11. Run: make clean-venv && make setup PYTHON=/path/to/python3.11")'; \
	else \
		$(PYTHON) -c 'import sys; v=sys.version_info; print(f"Python {v.major}.{v.minor}.{v.micro}"); raise SystemExit(0 if v >= (3, 11) else "Python 3.11+ is required. Install Python 3.11 or run: make setup PYTHON=/path/to/python3.11")'; \
	fi

venv: doctor
	@if [ -x "$(VENV)/bin/python" ]; then \
		echo "使用已有运行环境：$(VENV)"; \
	else \
		echo "创建本地运行环境：$(VENV)"; \
		$(PYTHON) -m venv $(VENV); \
		$(VENV)/bin/python -m ensurepip --upgrade; \
		$(PIP) install --upgrade pip setuptools wheel; \
	fi

install: venv
	@echo "安装 distill-up 基础依赖、Web 依赖、测试依赖..."
	$(PIP) install -e ".[browser,dev]"

install-browser: install
	@echo "安装 Playwright Chromium 浏览器，用于抖音登录/抓取辅助..."
	$(VENV)/bin/python -m playwright install chromium

install-transcribe: install
	@echo "安装本地转写依赖 faster-whisper。这个步骤可能比较慢、占用空间较大..."
	$(PIP) install -e ".[transcribe]"

setup: install-browser
	@mkdir -p "$(DISTILL_UP_HOME)"
	@if [ ! -f .env ]; then cp .env.example .env; echo "已从 .env.example 创建 .env。请填写 API Key 后再使用 LLM/ASR 功能。"; fi
	@echo "初始化完成。启动产品：make web"

web:
	@echo "启动 distill-up Web 控制台：http://$(HOST):$(PORT)"
	@echo "数据目录：$(DISTILL_UP_HOME)"
	DISTILL_UP_HOME="$(DISTILL_UP_HOME)" $(DISTILL_UP) web --host "$(HOST)" --port "$(PORT)" --no-open

web-open:
	@echo "启动 distill-up Web 控制台并尝试打开浏览器：http://$(HOST):$(PORT)"
	@echo "数据目录：$(DISTILL_UP_HOME)"
	DISTILL_UP_HOME="$(DISTILL_UP_HOME)" $(DISTILL_UP) web --host "$(HOST)" --port "$(PORT)" --open

test: install
	@echo "运行代码编译检查和自动化测试..."
	$(VENV)/bin/python -m compileall -q src tests
	$(VENV)/bin/python -m pytest

freeze: install
	@echo "输出当前 Python 依赖版本，主要用于排查环境问题..."
	$(PIP) freeze

clean:
	@echo "清理缓存文件。不会删除 data/、.env、视频或数据库。"
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" -o -name ".mypy_cache" \) -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name ".DS_Store" \) -delete

clean-venv:
	@echo "删除 .venv 运行环境。之后需要重新执行 make setup。"
	rm -rf "$(VENV)"
