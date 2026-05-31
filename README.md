# distill-up

`distill-up` is a local-first CLI for building an auditable knowledge base from a Douyin creator's public videos.

V1 scope:

- Douyin only.
- Uses an isolated Playwright browser profile for manual login.
- Downloads conservatively: low concurrency, resumable state, no captcha bypass, no proxy pool, no account risk tooling.
- Keeps original videos permanently.
- Transcribes videos into timestamped segments.
- Exports a local HTML viewer where clicking text jumps to the matching video timestamp.
- Stores transcripts, chunks, search indexes, and distillation outputs in SQLite.
- Builds a creator-specific multi-turn agent with traceable citations, long-term memory, and content planning helpers.
- Uses DeepSeek first and GLM as fallback through OpenAI-compatible chat APIs.

## Local Web Setup

Recommended local setup:

```bash
make setup
cp .env.example .env
# Fill API keys in .env, then start:
make web
```

Open:

```text
http://127.0.0.1:8765
```

Useful Make commands:

| Command | When to use it | What it does |
| --- | --- | --- |
| `make help` | When you forget how to run the app. | Prints a Chinese usage guide in the terminal. |
| `make doctor` | When setup fails or you are on a new machine. | Checks whether Python is 3.11+. |
| `make setup` | First time on a machine. | Creates `.venv`, installs the app, Web dependencies, and Playwright Chromium. |
| `make web` | Daily product entry. | Starts the local Web console at `http://127.0.0.1:8765`. |
| `make web-open` | Same as `make web`, but more convenient. | Starts the Web console and tries to open the browser. |
| `make test` | Before pushing code changes. | Runs compile checks and automated tests. Normal product use does not require it. |
| `make install-transcribe` | Only if you need local Whisper transcription. | Installs `faster-whisper`; this can be large and slow. |
| `make clean` | When caches get messy. | Removes Python/test caches and `.DS_Store`; it does not delete videos, `.env`, or the database. |

On a machine where `python3` is not Python 3.11+, install Python 3.11 first, then run:

```bash
make setup PYTHON=/path/to/python3.11
```

The default local data directory is `./data` when started through `make web`.

## Manual Setup

Install Python 3.11+, `uv`, and `ffmpeg`.

```bash
uv venv
uv pip install -e ".[browser,transcribe,dev]"
python -m playwright install chromium
```

Copy the local env template and fill in keys:

```bash
cp .env.example .env
```

The app auto-loads `.env` from the project root. Keep secrets in `.env`; it is ignored by git.

### Douyin Downloader

Clone the supported downloader:

```bash
distill-up setup douyin-downloader
uv pip install -e ".vendor/douyin-downloader[browser]"
```

This creates `.vendor/douyin-downloader`. It is ignored by git. During ingest, `distill-up` generates a low-concurrency `douyin-downloader.config.yml` under the creator media directory and runs:

```text
python .vendor/douyin-downloader/run.py -c <generated_config>
```

If you prefer a custom downloader, set `DISTILL_UP_DOUYIN_COMMAND` to a wrapper that accepts:

```text
--url <creator_homepage_url> --output <directory> --db <sqlite_path> --limit <n> --cookies <cookie_json> --rate-limit <seconds>
```

## Commands

```bash
distill-up login douyin
distill-up ingest douyin --url <creator_homepage_url> --limit 0
distill-up transcribe --creator <creator_id>
distill-up index --creator <creator_id>
distill-up export-viewer --creator <creator_id>
distill-up distill --creator <creator_id>
distill-up ask --creator <creator_id> "你的问题"
distill-up export-agent --creator <creator_id>
distill-up build-agent --creator <creator_id>
distill-up chat --creator <creator_id> "你的问题"
distill-up chat --creator <creator_id>
distill-up ideate --creator <creator_id> --topic <方向>
distill-up script --creator <creator_id> --topic <选题>
distill-up deck-outline --creator <creator_id> --topic <选题>
distill-up export-agent-web --creator <creator_id>
```

## LLM Configuration

DeepSeek is the default provider:

```dotenv
DEEPSEEK_API_KEY=...
```

GLM fallback:

```dotenv
GLM_API_KEY=...
```

Custom OpenAI-compatible settings:

```dotenv
DISTILL_UP_LLM_BASE_URL=https://api.deepseek.com
DISTILL_UP_LLM_MODEL=deepseek-v4-pro
DISTILL_UP_LLM_FAST_MODEL=deepseek-v4-flash
DISTILL_UP_LLM_API_KEY=...
DISTILL_UP_STYLE_MODE=inspired
DISTILL_UP_WEB_SEARCH=on_demand
DISTILL_UP_EMBEDDING_PROVIDER=local
```

`build-agent` creates a creator profile, knowledge cards, citation metadata, and a reusable system prompt.
`chat`, `ideate`, `script`, and `deck-outline` use local creator RAG first and list citations in the answer.
Optional web search can be enabled by setting `DISTILL_UP_WEB_SEARCH_COMMAND` to a command that accepts the query and prints JSON search results.

## Data Location

By default data is stored under your OS user data directory, for example:

```text
~/Library/Application Support/distill-up
```

Override it with:

```bash
export DISTILL_UP_HOME=/path/to/data
```

## Safety Boundary

This project is designed for authorized, low-rate, auditable collection. It does not implement anti-bot evasion, captcha solving, account pools, proxy rotation, or impersonation of a real creator.
