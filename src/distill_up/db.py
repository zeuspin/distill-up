from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import get_paths


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS creator (
  id TEXT PRIMARY KEY,
  platform TEXT NOT NULL,
  handle TEXT,
  display_name TEXT,
  homepage_url TEXT NOT NULL,
  raw_json TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS video (
  id TEXT PRIMARY KEY,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  platform TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  source_url TEXT,
  published_at TEXT,
  duration_ms INTEGER,
  status TEXT NOT NULL DEFAULT 'pending',
  raw_json TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS asset (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  mime_type TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, kind, path)
);

CREATE TABLE IF NOT EXISTS transcript_segment (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  segment_index INTEGER NOT NULL,
  start_ms INTEGER NOT NULL,
  end_ms INTEGER NOT NULL,
  text TEXT NOT NULL,
  model TEXT NOT NULL,
  confidence REAL,
  status TEXT NOT NULL DEFAULT 'ok',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, segment_index)
);

CREATE TABLE IF NOT EXISTS transcript_alt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  text TEXT NOT NULL,
  raw_json TEXT NOT NULL DEFAULT '{}',
  source_asset_path TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, provider, model)
);

CREATE TABLE IF NOT EXISTS transcript_segment_plus (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  segment_index INTEGER NOT NULL,
  start_ms INTEGER NOT NULL,
  end_ms INTEGER NOT NULL,
  text TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'tiny+qwen',
  alignment_score REAL,
  status TEXT NOT NULL DEFAULT 'ok',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, segment_index, source)
);

CREATE TABLE IF NOT EXISTS transcript_qwen_plus (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  item_index INTEGER NOT NULL,
  paragraph_index INTEGER NOT NULL,
  start_ms INTEGER NOT NULL,
  end_ms INTEGER NOT NULL,
  text TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'qwen+tiny',
  alignment_score REAL,
  status TEXT NOT NULL DEFAULT 'ok',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, item_index, source)
);

CREATE TABLE IF NOT EXISTS chunk (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  start_segment_id INTEGER NOT NULL REFERENCES transcript_segment(id) ON DELETE CASCADE,
  end_segment_id INTEGER NOT NULL REFERENCES transcript_segment(id) ON DELETE CASCADE,
  start_ms INTEGER NOT NULL,
  end_ms INTEGER NOT NULL,
  text TEXT NOT NULL,
  transcript_source TEXT NOT NULL DEFAULT 'tiny',
  citation_json TEXT NOT NULL DEFAULT '{}',
  token_estimate INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS embedding (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  chunk_id INTEGER NOT NULL REFERENCES chunk(id) ON DELETE CASCADE,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  vector_json TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(chunk_id, provider, model)
);

CREATE TABLE IF NOT EXISTS distillation_result (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  content TEXT NOT NULL,
  source_chunk_ids TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS creator_profile (
  creator_id TEXT PRIMARY KEY REFERENCES creator(id) ON DELETE CASCADE,
  style_mode TEXT NOT NULL DEFAULT 'inspired',
  version INTEGER NOT NULL DEFAULT 1,
  knowledge_map TEXT NOT NULL DEFAULT '',
  viewpoint_system TEXT NOT NULL DEFAULT '',
  argument_patterns TEXT NOT NULL DEFAULT '',
  style_profile TEXT NOT NULL DEFAULT '',
  topic_preferences TEXT NOT NULL DEFAULT '',
  safety_boundary TEXT NOT NULL DEFAULT '',
  agent_prompt TEXT NOT NULL DEFAULT '',
  raw_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS knowledge_card (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  title TEXT NOT NULL,
  card_type TEXT NOT NULL DEFAULT 'claim',
  summary TEXT NOT NULL,
  evidence TEXT NOT NULL DEFAULT '',
  counterpoint TEXT NOT NULL DEFAULT '',
  use_cases TEXT NOT NULL DEFAULT '',
  source_chunk_ids TEXT NOT NULL DEFAULT '[]',
  citation_json TEXT NOT NULL DEFAULT '[]',
  embedding_text TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS conversation (
  id TEXT PRIMARY KEY,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  title TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS message (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversation(id) ON DELETE CASCADE,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  citation_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS memory (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT REFERENCES creator(id) ON DELETE CASCADE,
  scope TEXT NOT NULL DEFAULT 'user',
  kind TEXT NOT NULL DEFAULT 'note',
  content TEXT NOT NULL,
  importance INTEGER NOT NULL DEFAULT 1,
  expires_at TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS citation (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT REFERENCES creator(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  label TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  url TEXT,
  video_id TEXT,
  chunk_id INTEGER REFERENCES chunk(id) ON DELETE SET NULL,
  start_ms INTEGER,
  end_ms INTEGER,
  source_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS content_project (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  project_type TEXT NOT NULL,
  topic TEXT NOT NULL,
  content TEXT NOT NULL,
  citation_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS video_tag (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  tag TEXT NOT NULL,
  tag_type TEXT NOT NULL DEFAULT 'topic',
  confidence REAL NOT NULL DEFAULT 0.6,
  source TEXT NOT NULL DEFAULT 'local_rule',
  evidence TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_video_tag_creator ON video_tag(creator_id, tag);
CREATE INDEX IF NOT EXISTS idx_video_tag_video ON video_tag(video_id);

CREATE TABLE IF NOT EXISTS quote_line (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  video_id TEXT NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  text TEXT NOT NULL,
  start_ms INTEGER,
  end_ms INTEGER,
  score REAL NOT NULL DEFAULT 0,
  reason TEXT NOT NULL DEFAULT '',
  tags_json TEXT NOT NULL DEFAULT '[]',
  source TEXT NOT NULL DEFAULT 'local_rule',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(video_id, text)
);

CREATE INDEX IF NOT EXISTS idx_quote_line_creator_score ON quote_line(creator_id, score);
CREATE INDEX IF NOT EXISTS idx_quote_line_video ON quote_line(video_id);

CREATE TABLE IF NOT EXISTS job (
  id TEXT PRIMARY KEY,
  creator_id TEXT REFERENCES creator(id) ON DELETE SET NULL,
  job_type TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  progress INTEGER NOT NULL DEFAULT 0,
  input_json TEXT NOT NULL DEFAULT '{}',
  result_json TEXT NOT NULL DEFAULT '{}',
  log TEXT NOT NULL DEFAULT '',
  error TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  started_at TEXT,
  finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_job_creator_status ON job(creator_id, status);
CREATE INDEX IF NOT EXISTS idx_job_created ON job(created_at);

CREATE TABLE IF NOT EXISTS creator_update_probe (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  homepage_url TEXT NOT NULL,
  discovered_count INTEGER NOT NULL DEFAULT 0,
  new_count INTEGER NOT NULL DEFAULT 0,
  new_items_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'ok',
  error TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_creator_update_probe_creator ON creator_update_probe(creator_id, created_at);

CREATE TABLE IF NOT EXISTS crawl_plan (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  platform TEXT NOT NULL,
  source_url TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  discovered_count INTEGER NOT NULL DEFAULT 0,
  new_count INTEGER NOT NULL DEFAULT 0,
  updated_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS crawl_plan_item (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  creator_id TEXT NOT NULL REFERENCES creator(id) ON DELETE CASCADE,
  platform TEXT NOT NULL,
  aweme_id TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  source_url TEXT NOT NULL,
  published_at INTEGER,
  duration_ms INTEGER,
  media_type TEXT NOT NULL DEFAULT 'video',
  status TEXT NOT NULL DEFAULT 'planned',
  priority INTEGER NOT NULL DEFAULT 0,
  raw_json TEXT NOT NULL DEFAULT '{}',
  first_seen_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_seen_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(platform, aweme_id)
);

CREATE INDEX IF NOT EXISTS idx_crawl_plan_item_creator ON crawl_plan_item(creator_id);
CREATE INDEX IF NOT EXISTS idx_crawl_plan_item_status ON crawl_plan_item(status);
CREATE INDEX IF NOT EXISTS idx_crawl_plan_item_published ON crawl_plan_item(published_at);

CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
  text,
  video_id UNINDEXED,
  segment_id UNINDEXED,
  start_ms UNINDEXED,
  end_ms UNINDEXED
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
  text,
  video_id UNINDEXED,
  chunk_id UNINDEXED,
  start_ms UNINDEXED,
  end_ms UNINDEXED
);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_paths().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with session(db_path) as conn:
        conn.executescript(SCHEMA)
        _ensure_schema_updates(conn)


def _ensure_schema_updates(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "chunk", "transcript_source", "TEXT NOT NULL DEFAULT 'tiny'")
    _add_column_if_missing(conn, "chunk", "citation_json", "TEXT NOT NULL DEFAULT '{}'")


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def upsert_creator(
    conn: sqlite3.Connection,
    *,
    creator_id: str,
    platform: str,
    homepage_url: str,
    handle: str | None = None,
    display_name: str | None = None,
    raw: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO creator (id, platform, handle, display_name, homepage_url, raw_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(id) DO UPDATE SET
          handle=excluded.handle,
          display_name=excluded.display_name,
          homepage_url=excluded.homepage_url,
          raw_json=excluded.raw_json,
          updated_at=CURRENT_TIMESTAMP
        """,
        (creator_id, platform, handle, display_name, homepage_url, json.dumps(raw or {}, ensure_ascii=False)),
    )


def upsert_video(
    conn: sqlite3.Connection,
    *,
    video_id: str,
    creator_id: str,
    platform: str,
    title: str,
    source_url: str | None = None,
    published_at: str | None = None,
    duration_ms: int | None = None,
    status: str = "downloaded",
    raw: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO video
          (id, creator_id, platform, title, source_url, published_at, duration_ms, status, raw_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(id) DO UPDATE SET
          title=excluded.title,
          source_url=excluded.source_url,
          published_at=excluded.published_at,
          duration_ms=excluded.duration_ms,
          status=excluded.status,
          raw_json=excluded.raw_json,
          updated_at=CURRENT_TIMESTAMP
        """,
        (
            video_id,
            creator_id,
            platform,
            title,
            source_url,
            published_at,
            duration_ms,
            status,
            json.dumps(raw or {}, ensure_ascii=False),
        ),
    )


def add_asset(conn: sqlite3.Connection, *, video_id: str, kind: str, path: Path, mime_type: str | None = None) -> None:
    normalized_path = str(path.expanduser().resolve())
    conn.execute(
        "INSERT OR IGNORE INTO asset (video_id, kind, path, mime_type) VALUES (?, ?, ?, ?)",
        (video_id, kind, normalized_path, mime_type),
    )


def upsert_crawl_plan_item(
    conn: sqlite3.Connection,
    *,
    creator_id: str,
    platform: str,
    aweme_id: str,
    title: str,
    source_url: str,
    published_at: int | None,
    duration_ms: int | None,
    media_type: str,
    raw: dict[str, Any] | None = None,
) -> bool:
    existing = conn.execute(
        "SELECT id, status FROM crawl_plan_item WHERE platform = ? AND aweme_id = ?",
        (platform, aweme_id),
    ).fetchone()
    downloaded = conn.execute("SELECT 1 FROM video WHERE id = ?", (aweme_id,)).fetchone()
    status = "downloaded" if downloaded else (existing["status"] if existing else "planned")
    conn.execute(
        """
        INSERT INTO crawl_plan_item
          (creator_id, platform, aweme_id, title, source_url, published_at, duration_ms, media_type, status, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(platform, aweme_id) DO UPDATE SET
          creator_id=excluded.creator_id,
          title=excluded.title,
          source_url=excluded.source_url,
          published_at=excluded.published_at,
          duration_ms=excluded.duration_ms,
          media_type=excluded.media_type,
          status=CASE
            WHEN crawl_plan_item.status IN ('downloaded', 'transcribed', 'indexed', 'skipped') THEN crawl_plan_item.status
            ELSE excluded.status
          END,
          raw_json=excluded.raw_json,
          last_seen_at=CURRENT_TIMESTAMP
        """,
        (
            creator_id,
            platform,
            aweme_id,
            title,
            source_url,
            published_at,
            duration_ms,
            media_type,
            status,
            json.dumps(raw or {}, ensure_ascii=False),
        ),
    )
    return existing is None
