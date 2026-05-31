from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .config import ensure_paths
from .db import init_db, session
from .douyin import _configured_downloader_dir, _run_jiji262_downloader, import_download_manifest
from .indexer import index_creator
from .transcribe import transcribe_creator


@dataclass(frozen=True)
class CrawlSummary:
    attempted: int
    downloaded: int
    transcribed: int
    failed: int


def crawl_douyin_plan(
    *,
    creator_id: str,
    limit: int = 0,
    delay_seconds: float = 20.0,
    transcribe_model: str = "medium",
    compute_type: str = "int8",
    start_index: int = 1,
    end_index: int | None = None,
    index_after: bool = True,
) -> CrawlSummary:
    paths = ensure_paths()
    init_db(paths.db_path)
    creator_dir = paths.media_dir / creator_id
    creator_dir.mkdir(parents=True, exist_ok=True)
    downloader_dir = _configured_downloader_dir()
    if not downloader_dir:
        raise RuntimeError("Douyin downloader is not configured. Run: distill-up setup douyin-downloader")

    items = _select_plan_items(creator_id=creator_id, start_index=start_index, end_index=end_index, limit=limit)
    attempted = downloaded = transcribed = failed = 0

    for position, item in enumerate(items, start=1):
        aweme_id = item["aweme_id"]
        attempted += 1
        _mark_status(aweme_id, "downloading")
        try:
            _run_jiji262_downloader(
                downloader_dir=downloader_dir,
                url=item["source_url"],
                creator_dir=creator_dir,
                limit=1,
                rate_limit=max(delay_seconds, 2.0),
            )
            import_download_manifest(creator_id, creator_dir)
            if _has_video_asset(aweme_id):
                _mark_status(aweme_id, "downloaded")
                downloaded += 1
                try:
                    count = transcribe_creator(
                        creator_id,
                        model_name=transcribe_model,
                        video_id=aweme_id,
                        compute_type=compute_type,
                    )
                except Exception:
                    _mark_status(aweme_id, "downloaded")
                    count = 0
                if count:
                    _mark_status(aweme_id, "transcribed")
                    transcribed += 1
            else:
                _mark_status(aweme_id, "failed")
                failed += 1
        except Exception:
            _mark_status(aweme_id, "failed")
            failed += 1
            raise
        finally:
            if position < len(items):
                time.sleep(max(delay_seconds, 0))

    if index_after and transcribed:
        index_creator(creator_id)
        with session(paths.db_path) as conn:
            conn.execute(
                """
                UPDATE crawl_plan_item
                SET status = 'indexed', last_seen_at = CURRENT_TIMESTAMP
                WHERE creator_id = ?
                  AND status = 'transcribed'
                  AND aweme_id IN (SELECT DISTINCT video_id FROM chunk)
                """,
                (creator_id,),
            )

    return CrawlSummary(attempted=attempted, downloaded=downloaded, transcribed=transcribed, failed=failed)


def _select_plan_items(*, creator_id: str, start_index: int, end_index: int | None, limit: int):
    with session() as conn:
        rows = conn.execute(
            """
            SELECT aweme_id, source_url, title, published_at, status
            FROM crawl_plan_item
            WHERE creator_id = ? AND status = 'planned'
            ORDER BY published_at DESC, aweme_id DESC
            """,
            (creator_id,),
        ).fetchall()
    start = max(start_index, 1) - 1
    stop = end_index if end_index and end_index > 0 else None
    selected = rows[start:stop]
    if limit > 0:
        selected = selected[:limit]
    return selected


def _mark_status(aweme_id: str, status: str) -> None:
    with session() as conn:
        conn.execute(
            "UPDATE crawl_plan_item SET status = ?, last_seen_at = CURRENT_TIMESTAMP WHERE aweme_id = ?",
            (status, aweme_id),
        )


def _has_video_asset(aweme_id: str) -> bool:
    with session() as conn:
        row = conn.execute(
            "SELECT 1 FROM asset WHERE video_id = ? AND kind = 'video' LIMIT 1",
            (aweme_id,),
        ).fetchone()
    return row is not None
