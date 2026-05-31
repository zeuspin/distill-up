from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import traceback
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from .agent import build_agent, chat_agent, create_content_project
from .aligner import align_qwen_timeline
from .config import ensure_paths
from .crawler import crawl_douyin_plan
from .db import init_db, session
from .douyin import _configured_downloader_dir
from .llm import chat, load_llm_config
from .plan import discover_douyin_plan
from .qwen_asr import transcribe_with_qwen
from .qwen_plus import align_qwen_script
from .viewer import export_viewer


ACTIVE_JOB_STATUSES = {"queued", "running"}


@dataclass(frozen=True)
class JobHandle:
    id: str
    status: str


def create_job(job_type: str, *, creator_id: str | None = None, payload: dict[str, Any] | None = None) -> JobHandle:
    paths = ensure_paths()
    init_db(paths.db_path)
    _ensure_no_conflicting_job(creator_id, job_type)
    job_id = str(uuid.uuid4())
    with session(paths.db_path) as conn:
        conn.execute(
            """
            INSERT INTO job (id, creator_id, job_type, status, input_json)
            VALUES (?, ?, ?, 'queued', ?)
            """,
            (job_id, creator_id, job_type, json.dumps(payload or {}, ensure_ascii=False)),
        )
    return JobHandle(id=job_id, status="queued")


def start_job(
    job_type: str,
    *,
    creator_id: str | None = None,
    payload: dict[str, Any] | None = None,
    target: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> JobHandle:
    handle = create_job(job_type, creator_id=creator_id, payload=payload)
    thread = threading.Thread(target=_run_job, args=(handle.id, target, payload or {}), daemon=True)
    thread.start()
    return handle


def get_jobs(creator_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
    paths = ensure_paths()
    init_db(paths.db_path)
    if creator_id:
        sql = "SELECT * FROM job WHERE creator_id = ? ORDER BY created_at DESC LIMIT ?"
        params: tuple[Any, ...] = (creator_id, limit)
    else:
        sql = "SELECT * FROM job ORDER BY created_at DESC LIMIT ?"
        params = (limit,)
    with session(paths.db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def get_init_status() -> dict[str, Any]:
    paths = ensure_paths()
    downloader = _configured_downloader_dir()
    ffmpeg = _ffmpeg_exe()
    checks = {
        "data_dir": {"ok": paths.home.exists(), "detail": str(paths.home)},
        "deepseek_key": {"ok": bool(os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DISTILL_UP_LLM_API_KEY"))},
        "dashscope_key": {"ok": bool(os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("QWEN_API_KEY"))},
        "douyin_cookies": {"ok": paths.cookie_path.exists(), "detail": str(paths.cookie_path)},
        "douyin_downloader": {"ok": bool(downloader and downloader.exists()), "detail": str(downloader or "")},
        "ffmpeg": {"ok": bool(ffmpeg), "detail": ffmpeg or ""},
    }
    return {"checks": checks, "ready": all(item["ok"] for item in checks.values())}


def start_douyin_plan_job(url: str, *, limit: int = 0) -> JobHandle:
    return start_job("douyin_plan", payload={"url": url, "limit": limit}, target=_job_douyin_plan)


def start_download_planned_job(
    creator_id: str,
    *,
    limit: int = 5,
    item_ids: list[str] | None = None,
    build_after: bool = False,
) -> JobHandle:
    return start_job(
        "download_planned",
        creator_id=creator_id,
        payload={"limit": limit, "item_ids": item_ids or [], "build_after": build_after},
        target=_job_download_planned,
    )


def start_build_knowledge_job(creator_id: str, *, style_mode: str = "inspired", max_chunks: int = 0) -> JobHandle:
    return start_job(
        "build_knowledge",
        creator_id=creator_id,
        payload={"style_mode": style_mode, "max_chunks": max_chunks},
        target=_job_build_knowledge,
    )


def start_tag_videos_job(creator_id: str, *, force: bool = False, limit: int = 0) -> JobHandle:
    return start_job(
        "tag_videos",
        creator_id=creator_id,
        payload={"force": force, "limit": limit},
        target=_job_tag_videos,
    )


def start_extract_quote_lines_job(
    creator_id: str,
    *,
    force: bool = False,
    limit: int = 0,
    max_per_video: int = 8,
) -> JobHandle:
    return start_job(
        "extract_quote_lines",
        creator_id=creator_id,
        payload={"force": force, "limit": limit, "max_per_video": max_per_video},
        target=_job_extract_quote_lines,
    )


def start_extract_quote_lines_deepseek_job(
    creator_id: str,
    *,
    force: bool = False,
    limit: int = 0,
    max_per_video: int = 3,
) -> JobHandle:
    return start_job(
        "extract_quote_lines_deepseek",
        creator_id=creator_id,
        payload={"force": force, "limit": limit, "max_per_video": max_per_video},
        target=_job_extract_quote_lines_deepseek,
    )


def start_repair_video_audio_job(creator_id: str, *, limit: int = 0, force: bool = False) -> JobHandle:
    return start_job(
        "repair_video_audio",
        creator_id=creator_id,
        payload={"limit": limit, "force": force},
        target=_job_repair_video_audio,
    )


def probe_creator_updates(creator_id: str, *, min_interval_minutes: int = 60) -> dict[str, Any]:
    paths = ensure_paths()
    init_db(paths.db_path)
    with session(paths.db_path) as conn:
        creator = conn.execute("SELECT * FROM creator WHERE id = ?", (creator_id,)).fetchone()
        if not creator:
            raise RuntimeError(f"Creator not found: {creator_id}")
        recent = conn.execute(
            """
            SELECT * FROM creator_update_probe
            WHERE creator_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (creator_id,),
        ).fetchone()
    if recent and _parse_dt(recent["created_at"]) > datetime.now() - timedelta(minutes=min_interval_minutes):
        return {"cached": True, **dict(recent), "new_items": json.loads(recent["new_items_json"] or "[]")}

    try:
        before_ids = _planned_ids(creator_id)
        result = discover_douyin_plan(url=creator["homepage_url"], limit=0, rate_limit=6.0, browser_fallback=True)
        after = _planned_items(creator_id)
        new_items = [item for item in after if item["aweme_id"] not in before_ids and item["status"] == "planned"]
        payload = {
            "cached": False,
            "creator_id": creator_id,
            "homepage_url": creator["homepage_url"],
            "discovered_count": result.discovered_count,
            "new_count": len(new_items),
            "new_items": new_items,
            "status": "ok",
            "error": None,
        }
        _save_probe(payload)
        return payload
    except Exception as exc:
        payload = {
            "cached": False,
            "creator_id": creator_id,
            "homepage_url": creator["homepage_url"],
            "discovered_count": 0,
            "new_count": 0,
            "new_items": [],
            "status": "failed",
            "error": str(exc),
        }
        _save_probe(payload)
        return payload


def get_creator_videos(creator_id: str, limit: int = 2000) -> list[dict[str, Any]]:
    paths = ensure_paths()
    init_db(paths.db_path)
    with session(paths.db_path) as conn:
        rows = conn.execute(
            """
            SELECT
              v.id,
              v.title,
              v.source_url,
              v.published_at,
              v.duration_ms,
              (SELECT a.path FROM asset a WHERE a.video_id = v.id AND a.kind = 'video' ORDER BY a.id DESC LIMIT 1) AS video_path,
              (SELECT count(*) FROM transcript_qwen_plus t WHERE t.video_id = v.id) AS qwen_plus_count,
              (SELECT ta.text FROM transcript_alt ta
                WHERE ta.video_id = v.id
                  AND ta.provider = 'dashscope'
                  AND ta.model = 'qwen3-asr-flash'
                ORDER BY ta.updated_at DESC
                LIMIT 1) AS qwen_text,
              (SELECT count(*) FROM transcript_segment ts WHERE ts.video_id = v.id) AS tiny_count
            FROM video v
            WHERE v.creator_id = ?
            ORDER BY CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC, v.created_at DESC
            LIMIT ?
            """,
            (creator_id, limit),
        ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        item["published_label"] = _format_published_at(item.get("published_at"))
        path = item.get("video_path")
        resolved = _resolve_media_path(path, video_id=item["id"]) if path else None
        item["video_path"] = str(resolved) if resolved else ""
        item["video_url"] = ""
        item["qwen_plus_segments"] = _video_qwen_plus_segments(item["id"])
        item["tiny_segments"] = _video_tiny_segments(item["id"])
        item["qwen_plus_text"] = _segments_to_paragraphs(item["qwen_plus_segments"])
        if not item["qwen_plus_text"] and item.get("qwen_text"):
            item["qwen_plus_text"] = str(item["qwen_text"]).strip()
        item["tags"] = _video_tags(item["id"])
        output.append(item)
    return output


def _resolve_media_path(value: str | os.PathLike[str], *, video_id: str | None = None) -> Path | None:
    paths = ensure_paths()
    raw = Path(value).expanduser()
    if raw.exists():
        return raw.resolve()

    parts = raw.parts
    if "data" in parts:
        index = parts.index("data")
        rebased = paths.home.joinpath(*parts[index + 1 :])
        if rebased.exists():
            return rebased.resolve()

    if "media" in parts:
        index = parts.index("media")
        rebased = paths.media_dir.joinpath(*parts[index + 1 :])
        if rebased.exists():
            return rebased.resolve()

    if video_id:
        matches = list(paths.media_dir.rglob(f"*{video_id}*.mp4"))
        if matches:
            return matches[0].resolve()

    filename = raw.name
    if filename:
        matches = list(paths.media_dir.rglob(filename))
        if matches:
            return matches[0].resolve()
    return None


def get_creator_tags(creator_id: str) -> list[dict[str, Any]]:
    with session() as conn:
        total = int(conn.execute("SELECT count(*) FROM video WHERE creator_id = ?", (creator_id,)).fetchone()[0])
        rows = conn.execute(
            """
            SELECT tag, tag_type, count(*) AS video_count, avg(confidence) AS confidence
            FROM video_tag
            WHERE creator_id = ?
            GROUP BY tag, tag_type
            ORDER BY tag_type = 'topic' DESC, video_count DESC, tag
            """,
            (creator_id,),
        ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        if total >= 20 and int(item["video_count"]) / total >= 0.8:
            continue
        output.append(item)
    return output


def tag_creator_videos(creator_id: str, *, force: bool = False, limit: int = 0) -> dict[str, Any]:
    videos = get_creator_videos(creator_id, limit=limit or 10000)
    tagged = 0
    skipped = 0
    with session() as conn:
        if force:
            conn.execute("DELETE FROM video_tag WHERE creator_id = ?", (creator_id,))
        for video in videos:
            if not force:
                exists = conn.execute("SELECT 1 FROM video_tag WHERE video_id = ? LIMIT 1", (video["id"],)).fetchone()
                if exists:
                    skipped += 1
                    continue
            tags = _infer_video_tags(video)
            if not tags:
                skipped += 1
                continue
            conn.execute("DELETE FROM video_tag WHERE video_id = ?", (video["id"],))
            for tag in tags:
                conn.execute(
                    """
                    INSERT INTO video_tag
                      (creator_id, video_id, tag, tag_type, confidence, source, evidence, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(video_id, tag) DO UPDATE SET
                      tag_type=excluded.tag_type,
                      confidence=excluded.confidence,
                      source=excluded.source,
                      evidence=excluded.evidence,
                      updated_at=CURRENT_TIMESTAMP
                    """,
                    (
                        creator_id,
                        video["id"],
                        tag["tag"],
                        tag.get("tag_type", "topic"),
                        float(tag.get("confidence", 0.6)),
                        tag.get("source", "local_rule"),
                        tag.get("evidence", ""),
                    ),
                )
            tagged += 1
    return {"creator_id": creator_id, "tagged_videos": tagged, "skipped_videos": skipped, "tags": get_creator_tags(creator_id)}


def get_creator_quote_lines(
    creator_id: str,
    *,
    tag: str = "",
    query: str = "",
    source: str = "",
    limit: int = 500,
) -> list[dict[str, Any]]:
    sql = """
        SELECT q.*, v.title, v.source_url, v.published_at
        FROM quote_line q
        JOIN video v ON v.id = q.video_id
        WHERE q.creator_id = ?
    """
    params: list[Any] = [creator_id]
    if tag:
        sql += " AND q.tags_json LIKE ?"
        params.append(f"%{tag}%")
    if query:
        sql += " AND q.text LIKE ?"
        params.append(f"%{query}%")
    if source:
        sql += " AND q.source = ?"
        params.append(source)
    sql += " ORDER BY q.score DESC, CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC LIMIT ?"
    params.append(limit)
    with session() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        item["tags"] = _safe_json_list(item.pop("tags_json", "[]"))
        item["published_label"] = _format_published_at(item.get("published_at"))
        output.append(item)
    return output


def extract_creator_quote_lines(
    creator_id: str,
    *,
    force: bool = False,
    limit: int = 0,
    max_per_video: int = 8,
) -> dict[str, Any]:
    videos = get_creator_videos(creator_id, limit=limit or 10000)
    extracted = 0
    skipped = 0
    total_lines = 0
    with session() as conn:
        if force:
            conn.execute("DELETE FROM quote_line WHERE creator_id = ?", (creator_id,))
        for video in videos:
            if not force:
                exists = conn.execute("SELECT 1 FROM quote_line WHERE video_id = ? LIMIT 1", (video["id"],)).fetchone()
                if exists:
                    skipped += 1
                    continue
            candidates = _infer_quote_lines(video, max_per_video=max_per_video)
            if not candidates:
                skipped += 1
                continue
            conn.execute("DELETE FROM quote_line WHERE video_id = ?", (video["id"],))
            for quote in candidates:
                conn.execute(
                    """
                    INSERT INTO quote_line
                      (creator_id, video_id, text, start_ms, end_ms, score, reason, tags_json, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(video_id, text) DO UPDATE SET
                      start_ms=excluded.start_ms,
                      end_ms=excluded.end_ms,
                      score=excluded.score,
                      reason=excluded.reason,
                      tags_json=excluded.tags_json,
                      source=excluded.source,
                      updated_at=CURRENT_TIMESTAMP
                    """,
                    (
                        creator_id,
                        video["id"],
                        quote["text"],
                        quote.get("start_ms"),
                        quote.get("end_ms"),
                        float(quote["score"]),
                        quote["reason"],
                        json.dumps(quote.get("tags", []), ensure_ascii=False),
                        quote.get("source", "local_rule"),
                    ),
                )
            extracted += 1
            total_lines += len(candidates)
    return {
        "creator_id": creator_id,
        "processed_videos": extracted,
        "skipped_videos": skipped,
        "quote_lines": total_lines,
    }


def extract_creator_quote_lines_deepseek(
    creator_id: str,
    *,
    force: bool = False,
    limit: int = 0,
    max_per_video: int = 3,
    progress_callback: Callable[[int, int, dict[str, Any], int], None] | None = None,
) -> dict[str, Any]:
    videos = get_creator_videos(creator_id, limit=limit or 10000)
    processed = 0
    skipped = 0
    total_lines = 0
    with session() as conn:
        if force:
            conn.execute("DELETE FROM quote_line WHERE creator_id = ? AND source = 'deepseek'", (creator_id,))
        total = len(videos)
        for index, video in enumerate(videos, start=1):
            rows = video.get("qwen_plus_segments") or []
            if not rows:
                skipped += 1
                if progress_callback:
                    progress_callback(index, total, video, 0)
                continue
            if not force:
                exists = conn.execute(
                    "SELECT 1 FROM quote_line WHERE video_id = ? AND source = 'deepseek' LIMIT 1",
                    (video["id"],),
                ).fetchone()
                if exists:
                    skipped += 1
                    if progress_callback:
                        progress_callback(index, total, video, 0)
                    continue
            candidates = _deepseek_video_quote_lines(video, max_per_video=max_per_video)
            if not candidates:
                skipped += 1
                if progress_callback:
                    progress_callback(index, total, video, 0)
                continue
            conn.execute("DELETE FROM quote_line WHERE video_id = ? AND source = 'deepseek'", (video["id"],))
            for quote in candidates:
                conn.execute(
                    """
                    INSERT INTO quote_line
                      (creator_id, video_id, text, start_ms, end_ms, score, reason, tags_json, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'deepseek', CURRENT_TIMESTAMP)
                    ON CONFLICT(video_id, text) DO UPDATE SET
                      start_ms=excluded.start_ms,
                      end_ms=excluded.end_ms,
                      score=excluded.score,
                      reason=excluded.reason,
                      tags_json=excluded.tags_json,
                      source='deepseek',
                      updated_at=CURRENT_TIMESTAMP
                    """,
                    (
                        creator_id,
                        video["id"],
                        quote["text"],
                        quote.get("start_ms"),
                        quote.get("end_ms"),
                        float(quote.get("score", 4.0)),
                        quote.get("reason", "DeepSeek 提炼"),
                        json.dumps(quote.get("tags", video.get("tags", []))[:6], ensure_ascii=False),
                    ),
                )
            processed += 1
            total_lines += len(candidates)
            if progress_callback:
                progress_callback(index, total, video, len(candidates))
    return {
        "creator_id": creator_id,
        "processed_videos": processed,
        "skipped_videos": skipped,
        "quote_lines": total_lines,
    }


def repair_creator_video_audio(
    creator_id: str,
    *,
    limit: int = 0,
    force: bool = False,
    progress_callback: Callable[[int, int, dict[str, Any], str], None] | None = None,
) -> dict[str, Any]:
    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. Install ffmpeg or imageio-ffmpeg.")
    videos = _video_audio_repair_rows(creator_id, limit=limit or 10000)
    repaired = 0
    skipped = 0
    failed = 0
    for index, video in enumerate(videos, start=1):
        status = "skipped"
        try:
            video_path = _resolve_media_path(video["video_path"], video_id=video["id"])
            audio_path = _resolve_media_path(video["audio_path"], video_id=video["id"])
            if not video_path or not audio_path:
                skipped += 1
                status = "缺少视频或音频文件"
                continue
            if _media_has_audio(video_path, ffmpeg=ffmpeg) and not force:
                skipped += 1
                status = "已有音轨"
                continue
            output = video_path.with_name(video_path.stem + ".with_audio.mp4")
            if output.exists() and not force and _media_has_audio(output, ffmpeg=ffmpeg):
                _save_repaired_video_asset(video["id"], output)
                skipped += 1
                status = "已存在修复文件"
                continue
            _mux_video_audio(video_path, audio_path, output, ffmpeg=ffmpeg)
            _save_repaired_video_asset(video["id"], output)
            repaired += 1
            status = "已修复"
        except Exception:
            failed += 1
            status = "失败"
        finally:
            if progress_callback:
                progress_callback(index, len(videos), video, status)
    return {"creator_id": creator_id, "checked": len(videos), "repaired": repaired, "skipped": skipped, "failed": failed}


def _format_published_at(value: Any) -> str:
    try:
        timestamp = int(value or 0)
    except (TypeError, ValueError):
        return "未知时间"
    if timestamp <= 0:
        return "未知时间"
    if timestamp > 10_000_000_000:
        timestamp = timestamp // 1000
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")


def _video_qwen_plus_segments(video_id: str) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT item_index, paragraph_index, start_ms, end_ms, text, alignment_score, status
            FROM transcript_qwen_plus
            WHERE video_id = ? AND source = 'qwen+tiny'
            ORDER BY item_index
            """,
            (video_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _video_tiny_segments(video_id: str) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT segment_index, start_ms, end_ms, text, status
            FROM transcript_segment
            WHERE video_id = ?
            ORDER BY segment_index
            """,
            (video_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _video_tags(video_id: str) -> list[str]:
    with session() as conn:
        rows = conn.execute(
            "SELECT tag FROM video_tag WHERE video_id = ? ORDER BY confidence DESC, tag LIMIT 12",
            (video_id,),
        ).fetchall()
    return [str(row["tag"]) for row in rows]


def _segments_to_paragraphs(rows: list[dict[str, Any]]) -> str:
    paragraphs: list[str] = []
    current = None
    parts: list[str] = []
    for row in rows:
        paragraph_index = row.get("paragraph_index")
        if current is not None and paragraph_index != current:
            paragraphs.append("".join(parts))
            parts = []
        current = paragraph_index
        parts.append(str(row.get("text") or ""))
    if parts:
        paragraphs.append("".join(parts))
    return "\n\n".join(part for part in paragraphs if part).strip()


def get_plan_items(creator_id: str, limit: int = 1000) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT id, aweme_id, title, source_url, published_at, duration_ms, media_type, status, last_seen_at
            FROM crawl_plan_item
            WHERE creator_id = ?
            ORDER BY published_at DESC, aweme_id DESC
            LIMIT ?
            """,
            (creator_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def search_library_segments(creator_id: str, query: str, limit: int = 80) -> list[dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        return []
    like = f"%{query}%"
    with session() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM (
              SELECT
                v.id AS video_id,
                v.title,
                v.source_url,
                v.published_at,
                t.item_index AS segment_index,
                t.paragraph_index,
                t.start_ms,
                t.end_ms,
                t.text,
                'qwen_plus' AS transcript_source,
                CAST(COALESCE(v.published_at, '0') AS INTEGER) AS published_sort
              FROM transcript_qwen_plus t
              JOIN video v ON v.id = t.video_id
              WHERE v.creator_id = ?
                AND t.source = 'qwen+tiny'
                AND t.text LIKE ?
              UNION ALL
              SELECT
                v.id AS video_id,
                v.title,
                v.source_url,
                v.published_at,
                ts.segment_index,
                NULL AS paragraph_index,
                ts.start_ms,
                ts.end_ms,
                ts.text,
                'tiny' AS transcript_source,
                CAST(COALESCE(v.published_at, '0') AS INTEGER) AS published_sort
              FROM transcript_segment ts
              JOIN video v ON v.id = ts.video_id
              WHERE v.creator_id = ?
                AND ts.text LIKE ?
                AND NOT EXISTS (
                  SELECT 1 FROM transcript_qwen_plus tqp
                  WHERE tqp.video_id = v.id AND tqp.source = 'qwen+tiny'
                )
            )
            ORDER BY published_sort DESC, start_ms
            LIMIT ?
            """,
            (creator_id, like, creator_id, like, limit),
        ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        item["published_label"] = _format_published_at(item.get("published_at"))
        output.append(item)
    return output


def create_quote_lines(creator_id: str, *, count: int = 10) -> dict[str, Any]:
    count = max(1, min(int(count), 100))
    answer = create_content_project(
        creator_id,
        project_type="quote_lines",
        topic=f"请基于该 UP 主本地理论体系，提炼 {count} 条可用于短视频口播/标题/结尾的金句。每条要有观点密度，并在末尾列出引用来源。",
        limit=12,
    )
    return asdict(answer)


def export_conversation_markdown(conversation_id: str, *, distill: bool = False) -> Path:
    paths = ensure_paths()
    with session(paths.db_path) as conn:
        conv = conn.execute("SELECT * FROM conversation WHERE id = ?", (conversation_id,)).fetchone()
        if not conv:
            raise RuntimeError(f"Conversation not found: {conversation_id}")
        messages = conn.execute(
            "SELECT role, content, created_at FROM message WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    output_dir = paths.export_dir / conv["creator_id"] / "conversations"
    output_dir.mkdir(parents=True, exist_ok=True)
    body = _conversation_markdown(dict(conv), [dict(row) for row in messages])
    suffix = "distilled" if distill else "raw"
    if distill:
        content, _ = chat(
            [
                {"role": "system", "content": "你是对话纪要整理助手，请提炼结构化结论、待办、可复用观点和引用线索。"},
                {"role": "user", "content": body},
            ]
        )
        body = content
    output = output_dir / f"{conversation_id}-{suffix}.md"
    output.write_text(body, encoding="utf-8")
    return output


def export_content_project_markdown(project_id: int, *, distill: bool = False) -> Path:
    paths = ensure_paths()
    with session(paths.db_path) as conn:
        project = conn.execute("SELECT * FROM content_project WHERE id = ?", (project_id,)).fetchone()
        if not project:
            raise RuntimeError(f"Content project not found: {project_id}")
    output_dir = paths.export_dir / project["creator_id"] / "content_projects"
    output_dir.mkdir(parents=True, exist_ok=True)
    body = f"# {project['topic']}\n\n- Type: `{project['project_type']}`\n- Created: {project['created_at']}\n\n{project['content']}\n"
    suffix = "distilled" if distill else "raw"
    if distill:
        content, _ = chat(
            [
                {"role": "system", "content": "你是内容企划编辑，请提炼为更清晰、可执行、可发布的 Markdown 方案。"},
                {"role": "user", "content": body},
            ]
        )
        body = content
    output = output_dir / f"project-{project_id}-{suffix}.md"
    output.write_text(body, encoding="utf-8")
    return output


def package_macos_universal(output_dir: Path | None = None) -> Path:
    paths = ensure_paths()
    root = Path.cwd().resolve()
    output = (output_dir or (root / "dist" / "distill-up-macos")).resolve()
    if output.exists():
        shutil.rmtree(output)
    (output / "bin").mkdir(parents=True)
    (output / "runtime").mkdir()
    (output / "vendor").mkdir()
    (output / "data").mkdir()
    shutil.copytree(root / "src", output / "src")
    shutil.copy2(root / "pyproject.toml", output / "pyproject.toml")
    if (root / "README.md").exists():
        shutil.copy2(root / "README.md", output / "README.md")
    if (root / ".env.example").exists():
        shutil.copy2(root / ".env.example", output / ".env")
    downloader = _configured_downloader_dir()
    if downloader and downloader.exists():
        shutil.copytree(downloader, output / "vendor" / "douyin-downloader", ignore=shutil.ignore_patterns(".git", "__pycache__"))
    ffmpeg = _ffmpeg_exe()
    if ffmpeg:
        target_ffmpeg = output / "runtime" / "ffmpeg"
        shutil.copy2(ffmpeg, target_ffmpeg)
        target_ffmpeg.chmod(0o755)
    launcher = output / "bin" / "distill-up"
    launcher.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DISTILL_UP_HOME="${DISTILL_UP_HOME:-$ROOT/data}"
export DISTILL_UP_DOUYIN_DOWNLOADER_DIR="${DISTILL_UP_DOUYIN_DOWNLOADER_DIR:-$ROOT/vendor/douyin-downloader}"
export PATH="$ROOT/runtime:$PATH"
cd "$ROOT"
exec python3 -m distill_up.cli "$@"
""",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    (output / "START.command").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$DIR/bin/distill-up" web --host 127.0.0.1 --port 8765 --open
""",
        encoding="utf-8",
    )
    (output / "START.command").chmod(0o755)
    (output / "PACKAGE_NOTES.md").write_text(
        "# distill-up macOS package\n\nRun `START.command` to open the local Web console. Fill `.env` with API keys before ASR/agent tasks.\n",
        encoding="utf-8",
    )
    return output


def _job_douyin_plan(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    _job_log(job_id, "开始生成抖音视频计划")
    result = discover_douyin_plan(url=payload["url"], limit=int(payload.get("limit") or 0), rate_limit=6.0)
    _job_progress(job_id, 100, "计划生成完成")
    return asdict(result) | {"output_path": str(result.output_path)}


def _job_download_planned(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    creator_id = _job_creator(job_id)
    item_ids = payload.get("item_ids") or []
    if item_ids:
        _mark_selected_planned(creator_id, item_ids)
    _job_log(job_id, "开始下载计划视频并转写")
    summary = crawl_douyin_plan(creator_id=creator_id, limit=int(payload.get("limit") or 5), delay_seconds=20.0, transcribe_model="tiny", compute_type="int8", index_after=True)
    _job_progress(job_id, 45, "tiny 时间轴完成，开始 Qwen ASR")
    try:
        transcribe_with_qwen(creator_id, limit=0, chunk_seconds=20, overlap_seconds=5, max_audio_mb=30)
    except RuntimeError as exc:
        _job_log(job_id, f"Qwen ASR 跳过或失败：{exc}")
    _job_progress(job_id, 70, "开始对齐 Qwen+")
    align_qwen_timeline(creator_id)
    align_qwen_script(creator_id)
    export_viewer(creator_id)
    _job_progress(job_id, 85, "开始更新视频标签和金句库")
    tag_creator_videos(creator_id, force=False)
    extract_creator_quote_lines(creator_id, force=False, max_per_video=10)
    if payload.get("build_after"):
        build_agent(creator_id, max_chunks=_chunk_count(creator_id) or 120)
    _job_progress(job_id, 100, "下载与知识入库完成")
    return asdict(summary)


def _job_build_knowledge(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    creator_id = _job_creator(job_id)
    max_chunks = int(payload.get("max_chunks") or 0)
    if max_chunks <= 0:
        max_chunks = _chunk_count(creator_id) or 120
    _job_log(job_id, f"开始构建知识库，max_chunks={max_chunks}")
    result = build_agent(creator_id, style_mode=payload.get("style_mode") or "inspired", max_chunks=max_chunks)
    export_viewer(creator_id)
    _job_progress(job_id, 100, "知识库构建完成")
    return result


def _job_tag_videos(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    creator_id = _job_creator(job_id)
    _job_log(job_id, "开始基于口播全文生成视频标签")
    result = tag_creator_videos(
        creator_id,
        force=bool(payload.get("force")),
        limit=int(payload.get("limit") or 0),
    )
    _job_progress(job_id, 100, f"标签生成完成：{result['tagged_videos']} 条视频")
    return result


def _job_extract_quote_lines(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    creator_id = _job_creator(job_id)
    _job_log(job_id, "开始从全部视频口播稿提炼金句")
    result = extract_creator_quote_lines(
        creator_id,
        force=bool(payload.get("force")),
        limit=int(payload.get("limit") or 0),
        max_per_video=int(payload.get("max_per_video") or 8),
    )
    _job_progress(job_id, 100, f"金句提炼完成：{result['quote_lines']} 条")
    return result


def _job_extract_quote_lines_deepseek(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    creator_id = _job_creator(job_id)
    _job_log(job_id, "开始用 DeepSeek 从全部 Qwen+ 口播稿提炼金句")
    def progress(index: int, total: int, video: dict[str, Any], quote_count: int) -> None:
        percent = 2 + int((index / max(total, 1)) * 96)
        title = str(video.get("title") or video.get("id") or "")[:48]
        _job_progress(job_id, percent, f"DeepSeek {index}/{total}：{title}，提炼 {quote_count} 条")

    result = extract_creator_quote_lines_deepseek(
        creator_id,
        force=bool(payload.get("force")),
        limit=int(payload.get("limit") or 0),
        max_per_video=int(payload.get("max_per_video") or 3),
        progress_callback=progress,
    )
    _job_progress(job_id, 100, f"DeepSeek 金句提炼完成：{result['quote_lines']} 条")
    return result


def _job_repair_video_audio(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    creator_id = _job_creator(job_id)
    _job_log(job_id, "开始检查并修复分离音轨视频")

    def progress(index: int, total: int, video: dict[str, Any], status: str) -> None:
        percent = 2 + int((index / max(total, 1)) * 96)
        title = str(video.get("title") or video.get("id") or "")[:48]
        _job_progress(job_id, percent, f"音轨修复 {index}/{total}：{title}，{status}")

    result = repair_creator_video_audio(
        creator_id,
        limit=int(payload.get("limit") or 0),
        force=bool(payload.get("force")),
        progress_callback=progress,
    )
    _job_progress(job_id, 100, f"音轨修复完成：修复 {result['repaired']} 条，跳过 {result['skipped']} 条，失败 {result['failed']} 条")
    return result


def _run_job(job_id: str, target: Callable[[str, dict[str, Any]], dict[str, Any]], payload: dict[str, Any]) -> None:
    paths = ensure_paths()
    with session(paths.db_path) as conn:
        conn.execute("UPDATE job SET status = 'running', started_at = CURRENT_TIMESTAMP, progress = 1 WHERE id = ?", (job_id,))
    try:
        result = target(job_id, payload)
        with session(paths.db_path) as conn:
            conn.execute(
                "UPDATE job SET status = 'succeeded', progress = 100, result_json = ?, finished_at = CURRENT_TIMESTAMP WHERE id = ?",
                (json.dumps(result or {}, ensure_ascii=False, default=str), job_id),
            )
    except Exception as exc:
        with session(paths.db_path) as conn:
            conn.execute(
                "UPDATE job SET status = 'failed', error = ?, log = log || ?, finished_at = CURRENT_TIMESTAMP WHERE id = ?",
                (str(exc), "\n" + traceback.format_exc(), job_id),
            )


def _ensure_no_conflicting_job(creator_id: str | None, job_type: str) -> None:
    if not creator_id or job_type == "douyin_plan":
        return
    with session() as conn:
        row = conn.execute(
            """
            SELECT id FROM job
            WHERE creator_id = ? AND status IN ('queued', 'running')
              AND job_type IN ('download_planned', 'build_knowledge', 'tag_videos', 'extract_quote_lines', 'extract_quote_lines_deepseek', 'repair_video_audio')
            LIMIT 1
            """,
            (creator_id,),
        ).fetchone()
    if row:
        raise RuntimeError(f"Creator already has an active job: {row['id']}")


def _job_creator(job_id: str) -> str:
    with session() as conn:
        row = conn.execute("SELECT creator_id FROM job WHERE id = ?", (job_id,)).fetchone()
    if not row or not row["creator_id"]:
        raise RuntimeError("Job has no creator_id")
    return row["creator_id"]


def _job_log(job_id: str, text: str) -> None:
    with session() as conn:
        conn.execute("UPDATE job SET log = log || ? WHERE id = ?", (f"\n[{datetime.now():%H:%M:%S}] {text}", job_id))


def _job_progress(job_id: str, progress: int, text: str) -> None:
    with session() as conn:
        conn.execute(
            "UPDATE job SET progress = ?, log = log || ? WHERE id = ?",
            (progress, f"\n[{datetime.now():%H:%M:%S}] {text}", job_id),
        )


def _chunk_count(creator_id: str) -> int:
    with session() as conn:
        return int(
            conn.execute(
                "SELECT count(*) FROM chunk c JOIN video v ON v.id = c.video_id WHERE v.creator_id = ?",
                (creator_id,),
            ).fetchone()[0]
        )


def _planned_ids(creator_id: str) -> set[str]:
    return {row["aweme_id"] for row in get_plan_items(creator_id)}


def _planned_items(creator_id: str) -> list[dict[str, Any]]:
    return get_plan_items(creator_id)


TAG_RULES: dict[str, tuple[str, ...]] = {
    "阅读能力": ("阅读", "读书", "书", "识字", "绘本", "语文"),
    "学习方法": ("学习方法", "方法", "做题", "复习", "预习", "听课", "错题", "考试", "作业"),
    "内驱力": ("内驱力", "主动", "动力", "自驱", "愿意学", "动起来"),
    "情绪管理": ("情绪", "发脾气", "焦虑", "压力", "哭", "崩溃", "安全感"),
    "亲子沟通": ("沟通", "关系", "陪伴", "倾听", "尊重", "批评", "表扬", "鼓励"),
    "习惯养成": ("习惯", "坚持", "自律", "拖延", "计划", "时间管理"),
    "思维训练": ("思维", "逻辑", "判断", "本质", "认知", "理解", "分析"),
    "数学启蒙": ("数学", "计算", "应用题", "几何", "数字"),
    "英语学习": ("英语", "单词", "听力", "口语", "自然拼读"),
    "家庭教育": ("家庭教育", "父母", "家长", "孩子", "教育", "养育"),
    "教师学校": ("老师", "学校", "课堂", "班级", "同学"),
    "成长心理": ("心理", "人格", "自信", "自尊", "挫折", "边界"),
}


def _infer_video_tags(video: dict[str, Any]) -> list[dict[str, Any]]:
    title = str(video.get("title") or "")
    text = str(video.get("qwen_plus_text") or video.get("qwen_text") or "")
    corpus = f"{title}\n{text}".lower()
    tags: list[dict[str, Any]] = []
    for tag, keywords in TAG_RULES.items():
        score = 0
        evidence = ""
        for keyword in keywords:
            count = corpus.count(keyword.lower())
            if count:
                score += count * (3 if keyword in title else 1)
                evidence = evidence or keyword
        if score:
            tags.append(
                {
                    "tag": tag,
                    "tag_type": "topic",
                    "confidence": min(0.95, 0.45 + score * 0.08),
                    "source": "local_rule",
                    "evidence": evidence,
                }
            )
    for hashtag in _extract_hashtags(title):
        if hashtag not in {tag["tag"] for tag in tags}:
            tags.append(
                {
                    "tag": hashtag,
                    "tag_type": "hashtag",
                    "confidence": 0.55,
                    "source": "title_hashtag",
                    "evidence": hashtag,
                }
            )
    tags.sort(key=lambda item: (item["confidence"], item["tag_type"] == "topic"), reverse=True)
    return tags[:6]


def _extract_hashtags(title: str) -> list[str]:
    tags: list[str] = []
    for part in title.replace("＃", "#").split("#")[1:]:
        tag = part.strip().split()[0] if part.strip() else ""
        if 1 < len(tag) <= 20:
            tags.append(tag)
    return tags


QUOTE_PATTERNS: tuple[tuple[str, float], ...] = (
    ("不是", 0.9),
    ("而是", 0.9),
    ("本质", 1.1),
    ("真正", 0.9),
    ("其实", 0.5),
    ("关键", 0.8),
    ("核心", 0.8),
    ("决定", 0.7),
    ("底层", 0.8),
    ("能力", 0.5),
    ("关系", 0.4),
    ("情绪", 0.4),
    ("习惯", 0.4),
    ("不要", 0.6),
    ("一定", 0.5),
    ("只有", 0.7),
    ("最重要", 1.0),
    ("第一", 0.3),
)


def _infer_quote_lines(video: dict[str, Any], *, max_per_video: int) -> list[dict[str, Any]]:
    tags = list(video.get("tags") or [])
    rows = video.get("qwen_plus_segments") or video.get("tiny_segments") or []
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        for sentence in _split_quote_sentences(str(row.get("text") or "")):
            normalized = _normalize_quote(sentence)
            if normalized in seen:
                continue
            score, reasons = _quote_score(normalized)
            if score < 1.15:
                continue
            seen.add(normalized)
            candidates.append(
                {
                    "text": normalized,
                    "start_ms": row.get("start_ms"),
                    "end_ms": row.get("end_ms"),
                    "score": score,
                    "reason": "、".join(reasons[:4]),
                    "tags": tags[:6],
                    "source": "local_rule",
                }
            )
    candidates.sort(key=lambda item: (item["score"], len(item["text"])), reverse=True)
    return candidates[: max(1, max_per_video)]


def _deepseek_video_quote_lines(video: dict[str, Any], *, max_per_video: int) -> list[dict[str, Any]]:
    rows = list(video.get("qwen_plus_segments") or [])
    transcript = "\n".join(
        f"[{index}] { _format_duration(row.get('start_ms')) }-{ _format_duration(row.get('end_ms')) } {row.get('text') or ''}"
        for index, row in enumerate(rows)
    )
    if len(transcript) > 24000:
        transcript = transcript[:24000]
    messages = [
        {
            "role": "system",
            "content": (
                "你是短视频内容资料库的金句提炼器。只允许从原文中抽取，不得改写、不得虚构。"
                "输出严格 JSON，不要 Markdown。"
            ),
        },
        {
            "role": "user",
            "content": f"""
请从下面这条视频的 Qwen+ 口播时间轴中提炼 {max(1, max_per_video)} 条以内金句，至少 1 条。
金句标准：观点密度高、可独立传播、能体现作者理论判断或行动原则。
要求：
1. text 必须尽量使用原文连续片段，不要二次创作。
2. segment_index 必须对应来源时间轴编号。
3. score 为 1-5。
4. reason 简短说明为什么是金句。
5. tags 给 1-4 个主题标签。

输出 JSON 格式：
{{"quotes":[{{"text":"原文金句","segment_index":0,"score":4.6,"reason":"...","tags":["..."]}}]}}

视频标题：{video.get("title") or video.get("id")}
时间轴：
{transcript}
""",
        },
    ]
    content, _ = chat(messages, config=load_llm_config(temperature=0.1))
    payload = _extract_json_payload(content)
    quotes = payload.get("quotes") if isinstance(payload, dict) else []
    if not isinstance(quotes, list):
        return []
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for quote in quotes[: max(1, max_per_video)]:
        if not isinstance(quote, dict):
            continue
        text = _normalize_quote(str(quote.get("text") or ""))
        if len(text) < 8 or text in seen:
            continue
        seen.add(text)
        row = _quote_source_segment(rows, quote.get("segment_index"), text)
        output.append(
            {
                "text": text,
                "start_ms": row.get("start_ms") if row else None,
                "end_ms": row.get("end_ms") if row else None,
                "score": max(1.0, min(5.0, float(quote.get("score") or 4.0))),
                "reason": str(quote.get("reason") or "DeepSeek 提炼"),
                "tags": [str(tag) for tag in (quote.get("tags") or video.get("tags") or [])][:6],
            }
        )
    return output


def _quote_source_segment(rows: list[dict[str, Any]], segment_index: Any, text: str) -> dict[str, Any] | None:
    try:
        index = int(segment_index)
    except (TypeError, ValueError):
        index = -1
    if 0 <= index < len(rows):
        return rows[index]
    for row in rows:
        source = str(row.get("text") or "")
        if text and (text in source or source in text):
            return row
    return rows[0] if rows else None


def _video_audio_repair_rows(creator_id: str, *, limit: int) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT
              v.id,
              v.title,
              (SELECT a.path FROM asset a WHERE a.video_id = v.id AND a.kind = 'video' ORDER BY a.id DESC LIMIT 1) AS video_path,
              (SELECT a.path FROM asset a WHERE a.video_id = v.id AND a.kind = 'audio' ORDER BY a.id DESC LIMIT 1) AS audio_path
            FROM video v
            WHERE v.creator_id = ?
              AND EXISTS (SELECT 1 FROM asset a WHERE a.video_id = v.id AND a.kind = 'audio')
              AND EXISTS (SELECT 1 FROM asset a WHERE a.video_id = v.id AND a.kind = 'video')
            ORDER BY CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC
            LIMIT ?
            """,
            (creator_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def _media_has_audio(path: Path, *, ffmpeg: str) -> bool:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        text=True,
        capture_output=True,
        check=False,
    )
    return "Audio:" in (result.stderr or "")


def _mux_video_audio(video_path: Path, audio_path: Path, output: Path, *, ffmpeg: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.mp4")
    if temp.exists():
        temp.unlink()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    result = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffmpeg exited with {result.returncode}")
    temp.replace(output)


def _save_repaired_video_asset(video_id: str, output: Path) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO asset (video_id, kind, path, mime_type)
            VALUES (?, 'video', ?, 'video/mp4')
            """,
            (video_id, str(output.resolve())),
        )


def _extract_json_payload(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return data if isinstance(data, dict) else {}


def _split_quote_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])", text.replace("\n", " "))
    output: list[str] = []
    for part in parts:
        part = _normalize_quote(part)
        if 12 <= len(part) <= 90:
            output.append(part)
    return output


def _normalize_quote(text: str) -> str:
    text = re.sub(r"\s+", "", text.strip())
    text = text.strip("，,。；;：:、 ")
    return text


def _quote_score(text: str) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    for pattern, weight in QUOTE_PATTERNS:
        if pattern in text:
            score += weight
            reasons.append(pattern)
    if "不是" in text and "而是" in text:
        score += 1.2
        reasons.append("对比句式")
    if "如果" in text and ("就" in text or "那么" in text):
        score += 0.7
        reasons.append("条件推理")
    if "为什么" in text:
        score += 0.4
        reasons.append("追问表达")
    if len(text) < 18:
        score -= 0.3
    if len(text) > 70:
        score -= 0.4
    if text.endswith(("吗", "呢")):
        score -= 0.2
    return score, reasons or ["高密度表达"]


def _safe_json_list(value: str) -> list[str]:
    try:
        data = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data]


def _format_duration(ms: Any) -> str:
    total = max(0, int(ms or 0) // 1000)
    return f"{total // 60:02d}:{total % 60:02d}"


def _save_probe(payload: dict[str, Any]) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT INTO creator_update_probe
              (creator_id, homepage_url, discovered_count, new_count, new_items_json, status, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["creator_id"],
                payload["homepage_url"],
                payload["discovered_count"],
                payload["new_count"],
                json.dumps(payload["new_items"], ensure_ascii=False),
                payload["status"],
                payload.get("error"),
            ),
        )
    output_dir = ensure_paths().export_dir / payload["creator_id"] / "update_probes"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{datetime.now():%Y%m%d-%H%M%S}.md"
    lines = [
        f"# Update Probe: {payload['creator_id']}",
        "",
        f"- Status: {payload['status']}",
        f"- New items: {payload['new_count']}",
        "",
    ]
    for item in payload["new_items"]:
        lines.append(f"- [{item.get('title') or item.get('aweme_id')}]({item.get('source_url')})")
    output.write_text("\n".join(lines), encoding="utf-8")


def _parse_dt(value: str) -> datetime:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return datetime.min


def _mark_selected_planned(creator_id: str, item_ids: list[str]) -> None:
    with session() as conn:
        conn.execute(
            "UPDATE crawl_plan_item SET priority = 1 WHERE creator_id = ? AND aweme_id IN ({})".format(
                ",".join("?" for _ in item_ids)
            ),
            (creator_id, *item_ids),
        )


def _conversation_markdown(conversation: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    lines = [
        f"# Conversation: {conversation.get('title') or conversation['id']}",
        "",
        f"- Conversation ID: `{conversation['id']}`",
        f"- Creator ID: `{conversation['creator_id']}`",
        "",
    ]
    for message in messages:
        role = "用户" if message["role"] == "user" else "Agent"
        lines.extend([f"## {role} · {message['created_at']}", "", message["content"], ""])
    return "\n".join(lines)


def _ffmpeg_exe() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        return candidate if candidate and Path(candidate).exists() else None
    except Exception:
        return None
