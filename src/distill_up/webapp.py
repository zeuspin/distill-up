from __future__ import annotations

import json
import threading
import webbrowser
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .agent import build_agent, chat_agent, create_content_project, stream_agent_answer
from .config import ensure_paths
from .db import init_db, session
from .indexer import hybrid_search_creator
from .product import (
    create_quote_lines,
    export_content_project_markdown,
    export_conversation_markdown,
    get_creator_quote_lines,
    get_creator_videos,
    get_creator_tags,
    get_init_status,
    get_jobs,
    get_plan_items,
    package_macos_universal,
    probe_creator_updates,
    search_library_segments,
    start_build_knowledge_job,
    start_douyin_plan_job,
    start_download_planned_job,
    start_extract_quote_lines_deepseek_job,
    start_extract_quote_lines_job,
    start_repair_video_audio_job,
    start_tag_videos_job,
)
from .viewer import export_agent_web


@dataclass(frozen=True)
class WebServerInfo:
    host: str
    port: int
    url: str


def serve_web(host: str = "127.0.0.1", port: int = 8765, *, open_browser: bool = False) -> WebServerInfo:
    paths = ensure_paths()
    init_db(paths.db_path)
    server = ThreadingHTTPServer((host, port), DistillUpHandler)
    actual_port = int(server.server_address[1])
    url = f"http://{host}:{actual_port}"
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return WebServerInfo(host=host, port=actual_port, url=url)


class DistillUpHandler(BaseHTTPRequestHandler):
    server_version = "distill-up-web/0.1"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(APP_HTML)
            return
        if parsed.path == "/api/state":
            query = parse_qs(parsed.query)
            self._send_json(get_state(_first(query.get("creator_id"))))
            return
        if parsed.path == "/api/search":
            query = parse_qs(parsed.query)
            creator_id = _required(_first(query.get("creator_id")), "creator_id")
            text = _first(query.get("q")) or ""
            limit = int(_first(query.get("limit")) or 8)
            rows = hybrid_search_creator(creator_id, text, limit=limit) if text.strip() else []
            self._send_json({"rows": rows})
            return
        if parsed.path == "/api/messages":
            query = parse_qs(parsed.query)
            conversation_id = _required(_first(query.get("conversation_id")), "conversation_id")
            self._send_json({"messages": get_conversation_messages(conversation_id)})
            return
        if parsed.path == "/api/init-status":
            self._send_json(get_init_status())
            return
        if parsed.path == "/media":
            query = parse_qs(parsed.query)
            self._send_file(Path(unquote(_required(_first(query.get("path")), "path"))))
            return
        if parsed.path == "/api/jobs":
            query = parse_qs(parsed.query)
            self._send_json({"jobs": get_jobs(_first(query.get("creator_id")))})
            return
        if parsed.path.startswith("/api/creators/") and parsed.path.endswith("/videos"):
            creator_id = parsed.path.split("/")[3]
            self._send_json({"videos": get_creator_videos(creator_id)})
            return
        if parsed.path.startswith("/api/creators/") and parsed.path.endswith("/tags"):
            creator_id = parsed.path.split("/")[3]
            self._send_json({"tags": get_creator_tags(creator_id)})
            return
        if parsed.path.startswith("/api/creators/") and parsed.path.endswith("/quote-lines"):
            query = parse_qs(parsed.query)
            creator_id = parsed.path.split("/")[3]
            self._send_json(
                {
                    "quote_lines": get_creator_quote_lines(
                        creator_id,
                        tag=_first(query.get("tag")) or "",
                        query=_first(query.get("q")) or "",
                        source=_first(query.get("source")) or "",
                        limit=int(_first(query.get("limit")) or 500),
                    )
                }
            )
            return
        if parsed.path.startswith("/api/creators/") and parsed.path.endswith("/library-search"):
            query = parse_qs(parsed.query)
            creator_id = parsed.path.split("/")[3]
            text = _first(query.get("q")) or ""
            limit = int(_first(query.get("limit")) or 80)
            self._send_json({"rows": search_library_segments(creator_id, text, limit=limit)})
            return
        if parsed.path.startswith("/api/creators/") and parsed.path.endswith("/plan-items"):
            creator_id = parsed.path.split("/")[3]
            self._send_json({"items": get_plan_items(creator_id)})
            return
        if parsed.path.startswith("/api/creators/") and parsed.path.endswith("/updates"):
            creator_id = parsed.path.split("/")[3]
            self._send_json(probe_creator_updates(creator_id))
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._read_json()
            if self.path == "/api/build-agent":
                result = build_agent(
                    _required(payload.get("creator_id"), "creator_id"),
                    style_mode=payload.get("style_mode") or None,
                    max_chunks=int(payload.get("max_chunks") or 120),
                )
                self._send_json({"ok": True, "result": result, "state": get_state(result["creator_id"])})
                return
            if self.path == "/api/chat":
                answer = chat_agent(
                    _required(payload.get("creator_id"), "creator_id"),
                    _required(payload.get("question"), "question"),
                    conversation_id=payload.get("conversation_id") or None,
                    limit=int(payload.get("limit") or 8),
                    use_web=bool(payload.get("use_web")),
                )
                self._send_json({"ok": True, "answer": asdict(answer), "state": get_state(payload.get("creator_id"))})
                return
            if self.path == "/api/chat-stream":
                creator_id = _required(payload.get("creator_id"), "creator_id")
                question = _required(payload.get("question"), "question")
                stream = stream_agent_answer(
                    creator_id,
                    question,
                    conversation_id=payload.get("conversation_id") or None,
                    limit=int(payload.get("limit") or 8),
                    use_web=bool(payload.get("use_web")),
                )
                self._send_ndjson(stream)
                return
            if self.path == "/api/content":
                answer = create_content_project(
                    _required(payload.get("creator_id"), "creator_id"),
                    project_type=_required(payload.get("project_type"), "project_type"),
                    topic=_required(payload.get("topic"), "topic"),
                    limit=int(payload.get("limit") or 8),
                )
                self._send_json({"ok": True, "answer": asdict(answer), "state": get_state(payload.get("creator_id"))})
                return
            if self.path == "/api/export-agent-web":
                output = export_agent_web(_required(payload.get("creator_id"), "creator_id"))
                self._send_json({"ok": True, "path": str(output), "url": _file_url(output)})
                return
            if self.path == "/api/creators/douyin-plan":
                handle = start_douyin_plan_job(_required(payload.get("url"), "url"), limit=int(payload.get("limit") or 0))
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/creators/") and self.path.endswith("/download-planned"):
                creator_id = self.path.split("/")[3]
                handle = start_download_planned_job(
                    creator_id,
                    limit=int(payload.get("limit") or 5),
                    item_ids=payload.get("item_ids") or [],
                    build_after=bool(payload.get("build_after")),
                )
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/creators/") and self.path.endswith("/build-knowledge"):
                creator_id = self.path.split("/")[3]
                handle = start_build_knowledge_job(
                    creator_id,
                    style_mode=payload.get("style_mode") or "inspired",
                    max_chunks=int(payload.get("max_chunks") or 0),
                )
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/creators/") and self.path.endswith("/tag-videos"):
                creator_id = self.path.split("/")[3]
                handle = start_tag_videos_job(
                    creator_id,
                    force=bool(payload.get("force")),
                    limit=int(payload.get("limit") or 0),
                )
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/creators/") and self.path.endswith("/extract-quote-lines"):
                creator_id = self.path.split("/")[3]
                handle = start_extract_quote_lines_job(
                    creator_id,
                    force=bool(payload.get("force")),
                    limit=int(payload.get("limit") or 0),
                    max_per_video=int(payload.get("max_per_video") or 8),
                )
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/creators/") and self.path.endswith("/extract-quote-lines-deepseek"):
                creator_id = self.path.split("/")[3]
                handle = start_extract_quote_lines_deepseek_job(
                    creator_id,
                    force=bool(payload.get("force")),
                    limit=int(payload.get("limit") or 0),
                    max_per_video=int(payload.get("max_per_video") or 3),
                )
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/creators/") and self.path.endswith("/repair-video-audio"):
                creator_id = self.path.split("/")[3]
                handle = start_repair_video_audio_job(
                    creator_id,
                    limit=int(payload.get("limit") or 0),
                    force=bool(payload.get("force")),
                )
                self._send_json({"ok": True, "job": asdict(handle)})
                return
            if self.path.startswith("/api/agent/") and self.path.endswith("/quote-lines"):
                creator_id = self.path.split("/")[3]
                self._send_json({"ok": True, "answer": create_quote_lines(creator_id, count=int(payload.get("count") or 10)), "state": get_state(creator_id)})
                return
            if self.path.startswith("/api/conversations/") and self.path.endswith("/export-md"):
                conversation_id = self.path.split("/")[3]
                output = export_conversation_markdown(conversation_id, distill=False)
                self._send_json({"ok": True, "path": str(output), "url": _file_url(output)})
                return
            if self.path.startswith("/api/conversations/") and self.path.endswith("/distill-md"):
                conversation_id = self.path.split("/")[3]
                output = export_conversation_markdown(conversation_id, distill=True)
                self._send_json({"ok": True, "path": str(output), "url": _file_url(output)})
                return
            if self.path.startswith("/api/content-projects/") and self.path.endswith("/export-md"):
                project_id = int(self.path.split("/")[3])
                output = export_content_project_markdown(project_id, distill=False)
                self._send_json({"ok": True, "path": str(output), "url": _file_url(output)})
                return
            if self.path.startswith("/api/content-projects/") and self.path.endswith("/distill-md"):
                project_id = int(self.path.split("/")[3])
                output = export_content_project_markdown(project_id, distill=True)
                self._send_json({"ok": True, "path": str(output), "url": _file_url(output)})
                return
            if self.path == "/api/package/macos-universal":
                output = package_macos_universal()
                self._send_json({"ok": True, "path": str(output)})
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:  # Local operator UI: show actionable errors instead of hiding them.
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _read_json(self) -> dict:
        size = int(self.headers.get("content-length") or 0)
        if size <= 0:
            return {}
        raw = self.rfile.read(size).decode("utf-8")
        return json.loads(raw) if raw else {}

    def _send_json(self, payload: dict, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        resolved = path.expanduser().resolve()
        if not resolved.exists() or not resolved.is_file():
            self._send_json({"error": "Media not found"}, status=HTTPStatus.NOT_FOUND)
            return
        size = resolved.stat().st_size
        start = 0
        end = size - 1
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            raw = range_header.split("=", 1)[1]
            left, _, right = raw.partition("-")
            start = int(left or 0)
            end = int(right or end)
            end = min(end, size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", _mime_type(resolved))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with resolved.open("rb") as file:
            file.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _send_ndjson(self, events) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event in events:
                line = json.dumps(event, ensure_ascii=False) + "\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
        except Exception as exc:
            line = json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()


def get_state(creator_id: str | None = None) -> dict:
    paths = ensure_paths()
    init_db(paths.db_path)
    with session(paths.db_path) as conn:
        creators = conn.execute(
            """
            SELECT c.id, c.platform, c.handle, c.display_name, c.homepage_url,
                   c.raw_json, cp.style_mode, cp.updated_at AS agent_updated_at
            FROM creator c
            LEFT JOIN creator_profile cp ON cp.creator_id = c.id
            ORDER BY c.updated_at DESC, c.created_at DESC
            """
        ).fetchall()
        selected = creator_id or (creators[0]["id"] if creators else None)
        if not selected:
            return {"creators": [], "selected_creator_id": None, "status": {}, "profile": {}, "cards": [], "projects": [], "conversations": []}
        status = _creator_status(conn, selected)
        profile = conn.execute("SELECT * FROM creator_profile WHERE creator_id = ?", (selected,)).fetchone()
        cards = conn.execute(
            """
            SELECT id, title, card_type, summary, citation_json, updated_at
            FROM knowledge_card
            WHERE creator_id = ?
            ORDER BY id DESC
            LIMIT 80
            """,
            (selected,),
        ).fetchall()
        projects = conn.execute(
            """
            SELECT id, project_type, topic, content, created_at
            FROM content_project
            WHERE creator_id = ?
            ORDER BY id DESC
            LIMIT 30
            """,
            (selected,),
        ).fetchall()
        conversations = conn.execute(
            """
            SELECT c.id, c.title, c.updated_at, count(m.id) AS message_count
            FROM conversation c
            LEFT JOIN message m ON m.conversation_id = c.id
            WHERE c.creator_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            LIMIT 30
            """,
            (selected,),
        ).fetchall()
    return {
        "creators": [_creator_payload(row) for row in creators],
        "selected_creator_id": selected,
        "status": status,
        "profile": dict(profile) if profile else {},
        "cards": [dict(row) for row in cards],
        "projects": [dict(row) for row in projects],
        "conversations": [dict(row) for row in conversations],
    }


def _creator_payload(row) -> dict:
    item = dict(row)
    raw = _json_loads(item.pop("raw_json", "") or "{}")
    user_info = raw.get("user_info") if isinstance(raw, dict) else {}
    if not isinstance(user_info, dict):
        user_info = {}
    platform_name = item.get("display_name") or user_info.get("nickname") or item.get("handle") or item["id"]
    item["platform_name"] = platform_name
    item["avatar_url"] = _creator_avatar_url(user_info)
    item["signature"] = user_info.get("signature") or ""
    return item


def _creator_avatar_url(user_info: dict) -> str:
    for key in ("avatar_168x168", "avatar_thumb", "avatar_300x300", "avatar_larger"):
        value = user_info.get(key)
        if isinstance(value, dict):
            urls = value.get("url_list") or []
            if urls:
                return str(urls[0])
    return ""


def _json_loads(value: str) -> dict:
    try:
        data = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def get_conversation_messages(conversation_id: str) -> list[dict]:
    paths = ensure_paths()
    init_db(paths.db_path)
    with session(paths.db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, citation_json, created_at
            FROM message
            WHERE conversation_id = ?
            ORDER BY id
            """,
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _creator_status(conn, creator_id: str) -> dict[str, int]:
    query = {
        "videos": "SELECT count(*) FROM video WHERE creator_id = ?",
        "planned": "SELECT count(*) FROM crawl_plan_item WHERE creator_id = ?",
        "pending": "SELECT count(*) FROM crawl_plan_item WHERE creator_id = ? AND status = 'planned'",
        "missing_video": "SELECT count(*) FROM crawl_plan_item WHERE creator_id = ? AND aweme_id NOT IN (SELECT id FROM video)",
        "qwen_plus": """
            SELECT count(DISTINCT t.video_id)
            FROM transcript_qwen_plus t
            JOIN video v ON v.id = t.video_id
            WHERE v.creator_id = ?
        """,
        "chunks": """
            SELECT count(*)
            FROM chunk c
            JOIN video v ON v.id = c.video_id
            WHERE v.creator_id = ?
        """,
        "cards": "SELECT count(*) FROM knowledge_card WHERE creator_id = ?",
        "conversations": "SELECT count(*) FROM conversation WHERE creator_id = ?",
        "projects": "SELECT count(*) FROM content_project WHERE creator_id = ?",
    }
    return {key: int(conn.execute(sql, (creator_id,)).fetchone()[0]) for key, sql in query.items()}


def _first(values: list[str] | None) -> str | None:
    return values[0] if values else None


def _required(value, name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required field: {name}")
    return str(value)


def _file_url(path: Path) -> str:
    return path.expanduser().resolve().as_uri()


def _mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".mp4":
        return "video/mp4"
    if suffix == ".mov":
        return "video/quicktime"
    if suffix == ".webm":
        return "video/webm"
    if suffix == ".mp3":
        return "audio/mpeg"
    if suffix == ".m4a":
        return "audio/mp4"
    return "application/octet-stream"


APP_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>distill-up 控制台</title>
  <style>
    :root { --bg: #f8fafc; --ink: #0f172a; --muted: #64748b; --line: #e2e8f0; --panel: #fff; --accent: #0f766e; --warn: #b45309; --bad: #b91c1c; --soft: #f1f5f9; }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--ink); background: var(--bg); }
    header { min-height: 60px; display: grid; grid-template-columns: minmax(220px, auto) 1fr auto; align-items: center; gap: 16px; padding: 10px 18px; border-bottom: 1px solid var(--line); background: #fff; position: sticky; top: 0; z-index: 10; }
    header strong { font-size: 17px; }
    select, input, textarea, button { border: 1px solid var(--line); border-radius: 6px; background: #fff; color: var(--ink); font: inherit; }
    select, input, button { height: 34px; padding: 0 10px; }
    textarea { width: 100%; min-height: 96px; padding: 10px; resize: vertical; line-height: 1.55; }
    button { cursor: pointer; }
    button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    button:disabled { opacity: .55; cursor: wait; }
    .shell { min-height: calc(100vh - 60px); }
    main { padding: 16px; overflow: auto; }
    .creator-card { border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fff; margin-bottom: 12px; }
    .creator { width: 100%; margin: 8px 0; }
    .status { display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 8px; }
    .metric { border: 1px solid var(--line); border-radius: 6px; padding: 10px; background: #fbfbf9; }
    .metric b { display: block; font-size: 20px; }
    .muted { color: var(--muted); font-size: 13px; }
    .tabs { display: flex; gap: 8px; flex-wrap: wrap; }
    .tabs button { background: transparent; }
    .tabs button.active { background: var(--ink); border-color: var(--ink); color: #fff; }
    .top-title { display: grid; gap: 2px; }
    .creator-dock { display: flex; align-items: center; gap: 6px; justify-content: flex-end; }
    .creator-switcher { display: flex; align-items: center; gap: 6px; max-width: 320px; overflow-x: auto; padding: 2px; }
    .creator-chip { width: 42px; min-width: 42px; height: 42px; border-radius: 999px; padding: 0; display: grid; place-items: center; overflow: hidden; border-color: var(--line); background: #fff; position: relative; }
    .creator-chip.active { border: 2px solid var(--accent); }
    .creator-chip img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .creator-initial { width: 100%; height: 100%; display: grid; place-items: center; background: #e0f2fe; color: #075985; font-weight: 700; }
    .creator-add { width: 34px; min-width: 34px; height: 34px; border-radius: 999px; font-size: 20px; padding: 0; }
    .selected-creator { min-width: 150px; text-align: right; }
    .workbench-grid { display: grid; grid-template-columns: minmax(280px, 360px) 1fr; gap: 12px; align-items: start; margin-bottom: 14px; }
    .panel-lite { border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fff; }
    .action-grid { display: grid; grid-template-columns: repeat(3, minmax(260px, 1fr)); gap: 12px; margin: 14px 0; }
    .action-card { border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fff; display: grid; gap: 10px; align-content: start; }
    .action-card h3 { margin: 0; font-size: 15px; }
    .action-card p { margin: 0; }
    .action-card .row { align-items: center; }
    .job-progress { height: 8px; border-radius: 999px; background: var(--soft); overflow: hidden; margin: 8px 0; }
    .job-progress span { display: block; height: 100%; background: var(--accent); }
    section.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; margin-bottom: 14px; }
    .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .grow { flex: 1; min-width: 220px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
    .item { border: 1px solid var(--line); border-radius: 6px; padding: 12px; background: #fff; }
    .item h3 { margin: 0 0 8px; font-size: 15px; }
    .tag { color: var(--accent); font-size: 12px; }
    .output { white-space: pre-wrap; line-height: 1.65; background: var(--soft); border: 1px solid var(--line); border-radius: 6px; padding: 12px; min-height: 120px; }
    .steps { display: grid; grid-template-columns: repeat(4, minmax(160px, 1fr)); gap: 10px; margin-bottom: 14px; }
    .step { border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fff; }
    .step b { display: block; margin-bottom: 4px; }
    .subtabs { display: flex; gap: 8px; margin: 10px 0 14px; }
    .subtabs button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
    .toolbar { display: flex; justify-content: space-between; gap: 8px; align-items: center; flex-wrap: wrap; margin: 10px 0; }
    .split { display: grid; grid-template-columns: minmax(280px, 360px) minmax(0, 1fr); gap: 12px; align-items: stretch; }
    .library-workspace { display: grid; grid-template-columns: minmax(320px, 45%) minmax(360px, 1fr); gap: 12px; align-items: start; }
    .library-media { position: sticky; top: 78px; display: grid; gap: 8px; }
    .library-text { display: grid; grid-template-rows: auto minmax(220px, 36vh) auto minmax(260px, auto); gap: 8px; min-width: 0; }
    .list { display: grid; gap: 8px; max-height: 68vh; overflow: auto; }
    .list button { height: auto; min-height: 42px; text-align: left; padding: 9px 10px; }
    #videoList { display: flex; flex-direction: column; max-height: calc(100vh - 160px); gap: 8px; padding-right: 2px; }
    #videoList .video-item { flex: 0 0 auto; }
    .video-item { display: grid; gap: 7px; width: 100%; min-height: 0; padding: 11px 12px 12px 15px; border: 1px solid var(--line); border-radius: 8px; position: relative; background: #fff; line-height: 1.45; overflow: visible; cursor: pointer; }
    .video-item:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    .video-item::before { content: ""; position: absolute; left: 0; top: 12px; bottom: 12px; width: 3px; border-radius: 999px; background: transparent; }
    .video-item.active { border-color: var(--accent); background: #f0fdfa; box-shadow: 0 1px 0 rgba(15, 118, 110, .08); }
    .video-item.active::before { background: var(--accent); }
    .video-item-title { display: block; margin-top: 6px; color: var(--ink); font-size: 14px; line-height: 1.55; font-weight: 650; letter-spacing: 0; overflow-wrap: anywhere; text-align: left; white-space: normal; }
    .video-item-meta { display: flex; align-items: center; gap: 6px; color: var(--muted); font-size: 12px; line-height: 1.3; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .video-item-meta strong { color: var(--accent); font-weight: 600; }
    .video-item-sub { display: none; }
    .mini-pill { display: inline-flex; align-items: center; border: 1px solid var(--line); border-radius: 999px; padding: 1px 7px; background: #fff; color: var(--muted); font-size: 11px; line-height: 1.6; }
    .tag-filter { display: flex; gap: 8px; overflow-x: auto; padding: 4px 0 10px; margin-bottom: 4px; }
    .tag-filter button { flex: 0 0 auto; border-radius: 999px; background: #fff; }
    .tag-filter button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
    .video-tags { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 7px; }
    .video-tag { color: var(--accent); font-size: 11px; line-height: 1.2; }
    .video { width: 100%; max-height: min(58vh, 560px); background: #111; border-radius: 6px; }
    .timeline { display: grid; gap: 6px; overflow: auto; margin-top: 0; overscroll-behavior: contain; }
    .segment { display: grid; grid-template-columns: 74px 1fr; gap: 8px; height: auto; padding: 8px; text-align: left; line-height: 1.55; }
    .segment.active { border-color: var(--accent); background: #ecfdf5; }
    .time { color: var(--accent); font-variant-numeric: tabular-nums; font-size: 12px; padding-top: 3px; }
    .search-box { display: grid; gap: 12px; max-width: 980px; }
    .search-hit { display: grid; grid-template-columns: 88px 1fr; gap: 10px; height: auto; min-height: 76px; align-items: start; text-align: left; padding: 12px; }
    .search-hit b { display: block; margin-bottom: 4px; }
    .search-hit mark { background: #fef08a; border-radius: 3px; padding: 0 2px; }
    .table { width: 100%; border-collapse: collapse; font-size: 13px; }
    .table th, .table td { border-bottom: 1px solid var(--line); padding: 7px; text-align: left; vertical-align: top; }
    .table th { color: var(--muted); font-weight: 500; }
    .pill { display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: 2px 8px; font-size: 12px; background: #fff; }
    .chat-panel { height: calc(100vh - 104px); display: grid; grid-template-rows: auto 1fr auto; padding: 0; overflow: hidden; }
    .chat-head { padding: 14px; border-bottom: 1px solid var(--line); background: #fff; }
    .chatlog { display: flex; flex-direction: column; gap: 10px; overflow: auto; padding: 14px; background: #fbfbf9; }
    .composer { border-top: 1px solid var(--line); background: #fff; padding: 12px 14px; }
    .composer textarea { min-height: 52px; max-height: 160px; }
    .bubble { max-width: min(860px, 88%); border: 1px solid var(--line); border-radius: 6px; padding: 12px; line-height: 1.65; white-space: pre-wrap; background: #fff; overflow-wrap: anywhere; }
    .bubble.user { align-self: flex-end; border-color: #cbd5e1; background: #f8fafc; }
    .bubble.assistant { align-self: flex-start; }
    .bubble.streaming::after { content: "▋"; color: var(--accent); animation: blink 1s step-end infinite; }
    .quote-grid { display: grid; gap: 10px; width: min(980px, 100%); }
    .quote-card { border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fff; line-height: 1.65; }
    .quote-card b { display: block; font-size: 15px; margin-bottom: 6px; }
    .quote-card .muted { display: block; margin-top: 8px; }
    @keyframes blink { 50% { opacity: 0; } }
    .hidden { display: none; }
    .notice { color: var(--warn); }
    @media (max-width: 1100px) { header { grid-template-columns: 1fr; } .selected-creator { text-align: left; } .creator-dock { justify-content: flex-start; } .workbench-grid, .action-grid, .split, .library-workspace { grid-template-columns: 1fr; } .library-media { position: static; } }
  </style>
</head>
<body>
  <header>
    <div class="top-title">
      <strong>distill-up 控制台</strong>
      <span class="muted">单机无登录 · UP 主资料库 · 专属 agent · 内容生产</span>
    </div>
    <div class="tabs">
      <button data-tab="workbench" class="active">UP 主工作台</button>
      <button data-tab="library">内容资料库</button>
      <button data-tab="agent">Agent 生产台</button>
    </div>
    <div class="creator-dock">
      <div id="selectedCreatorName" class="selected-creator muted"></div>
      <div id="creatorSwitcher" class="creator-switcher"></div>
      <button id="quickNewCreatorBtn" class="creator-add" title="新建 UP 主">+</button>
    </div>
  </header>
  <div class="shell">
    <main>
      <section id="workbench" class="panel">
        <h2>UP 主工作台</h2>
        <div class="workbench-grid">
          <div class="creator-card" id="newCreatorPanel">
            <h3>选择和新建 UP 主</h3>
            <div class="muted">顶部头像用于切换当前 UP 主；粘贴主页链接后只生成计划，下载和构建仍由你确认。</div>
            <input id="douyinUrl" class="creator" placeholder="新建：粘贴抖音 UP 主页链接">
            <button class="primary" id="planBtn">新建 / 生成计划</button>
          </div>
          <div class="panel-lite">
            <div class="toolbar"><h3>当前 UP 主状态</h3><span class="muted" id="creatorHint"></span></div>
            <div class="status" id="status"></div>
          </div>
          <div class="panel-lite">
            <div class="muted">初始化状态</div>
            <div id="initStatus"></div>
          </div>
          <div class="panel-lite">
            <div class="muted">后台任务</div>
            <div id="jobs" class="list"></div>
          </div>
        </div>
        <div class="action-grid">
          <div class="action-card">
            <h3>1. 采集更新</h3>
            <p class="muted">先低频检查新增；确认后下载、转写并自动补齐标签和本地金句。</p>
            <div class="row">
              <button id="probeBtn">检查更新</button>
              <button id="downloadBtn">下载新增/计划</button>
              <button id="repairAudioBtn">修复无声视频</button>
            </div>
            <label>下载条数 <input id="downloadLimit" type="number" min="1" value="5"></label>
          </div>
          <div class="action-card">
            <h3>2. 知识库构建</h3>
            <p class="muted">生成 chunk、知识卡片和专属 Agent 档案；通常在新增一批内容后执行。</p>
            <label>构建范围
              <select id="coverageMode">
                <option value="all">完整构建：全部 chunk</option>
                <option value="fast">快速构建：120 张</option>
                <option value="custom">自定义数量</option>
              </select>
            </label>
            <label id="customChunksLabel">自定义数量 <input id="maxChunks" type="number" min="20" step="20" value="120"></label>
            <button id="buildKnowledgeBtn">构建知识库</button>
          </div>
          <div class="action-card">
            <h3>3. 资料整理</h3>
            <p class="muted">标签和本地金句速度快；DeepSeek 金句成本更高，建议先用小范围预览。</p>
            <div class="row">
              <button id="tagVideosBtn">生成视频标签</button>
              <button id="extractQuotesBtn">生成/更新金句库</button>
            </div>
            <div class="row">
              <label>DeepSeek 范围
                <select id="deepseekQuoteLimit">
                  <option value="20">预览 20 条</option>
                  <option value="100">小批量 100 条</option>
                  <option value="0">全部视频</option>
                </select>
              </label>
              <label>每条最多 <input id="deepseekQuotesPerVideo" type="number" min="1" max="8" value="3"></label>
            </div>
            <button id="deepseekQuotesBtn" class="primary">DeepSeek 提炼金句</button>
          </div>
        </div>
        <div id="workbenchOutput" class="output"></div>
        <div class="toolbar">
          <h3>计划列表</h3>
          <label>显示
            <select id="planFilter">
              <option value="todo">待处理</option>
              <option value="all">全部计划</option>
              <option value="done">已完成</option>
              <option value="failed">失败</option>
            </select>
          </label>
        </div>
        <div id="planItems"></div>
      </section>

      <section id="library" class="panel hidden">
        <h2>内容资料库</h2>
        <div class="subtabs">
          <button data-library-tab="browseLibrary" class="active">按视频浏览</button>
          <button data-library-tab="searchLibrary">全局字幕搜索</button>
          <button data-library-tab="quoteLibrary">金句检索</button>
        </div>
        <div id="tagFilter" class="tag-filter"></div>
        <div id="browseLibrary" class="split">
          <div class="list" id="videoList"></div>
          <div class="library-workspace">
            <div class="library-media">
              <video id="videoPlayer" class="video" controls></video>
              <div id="videoMeta" class="muted"></div>
            </div>
            <div class="library-text">
              <div class="toolbar">
                <h3>字幕时间轴</h3>
                <select id="timelineSource">
                  <option value="qwen">Qwen+ 口播稿</option>
                  <option value="tiny">tiny 时间轴</option>
                </select>
              </div>
              <div id="scriptText" class="timeline"></div>
              <div class="toolbar">
                <h3>完整口播稿</h3>
                <button id="copyFullScriptBtn">复制全文</button>
              </div>
              <div id="fullScriptText" class="output"></div>
            </div>
          </div>
        </div>
        <div id="searchLibrary" class="search-box hidden">
          <div class="row">
            <input id="librarySearchInput" class="grow" placeholder="输入关键词，搜索全部视频的字幕时间轴">
            <button class="primary" id="librarySearchBtn">搜索字幕</button>
          </div>
          <div class="muted">优先搜索 Qwen+ 口播稿时间轴；没有 Qwen+ 的视频会自动回退到 tiny 字幕。点击结果会跳到对应视频并从命中时间播放。</div>
          <div id="librarySearchResults" class="list"></div>
        </div>
        <div id="quoteLibrary" class="search-box hidden">
          <div class="row">
            <input id="libraryQuoteSearch" class="grow" placeholder="搜索金句，例如：内驱力、真正、不是">
            <select id="quoteSourceFilter">
              <option value="">全部来源</option>
              <option value="deepseek">DeepSeek</option>
              <option value="local_rule">本地规则</option>
            </select>
            <button class="primary" id="libraryQuoteSearchBtn">搜索金句</button>
          </div>
          <div class="muted">金句来自已下载视频的原始口播内容，保留视频来源和时间点；生成/更新在 UP 主工作台完成。</div>
          <div id="quoteLibraryResults" class="quote-grid"></div>
        </div>
      </section>

      <section id="agent" class="panel chat-panel hidden">
        <div class="chat-head">
          <div class="subtabs">
            <button data-agent-tab="chatFlow" class="active">对话</button>
            <button data-agent-tab="createFlow">内容生产</button>
            <button data-agent-tab="exportFlow">导出</button>
          </div>
          <div id="chatFlow">
          <div class="row">
            <strong>Agent 生产台</strong>
            <select id="conversation" class="grow"></select>
            <label><input id="useWeb" type="checkbox"> 本轮允许联网</label>
          </div>
          </div>
          <div id="createFlow" class="hidden">
          <div class="row">
            <select id="projectType">
              <option value="ideate">选题企划</option>
              <option value="script">口播稿 + 分镜稿</option>
              <option value="deck_outline">讲解 PPT 大纲</option>
            </select>
            <input id="topic" class="grow" placeholder="输入方向或选题">
            <button id="createBtn">生成内容</button>
          </div>
          </div>
          <div id="exportFlow" class="hidden">
            <div class="row">
              <button id="exportConversationBtn">导出当前对话 MD</button>
              <button id="distillConversationBtn">DeepSeek 提炼当前对话</button>
              <button id="exportProjectBtn">导出最新内容项目</button>
              <button id="distillProjectBtn">DeepSeek 提炼最新项目</button>
            </div>
          </div>
        </div>
        <div id="chatLog" class="chatlog"></div>
        <div class="composer">
          <textarea id="question" placeholder="继续追问。Enter 发送，Shift+Enter 换行。"></textarea>
          <div class="row"><button class="primary" id="askBtn">发送</button><span class="muted">回答会保存到当前会话，可导出 Markdown</span></div>
        </div>
      </section>
    </main>
  </div>

  <script>
    let state = null;
    let selectedCreator = null;
    let activeConversation = null;
    let videos = [];
    let allVideos = [];
    let creatorTags = [];
    let activeTag = '';
    let planRows = [];
    let currentVideo = null;
    let lastLibraryQuery = '';
    const $ = id => document.getElementById(id);
    function escapeHtml(value) {
      return String(value || '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
    }
    function escapeRegExp(value) {
      return String(value || '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }
    function highlightText(value, query) {
      const text = escapeHtml(value);
      const q = String(query || '').trim();
      if (!q) return text;
      return text.replace(new RegExp('(' + escapeRegExp(q) + ')', 'gi'), '<mark>$1</mark>');
    }
    async function api(path, options = {}) {
      const res = await fetch(path, options);
      const data = await res.json();
      if (!res.ok || data.ok === false) throw new Error(data.error || '请求失败');
      return data;
    }
    async function loadState(creatorId) {
      const previousCreator = selectedCreator;
      state = await api('/api/state' + (creatorId ? '?creator_id=' + encodeURIComponent(creatorId) : ''));
      selectedCreator = state.selected_creator_id;
      if (previousCreator && previousCreator !== selectedCreator) activeTag = '';
      renderState();
      await Promise.all([loadJobs(), loadPlanItems(), loadVideos(), loadTags(), loadInit()]);
    }
    function renderState() {
      renderCreatorSwitcher();
      const current = state.creators.find(c => c.id === selectedCreator);
      $('selectedCreatorName').textContent = current ? `${current.platform} · ${current.platform_name || current.id}` : '尚未选择 UP 主';
      $('creatorHint').textContent = current ? `${current.platform} · ${current.platform_name || current.id}` : '';
      $('status').innerHTML = Object.entries(state.status).map(([k, v]) => `<div class="metric"><span class="muted">${k}</span><b>${v}</b></div>`).join('');
      $('conversation').innerHTML = '<option value="">新会话</option>' + state.conversations.map(c => `<option value="${escapeHtml(c.id)}">${escapeHtml(c.title || c.id)} · ${c.message_count}</option>`).join('');
      if (activeConversation) $('conversation').value = activeConversation;
      updateCoverageControls();
    }
    function renderCreatorSwitcher() {
      $('creatorSwitcher').innerHTML = state.creators.map(creator => {
        const active = creator.id === selectedCreator ? ' active' : '';
        const name = creator.platform_name || creator.display_name || creator.handle || creator.id;
        const avatar = creator.avatar_url
          ? `<img src="${escapeHtml(creator.avatar_url)}" alt="${escapeHtml(name)}">`
          : `<span class="creator-initial">${escapeHtml(String(name || '?').slice(0, 1))}</span>`;
        return `<button class="creator-chip${active}" data-creator="${escapeHtml(creator.id)}" title="${escapeHtml(creator.platform)} · ${escapeHtml(name)}">${avatar}</button>`;
      }).join('');
      for (const btn of $('creatorSwitcher').querySelectorAll('[data-creator]')) {
        btn.addEventListener('click', () => loadState(btn.dataset.creator));
      }
    }
    function setBusy(button, busy) {
      button.disabled = busy;
      button.dataset.oldText ||= button.textContent;
      button.textContent = busy ? '处理中...' : button.dataset.oldText;
    }
    for (const btn of document.querySelectorAll('[data-tab]')) {
      btn.addEventListener('click', () => {
        for (const section of ['workbench','library','agent']) $(section).classList.toggle('hidden', section !== btn.dataset.tab);
        for (const item of document.querySelectorAll('[data-tab]')) item.classList.toggle('active', item === btn);
        if (btn.dataset.tab === 'library') loadVideos();
      });
    }
    for (const btn of document.querySelectorAll('[data-agent-tab]')) {
      btn.addEventListener('click', () => {
        for (const section of ['chatFlow','createFlow','exportFlow']) $(section).classList.toggle('hidden', section !== btn.dataset.agentTab);
        for (const item of document.querySelectorAll('[data-agent-tab]')) item.classList.toggle('active', item === btn);
      });
    }
    function activateLibraryTab(tabId) {
      for (const section of ['browseLibrary','searchLibrary','quoteLibrary']) $(section).classList.toggle('hidden', section !== tabId);
      for (const item of document.querySelectorAll('[data-library-tab]')) item.classList.toggle('active', item.dataset.libraryTab === tabId);
      if (tabId === 'quoteLibrary') loadLibraryQuoteLines();
    }
    for (const btn of document.querySelectorAll('[data-library-tab]')) {
      btn.addEventListener('click', () => activateLibraryTab(btn.dataset.libraryTab));
    }
    $('quickNewCreatorBtn').addEventListener('click', () => {
      for (const section of ['workbench','library','agent']) $(section).classList.toggle('hidden', section !== 'workbench');
      for (const item of document.querySelectorAll('[data-tab]')) item.classList.toggle('active', item.dataset.tab === 'workbench');
      $('douyinUrl').focus();
    });
    function selectedMaxChunks() {
      const mode = $('coverageMode').value;
      if (mode === 'fast') return 120;
      if (mode === 'all') return Number(state?.status?.chunks || $('maxChunks').value || 120);
      return Number($('maxChunks').value || 120);
    }
    function updateCoverageControls() {
      const total = Number(state?.status?.chunks || 0);
      const label = total > 0 ? `完整构建：全部 ${total} 个 chunk` : '完整构建：全部 chunk';
      const allOption = [...$('coverageMode').options].find(option => option.value === 'all');
      if (allOption) allOption.textContent = label;
      $('customChunksLabel').style.display = $('coverageMode').value === 'custom' ? '' : 'none';
      if ($('coverageMode').value === 'all' && total > 0) $('maxChunks').value = total;
      if ($('coverageMode').value === 'fast') $('maxChunks').value = 120;
    }
    $('coverageMode').addEventListener('change', updateCoverageControls);
    $('planFilter').addEventListener('change', renderPlanItems);
    async function loadInit() {
      try {
        const data = await api('/api/init-status');
        $('initStatus').innerHTML = Object.entries(data.checks || {}).map(([k, v]) => `<div><span class="pill">${v.ok ? 'OK' : '缺失'}</span> ${escapeHtml(k)} <span class="muted">${escapeHtml(v.detail || '')}</span></div>`).join('');
      } catch (err) { $('initStatus').textContent = err.message; }
    }
    async function loadJobs() {
      if (!selectedCreator) return;
      const data = await api('/api/jobs?creator_id=' + encodeURIComponent(selectedCreator));
      $('jobs').innerHTML = (data.jobs || []).map(j => {
        const progress = Math.max(0, Math.min(100, Number(j.progress || 0)));
        return `<div class="item">
          <span class="tag">${escapeHtml(j.job_type)} · ${escapeHtml(j.status)} · ${progress}%</span>
          <div class="job-progress"><span style="width:${progress}%"></span></div>
          <pre>${escapeHtml(j.log || j.error || '')}</pre>
        </div>`;
      }).join('');
    }
    async function loadPlanItems() {
      if (!selectedCreator) return;
      const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/plan-items');
      planRows = data.items || [];
      renderPlanItems();
    }
    function renderPlanItems() {
      const mode = $('planFilter').value;
      const done = new Set(['downloaded', 'transcribed', 'indexed']);
      let rows = planRows;
      if (mode === 'todo') rows = rows.filter(r => r.status === 'planned');
      if (mode === 'done') rows = rows.filter(r => done.has(r.status));
      if (mode === 'failed') rows = rows.filter(r => r.status === 'failed');
      const summary = `当前视图 ${rows.length} 条；全部计划 ${planRows.length} 条。默认“待处理”只显示还没下载入库的视频。`;
      $('planItems').innerHTML = `<p class="muted">${escapeHtml(summary)}</p><table class="table"><tr><th>状态</th><th>标题</th><th>链接</th></tr>${rows.slice(0,100).map(r => `<tr><td><span class="pill">${escapeHtml(r.status)}</span></td><td>${escapeHtml(r.title || r.aweme_id)}</td><td><a target="_blank" href="${escapeHtml(r.source_url)}">查看</a></td></tr>`).join('')}</table>`;
    }
    async function loadTags() {
      if (!selectedCreator) return;
      const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/tags');
      creatorTags = data.tags || [];
      if (activeTag && !creatorTags.some(tag => tag.tag === activeTag)) activeTag = '';
      renderTagFilter();
    }
    function renderTagFilter() {
      const total = allVideos.length || videos.length || 0;
      const items = [`<button data-tag="" class="${activeTag ? '' : 'active'}">全部 ${total}</button>`].concat(
        creatorTags.slice(0, 30).map(tag => `<button data-tag="${escapeHtml(tag.tag)}" class="${activeTag === tag.tag ? 'active' : ''}">${escapeHtml(tag.tag)} ${tag.video_count}</button>`)
      );
      $('tagFilter').innerHTML = items.join('');
      for (const btn of $('tagFilter').querySelectorAll('[data-tag]')) {
        btn.addEventListener('click', () => {
          activeTag = btn.dataset.tag || '';
          renderTagFilter();
          renderVideoList();
        });
      }
    }
    async function loadVideos() {
      if (!selectedCreator) return;
      const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/videos');
      allVideos = (data.videos || []).sort((a, b) => Number(b.published_at || 0) - Number(a.published_at || 0));
      renderVideoList();
    }
    function renderVideoList() {
      videos = activeTag ? allVideos.filter(video => (video.tags || []).includes(activeTag)) : allVideos;
      if (!videos.length) {
        $('videoList').innerHTML = '<div class="output">当前标签下没有视频。可以先在 UP 主工作台点击“生成视频标签”。</div>';
        currentVideo = null;
        renderTagFilter();
        return;
      }
      $('videoList').innerHTML = videos.map((v, i) => {
        const sourceCount = Number(v.qwen_plus_count || 0);
        const tinyCount = Number(v.tiny_count || 0);
        const sourceLabel = sourceCount > 0 ? `Qwen+ ${sourceCount}` : `tiny ${tinyCount}`;
        const tags = (v.tags || []).slice(0, 4).map(tag => `<span class="video-tag">#${escapeHtml(tag)}</span>`).join('');
        return `<div class="video-item" role="button" tabindex="0" data-video="${i}" title="${escapeHtml(v.title || v.id)}">
          <span class="video-item-meta"><span>${escapeHtml(v.published_label || '未知时间')}</span><span>·</span><strong>${escapeHtml(sourceLabel)}</strong>${v.video_path ? '' : '<span>·</span><span>未下载</span>'}</span>
          <span class="video-item-title">${escapeHtml(v.title || v.id)}</span>
          ${tags ? `<span class="video-tags">${tags}</span>` : ''}
        </div>`;
      }).join('');
      for (const item of $('videoList').querySelectorAll('[data-video]')) {
        item.addEventListener('click', () => renderVideo(Number(item.dataset.video)));
        item.addEventListener('keydown', event => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            renderVideo(Number(item.dataset.video));
          }
        });
      }
      if (videos.length) renderVideo(0);
      renderTagFilter();
    }
    function renderVideo(index) {
      const v = videos[index];
      currentVideo = v;
      for (const btn of $('videoList').querySelectorAll('[data-video]')) {
        btn.classList.toggle('active', Number(btn.dataset.video) === index);
      }
      $('videoPlayer').src = v.video_path ? '/media?path=' + encodeURIComponent(v.video_path) : '';
      $('videoMeta').innerHTML = `${escapeHtml(v.published_label || '未知时间')} · ${escapeHtml(v.title || v.id)} · <a target="_blank" href="${escapeHtml(v.source_url || '')}">抖音来源</a>`;
      $('fullScriptText').textContent = v.qwen_plus_text || v.qwen_text || '当前视频还没有完整口播稿。';
      renderTimeline();
    }
    function fmtMs(ms) {
      const total = Math.max(0, Math.floor(Number(ms || 0) / 1000));
      const m = String(Math.floor(total / 60)).padStart(2, '0');
      const s = String(total % 60).padStart(2, '0');
      return `${m}:${s}`;
    }
    function renderTimeline() {
      if (!currentVideo) return;
      const source = $('timelineSource').value;
      const rows = source === 'tiny' ? (currentVideo.tiny_segments || []) : (currentVideo.qwen_plus_segments || []);
      if (!rows.length) {
        $('scriptText').innerHTML = `<div class="output">当前视频还没有 ${source === 'tiny' ? 'tiny 时间轴' : 'Qwen+ 口播稿'}。</div>`;
        return;
      }
      $('scriptText').innerHTML = rows.map((seg, index) => `<button class="segment" data-index="${index}" data-start="${seg.start_ms}" data-end="${seg.end_ms}"><span class="time">${fmtMs(seg.start_ms)}</span><span>${escapeHtml(seg.text || '')}</span></button>`).join('');
      for (const btn of $('scriptText').querySelectorAll('.segment')) {
        btn.addEventListener('click', () => {
          $('videoPlayer').currentTime = Math.max(0, Number(btn.dataset.start || 0) / 1000);
          $('videoPlayer').play();
          scrollSegmentInsideTimeline(btn);
        });
      }
    }
    function scrollSegmentInsideTimeline(node) {
      const container = $('scriptText');
      if (!node || !container) return;
      const target = node.offsetTop - container.offsetTop - Math.max(24, (container.clientHeight - node.clientHeight) / 2);
      container.scrollTo({top: Math.max(0, target), behavior: 'smooth'});
    }
    $('timelineSource').addEventListener('change', renderTimeline);
    async function runLibrarySearch() {
      if (!selectedCreator) return;
      const query = $('librarySearchInput').value.trim();
      lastLibraryQuery = query;
      if (!query) {
        $('librarySearchResults').innerHTML = '<div class="muted">输入关键词后开始搜索。</div>';
        return;
      }
      $('librarySearchResults').innerHTML = '<div class="muted">正在搜索字幕时间轴...</div>';
      const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/library-search?q=' + encodeURIComponent(query) + '&limit=100');
      const rows = data.rows || [];
      if (!rows.length) {
        $('librarySearchResults').innerHTML = '<div class="output">没有找到匹配的字幕片段。</div>';
        return;
      }
      $('librarySearchResults').innerHTML = rows.map((row, index) => `
        <button class="search-hit" data-hit="${index}">
          <span class="time">${fmtMs(row.start_ms)}-${fmtMs(row.end_ms)}</span>
          <span>
            <b>${escapeHtml(row.title || row.video_id)}</b>
            <span class="muted">${escapeHtml(row.published_label || '未知时间')} · ${row.transcript_source === 'tiny' ? 'tiny 字幕' : 'Qwen+ 口播稿'}</span><br>
            ${highlightText(row.text || '', query)}
          </span>
        </button>`).join('');
      for (const btn of $('librarySearchResults').querySelectorAll('[data-hit]')) {
        btn.addEventListener('click', () => openSearchHit(rows[Number(btn.dataset.hit)]));
      }
    }
    async function openSearchHit(row) {
      if (!videos.length) await loadVideos();
      const index = videos.findIndex(video => video.id === row.video_id);
      if (index < 0) return;
      activateLibraryTab('browseLibrary');
      $('timelineSource').value = row.transcript_source === 'tiny' ? 'tiny' : 'qwen';
      renderVideo(index);
      const player = $('videoPlayer');
      player.currentTime = Math.max(0, Number(row.start_ms || 0) / 1000);
      try { await player.play(); } catch (err) { /* Browser may require a second user gesture. */ }
    }
    $('librarySearchBtn').addEventListener('click', runLibrarySearch);
    $('librarySearchInput').addEventListener('keydown', event => {
      if (event.key === 'Enter') runLibrarySearch();
    });
    $('copyFullScriptBtn').addEventListener('click', async () => {
      const text = $('fullScriptText').textContent || '';
      await navigator.clipboard.writeText(text);
      $('copyFullScriptBtn').textContent = '已复制';
      window.setTimeout(() => $('copyFullScriptBtn').textContent = '复制全文', 1200);
    });
    $('videoPlayer').addEventListener('timeupdate', () => {
      const now = $('videoPlayer').currentTime * 1000;
      let active = null;
      for (const row of $('scriptText').querySelectorAll('.segment')) {
        const start = Number(row.dataset.start || 0);
        const end = Number(row.dataset.end || 0);
        row.classList.remove('active');
        if (now >= start && now < end) active = row;
      }
      if (active) {
        active.classList.add('active');
        scrollSegmentInsideTimeline(active);
      }
    });
    function pollJobsSoon() {
      window.setTimeout(async () => { await loadJobs(); await loadState(selectedCreator); }, 1200);
    }
    $('planBtn').addEventListener('click', async () => {
      const btn = $('planBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/creators/douyin-plan', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({url:$('douyinUrl').value})});
        $('workbenchOutput').textContent = '已创建计划任务：' + data.job.id;
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('probeBtn').addEventListener('click', async () => {
      const btn = $('probeBtn'); setBusy(btn, true); $('workbenchOutput').textContent = '正在低频嗅探更新...';
      try {
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/updates');
        $('workbenchOutput').textContent = JSON.stringify(data, null, 2);
        await loadPlanItems();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('downloadBtn').addEventListener('click', async () => {
      const btn = $('downloadBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/download-planned', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({limit:Number($('downloadLimit').value || 5)})});
        $('workbenchOutput').textContent = '已创建下载任务：' + data.job.id;
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('repairAudioBtn').addEventListener('click', async () => {
      const btn = $('repairAudioBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/repair-video-audio', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({force:false})});
        $('workbenchOutput').textContent = '已创建无声视频修复任务：' + data.job.id + '\\n会把分离保存的 mp4 画面和 mp3 音频重新封装成带声音的 mp4。';
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('buildKnowledgeBtn').addEventListener('click', async () => {
      const btn = $('buildKnowledgeBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/build-knowledge', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({max_chunks:selectedMaxChunks()})});
        $('workbenchOutput').textContent = '已创建构建任务：' + data.job.id;
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('tagVideosBtn').addEventListener('click', async () => {
      const btn = $('tagVideosBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/tag-videos', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({force:true})});
        $('workbenchOutput').textContent = '已创建视频打标任务：' + data.job.id;
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('extractQuotesBtn').addEventListener('click', async () => {
      const btn = $('extractQuotesBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/extract-quote-lines', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({force:true, max_per_video:10})});
        $('workbenchOutput').textContent = '已创建金句库更新任务：' + data.job.id;
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    $('deepseekQuotesBtn').addEventListener('click', async () => {
      const btn = $('deepseekQuotesBtn'); setBusy(btn, true);
      try {
        const limit = Number($('deepseekQuoteLimit').value || 0);
        const maxPerVideo = Number($('deepseekQuotesPerVideo').value || 3);
        const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/extract-quote-lines-deepseek', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({force:true, limit, max_per_video:maxPerVideo})});
        $('workbenchOutput').textContent = '已创建 DeepSeek 金句提炼任务：' + data.job.id + `\\n范围：${limit ? limit + ' 条视频' : '全部视频'}；每条最多 ${maxPerVideo} 条。\\n进度会在“后台任务”中逐视频显示。`;
        pollJobsSoon();
      } catch (err) { $('workbenchOutput').textContent = err.message; } finally { setBusy(btn, false); }
    });
    function appendBubble(role, content = '') {
      const node = document.createElement('div');
      node.className = role === 'user' ? 'bubble user' : 'bubble assistant';
      node.textContent = content;
      $('chatLog').appendChild(node);
      $('chatLog').scrollTop = $('chatLog').scrollHeight;
      return node;
    }
    async function sendQuestion() {
      const question = $('question').value.trim(); if (!question) return;
      const btn = $('askBtn'); setBusy(btn, true);
      appendBubble('user', question);
      const assistantBubble = appendBubble('assistant', '');
      assistantBubble.classList.add('streaming');
      try {
        const data = await streamChat({creator_id:selectedCreator, question, conversation_id:activeConversation || $('conversation').value, use_web:$('useWeb').checked});
        activeConversation = data.conversation_id;
        state = await api('/api/state?creator_id=' + encodeURIComponent(selectedCreator));
        renderState();
        $('conversation').value = activeConversation;
        $('question').value = '';
      } catch (err) {
        assistantBubble.textContent += (assistantBubble.textContent ? '\n\n' : '') + err.message;
        assistantBubble.classList.add('notice');
      } finally {
        assistantBubble.classList.remove('streaming');
        setBusy(btn, false);
      }
    }
    async function streamChat(payload) {
      const res = await fetch('/api/chat-stream', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
      if (!res.ok || !res.body) throw new Error('请求失败');
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let donePayload = {};
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === 'delta') {
            const bubbles = $('chatLog').querySelectorAll('.bubble.assistant');
            const current = bubbles[bubbles.length - 1];
            current.textContent += event.content || '';
            $('chatLog').scrollTop = $('chatLog').scrollHeight;
          } else if (event.type === 'done') {
            donePayload = event;
          } else if (event.type === 'error') {
            throw new Error(event.error || '生成失败');
          }
        }
      }
      return donePayload;
    }
    $('askBtn').addEventListener('click', sendQuestion);
    $('question').addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        sendQuestion();
      }
    });
    function renderMessages(messages) {
      $('chatLog').innerHTML = '';
      for (const message of messages || []) {
        const cls = message.role === 'user' ? 'bubble user' : 'bubble assistant';
        $('chatLog').insertAdjacentHTML('beforeend', `<div class="${cls}">${escapeHtml(message.content)}</div>`);
      }
      $('chatLog').scrollTop = $('chatLog').scrollHeight;
    }
    async function loadConversationMessages(conversationId) {
      if (!conversationId) {
        renderMessages([]);
        return;
      }
      const data = await api('/api/messages?conversation_id=' + encodeURIComponent(conversationId));
      renderMessages(data.messages);
    }
    $('conversation').addEventListener('change', async () => {
      activeConversation = $('conversation').value || null;
      await loadConversationMessages(activeConversation);
    });
    $('createBtn').addEventListener('click', async () => {
      const btn = $('createBtn'); setBusy(btn, true);
      try {
        const data = await api('/api/content', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({creator_id:selectedCreator, project_type:$('projectType').value, topic:$('topic').value})});
        state = data.state; renderState(); appendBubble('assistant', data.answer.content);
      } catch (err) { appendBubble('assistant', err.message).classList.add('notice'); } finally { setBusy(btn, false); }
    });
    async function loadLibraryQuoteLines() {
      if (!selectedCreator) return;
      const query = $('libraryQuoteSearch').value.trim();
      const source = $('quoteSourceFilter').value;
      const data = await api('/api/creators/' + encodeURIComponent(selectedCreator) + '/quote-lines?q=' + encodeURIComponent(query) + '&source=' + encodeURIComponent(source) + '&limit=300');
      renderLibraryQuoteLines(data.quote_lines || []);
    }
    function renderLibraryQuoteLines(lines) {
      if (!lines.length) {
        $('quoteLibraryResults').innerHTML = '<div class="output">还没有金句。可以先到 UP 主工作台点击“生成/更新金句库”。</div>';
        return;
      }
      $('quoteLibraryResults').innerHTML = `<div class="output">金句库共显示 ${lines.length} 条。每条都保留视频来源和时间点；点击金句可跳到对应视频帧。</div>${lines.map((line, index) => `
        <div class="quote-card" role="button" tabindex="0" data-video-id="${escapeHtml(line.video_id)}" data-start="${line.start_ms || 0}">
          <b>${index + 1}. ${escapeHtml(line.text)}</b>
          <span class="muted">${escapeHtml(line.title || line.video_id)} · ${fmtMs(line.start_ms)}-${fmtMs(line.end_ms)} · ${line.source === 'deepseek' ? 'DeepSeek' : '本地规则'} · score ${Number(line.score || 0).toFixed(2)}</span>
          <span class="muted">${(line.tags || []).slice(0, 5).map(tag => '#' + escapeHtml(tag)).join(' ')}</span>
        </div>`).join('')}`;
      for (const card of $('quoteLibraryResults').querySelectorAll('.quote-card[data-video-id]')) {
        card.addEventListener('click', () => openQuoteLine(card.dataset.videoId, Number(card.dataset.start || 0)));
        card.addEventListener('keydown', event => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            openQuoteLine(card.dataset.videoId, Number(card.dataset.start || 0));
          }
        });
      }
    }
    async function openQuoteLine(videoId, startMs) {
      if (!allVideos.length) await loadVideos();
      activeTag = '';
      const index = allVideos.findIndex(video => video.id === videoId);
      if (index < 0) return;
      activateLibraryTab('browseLibrary');
      videos = allVideos;
      renderVideoList();
      const listIndex = videos.findIndex(video => video.id === videoId);
      renderVideo(listIndex);
      const player = $('videoPlayer');
      player.currentTime = Math.max(0, Number(startMs || 0) / 1000);
      try { await player.play(); } catch (err) { /* Browser may require a user gesture. */ }
    }
    $('libraryQuoteSearchBtn').addEventListener('click', loadLibraryQuoteLines);
    $('quoteSourceFilter').addEventListener('change', loadLibraryQuoteLines);
    $('libraryQuoteSearch').addEventListener('keydown', event => {
      if (event.key === 'Enter') loadLibraryQuoteLines();
    });
    async function exportCurrentConversation(distill) {
      const id = activeConversation || $('conversation').value;
      if (!id) return appendBubble('assistant', '请先选择或创建一个会话。');
      const data = await api('/api/conversations/' + encodeURIComponent(id) + (distill ? '/distill-md' : '/export-md'), {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
      appendBubble('assistant', `已导出：\n${data.path}`);
    }
    $('exportConversationBtn').addEventListener('click', () => exportCurrentConversation(false));
    $('distillConversationBtn').addEventListener('click', () => exportCurrentConversation(true));
    async function exportLatestProject(distill) {
      const latest = (state.projects || [])[0];
      if (!latest) return appendBubble('assistant', '还没有内容项目。');
      const data = await api('/api/content-projects/' + latest.id + (distill ? '/distill-md' : '/export-md'), {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
      appendBubble('assistant', `已导出：\n${data.path}`);
    }
    $('exportProjectBtn').addEventListener('click', () => exportLatestProject(false));
    $('distillProjectBtn').addEventListener('click', () => exportLatestProject(true));
    window.setInterval(loadJobs, 5000);
    loadState();
  </script>
</body>
</html>
"""
