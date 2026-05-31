from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import ensure_paths, load_env
from .db import init_db, session, upsert_crawl_plan_item, upsert_creator
from .douyin import _cookies_as_mapping, _default_downloader_dir, creator_id_from_url


@dataclass(frozen=True)
class PlanResult:
    creator_id: str
    discovered_count: int
    new_count: int
    updated_count: int
    output_path: Path


def discover_douyin_plan(
    *,
    url: str,
    limit: int = 0,
    rate_limit: float = 6.0,
    browser_fallback: bool = True,
    max_scrolls: int = 260,
) -> PlanResult:
    return asyncio.run(
        _discover_douyin_plan_async(
            url=url,
            limit=limit,
            rate_limit=rate_limit,
            browser_fallback=browser_fallback,
            max_scrolls=max_scrolls,
        )
    )


async def _discover_douyin_plan_async(
    *,
    url: str,
    limit: int,
    rate_limit: float,
    browser_fallback: bool,
    max_scrolls: int,
) -> PlanResult:
    load_env()
    paths = ensure_paths()
    init_db(paths.db_path)
    downloader_dir = _default_downloader_dir()
    if str(downloader_dir) not in sys.path:
        sys.path.insert(0, str(downloader_dir))

    from auth import CookieManager
    from core import DouyinAPIClient, URLParser

    if not paths.cookie_path.exists():
        raise RuntimeError("Douyin cookies are missing. Run: distill-up login douyin")

    parsed = URLParser.parse(url)
    if not parsed or parsed.get("type") != "user" or not parsed.get("sec_uid"):
        raise RuntimeError(f"Expected a Douyin creator homepage URL, got: {url}")

    sec_uid = str(parsed["sec_uid"])
    creator_id = creator_id_from_url(url)
    cookie_manager = CookieManager()
    cookie_manager.set_cookies(_cookies_as_mapping(paths.cookie_path))
    items: list[dict[str, Any]] = []
    expected_total = 0
    user_info: dict[str, Any] = {}

    async with DouyinAPIClient(cookie_manager.get_cookies()) as api:
        user_info = await api.get_user_info(sec_uid) or {}
        expected_total = _extract_aweme_count(user_info)
        max_cursor = 0
        has_more = True
        seen: set[str] = set()
        while has_more:
            page = await api.get_user_post(sec_uid, max_cursor, 20)
            page_items = page.get("aweme_list") or page.get("items") or []
            if not page_items:
                break
            for item in page_items:
                aweme_id = str(item.get("aweme_id") or "")
                if not aweme_id or aweme_id in seen:
                    continue
                if not _matches_author(item, sec_uid):
                    continue
                seen.add(aweme_id)
                items.append(item)
                if limit > 0 and len(items) >= limit:
                    has_more = False
                    break
            if not has_more:
                break
            has_more = bool(page.get("has_more", False))
            next_cursor = int(page.get("max_cursor", 0) or 0)
            if not has_more or next_cursor == max_cursor:
                break
            max_cursor = next_cursor
            await asyncio.sleep(max(float(rate_limit), 2.0))

        should_try_browser = browser_fallback and (limit == 0 or len(items) < limit)
        browser_needed = False
        if should_try_browser and expected_total:
            browser_needed = len(items) < min(expected_total, limit or expected_total)
        elif should_try_browser and limit == 0:
            browser_needed = len(items) <= 20
        elif should_try_browser and limit > 0:
            browser_needed = len(items) < limit
        if browser_needed:
            browser_items = await _collect_user_post_items_with_persistent_browser(
                url=url,
                sec_uid=sec_uid,
                expected_count=limit,
                max_scrolls=max_scrolls,
            )
            for aweme_id, detail in browser_items.items():
                if limit > 0 and len(items) >= limit:
                    break
                if aweme_id in seen:
                    continue
                if not detail:
                    await asyncio.sleep(max(float(rate_limit), 2.0))
                    detail = await api.get_video_detail(str(aweme_id), suppress_error=True)
                if detail and _matches_author(detail, sec_uid):
                    seen.add(str(aweme_id))
                    items.append(detail)

    nickname = _extract_nickname(user_info)
    with session(paths.db_path) as conn:
        upsert_creator(
            conn,
            creator_id=creator_id,
            platform="douyin",
            homepage_url=url,
            handle=sec_uid,
            display_name=nickname,
            raw={"sec_uid": sec_uid, "user_info": user_info},
        )
        new_count = 0
        for item in items:
            aweme_id = str(item.get("aweme_id") or "")
            if not aweme_id:
                continue
            is_new = upsert_crawl_plan_item(
                conn,
                creator_id=creator_id,
                platform="douyin",
                aweme_id=aweme_id,
                title=str(item.get("desc") or ""),
                source_url=f"https://www.douyin.com/video/{aweme_id}",
                published_at=_safe_int(item.get("create_time")),
                duration_ms=_extract_duration_ms(item),
                media_type=_detect_media_type(item),
                raw=_compact_aweme(item),
            )
            if is_new:
                new_count += 1
        conn.execute(
            """
            DELETE FROM crawl_plan_item
            WHERE creator_id = ?
              AND json_extract(raw_json, '$.author.sec_uid') IS NOT NULL
              AND json_extract(raw_json, '$.author.sec_uid') != ?
              AND status = 'planned'
            """,
            (creator_id, sec_uid),
        )
        updated_count = max(0, len(items) - new_count)
        cursor = conn.execute(
            """
            INSERT INTO crawl_plan (creator_id, platform, source_url, discovered_count, new_count, updated_count)
            VALUES (?, 'douyin', ?, ?, ?, ?)
            """,
            (creator_id, url, len(items), new_count, updated_count),
        )
        _plan_id = cursor.lastrowid

    output_path = export_plan_markdown(creator_id)
    return PlanResult(creator_id, len(items), new_count, updated_count, output_path)


def export_plan_markdown(creator_id: str) -> Path:
    paths = ensure_paths()
    output_dir = paths.export_dir / creator_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "crawl_plan.md"
    with session(paths.db_path) as conn:
        creator = conn.execute("SELECT * FROM creator WHERE id = ?", (creator_id,)).fetchone()
        rows = conn.execute(
            """
            SELECT aweme_id, title, source_url, published_at, duration_ms, media_type, status
            FROM crawl_plan_item
            WHERE creator_id = ?
            ORDER BY published_at DESC, aweme_id DESC
            """,
            (creator_id,),
        ).fetchall()
        counts = conn.execute(
            """
            SELECT status, COUNT(*) FROM crawl_plan_item WHERE creator_id = ? GROUP BY status
            """,
            (creator_id,),
        ).fetchall()

    lines = [
        f"# Douyin Crawl Plan: {creator['display_name'] or creator_id if creator else creator_id}",
        "",
        f"- Creator ID: `{creator_id}`",
        f"- Total planned items: {len(rows)}",
        f"- Updated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Status",
        "",
    ]
    for status, count in counts:
        lines.append(f"- {status}: {count}")
    lines.extend(["", "## Items", "", "| # | Published | Status | Type | Duration | Title | URL |", "|---:|---|---|---|---:|---|---|"])
    for index, row in enumerate(rows, start=1):
        lines.append(
            "| {index} | {published} | {status} | {media_type} | {duration} | {title} | {url} |".format(
                index=index,
                published=_fmt_ts(row["published_at"]),
                status=row["status"],
                media_type=row["media_type"],
                duration=_fmt_duration(row["duration_ms"]),
                title=_escape_md(row["title"]),
                url=row["source_url"],
            )
        )
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def _extract_aweme_count(user_info: dict[str, Any]) -> int:
    user = user_info.get("user") if isinstance(user_info, dict) else {}
    if isinstance(user, dict):
        return _safe_int(user.get("aweme_count")) or 0
    return 0


def _extract_nickname(user_info: dict[str, Any]) -> str | None:
    user = user_info.get("user") if isinstance(user_info, dict) else {}
    if isinstance(user, dict):
        return user.get("nickname")
    return None


def _extract_duration_ms(item: dict[str, Any]) -> int | None:
    duration = (item.get("video") or {}).get("duration") if isinstance(item.get("video"), dict) else None
    return _safe_int(duration)


def _detect_media_type(item: dict[str, Any]) -> str:
    if item.get("image_post_info") or item.get("images"):
        return "gallery"
    return "video"


def _compact_aweme(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "aweme_id": item.get("aweme_id"),
        "desc": item.get("desc"),
        "create_time": item.get("create_time"),
        "duration_ms": _extract_duration_ms(item),
        "media_type": _detect_media_type(item),
        "author": item.get("author"),
        "statistics": item.get("statistics"),
        "share_url": (item.get("share_info") or {}).get("share_url") if isinstance(item.get("share_info"), dict) else None,
    }


def _matches_author(item: dict[str, Any], sec_uid: str) -> bool:
    author = item.get("author") if isinstance(item, dict) else None
    if not isinstance(author, dict):
        return True
    item_sec_uid = author.get("sec_uid")
    return not item_sec_uid or str(item_sec_uid) == str(sec_uid)


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _fmt_ts(value: int | None) -> str:
    if not value:
        return ""
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d")


def _fmt_duration(value: int | None) -> str:
    if not value:
        return ""
    seconds = int(value / 1000)
    return f"{seconds // 60:02}:{seconds % 60:02}"


def _escape_md(value: str) -> str:
    return (value or "").replace("|", "\\|").replace("\n", " ")


async def _collect_user_post_items_with_persistent_browser(
    *,
    url: str,
    sec_uid: str,
    expected_count: int,
    max_scrolls: int,
) -> dict[str, dict[str, Any]]:
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is not installed. Run the setup command from README.") from exc

    paths = ensure_paths()
    target_url = _force_video_tab(url)
    items: dict[str, dict[str, Any]] = {}

    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(
            user_data_dir=str(paths.browser_dir / "douyin"),
            headless=False,
            locale="zh-CN",
            viewport={"width": 1440, "height": 1100},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
                "--no-sandbox",
            ],
        )
        page = context.pages[0] if context.pages else await context.new_page()
        pending_response_tasks: list[asyncio.Task] = []

        async def handle_response(response):
            response_url = response.url or ""
            if "/aweme/v1/web/aweme/post/" not in response_url:
                return
            try:
                data = await response.json()
            except Exception:
                return
            aweme_list = data.get("aweme_list") if isinstance(data, dict) else None
            if not isinstance(aweme_list, list):
                return
            for item in aweme_list:
                if not isinstance(item, dict):
                    continue
                aweme_id = str(item.get("aweme_id") or "")
                if aweme_id and _matches_author(item, sec_uid):
                    items.setdefault(aweme_id, item)

        def on_response(response):
            pending_response_tasks.append(asyncio.create_task(handle_response(response)))

        page.on("response", on_response)
        await page.goto(target_url, wait_until="domcontentloaded", timeout=120_000)

        stable_rounds = 0
        last_count = 0
        for scroll_index in range(max(1, max_scrolls)):
            if expected_count > 0 and len(items) >= expected_count:
                break
            if len(items) == last_count:
                stable_rounds += 1
            else:
                stable_rounds = 0
                last_count = len(items)
            if scroll_index > 20 and stable_rounds >= 18:
                break
            await _scroll_list_page(page)
            await page.wait_for_timeout(1300)

        if pending_response_tasks:
            await asyncio.gather(*pending_response_tasks, return_exceptions=True)
        await context.close()

    return items


async def _scroll_list_page(page) -> None:
    script = """
() => {
  window.scrollBy(0, Math.max(1200, window.innerHeight * 1.4));
  const nodes = Array.from(document.querySelectorAll('*'));
  for (const node of nodes) {
    const style = window.getComputedStyle(node);
    const canScroll = /(auto|scroll)/.test(style.overflowY || '') && node.scrollHeight > node.clientHeight + 80;
    if (canScroll) {
      node.scrollTop = Math.min(node.scrollHeight, node.scrollTop + Math.max(1200, node.clientHeight * 1.4));
    }
  }
}
"""
    try:
        await page.evaluate(script)
    except Exception:
        pass
    try:
        await page.keyboard.press("PageDown")
    except Exception:
        pass
    try:
        await page.mouse.wheel(0, 3200)
    except Exception:
        pass


def _force_video_tab(url: str) -> str:
    parsed = urlparse(url)
    separator = "&" if parsed.query else "?"
    if "showSubTab=video" in url:
        return url
    return f"{url}{separator}showSubTab=video"
