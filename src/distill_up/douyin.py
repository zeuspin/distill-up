from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from .config import ensure_paths, load_env
from .db import add_asset, init_db, session, upsert_creator, upsert_video


def creator_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    stable = f"{parsed.netloc}{parsed.path}".strip("/") or url
    return "douyin_" + hashlib.sha1(stable.encode("utf-8")).hexdigest()[:12]


def ingest_creator(url: str, limit: int = 0, rate_limit: float = 6.0) -> str:
    load_env()
    paths = ensure_paths()
    init_db(paths.db_path)
    creator_id = creator_id_from_url(url)
    creator_dir = paths.media_dir / creator_id
    creator_dir.mkdir(parents=True, exist_ok=True)

    with session(paths.db_path) as conn:
        upsert_creator(
            conn,
            creator_id=creator_id,
            platform="douyin",
            homepage_url=url,
            raw={"source": "user_input"},
        )

    if not paths.cookie_path.exists():
        raise RuntimeError("Douyin cookies are missing. Run: distill-up login douyin")

    downloader_dir = _configured_downloader_dir()
    if downloader_dir:
        _run_jiji262_downloader(
            downloader_dir=downloader_dir,
            url=url,
            creator_dir=creator_dir,
            limit=limit,
            rate_limit=rate_limit,
        )
    else:
        _run_custom_downloader(
            url=url,
            creator_dir=creator_dir,
            db_path=paths.db_path,
            cookie_path=paths.cookie_path,
            limit=limit,
            rate_limit=rate_limit,
        )
    import_download_manifest(creator_id, creator_dir)
    return creator_id


def setup_jiji262_downloader(target_dir: Path | None = None, update: bool = False) -> Path:
    load_env()
    target = target_dir or _default_downloader_dir()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if update:
            subprocess.run(["git", "-C", str(target), "pull", "--ff-only"], check=True)
        return target
    subprocess.run(["git", "clone", "https://github.com/jiji262/douyin-downloader.git", str(target)], check=True)
    return target


def _run_custom_downloader(
    *,
    url: str,
    creator_dir: Path,
    db_path: Path,
    cookie_path: Path,
    limit: int,
    rate_limit: float,
) -> None:
    command = os.environ.get("DISTILL_UP_DOUYIN_COMMAND")
    if not command:
        raise RuntimeError(
            "No Douyin downloader configured. Set DISTILL_UP_DOUYIN_DOWNLOADER_DIR or DISTILL_UP_DOUYIN_COMMAND."
        )
    args = [
        command,
        "--url",
        url,
        "--output",
        str(creator_dir),
        "--db",
        str(paths.db_path),
        "--limit",
        str(limit),
        "--cookies",
        str(paths.cookie_path),
        "--rate-limit",
        str(rate_limit),
    ]
    subprocess.run(args, check=True)


def _run_jiji262_downloader(
    *,
    downloader_dir: Path,
    url: str,
    creator_dir: Path,
    limit: int,
    rate_limit: float,
) -> None:
    run_py = downloader_dir / "run.py"
    if not run_py.exists():
        raise RuntimeError(f"run.py not found in Douyin downloader dir: {downloader_dir}")
    config_path = creator_dir / "douyin-downloader.config.yml"
    config = _build_jiji262_config(url=url, creator_dir=creator_dir, limit=limit, rate_limit=rate_limit)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is not installed. Run: uv pip install -e '.[browser,transcribe,dev]'") from exc
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    subprocess.run([sys.executable, str(run_py), "-c", str(config_path)], cwd=str(downloader_dir), check=True)


def _build_jiji262_config(*, url: str, creator_dir: Path, limit: int, rate_limit: float) -> dict:
    paths = ensure_paths()
    return {
        "link": [url],
        "path": str(creator_dir),
        "mode": ["post"],
        "number": {
            "post": limit,
            "like": 0,
            "mix": 0,
            "music": 0,
            "collect": 0,
            "collectmix": 0,
        },
        "increase": {
            "post": False,
            "like": False,
            "mix": False,
            "music": False,
        },
        "thread": 1,
        "retry_times": 3,
        "rate_limit": max(float(rate_limit), 2.0),
        "proxy": os.environ.get("DISTILL_UP_DOUYIN_PROXY", ""),
        "database": True,
        "database_path": str(creator_dir / "douyin-downloader.sqlite3"),
        "folderstyle": True,
        "music": True,
        "cover": True,
        "avatar": True,
        "json": True,
        "media_quality": "lowest",
        "progress": {"quiet_logs": True},
        "cookies": _cookies_as_mapping(paths.cookie_path),
        "browser_fallback": {
            "enabled": True,
            "headless": False,
            "max_scrolls": 240,
            "idle_rounds": 8,
            "wait_timeout_seconds": 600,
        },
        "transcript": {
            "enabled": False,
            "model": "gpt-4o-mini-transcribe",
            "output_dir": "",
            "response_formats": ["txt", "json"],
            "api_url": "https://api.openai.com/v1/audio/transcriptions",
            "api_key_env": "OPENAI_API_KEY",
            "api_key": "",
        },
    }


def _cookies_as_mapping(cookie_path: Path) -> dict[str, str]:
    cookies = json.loads(cookie_path.read_text(encoding="utf-8"))
    if isinstance(cookies, dict):
        return {str(key): str(value) for key, value in cookies.items()}
    if isinstance(cookies, list):
        return {
            str(cookie["name"]): str(cookie["value"])
            for cookie in cookies
            if isinstance(cookie, dict) and cookie.get("name") and cookie.get("value") is not None
        }
    raise RuntimeError(f"Unsupported cookie file format: {cookie_path}")


def _configured_downloader_dir() -> Path | None:
    value = os.environ.get("DISTILL_UP_DOUYIN_DOWNLOADER_DIR")
    if not value:
        default = _default_downloader_dir()
        return default if default.exists() else None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _default_downloader_dir() -> Path:
    return (Path.cwd() / ".vendor" / "douyin-downloader").resolve()


def import_download_manifest(creator_id: str, creator_dir: Path) -> None:
    """Import normalized downloader metadata if present.

    Wrapper commands can emit either one manifest.json file or many *.json sidecars.
    """
    candidates = []
    manifest = creator_dir / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        candidates.extend(data.get("videos", data if isinstance(data, list) else []))
    jsonl = creator_dir / "download_manifest.jsonl"
    if jsonl.exists():
        candidates.extend(_read_jsonl_manifest(jsonl))
    candidates.extend(_read_sidecars(creator_dir))

    with session() as conn:
        for item in candidates:
            video_id = str(item.get("id") or item.get("aweme_id") or item.get("video_id") or "").strip()
            if not video_id:
                continue
            upsert_video(
                conn,
                video_id=video_id,
                creator_id=creator_id,
                platform="douyin",
                title=str(item.get("title") or item.get("desc") or ""),
                source_url=item.get("source_url") or item.get("url"),
                published_at=item.get("published_at") or item.get("create_time"),
                duration_ms=item.get("duration_ms"),
                status="downloaded",
                raw=item,
            )
            for kind, key in [
                ("video", "video_path"),
                ("cover", "cover_path"),
                ("audio", "audio_path"),
            ]:
                value = item.get(key)
                if _is_pathlike_value(value):
                    add_asset(conn, video_id=video_id, kind=kind, path=Path(str(value)))


def _read_jsonl_manifest(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            items.append(_normalize_manifest_item(item, path.parent))
    return items


def _normalize_manifest_item(item: dict, root: Path) -> dict:
    normalized = dict(item)
    aweme_id = normalized.get("aweme_id") or normalized.get("id") or normalized.get("video_id")
    if aweme_id:
        video_path = _find_video_by_aweme_id(root, str(aweme_id))
        if video_path:
            normalized.setdefault("video_path", str(video_path))
            cover_path = _find_sibling_asset(video_path, "_cover.jpg")
            audio_path = _find_sibling_asset(video_path, "_music.mp3")
            if cover_path:
                normalized.setdefault("cover_path", str(cover_path))
            if audio_path:
                normalized.setdefault("audio_path", str(audio_path))
    return normalized


def _find_video_by_aweme_id(root: Path, aweme_id: str) -> Path | None:
    for suffix in ["*.mp4", "*.m4v", "*.webm", "*.mov"]:
        for path in root.rglob(suffix):
            if aweme_id in path.name or aweme_id in str(path.parent):
                return path
    return None


def _find_sibling_asset(video_path: Path, suffix: str) -> Path | None:
    candidate = video_path.with_name(video_path.stem + suffix)
    return candidate if candidate.exists() else None


def _is_pathlike_value(value) -> bool:
    return isinstance(value, (str, bytes, os.PathLike)) and bool(str(value).strip())


def _read_sidecars(root: Path) -> list[dict]:
    items: list[dict] = []
    for path in root.rglob("*.json"):
        if path.name == "manifest.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            video_path = _matching_video(path)
            if video_path and "video_path" not in data:
                data["video_path"] = str(video_path)
            items.append(data)
    return items


def _matching_video(sidecar: Path) -> Path | None:
    for suffix in [".mp4", ".m4v", ".webm", ".mov"]:
        candidate = sidecar.with_suffix(suffix)
        if candidate.exists():
            return candidate
    return None
