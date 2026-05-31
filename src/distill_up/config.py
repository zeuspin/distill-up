from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from platformdirs import user_data_dir
except ImportError:
    user_data_dir = None


APP_NAME = "distill-up"
_ENV_LOADED = False


@dataclass(frozen=True)
class AppPaths:
    home: Path
    db_path: Path
    media_dir: Path
    browser_dir: Path
    export_dir: Path
    cookie_path: Path


def load_env(path: Path | None = None) -> None:
    global _ENV_LOADED
    if _ENV_LOADED and path is None:
        return
    env_path = path or Path.cwd() / ".env"
    if not env_path.exists():
        _ENV_LOADED = True
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = _clean_env_value(value.strip())
        os.environ.setdefault(key, value)
    _ENV_LOADED = True


def _clean_env_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def get_paths() -> AppPaths:
    load_env()
    default_home = Path.home() / f".{APP_NAME}" if user_data_dir is None else Path(user_data_dir(APP_NAME))
    home = Path(os.environ.get("DISTILL_UP_HOME", str(default_home))).expanduser()
    if not home.is_absolute():
        home = (Path.cwd() / home).resolve()
    return AppPaths(
        home=home,
        db_path=home / "distill-up.sqlite3",
        media_dir=home / "media",
        browser_dir=home / "browser",
        export_dir=home / "exports",
        cookie_path=home / "auth" / "douyin-cookies.json",
    )


def ensure_paths(paths: AppPaths | None = None) -> AppPaths:
    paths = paths or get_paths()
    for directory in [
        paths.home,
        paths.media_dir,
        paths.browser_dir,
        paths.export_dir,
        paths.cookie_path.parent,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    return paths
