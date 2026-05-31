from __future__ import annotations

import json

from .config import ensure_paths


def login_douyin() -> None:
    paths = ensure_paths()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is not installed. Run: uv pip install -e '.[browser]' && python -m playwright install chromium") from exc

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(paths.browser_dir / "douyin"),
            headless=False,
            locale="zh-CN",
        )
        page = context.new_page()
        page.goto("https://www.douyin.com/", wait_until="domcontentloaded")
        print("A browser window is open. Log in to Douyin manually, then press Enter here.")
        input()
        cookies = context.cookies()
        paths.cookie_path.write_text(json.dumps(cookies, ensure_ascii=False, indent=2), encoding="utf-8")
        context.close()
    print(f"Saved Douyin cookies to {paths.cookie_path}")
