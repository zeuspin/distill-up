from __future__ import annotations

import json
from pathlib import Path

from .config import ensure_paths
from .db import init_db, session
from .llm import chat


SYSTEM_PROMPT = """你是一个严谨的内容研究助理。你的任务是从公开转写文本中提炼观点结构、论证习惯和表达风格。
不要声称自己是原作者本人，不要生成冒充真人身份的文案。输出应服务于内部研究型 agent。"""


def distill_creator(creator_id: str, max_chunks: int = 80) -> list[int]:
    paths = ensure_paths()
    init_db(paths.db_path)
    with session(paths.db_path) as conn:
        chunks = conn.execute(
            """
            SELECT c.id, c.text, v.title
            FROM chunk c
            JOIN video v ON v.id = c.video_id
            WHERE v.creator_id = ?
            ORDER BY v.published_at, c.start_ms
            LIMIT ?
            """,
            (creator_id, max_chunks),
        ).fetchall()
    if not chunks:
        raise RuntimeError("No chunks found. Run: distill-up index --creator <id>")

    corpus = "\n\n".join(f"[chunk:{row['id']}] {row['title']}\n{row['text']}" for row in chunks)
    tasks = {
        "viewpoint_map": "提炼作者反复出现的核心观点、价值判断、因果逻辑和反对对象，用 Markdown 输出。",
        "argument_patterns": "提炼作者常用论证结构：如何开场、如何举例、如何转折、如何下结论。",
        "style_profile": "提炼表达习惯：句式、语气、常用词、节奏、比喻方式、情绪强度和禁忌边界。",
        "agent_prompt": "生成一个内部研究 agent 的 system prompt，使其受该作者公开内容启发，但明确不冒充原作者。",
    }

    result_ids = []
    for kind, instruction in tasks.items():
        content, config = chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{instruction}\n\n资料：\n{corpus}"},
            ]
        )
        with session(paths.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO distillation_result (creator_id, kind, provider, model, content, source_chunk_ids)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (creator_id, kind, config.provider, config.model, content, json.dumps([row["id"] for row in chunks])),
            )
            result_ids.append(cursor.lastrowid)
    return result_ids


def export_agent(creator_id: str) -> Path:
    paths = ensure_paths()
    output_dir = paths.export_dir / creator_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "agent.md"
    with session(paths.db_path) as conn:
        rows = conn.execute(
            """
            SELECT kind, provider, model, content, created_at
            FROM distillation_result
            WHERE creator_id = ?
            ORDER BY id
            """,
            (creator_id,),
        ).fetchall()
    if not rows:
        raise RuntimeError("No distillation results found. Run: distill-up distill --creator <id>")
    sections = [
        "# Creator-Inspired Agent",
        "",
        "> Internal research assistant. This prompt must not be used to impersonate the original creator.",
        "",
    ]
    for row in rows:
        sections.extend([f"## {row['kind']}", "", row["content"], ""])
    output.write_text("\n".join(sections), encoding="utf-8")
    return output
