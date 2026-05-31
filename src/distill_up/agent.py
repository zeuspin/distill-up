from __future__ import annotations

import json
import os
import shlex
import subprocess
import uuid
from dataclasses import dataclass
from datetime import date
from typing import Any

from .config import ensure_paths, load_env
from .db import init_db, session
from .indexer import hybrid_search_creator, index_creator
from .llm import chat, load_llm_config, stream_chat


PROFILE_VERSION = 1
STYLE_MODES = {"inspired", "authorized_high_similarity"}


@dataclass(frozen=True)
class AgentAnswer:
    content: str
    conversation_id: str
    citations: list[dict[str, Any]]


@dataclass(frozen=True)
class AgentRequest:
    messages: list[dict[str, str]]
    conversation_id: str
    citations: list[dict[str, Any]]


def build_agent(creator_id: str, *, style_mode: str | None = None, max_chunks: int = 120) -> dict[str, Any]:
    paths = ensure_paths()
    init_db(paths.db_path)
    style_mode = _style_mode(style_mode)
    indexed = index_creator(creator_id)
    chunks = _load_profile_chunks(creator_id, max_chunks=max_chunks)
    if not chunks:
        raise RuntimeError("No chunks found. Run transcription/indexing before building an agent.")

    corpus = _format_context(chunks, numbered=False, max_chars=30000)
    profile = _distill_profile(corpus, style_mode=style_mode)
    agent_prompt = _build_system_prompt(profile, style_mode)
    with session(paths.db_path) as conn:
        conn.execute("DELETE FROM knowledge_card WHERE creator_id = ?", (creator_id,))
        for chunk in chunks:
            card = _chunk_to_card(chunk)
            conn.execute(
                """
                INSERT INTO knowledge_card
                  (creator_id, title, card_type, summary, evidence, use_cases, source_chunk_ids, citation_json, embedding_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    creator_id,
                    card["title"],
                    card["card_type"],
                    card["summary"],
                    card["evidence"],
                    card["use_cases"],
                    json.dumps([chunk["chunk_id"]], ensure_ascii=False),
                    json.dumps([_local_citation(chunk, 1)], ensure_ascii=False),
                    chunk["text"],
                ),
            )
        conn.execute(
            """
            INSERT INTO creator_profile
              (creator_id, style_mode, version, knowledge_map, viewpoint_system, argument_patterns,
               style_profile, topic_preferences, safety_boundary, agent_prompt, raw_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(creator_id) DO UPDATE SET
              style_mode=excluded.style_mode,
              version=excluded.version,
              knowledge_map=excluded.knowledge_map,
              viewpoint_system=excluded.viewpoint_system,
              argument_patterns=excluded.argument_patterns,
              style_profile=excluded.style_profile,
              topic_preferences=excluded.topic_preferences,
              safety_boundary=excluded.safety_boundary,
              agent_prompt=excluded.agent_prompt,
              raw_json=excluded.raw_json,
              updated_at=CURRENT_TIMESTAMP
            """,
            (
                creator_id,
                style_mode,
                PROFILE_VERSION,
                profile["knowledge_map"],
                profile["viewpoint_system"],
                profile["argument_patterns"],
                profile["style_profile"],
                profile["topic_preferences"],
                profile["safety_boundary"],
                agent_prompt,
                json.dumps(profile, ensure_ascii=False),
            ),
        )
    return {"creator_id": creator_id, "indexed_chunks": indexed, "knowledge_cards": len(chunks), "style_mode": style_mode}


def chat_agent(
    creator_id: str,
    question: str,
    *,
    conversation_id: str | None = None,
    limit: int = 8,
    use_web: bool | None = None,
) -> AgentAnswer:
    request = prepare_agent_request(creator_id, question, conversation_id=conversation_id, limit=limit, use_web=use_web)
    content, _ = chat(request.messages)
    persist_agent_answer(creator_id, question, content, request)
    return AgentAnswer(content=content, conversation_id=request.conversation_id, citations=request.citations)


def stream_agent_answer(
    creator_id: str,
    question: str,
    *,
    conversation_id: str | None = None,
    limit: int = 8,
    use_web: bool | None = None,
):
    request = prepare_agent_request(creator_id, question, conversation_id=conversation_id, limit=limit, use_web=use_web)
    parts: list[str] = []
    for delta in stream_chat(request.messages):
        parts.append(delta)
        yield {"type": "delta", "content": delta, "conversation_id": request.conversation_id}
    content = "".join(parts)
    persist_agent_answer(creator_id, question, content, request)
    yield {
        "type": "done",
        "content": content,
        "conversation_id": request.conversation_id,
        "citations": request.citations,
    }


def prepare_agent_request(
    creator_id: str,
    question: str,
    *,
    conversation_id: str | None = None,
    limit: int = 8,
    use_web: bool | None = None,
) -> AgentRequest:
    paths = ensure_paths()
    init_db(paths.db_path)
    conversation_id = conversation_id or str(uuid.uuid4())
    _ensure_conversation(creator_id, conversation_id, question)
    profile = _load_profile(creator_id)
    rows = hybrid_search_creator(creator_id, question, limit=limit)
    local_citations = [_local_citation(row, index + 1) for index, row in enumerate(rows)]
    web_results = _maybe_web_search(question, use_web=use_web)
    web_citations = [_web_citation(row, index + 1) for index, row in enumerate(web_results)]
    history = _load_recent_messages(conversation_id)
    memories = _load_memories(creator_id, question)
    messages = [
        {"role": "system", "content": profile["agent_prompt"]},
        {"role": "system", "content": _runtime_rules()},
        {"role": "system", "content": "长期记忆：\n" + ("\n".join(memories) if memories else "暂无。")},
        {"role": "system", "content": "本地检索资料：\n" + _format_context(rows, numbered=True)},
    ]
    if web_results:
        messages.append({"role": "system", "content": "外部网页资料：\n" + _format_web_results(web_results)})
    messages.extend(history)
    messages.append({"role": "user", "content": question})
    return AgentRequest(messages=messages, conversation_id=conversation_id, citations=local_citations + web_citations)


def persist_agent_answer(creator_id: str, question: str, content: str, request: AgentRequest) -> None:
    paths = ensure_paths()
    with session(paths.db_path) as conn:
        conn.execute(
            "INSERT INTO message (conversation_id, role, content) VALUES (?, 'user', ?)",
            (request.conversation_id, question),
        )
        conn.execute(
            "INSERT INTO message (conversation_id, role, content, citation_json) VALUES (?, 'assistant', ?, ?)",
            (request.conversation_id, content, json.dumps(request.citations, ensure_ascii=False)),
        )
        _insert_citations(conn, creator_id, request.citations)
        conn.execute("UPDATE conversation SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (request.conversation_id,))
    _remember_if_useful(creator_id, question)


def create_content_project(creator_id: str, *, project_type: str, topic: str, limit: int = 8) -> AgentAnswer:
    prompts = {
        "ideate": "请输出短视频选题企划：选题定位、受众、核心冲突、爆点标题、系列化方向、风险边界。",
        "script": "请输出短视频口播稿和分镜稿：开场钩子、主体段落、转折、收束、镜头/字幕/素材建议。",
        "deck_outline": "请输出辅助讲解 PPT 大纲：页标题、每页论点、图表/案例建议、讲解备注。",
        "quote_lines": "请输出金句提炼：每条金句都要来自该 UP 主的本地理论体系，适合作为短视频标题、开场或结尾，并列出引用来源。",
    }
    if project_type not in prompts:
        raise ValueError(f"Unknown project type: {project_type}")
    answer = chat_agent(creator_id, f"{prompts[project_type]}\n\n主题：{topic}", limit=limit)
    with session() as conn:
        conn.execute(
            """
            INSERT INTO content_project (creator_id, project_type, topic, content, citation_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (creator_id, project_type, topic, answer.content, json.dumps(answer.citations, ensure_ascii=False)),
        )
        _insert_citations(conn, creator_id, answer.citations)
    return answer


def _distill_profile(corpus: str, *, style_mode: str) -> dict[str, str]:
    prompt = f"""
请基于以下公开视频转写语料，生成创作者 agent 档案。必须输出 JSON，字段为：
knowledge_map, viewpoint_system, argument_patterns, style_profile, topic_preferences, safety_boundary。
风格模式：{style_mode}
要求：不要冒充原作者本人；高相似模式也只能生成授权语料的风格化草稿。

语料：
{corpus}
"""
    content, _ = chat(
        [
            {"role": "system", "content": "你是严谨的中文内容研究员，擅长把长视频语料蒸馏成可追溯 agent 档案。"},
            {"role": "user", "content": prompt},
        ],
        config=load_llm_config(fast=True, temperature=0.1),
    )
    parsed = _parse_json_object(content)
    defaults = {
        "knowledge_map": "围绕创作者公开视频语料建立知识地图。",
        "viewpoint_system": "优先依据本地语料回答，必要时说明资料不足。",
        "argument_patterns": "先抛问题，再给判断，随后用案例或反例推进。",
        "style_profile": "中文口语化、结构清楚、避免冒充原作者本人。",
        "topic_preferences": "从历史内容中提取高频主题和可延展选题。",
        "safety_boundary": "不声称自己是原作者；不编造未见于语料的原作者经历或立场。",
    }
    return {key: str(parsed.get(key) or value) for key, value in defaults.items()}


def _build_system_prompt(profile: dict[str, str], style_mode: str) -> str:
    style_note = (
        "你可以更强地模拟授权语料中的措辞、节奏和口头表达，但每次内容生产都要标记为“基于授权语料生成的风格化草稿”。"
        if style_mode == "authorized_high_similarity"
        else "你只能做风格启发：学习表达结构、知识框架和口播节奏，不要模仿到让人误以为原作者本人在发言。"
    )
    return f"""你是一个 UP 主公开语料蒸馏出的研究型 agent，不是原作者本人。

{style_note}

知识地图：
{profile['knowledge_map']}

观点体系：
{profile['viewpoint_system']}

论证结构：
{profile['argument_patterns']}

表达风格：
{profile['style_profile']}

选题偏好：
{profile['topic_preferences']}

安全边界：
{profile['safety_boundary']}
"""


def _runtime_rules() -> str:
    return """回答规则：
1. 先使用本地 UP 主语料；本地资料不足时要明确说明不足。
2. 如果使用外部网页资料，必须和本地语料出处分开列出。
3. 默认结构为：直接回答、依据/推理、引用来源。
4. 本地引用格式：[本地-1] 视频标题 | 00:12-00:31 | chunk:123 | video_id:xxx
5. 网页引用格式：[网页-1] 标题 | URL | 访问日期
6. 不要编造引用，不要声称自己是原作者本人。"""


def _load_profile(creator_id: str) -> dict[str, str]:
    with session() as conn:
        row = conn.execute("SELECT * FROM creator_profile WHERE creator_id = ?", (creator_id,)).fetchone()
    if row:
        return dict(row)
    build_agent(creator_id)
    with session() as conn:
        row = conn.execute("SELECT * FROM creator_profile WHERE creator_id = ?", (creator_id,)).fetchone()
    return dict(row)


def _load_profile_chunks(creator_id: str, *, max_chunks: int) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.video_id, c.start_ms, c.end_ms, c.text, c.transcript_source,
                   c.citation_json, v.title, v.source_url
            FROM chunk c
            JOIN video v ON v.id = c.video_id
            WHERE v.creator_id = ?
            ORDER BY CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC, c.start_ms
            LIMIT ?
            """,
            (creator_id, max_chunks),
        ).fetchall()
    return [dict(row) for row in rows]


def _chunk_to_card(chunk: dict[str, Any]) -> dict[str, str]:
    text = " ".join(str(chunk["text"]).split())
    summary = text[:220] + ("..." if len(text) > 220 else "")
    title = str(chunk.get("title") or chunk["video_id"])[:80]
    return {
        "title": title,
        "card_type": "claim",
        "summary": summary,
        "evidence": summary,
        "use_cases": "问答引用、选题企划、口播稿论据、分镜素材定位",
    }


def _format_context(rows: list[dict[str, Any]], *, numbered: bool = True, max_chars: int = 18000) -> str:
    parts = []
    used = 0
    for index, row in enumerate(rows, 1):
        label = f"[本地-{index}] " if numbered else ""
        text = (
            f"{label}{row.get('title') or row.get('video_id')} | {_fmt_ms(row['start_ms'])}-{_fmt_ms(row['end_ms'])} "
            f"| chunk:{row.get('chunk_id')} | video_id:{row.get('video_id')} | source:{row.get('transcript_source', 'unknown')}\n"
            f"{row.get('text', '')}"
        )
        if used + len(text) > max_chars:
            break
        parts.append(text)
        used += len(text)
    return "\n\n".join(parts) if parts else "没有检索到本地资料。"


def _format_web_results(rows: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[网页-{index}] {row.get('title') or 'Untitled'} | {row.get('url') or ''}\n{row.get('snippet') or row.get('text') or ''}"
        for index, row in enumerate(rows, 1)
    )


def _local_citation(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "kind": "local",
        "label": f"本地-{index}",
        "title": row.get("title") or row.get("video_id") or "",
        "video_id": row.get("video_id"),
        "chunk_id": row.get("chunk_id"),
        "start_ms": row.get("start_ms"),
        "end_ms": row.get("end_ms"),
        "source_url": row.get("source_url"),
        "text": row.get("text", "")[:500],
        "display": f"[本地-{index}] {row.get('title') or row.get('video_id')} | {_fmt_ms(row['start_ms'])}-{_fmt_ms(row['end_ms'])} | chunk:{row.get('chunk_id')} | video_id:{row.get('video_id')}",
    }


def _web_citation(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "kind": "web",
        "label": f"网页-{index}",
        "title": row.get("title") or "",
        "url": row.get("url") or "",
        "accessed_at": date.today().isoformat(),
        "snippet": row.get("snippet") or row.get("text") or "",
        "display": f"[网页-{index}] {row.get('title') or 'Untitled'} | {row.get('url') or ''} | {date.today().isoformat()}",
    }


def _insert_citations(conn, creator_id: str, citations: list[dict[str, Any]]) -> None:
    for citation in citations:
        conn.execute(
            """
            INSERT INTO citation
              (creator_id, kind, label, title, url, video_id, chunk_id, start_ms, end_ms, source_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                creator_id,
                citation.get("kind") or "local",
                citation.get("label") or "",
                citation.get("title") or "",
                citation.get("url") or citation.get("source_url"),
                citation.get("video_id"),
                citation.get("chunk_id"),
                citation.get("start_ms"),
                citation.get("end_ms"),
                json.dumps(citation, ensure_ascii=False),
            ),
        )


def _ensure_conversation(creator_id: str, conversation_id: str, first_question: str) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO conversation (id, creator_id, title)
            VALUES (?, ?, ?)
            """,
            (conversation_id, creator_id, first_question[:80]),
        )


def _load_recent_messages(conversation_id: str, limit: int = 10) -> list[dict[str, str]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM message
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conversation_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]


def _load_memories(creator_id: str, query: str, limit: int = 8) -> list[str]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT scope, kind, content
            FROM memory
            WHERE creator_id IS NULL OR creator_id = ?
            ORDER BY importance DESC, updated_at DESC
            LIMIT ?
            """,
            (creator_id, limit),
        ).fetchall()
    query_tokens = set(query)
    memories = []
    for row in rows:
        content = str(row["content"])
        if not query_tokens or query_tokens.intersection(content) or len(memories) < 3:
            memories.append(f"- {row['scope']}/{row['kind']}: {content}")
    return memories


def _remember_if_useful(creator_id: str, question: str) -> None:
    markers = ("以后", "记住", "我的偏好", "我希望", "下次")
    if not any(marker in question for marker in markers):
        return
    with session() as conn:
        conn.execute(
            """
            INSERT INTO memory (creator_id, scope, kind, content, importance)
            VALUES (?, 'user', 'preference', ?, 2)
            """,
            (creator_id, question),
        )


def _maybe_web_search(query: str, *, use_web: bool | None) -> list[dict[str, Any]]:
    load_env()
    mode = os.environ.get("DISTILL_UP_WEB_SEARCH", "on_demand")
    if use_web is False or mode == "off":
        return []
    needs_web = use_web is True or mode == "always" or any(word in query for word in ("联网", "搜索", "最新", "资料", "论文", "报告"))
    command = os.environ.get("DISTILL_UP_WEB_SEARCH_COMMAND")
    if not needs_web or not command:
        return []
    try:
        result = subprocess.run(
            [*shlex.split(command), query],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    output = result.stdout.strip()
    if not output:
        return []
    parsed = _parse_json_array(output)
    if parsed:
        return parsed[:5]
    return [{"title": "Web search result", "url": "", "snippet": output[:2000]}]


def _style_mode(value: str | None) -> str:
    load_env()
    mode = value or os.environ.get("DISTILL_UP_STYLE_MODE", "inspired")
    if mode not in STYLE_MODES:
        raise ValueError(f"style_mode must be one of: {', '.join(sorted(STYLE_MODES))}")
    return mode


def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(text[start : end + 1])
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}


def _parse_json_array(text: str) -> list[dict[str, Any]]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _fmt_ms(ms: int) -> str:
    total = max(0, int(ms) // 1000)
    minutes, seconds = divmod(total, 60)
    return f"{minutes:02d}:{seconds:02d}"
