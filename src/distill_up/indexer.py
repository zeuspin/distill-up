from __future__ import annotations

import hashlib
import json
import math
import re

from .config import ensure_paths
from .db import init_db, session


def index_creator(creator_id: str, max_chars: int = 1200) -> int:
    paths = ensure_paths()
    init_db(paths.db_path)
    created = 0
    with session(paths.db_path) as conn:
        conn.execute("DELETE FROM transcript_fts WHERE video_id IN (SELECT id FROM video WHERE creator_id = ?)", (creator_id,))
        conn.execute("DELETE FROM chunk_fts WHERE video_id IN (SELECT id FROM video WHERE creator_id = ?)", (creator_id,))
        conn.execute("DELETE FROM chunk WHERE video_id IN (SELECT id FROM video WHERE creator_id = ?)", (creator_id,))

        videos = conn.execute("SELECT id FROM video WHERE creator_id = ? ORDER BY published_at, created_at", (creator_id,)).fetchall()
        for video in videos:
            segments = conn.execute(
                "SELECT * FROM transcript_segment WHERE video_id = ? ORDER BY segment_index",
                (video["id"],),
            ).fetchall()
            for seg in segments:
                conn.execute(
                    "INSERT INTO transcript_fts (text, video_id, segment_id, start_ms, end_ms) VALUES (?, ?, ?, ?, ?)",
                    (seg["text"], seg["video_id"], seg["id"], seg["start_ms"], seg["end_ms"]),
                )
            source_rows, source_name = _preferred_source_rows(conn, video["id"], segments)
            for group in _group_segments(source_rows, max_chars=max_chars):
                text = "\n".join(str(seg["text"]) for seg in group)
                start_anchor = _anchor_segment(segments, group[0]["start_ms"])
                end_anchor = _anchor_segment(segments, group[-1]["end_ms"])
                if start_anchor is None or end_anchor is None:
                    continue
                citation = {
                    "kind": "local",
                    "video_id": video["id"],
                    "start_ms": group[0]["start_ms"],
                    "end_ms": group[-1]["end_ms"],
                    "transcript_source": source_name,
                }
                cursor = conn.execute(
                    """
                    INSERT INTO chunk
                      (video_id, start_segment_id, end_segment_id, start_ms, end_ms, text, transcript_source, citation_json, token_estimate)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        video["id"],
                        start_anchor["id"],
                        end_anchor["id"],
                        group[0]["start_ms"],
                        group[-1]["end_ms"],
                        text,
                        source_name,
                        json.dumps(citation, ensure_ascii=False),
                        math.ceil(len(text) / 1.8),
                    ),
                )
                chunk_id = cursor.lastrowid
                conn.execute(
                    "INSERT INTO chunk_fts (text, video_id, chunk_id, start_ms, end_ms) VALUES (?, ?, ?, ?, ?)",
                    (text, video["id"], chunk_id, group[0]["start_ms"], group[-1]["end_ms"]),
                )
                conn.execute(
                    "INSERT INTO embedding (chunk_id, provider, model, vector_json) VALUES (?, ?, ?, ?)",
                    (chunk_id, "local", "hash-v1", json.dumps(_hash_embedding(text))),
                )
                created += 1
    return created


def search_creator(creator_id: str, query: str, limit: int = 8) -> list[dict]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT
              c.chunk_id,
              c.video_id,
              c.start_ms,
              c.end_ms,
              c.text,
              ch.transcript_source,
              ch.citation_json,
              v.title,
              v.source_url
            FROM chunk_fts c
            JOIN video v ON v.id = c.video_id
            LEFT JOIN chunk ch ON ch.id = c.chunk_id
            WHERE chunk_fts MATCH ? AND v.creator_id = ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, creator_id, limit),
        ).fetchall()
        if not rows:
            rows = conn.execute(
                """
                SELECT
                  c.id AS chunk_id,
                  c.video_id,
                  c.start_ms,
                  c.end_ms,
                  c.text,
                  c.transcript_source,
                  c.citation_json,
                  v.title,
                  v.source_url
                FROM chunk c
                JOIN video v ON v.id = c.video_id
                WHERE v.creator_id = ? AND c.text LIKE ?
                ORDER BY v.published_at, c.start_ms
                LIMIT ?
                """,
                (creator_id, f"%{query}%", limit),
            ).fetchall()
        return [dict(row) for row in rows]


def hybrid_search_creator(creator_id: str, query: str, limit: int = 8) -> list[dict]:
    lexical_rows = search_creator(creator_id, query, limit=limit * 2)
    query_vec = _hash_embedding(query)
    with session() as conn:
        vector_rows = conn.execute(
            """
            SELECT
              c.id AS chunk_id,
              c.video_id,
              c.start_ms,
              c.end_ms,
              c.text,
              c.transcript_source,
              c.citation_json,
              e.vector_json,
              v.title,
              v.source_url
            FROM chunk c
            JOIN video v ON v.id = c.video_id
            JOIN embedding e ON e.chunk_id = c.id
            WHERE v.creator_id = ?
            """,
            (creator_id,),
        ).fetchall()
    scored: dict[int, dict] = {}
    for rank, row in enumerate(lexical_rows):
        item = dict(row)
        item["_score"] = item.get("_score", 0.0) + 2.0 / (rank + 1)
        scored[item["chunk_id"]] = item
    for row in vector_rows:
        item = dict(row)
        try:
            vector = json.loads(item.pop("vector_json"))
        except json.JSONDecodeError:
            vector = []
        item["_score"] = scored.get(item["chunk_id"], {}).get("_score", 0.0) + _cosine(query_vec, vector)
        if query and query in item["text"]:
            item["_score"] += 0.5
        scored[item["chunk_id"]] = item
    return sorted(scored.values(), key=lambda item: item["_score"], reverse=True)[:limit]


def _group_segments(segments, max_chars: int):
    group = []
    size = 0
    for seg in segments:
        text = seg["text"]
        if group and size + len(text) > max_chars:
            yield group
            group = []
            size = 0
        group.append(seg)
        size += len(text)
    if group:
        yield group


def _preferred_source_rows(conn, video_id: str, tiny_segments):
    qwen_plus = conn.execute(
        """
        SELECT id, item_index AS segment_index, start_ms, end_ms, text
        FROM transcript_qwen_plus
        WHERE video_id = ? AND source = 'qwen+tiny' AND status = 'ok'
        ORDER BY item_index
        """,
        (video_id,),
    ).fetchall()
    if qwen_plus:
        return qwen_plus, "qwen_plus"
    tiny_plus = conn.execute(
        """
        SELECT id, segment_index, start_ms, end_ms, text
        FROM transcript_segment_plus
        WHERE video_id = ? AND source = 'tiny+qwen'
        ORDER BY segment_index
        """,
        (video_id,),
    ).fetchall()
    if tiny_plus:
        return tiny_plus, "tiny_plus"
    return tiny_segments, "tiny"


def _anchor_segment(segments, target_ms: int):
    if not segments:
        return None
    return min(segments, key=lambda seg: abs(int(seg["start_ms"]) - int(target_ms)))


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))


def _hash_embedding(text: str, dimensions: int = 64) -> list[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text)
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = digest[0] % dimensions
        vector[index] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [round(v / norm, 6) for v in vector]
