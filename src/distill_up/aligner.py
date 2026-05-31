from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .config import ensure_paths
from .db import init_db, session
from .subtitles import write_srt, write_vtt
from .transcribe import normalize_text


SOURCE = "tiny+qwen"
LOW_SCORE_THRESHOLD = 0.28


@dataclass(frozen=True)
class AlignSummary:
    processed: int
    skipped: int
    needs_review: int


def align_qwen_timeline(
    creator_id: str,
    *,
    video_id: str | None = None,
    overwrite: bool = False,
    max_chars_per_segment: int = 42,
) -> AlignSummary:
    paths = ensure_paths()
    init_db(paths.db_path)
    rows = _select_videos(creator_id, video_id=video_id, overwrite=overwrite)
    processed = skipped = needs_review = 0
    for row in rows:
        result = _align_one_video(
            row["id"],
            qwen_text=row["qwen_text"] or "",
            overwrite=overwrite,
            max_chars_per_segment=max_chars_per_segment,
        )
        if result is None:
            skipped += 1
            continue
        processed += 1
        needs_review += result
    return AlignSummary(processed=processed, skipped=skipped, needs_review=needs_review)


def _select_videos(creator_id: str, *, video_id: str | None, overwrite: bool):
    skip_clause = (
        ""
        if overwrite
        else """
          AND NOT EXISTS (
            SELECT 1 FROM transcript_segment_plus tsp
            WHERE tsp.video_id = v.id AND tsp.source = ?
          )
        """
    )
    params = [creator_id, video_id, video_id, SOURCE] if not overwrite else [creator_id, video_id, video_id]
    with session() as conn:
        return conn.execute(
            f"""
            SELECT v.id, ta.text AS qwen_text
            FROM video v
            JOIN transcript_alt ta
              ON ta.video_id = v.id
             AND ta.provider = 'dashscope'
             AND ta.model = 'qwen3-asr-flash'
            WHERE v.creator_id = ?
              AND (? IS NULL OR v.id = ?)
              AND EXISTS (SELECT 1 FROM transcript_segment ts WHERE ts.video_id = v.id)
              {skip_clause}
            ORDER BY CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC, v.created_at DESC
            """,
            params,
        ).fetchall()


def _align_one_video(
    video_id: str,
    *,
    qwen_text: str,
    overwrite: bool,
    max_chars_per_segment: int,
) -> int | None:
    qwen_text = _clean_qwen_text(qwen_text)
    if not qwen_text:
        return None
    with session() as conn:
        tiny_rows = conn.execute(
            """
            SELECT video_id, segment_index, start_ms, end_ms, text
            FROM transcript_segment
            WHERE video_id = ?
            ORDER BY segment_index
            """,
            (video_id,),
        ).fetchall()
    if not tiny_rows:
        return None

    corrected = _align_segments(tiny_rows, qwen_text, max_chars_per_segment=max_chars_per_segment)
    if not corrected:
        return None
    needs_review = sum(1 for row in corrected if row[-1] == "needs_review")

    with session() as conn:
        if overwrite:
            conn.execute("DELETE FROM transcript_segment_plus WHERE video_id = ? AND source = ?", (video_id, SOURCE))
        conn.executemany(
            """
            INSERT OR REPLACE INTO transcript_segment_plus
              (video_id, segment_index, start_ms, end_ms, text, source, alignment_score, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            corrected,
        )
        asset = conn.execute(
            "SELECT path FROM asset WHERE video_id = ? AND kind = 'video' ORDER BY id DESC LIMIT 1",
            (video_id,),
        ).fetchone()
    if asset and asset["path"]:
        video_path = Path(asset["path"]).expanduser()
        if not video_path.is_absolute():
            video_path = (Path.cwd() / video_path).resolve()
        subtitle_rows = [
            (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7])
            for row in corrected
        ]
        write_srt(video_path.with_name(video_path.stem + ".tiny_plus.srt"), subtitle_rows)
        write_vtt(video_path.with_name(video_path.stem + ".tiny_plus.vtt"), subtitle_rows)
    return needs_review


def _align_segments(tiny_rows, qwen_text: str, *, max_chars_per_segment: int):
    qwen_norm, qwen_norm_to_raw = _normalize_with_map(qwen_text)
    tiny_norm_parts = []
    tiny_ranges = []
    cursor = 0
    for tiny in tiny_rows:
        tiny_norm, _tiny_map = _normalize_with_map(tiny["text"] or "")
        start = cursor
        tiny_norm_parts.append(tiny_norm)
        cursor += len(tiny_norm)
        tiny_ranges.append((start, cursor))
    tiny_norm_all = "".join(tiny_norm_parts)
    tiny_to_qwen = _build_alignment_map(tiny_norm_all, qwen_norm)
    output = []
    last_qwen_end = 0
    for tiny, (tiny_start, tiny_end) in zip(tiny_rows, tiny_ranges):
        tiny_text = normalize_text(tiny["text"] or "")
        tiny_norm = _normalize(tiny_text)
        if not tiny_norm:
            corrected_text = tiny_text
            score = 0.0
        else:
            qwen_start, qwen_end = _qwen_range_for_tiny_range(tiny_to_qwen, tiny_start, tiny_end, last_qwen_end)
            qwen_start = max(qwen_start, last_qwen_end)
            qwen_end = max(qwen_end, qwen_start)
            raw_start = _raw_index_for_norm(qwen_norm_to_raw, qwen_start, len(qwen_text))
            raw_end = _raw_index_for_norm(qwen_norm_to_raw, qwen_end, len(qwen_text), end=True)
            corrected_text = _trim_corrected_text(qwen_text[raw_start:raw_end], max_chars=max_chars_per_segment)
            score = SequenceMatcher(None, tiny_norm, _normalize(corrected_text)).ratio() if corrected_text else 0.0
            last_qwen_end = max(last_qwen_end, qwen_end)
            if not corrected_text:
                corrected_text = tiny_text
        status = "needs_review" if score < LOW_SCORE_THRESHOLD else "ok"
        output.append(
            (
                tiny["video_id"] if "video_id" in tiny.keys() else "",
                tiny["segment_index"],
                tiny["start_ms"],
                tiny["end_ms"],
                corrected_text,
                SOURCE,
                round(float(score), 4),
                status,
            )
        )
    return output


def _clean_qwen_text(text: str) -> str:
    text = normalize_text(text or "")
    text = re.sub(r"【Qwen ASR 未生成[^】]*】", "", text)
    return re.sub(r"\s+", "", text)


def _normalize(text: str) -> str:
    text = normalize_text(text or "").lower()
    text = re.sub(r"【[^】]+】", "", text)
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text)
    return text


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    normalized_chars = []
    raw_indexes = []
    for index, char in enumerate(normalize_text(text or "").lower()):
        if re.match(r"[\w\u4e00-\u9fff]", char):
            normalized_chars.append(char)
            raw_indexes.append(index)
    return "".join(normalized_chars), raw_indexes


def _build_alignment_map(source: str, target: str) -> list[int | None]:
    mapping: list[int | None] = [None] * len(source)
    matcher = SequenceMatcher(None, source, target, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if i1 == i2:
            continue
        if tag == "equal":
            for offset in range(i2 - i1):
                mapping[i1 + offset] = j1 + offset
        else:
            source_len = i2 - i1
            target_len = max(j2 - j1, 1)
            for offset in range(source_len):
                mapping[i1 + offset] = min(j2, j1 + int(offset * target_len / max(source_len, 1)))
    return mapping


def _qwen_range_for_tiny_range(
    mapping: list[int | None],
    tiny_start: int,
    tiny_end: int,
    fallback_start: int,
) -> tuple[int, int]:
    values = [value for value in mapping[tiny_start:tiny_end] if value is not None]
    if not values:
        return fallback_start, fallback_start
    start = min(values)
    end = max(values) + 1
    return start, end


def _raw_index_for_norm(norm_to_raw: list[int], norm_index: int, raw_len: int, *, end: bool = False) -> int:
    if not norm_to_raw:
        return 0
    if norm_index <= 0:
        return 0
    if norm_index >= len(norm_to_raw):
        return raw_len
    raw_index = norm_to_raw[norm_index]
    return min(raw_len, raw_index + (1 if end else 0))


def _trim_corrected_text(text: str, *, max_chars: int) -> str:
    text = re.sub(r"\s+", "", text or "")
    text = text.strip("，,。！？!?；;：:、")
    for index in range(len(text) - 1, -1, -1):
        if text[index] in "。！？!?；;，," and len(text) - index - 1 <= 2:
            text = text[: index + 1]
            break
    if len(text) <= max_chars:
        return text
    cut = max_chars
    for mark in "，,。！？!?；;":
        pos = text.rfind(mark, 0, max_chars + 1)
        if pos >= max(8, max_chars // 2):
            cut = pos + 1
            break
    return text[:cut].strip("，,。！？!?；;：:、")
