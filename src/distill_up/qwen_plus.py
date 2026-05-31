from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .config import ensure_paths
from .db import init_db, session
from .qwen_asr import EMPTY_AUDIO_MARKER, QWEN_ERROR_MARKER, TRANSCODE_ERROR_MARKER
from .transcribe import normalize_text


SOURCE = "qwen+tiny"
LOW_SCORE_THRESHOLD = 0.22
QWEN_MARKERS = {EMPTY_AUDIO_MARKER, QWEN_ERROR_MARKER, TRANSCODE_ERROR_MARKER}
BOUNDARY_REPAIRS = (
    ("头。其所好", "投其所好"),
    ("头，其所好", "投其所好"),
    ("强。或", "强迫"),
    ("强，或", "强迫"),
    ("计。就是", "计算就是"),
)


@dataclass(frozen=True)
class QwenPlusSummary:
    processed: int
    skipped: int
    needs_review: int


def align_qwen_script(
    creator_id: str,
    *,
    video_id: str | None = None,
    overwrite: bool = False,
    max_paragraph_chars: int = 220,
    max_sentence_chars: int = 120,
    min_item_chars: int = 18,
) -> QwenPlusSummary:
    paths = ensure_paths()
    init_db(paths.db_path)
    rows = _select_videos(creator_id, video_id=video_id, overwrite=overwrite)
    processed = skipped = needs_review = 0
    for row in rows:
        result = _align_one_video(
            row["id"],
            qwen_text=row["qwen_text"] or "",
            overwrite=overwrite,
            max_paragraph_chars=max_paragraph_chars,
            max_sentence_chars=max_sentence_chars,
            min_item_chars=min_item_chars,
        )
        if result is None:
            skipped += 1
            continue
        processed += 1
        needs_review += result
    return QwenPlusSummary(processed=processed, skipped=skipped, needs_review=needs_review)


def _select_videos(creator_id: str, *, video_id: str | None, overwrite: bool):
    skip_clause = (
        ""
        if overwrite
        else """
          AND NOT EXISTS (
            SELECT 1 FROM transcript_qwen_plus tqp
            WHERE tqp.video_id = v.id AND tqp.source = ?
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
    max_paragraph_chars: int,
    max_sentence_chars: int,
    min_item_chars: int,
) -> int | None:
    script_text = _clean_display_text(qwen_text)
    if not script_text:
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

    script_items = _split_script(script_text, max_sentence_chars=max_sentence_chars, min_item_chars=min_item_chars)
    if not script_items:
        return None
    aligned = _align_script_items(
        tiny_rows,
        script_items,
        max_paragraph_chars=max_paragraph_chars,
    )
    if not aligned:
        return None
    needs_review = sum(1 for row in aligned if row[-1] == "needs_review")

    with session() as conn:
        if overwrite:
            conn.execute("DELETE FROM transcript_qwen_plus WHERE video_id = ? AND source = ?", (video_id, SOURCE))
        conn.executemany(
            """
            INSERT OR REPLACE INTO transcript_qwen_plus
              (video_id, item_index, paragraph_index, start_ms, end_ms, text, source, alignment_score, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            aligned,
        )
    return needs_review


def _clean_display_text(text: str) -> str:
    text = (text or "").strip()
    if not text or text in QWEN_MARKERS:
        return ""
    text = re.sub(r"【Qwen ASR 未生成[^】]*】", "", text)
    text = re.sub(r"\s+", "", text)
    return _repair_asr_boundaries(text)


def _repair_asr_boundaries(text: str) -> str:
    for wrong, corrected in BOUNDARY_REPAIRS:
        text = text.replace(wrong, corrected)
    text = re.sub(r"([\u4e00-\u9fff])。\1(?=[\u4e00-\u9fff])", r"\1", text)
    text = re.sub(r"([\u4e00-\u9fff])，\1(?=[\u4e00-\u9fff])", r"\1", text)
    return text


def _split_script(text: str, *, max_sentence_chars: int, min_item_chars: int) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start = 0
    for match in re.finditer(r"[^。！？!?；;]+[。！？!?；;]*", text):
        raw_start, raw_end = match.span()
        piece = match.group(0)
        if not piece:
            continue
        spans.extend(_split_long_piece(text, raw_start, raw_end, max_sentence_chars=max_sentence_chars))
        start = raw_end
    if start < len(text):
        spans.extend(_split_long_piece(text, start, len(text), max_sentence_chars=max_sentence_chars))
    return _merge_short_items([row for row in spans if row[2]], min_item_chars=min_item_chars, max_item_chars=max_sentence_chars)


def _split_long_piece(text: str, start: int, end: int, *, max_sentence_chars: int) -> list[tuple[int, int, str]]:
    if end - start <= max_sentence_chars:
        return [(start, end, text[start:end])]
    output = []
    cursor = start
    while cursor < end:
        limit = min(end, cursor + max_sentence_chars)
        cut = -1
        for mark in "，,、：:":
            pos = text.rfind(mark, cursor + 12, limit + 1)
            if pos > cut:
                cut = pos + 1
        if cut <= cursor:
            cut = limit
        output.append((cursor, cut, text[cursor:cut]))
        cursor = cut
    return output


def _merge_short_items(
    items: list[tuple[int, int, str]],
    *,
    min_item_chars: int,
    max_item_chars: int,
) -> list[tuple[int, int, str]]:
    output: list[tuple[int, int, str]] = []
    for start, end, text in items:
        if not text:
            continue
        if output and _should_merge_with_previous(text, output[-1][2], min_item_chars=min_item_chars, max_item_chars=max_item_chars):
            prev_start, _prev_end, prev_text = output[-1]
            output[-1] = (prev_start, end, prev_text + text)
        else:
            output.append((start, end, text))

    merged: list[tuple[int, int, str]] = []
    index = 0
    while index < len(output):
        start, end, text = output[index]
        if (
            len(_normalize(text)) < min_item_chars
            and index + 1 < len(output)
            and len(text) + len(output[index + 1][2]) <= max_item_chars
        ):
            next_start, next_end, next_text = output[index + 1]
            merged.append((start, next_end, text + next_text))
            index += 2
            continue
        merged.append((start, end, text))
        index += 1
    return merged


def _should_merge_with_previous(text: str, previous: str, *, min_item_chars: int, max_item_chars: int) -> bool:
    if len(previous) + len(text) > max_item_chars:
        return False
    normalized_len = len(_normalize(text))
    if normalized_len < min_item_chars:
        return True
    if previous.endswith(("，", ",", "、", "：", ":")):
        return True
    return bool(re.match(r"^[啊嗯呃那这所以但是因为而且然后如果就是你我他她它们的了吧呢嘛呀哦]", text))


def _align_script_items(tiny_rows, script_items: list[tuple[int, int, str]], *, max_paragraph_chars: int):
    qwen_text = "".join(item[2] for item in script_items)
    qwen_norm, qwen_norm_to_raw = _normalize_with_map(qwen_text)
    raw_to_norm = _raw_to_norm_map(qwen_norm_to_raw, len(qwen_text))
    tiny_norm_parts = []
    tiny_norm_to_segment = []
    for index, tiny in enumerate(tiny_rows):
        tiny_norm, _ = _normalize_with_map(tiny["text"] or "")
        tiny_norm_parts.append(tiny_norm)
        tiny_norm_to_segment.extend([index] * len(tiny_norm))
    tiny_norm_all = "".join(tiny_norm_parts)
    qwen_to_tiny = _build_alignment_map(qwen_norm, tiny_norm_all)

    output = []
    joined_cursor = 0
    paragraph_index = 0
    paragraph_chars = 0
    last_end_ms = int(tiny_rows[0]["start_ms"]) if tiny_rows else 0
    for item_index, (_raw_start, _raw_end, text) in enumerate(script_items):
        raw_start = joined_cursor
        raw_end = joined_cursor + len(text)
        joined_cursor = raw_end
        norm_start = _nearest_norm_index(raw_to_norm, raw_start, forward=True)
        norm_end = _nearest_norm_index(raw_to_norm, raw_end - 1, forward=False) + 1
        tiny_positions = [value for value in qwen_to_tiny[norm_start:norm_end] if value is not None]
        tiny_indexes = [
            tiny_norm_to_segment[pos]
            for pos in tiny_positions
            if 0 <= pos < len(tiny_norm_to_segment)
        ]
        mapped_count = len(tiny_indexes)
        if tiny_indexes:
            first = min(tiny_indexes)
            last = max(tiny_indexes)
            start_ms = int(tiny_rows[first]["start_ms"])
            end_ms = int(tiny_rows[last]["end_ms"])
            tiny_slice = "".join(tiny_norm_parts[first : last + 1])
            score = SequenceMatcher(None, _normalize(text), tiny_slice).ratio() if tiny_slice else 0.0
            last_end_ms = max(end_ms, last_end_ms)
        else:
            start_ms = last_end_ms
            end_ms = last_end_ms
            score = 0.0
        if paragraph_chars and paragraph_chars + len(text) > max_paragraph_chars:
            paragraph_index += 1
            paragraph_chars = 0
        paragraph_chars += len(text)
        normalized_len = len(_normalize(text))
        if end_ms <= start_ms or mapped_count == 0:
            status = "needs_review"
        elif score < LOW_SCORE_THRESHOLD and normalized_len < 12:
            status = "needs_review"
        elif score < LOW_SCORE_THRESHOLD:
            status = "low_confidence"
        else:
            status = "ok"
        output.append(
            (
                tiny_rows[0]["video_id"],
                item_index,
                paragraph_index,
                start_ms,
                max(end_ms, start_ms + 500),
                text,
                SOURCE,
                round(float(score), 4),
                status,
            )
        )
    return output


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


def _raw_to_norm_map(norm_to_raw: list[int], raw_len: int) -> list[int | None]:
    mapping: list[int | None] = [None] * raw_len
    for norm_index, raw_index in enumerate(norm_to_raw):
        if 0 <= raw_index < raw_len:
            mapping[raw_index] = norm_index
    return mapping


def _nearest_norm_index(raw_to_norm: list[int | None], raw_index: int, *, forward: bool) -> int:
    if not raw_to_norm:
        return 0
    raw_index = min(max(raw_index, 0), len(raw_to_norm) - 1)
    if raw_to_norm[raw_index] is not None:
        return int(raw_to_norm[raw_index])
    step = 1 if forward else -1
    cursor = raw_index
    while 0 <= cursor < len(raw_to_norm):
        if raw_to_norm[cursor] is not None:
            return int(raw_to_norm[cursor])
        cursor += step
    cursor = raw_index
    while 0 <= cursor < len(raw_to_norm):
        if raw_to_norm[cursor] is not None:
            return int(raw_to_norm[cursor])
        cursor -= step
    return 0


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
                mapping[i1 + offset] = min(max(j1, 0), max(j2 - 1, 0)) if target_len <= 1 else min(
                    j2 - 1,
                    j1 + int(offset * target_len / max(source_len, 1)),
                )
    return mapping
