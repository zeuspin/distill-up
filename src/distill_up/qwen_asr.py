from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx

from .config import ensure_paths
from .db import init_db, session
from .transcribe import normalize_text


DEFAULT_MODEL = "qwen3-asr-flash"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MAX_SYNC_AUDIO_BYTES = 10 * 1024 * 1024
EMPTY_AUDIO_MARKER = "【Qwen ASR 未生成：音频为空或无可识别人声】"
TRANSCODE_ERROR_MARKER = "【Qwen ASR 未生成：音频转码或切片失败】"
QWEN_ERROR_MARKER = "【Qwen ASR 未生成：Qwen API 调用失败】"


class EmptyAudioError(RuntimeError):
    pass


class AudioChunkError(RuntimeError):
    pass


@dataclass(frozen=True)
class QwenAsrResult:
    video_id: str
    title: str
    audio_path: Path
    text: str


def transcribe_with_qwen(
    creator_id: str,
    *,
    limit: int = 3,
    video_id: str | None = None,
    model: str = DEFAULT_MODEL,
    max_audio_mb: int = 10,
    chunk_seconds: int = 45,
    overlap_seconds: int = 0,
    overwrite: bool = False,
) -> tuple[list[QwenAsrResult], Path]:
    paths = ensure_paths()
    init_db(paths.db_path)
    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("QWEN_API_KEY")
    if not api_key:
        raise RuntimeError("Missing DASHSCOPE_API_KEY or QWEN_API_KEY in .env")

    max_bytes = max_audio_mb * 1024 * 1024
    rows = _select_audio_rows(creator_id, video_id=video_id, limit=limit, model=model, overwrite=overwrite)
    client = httpx.Client(timeout=httpx.Timeout(180.0, connect=20.0))
    results: list[QwenAsrResult] = []
    try:
        for row in rows:
            audio_path = _resolve_path(row["audio_path"])
            if not audio_path.exists():
                continue
            if chunk_seconds <= 0 and audio_path.stat().st_size > min(max_bytes, MAX_SYNC_AUDIO_BYTES):
                continue
            try:
                text, raw = _transcribe_audio_file(
                    client,
                    api_key=api_key,
                    audio_path=audio_path,
                    model=model,
                    creator_id=creator_id,
                    video_id=row["id"],
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                )
            except AudioChunkError as exc:
                text = TRANSCODE_ERROR_MARKER
                raw = {"skipped": "audio_chunk_error", "detail": str(exc), "path": str(audio_path)}
            except RuntimeError as exc:
                text = QWEN_ERROR_MARKER
                raw = {"skipped": "qwen_api_error", "detail": str(exc), "path": str(audio_path)}
            text = normalize_text(text)
            if not _has_meaningful_text(text):
                text = EMPTY_AUDIO_MARKER
            _save_alt_transcript(
                video_id=row["id"],
                provider="dashscope",
                model=model,
                text=text,
                raw=raw,
                source_asset_path=audio_path,
            )
            _write_qwen_text_file(
                creator_id=creator_id,
                video_id=row["id"],
                title=row["title"] or row["id"],
                model=model,
                text=text,
            )
            results.append(
                QwenAsrResult(
                    video_id=row["id"],
                    title=row["title"] or row["id"],
                    audio_path=audio_path,
                    text=text,
                )
            )
    finally:
        client.close()

    output_path = export_qwen_compare(creator_id, model=model)
    return results, output_path


def export_qwen_text_files(creator_id: str, *, model: str = DEFAULT_MODEL) -> list[Path]:
    paths = ensure_paths()
    init_db(paths.db_path)
    with session(paths.db_path) as conn:
        rows = conn.execute(
            """
            SELECT v.id, v.title, ta.text
            FROM transcript_alt ta
            JOIN video v ON v.id = ta.video_id
            WHERE v.creator_id = ?
              AND ta.provider = 'dashscope'
              AND ta.model = ?
            ORDER BY ta.updated_at DESC
            """,
            (creator_id, model),
        ).fetchall()
    outputs = []
    for row in rows:
        outputs.append(
            _write_qwen_text_file(
                creator_id=creator_id,
                video_id=row["id"],
                title=row["title"] or row["id"],
                model=model,
                text=row["text"] or "",
            )
        )
    return outputs


def export_qwen_compare(creator_id: str, *, model: str = DEFAULT_MODEL) -> Path:
    paths = ensure_paths()
    export_dir = paths.export_dir / creator_id
    export_dir.mkdir(parents=True, exist_ok=True)
    export_qwen_text_files(creator_id, model=model)
    output_path = export_dir / f"qwen_asr_compare_{model}.md"
    with session(paths.db_path) as conn:
        rows = conn.execute(
            """
            SELECT
              v.id,
              v.title,
              ta.text AS qwen_text,
              ta.source_asset_path,
              (
                SELECT group_concat(ts.text, char(10))
                FROM transcript_segment ts
                WHERE ts.video_id = v.id
                ORDER BY ts.segment_index
              ) AS whisper_text
            FROM transcript_alt ta
            JOIN video v ON v.id = ta.video_id
            WHERE v.creator_id = ?
              AND ta.provider = 'dashscope'
              AND ta.model = ?
            ORDER BY ta.updated_at DESC
            """,
            (creator_id, model),
        ).fetchall()
    lines = [
        f"# Qwen ASR Compare: {creator_id}",
        "",
        f"- Provider: DashScope",
        f"- Model: `{model}`",
        f"- Items: {len(rows)}",
        "",
    ]
    for index, row in enumerate(rows, start=1):
        lines.extend(
            [
                f"## {index}. {row['title'] or row['id']}",
                "",
                f"- Video ID: `{row['id']}`",
                f"- Audio: `{row['source_asset_path'] or ''}`",
                "",
                "### Qwen",
                "",
                row["qwen_text"] or "",
                "",
                "### Whisper Current",
                "",
                row["whisper_text"] or "_No local transcript yet._",
                "",
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _write_qwen_text_file(*, creator_id: str, video_id: str, title: str, model: str, text: str) -> Path:
    paths = ensure_paths()
    output_dir = paths.export_dir / creator_id / "qwen_asr"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_id}.txt"
    lines = [
        f"Video ID: {video_id}",
        f"Title: {title}",
        "Provider: DashScope",
        f"Model: {model}",
        "",
        text.strip(),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _select_audio_rows(
    creator_id: str,
    *,
    video_id: str | None,
    limit: int,
    model: str,
    overwrite: bool,
) -> list[Any]:
    limit_clause = "" if limit == 0 else "LIMIT ?"
    params: list[Any] = [creator_id, video_id, video_id]
    if not overwrite:
        params.append(model)
    if limit != 0:
        params.append(limit)
    skip_clause = (
        ""
        if overwrite
        else """
          AND NOT EXISTS (
            SELECT 1 FROM transcript_alt ta
            WHERE ta.video_id = v.id
              AND ta.provider = 'dashscope'
              AND ta.model = ?
          )
        """
    )
    with session() as conn:
        return conn.execute(
            f"""
            SELECT v.id, v.title, MIN(a.path) AS audio_path
            FROM video v
            JOIN asset a ON a.video_id = v.id AND a.kind = 'audio'
            WHERE v.creator_id = ?
              AND (? IS NULL OR v.id = ?)
              {skip_clause}
            GROUP BY v.id
            ORDER BY v.created_at
            {limit_clause}
            """,
            params,
        ).fetchall()


def _call_qwen_asr(client: httpx.Client, *, api_key: str, audio_path: Path, model: str) -> dict[str, Any]:
    data_url = _audio_data_url(audio_path)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": data_url}},
                ],
            }
        ],
        "stream": False,
        "asr_options": {"language": "zh"},
    }
    url = f"{os.environ.get('DASHSCOPE_BASE_URL', DEFAULT_BASE_URL).rstrip('/')}/chat/completions"
    last_detail = ""
    for attempt in range(1, 4):
        try:
            response = client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, httpx.TimeoutException) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            detail = exc.response.text[:1200] if isinstance(exc, httpx.HTTPStatusError) else str(exc)
            last_detail = f"HTTP {status}: {detail}" if status else detail
            if status and status < 500 and status != 429:
                break
            if attempt < 3:
                time.sleep(2 * attempt)
                continue
            break
    if "audio is empty" in last_detail.lower():
        raise EmptyAudioError(last_detail)
    raise RuntimeError(f"Qwen ASR request failed: {last_detail}")


def _transcribe_audio_file(
    client: httpx.Client,
    *,
    api_key: str,
    audio_path: Path,
    model: str,
    creator_id: str,
    video_id: str,
    chunk_seconds: int,
    overlap_seconds: int,
) -> tuple[str, dict[str, Any]]:
    chunks = _audio_chunks(
        audio_path,
        creator_id=creator_id,
        video_id=video_id,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    if len(chunks) == 1:
        try:
            raw = _call_qwen_asr(client, api_key=api_key, audio_path=chunks[0], model=model)
        except EmptyAudioError as exc:
            return EMPTY_AUDIO_MARKER, {"skipped": "empty_audio", "detail": str(exc), "path": str(chunks[0])}
        return _extract_text(raw), raw

    texts = []
    raws = []
    for index, chunk_path in enumerate(chunks):
        try:
            raw = _call_qwen_asr(client, api_key=api_key, audio_path=chunk_path, model=model)
        except EmptyAudioError as exc:
            raws.append({"index": index, "path": str(chunk_path), "skipped": "empty_audio", "detail": str(exc)})
            continue
        text = _extract_text(raw)
        if text:
            texts.append(text)
        raws.append({"index": index, "path": str(chunk_path), "response": raw})
    merged_text = _merge_chunk_texts(texts) if overlap_seconds > 0 else "\n".join(texts)
    return (merged_text if merged_text else EMPTY_AUDIO_MARKER), {"chunks": raws, "overlap_seconds": overlap_seconds}


def _audio_chunks(
    audio_path: Path,
    *,
    creator_id: str,
    video_id: str,
    chunk_seconds: int,
    overlap_seconds: int = 0,
) -> list[Path]:
    if chunk_seconds <= 0:
        return [audio_path]
    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        return [audio_path]

    paths = ensure_paths()
    overlap_seconds = max(0, min(overlap_seconds, max(chunk_seconds - 1, 0)))
    chunk_name = f"{chunk_seconds}s_overlap{overlap_seconds}s_mp3_16k" if overlap_seconds else f"{chunk_seconds}s_mp3_16k"
    chunk_dir = paths.home / "tmp" / "qwen_asr_chunks" / creator_id / video_id / chunk_name
    chunk_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(chunk_dir.glob("chunk_*.mp3"))
    if existing:
        return existing
    if overlap_seconds > 0:
        return _audio_chunks_with_overlap(
            ffmpeg,
            audio_path,
            chunk_dir=chunk_dir,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
        )
    pattern = chunk_dir / "chunk_%03d.mp3"
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-f",
            "segment",
            "-segment_time",
            str(chunk_seconds),
            "-c:a",
            "libmp3lame",
            str(pattern),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AudioChunkError(result.stderr.strip() or f"ffmpeg exited with {result.returncode}")
    chunks = sorted(chunk_dir.glob("chunk_*.mp3"))
    chunks = [chunk for chunk in chunks if chunk.exists() and chunk.stat().st_size > 0]
    return chunks or [audio_path]


def _audio_chunks_with_overlap(
    ffmpeg: str,
    audio_path: Path,
    *,
    chunk_dir: Path,
    chunk_seconds: int,
    overlap_seconds: int,
) -> list[Path]:
    duration = _audio_duration_seconds(audio_path)
    if not duration:
        raise AudioChunkError("Could not determine audio duration for overlapped chunks")
    step = max(1, chunk_seconds - overlap_seconds)
    chunks: list[Path] = []
    start = 0.0
    index = 0
    while start < duration:
        output = chunk_dir / f"chunk_{index:03d}.mp3"
        actual_duration = min(chunk_seconds, max(duration - start, 0.1))
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{actual_duration:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                "-c:a",
                "libmp3lame",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AudioChunkError(result.stderr.strip() or f"ffmpeg exited with {result.returncode}")
        if output.exists() and output.stat().st_size > 0:
            chunks.append(output)
        index += 1
        start += step
    return chunks or [audio_path]


def _audio_duration_seconds(audio_path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        try:
            return float(result.stdout.strip())
        except ValueError:
            pass
    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        return None
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(audio_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr or "")
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _merge_chunk_texts(texts: list[str]) -> str:
    merged = ""
    for text in texts:
        text = re.sub(r"\s+", "", text or "")
        if not text:
            continue
        if not merged:
            merged = text
            continue
        merged = _merge_two_chunk_texts(merged, text)
    return merged


def _merge_two_chunk_texts(previous: str, current: str) -> str:
    previous = previous or ""
    current = current or ""
    if not previous:
        return current
    if not current:
        return previous
    previous_tail_start = max(0, len(previous) - 360)
    current_head_end = min(len(current), 360)
    previous_tail = previous[previous_tail_start:]
    current_head = current[:current_head_end]
    previous_norm, previous_norm_to_raw = _merge_normalize_with_map(previous_tail)
    current_norm, _current_norm_to_raw = _merge_normalize_with_map(current_head)
    max_overlap = min(len(previous_norm), len(current_norm), 80)
    for overlap_len in range(max_overlap, 2, -1):
        prefix = current_norm[:overlap_len]
        start = previous_norm.rfind(prefix)
        if start >= 0:
            raw_start = previous_norm_to_raw[start]
            return previous[: previous_tail_start + raw_start] + current

    matcher = SequenceMatcher(None, previous_norm, current_norm, autojunk=False)
    best_start = None
    best_current_start = None
    best_size = 0
    for match in matcher.get_matching_blocks():
        if match.b <= 2 and match.size > best_size:
            best_start = match.a
            best_current_start = match.b
            best_size = match.size
    if best_start is not None and best_current_start is not None and best_size >= 5:
        raw_start = previous_norm_to_raw[best_start]
        if best_current_start == 1 and best_start > 0 and current_norm and previous_norm[best_start] != current_norm[0]:
            raw_start = previous_norm_to_raw[best_start - 1]
        return previous[: previous_tail_start + raw_start] + current
    return previous + current


def _merge_normalize(text: str) -> str:
    text = normalize_text(text or "").lower()
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text)
    return text


def _merge_normalize_with_map(text: str) -> tuple[str, list[int]]:
    chars = []
    indexes = []
    for index, char in enumerate(normalize_text(text or "").lower()):
        if re.match(r"[\w\u4e00-\u9fff]", char):
            chars.append(char)
            indexes.append(index)
    return "".join(chars), indexes


def _merge_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def _ffmpeg_exe() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _audio_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    suffix = path.suffix.lower()
    mime_type = "audio/mp4" if suffix in {".m4a", ".mp4"} else "audio/mpeg"
    return f"data:{mime_type};base64,{encoded}"


def _extract_text(raw: dict[str, Any]) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text") or item.get("transcript")
                if value:
                    parts.append(str(value))
            elif item:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return ""


def _has_meaningful_text(text: str) -> bool:
    return bool(re.search(r"[\w\u4e00-\u9fff]", text or ""))


def _save_alt_transcript(
    *,
    video_id: str,
    provider: str,
    model: str,
    text: str,
    raw: dict[str, Any],
    source_asset_path: Path,
) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT INTO transcript_alt
              (video_id, provider, model, text, raw_json, source_asset_path, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(video_id, provider, model) DO UPDATE SET
              text=excluded.text,
              raw_json=excluded.raw_json,
              source_asset_path=excluded.source_asset_path,
              updated_at=CURRENT_TIMESTAMP
            """,
            (video_id, provider, model, text, json.dumps(raw, ensure_ascii=False), str(source_asset_path)),
        )


def _resolve_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()
