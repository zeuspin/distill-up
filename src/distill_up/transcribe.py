from __future__ import annotations

import subprocess
import shutil
from pathlib import Path

from .config import ensure_paths
from .db import init_db, session
from .subtitles import write_srt, write_vtt

_OPENCC = None


def transcribe_creator(
    creator_id: str,
    model_name: str = "medium",
    video_id: str | None = None,
    compute_type: str = "int8",
) -> int:
    paths = ensure_paths()
    init_db(paths.db_path)
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed. Run: uv pip install -e '.[transcribe]'") from exc

    model = WhisperModel(model_name, device="cpu", compute_type=compute_type)
    completed = 0
    with session(paths.db_path) as conn:
        videos = conn.execute(
            """
            SELECT
              v.id,
              video_asset.path AS video_path,
              audio_asset.path AS audio_path
            FROM video v
            JOIN asset video_asset ON video_asset.video_id = v.id AND video_asset.kind = 'video'
            LEFT JOIN asset audio_asset ON audio_asset.video_id = v.id AND audio_asset.kind = 'audio'
            WHERE v.creator_id = ?
              AND (? IS NULL OR v.id = ?)
              AND NOT EXISTS (SELECT 1 FROM transcript_segment ts WHERE ts.video_id = v.id)
            ORDER BY v.created_at
            """,
            (creator_id, video_id, video_id),
        ).fetchall()

    for row in videos:
        video_id = row["id"]
        video_path = Path(row["video_path"])
        media_path = Path(row["audio_path"]) if row["audio_path"] else _prepare_transcription_media(video_path)
        segments, _info = model.transcribe(str(media_path), vad_filter=True)
        segment_rows = []
        for index, seg in enumerate(segments):
            start_ms = int(seg.start * 1000)
            end_ms = int(seg.end * 1000)
            text = normalize_text(seg.text.strip())
            if text:
                segment_rows.append((video_id, index, start_ms, end_ms, text, f"{model_name}:{compute_type}", None, "ok"))

        with session(paths.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO transcript_segment
                  (video_id, segment_index, start_ms, end_ms, text, model, confidence, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                segment_rows,
            )
            conn.execute("UPDATE video SET status = 'transcribed', updated_at = CURRENT_TIMESTAMP WHERE id = ?", (video_id,))
        write_srt(video_path.with_suffix(".srt"), segment_rows)
        write_vtt(video_path.with_suffix(".vtt"), segment_rows)
        completed += 1
    return completed


def _prepare_transcription_media(video_path: Path) -> Path:
    audio_path = video_path.with_suffix(".wav")
    ffmpeg = _ffmpeg_exe()
    if ffmpeg:
        _extract_audio(video_path, audio_path, ffmpeg=ffmpeg)
        return audio_path
    return video_path


def _extract_audio(video_path: Path, audio_path: Path, *, ffmpeg: str = "ffmpeg") -> None:
    if audio_path.exists():
        return
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(audio_path),
        ],
        check=True,
    )


def _ffmpeg_exe() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        return candidate if candidate and Path(candidate).exists() else None
    except Exception:
        return None


def normalize_text(text: str) -> str:
    global _OPENCC
    if not text:
        return text
    if _OPENCC is None:
        try:
            from opencc import OpenCC

            _OPENCC = OpenCC("t2s")
        except Exception:
            _OPENCC = False
    if _OPENCC:
        return _OPENCC.convert(text)
    return text
