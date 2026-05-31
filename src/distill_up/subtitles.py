from __future__ import annotations

from pathlib import Path


SegmentRow = tuple[str, int, int, int, str, str, float | None, str]


def write_srt(path: Path, segments: list[SegmentRow]) -> None:
    lines: list[str] = []
    for number, row in enumerate(segments, start=1):
        _video_id, _idx, start_ms, end_ms, text, *_rest = row
        lines.extend([str(number), f"{_srt_time(start_ms)} --> {_srt_time(end_ms)}", text, ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_vtt(path: Path, segments: list[SegmentRow]) -> None:
    lines = ["WEBVTT", ""]
    for row in segments:
        _video_id, _idx, start_ms, end_ms, text, *_rest = row
        lines.extend([f"{_vtt_time(start_ms)} --> {_vtt_time(end_ms)}", text, ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _srt_time(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02},{milli:03}"


def _vtt_time(ms: int) -> str:
    return _srt_time(ms).replace(",", ".")
