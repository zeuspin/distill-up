from pathlib import Path

from distill_up.subtitles import write_srt, write_vtt


def test_write_subtitles(tmp_path: Path) -> None:
    segments = [("v1", 0, 1234, 3456, "hello", "test", None, "ok")]
    srt = tmp_path / "a.srt"
    vtt = tmp_path / "a.vtt"
    write_srt(srt, segments)
    write_vtt(vtt, segments)
    assert "00:00:01,234 --> 00:00:03,456" in srt.read_text()
    assert "WEBVTT" in vtt.read_text()
    assert "00:00:01.234 --> 00:00:03.456" in vtt.read_text()
