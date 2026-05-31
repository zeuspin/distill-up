from pathlib import Path

from distill_up.db import add_asset, init_db, session, upsert_creator, upsert_video
from distill_up.indexer import index_creator, search_creator


def test_index_and_search(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DISTILL_UP_HOME", str(tmp_path))
    db_path = tmp_path / "distill-up.sqlite3"
    init_db(db_path)
    with session(db_path) as conn:
        upsert_creator(conn, creator_id="c1", platform="douyin", homepage_url="https://example.test/u")
        upsert_video(conn, video_id="v1", creator_id="c1", platform="douyin", title="t")
        add_asset(conn, video_id="v1", kind="video", path=tmp_path / "v1.mp4")
        conn.execute(
            """
            INSERT INTO transcript_segment (video_id, segment_index, start_ms, end_ms, text, model)
            VALUES ('v1', 0, 1000, 2000, '清华爸爸讲教育方法', 'test')
            """
        )
    assert index_creator("c1") == 1
    rows = search_creator("c1", "清华")
    assert rows
    assert rows[0]["start_ms"] == 1000
