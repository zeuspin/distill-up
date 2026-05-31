import json
from pathlib import Path

from distill_up.agent import build_agent
from distill_up.product import (
    extract_creator_quote_lines,
    extract_creator_quote_lines_deepseek,
    get_creator_quote_lines,
    get_creator_videos,
    get_creator_tags,
    get_init_status,
    get_jobs,
    get_plan_items,
    package_macos_universal,
    search_library_segments,
    tag_creator_videos,
    start_build_knowledge_job,
    _resolve_media_path,
)
from distill_up.webapp import _mime_type
from distill_up.db import add_asset, init_db, session, upsert_creator, upsert_video
from distill_up.agent import chat_agent
from distill_up.webapp import APP_HTML, get_conversation_messages, get_state


def seed_creator(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DISTILL_UP_HOME", str(tmp_path))
    init_db(tmp_path / "distill-up.sqlite3")
    with session(tmp_path / "distill-up.sqlite3") as conn:
        upsert_creator(conn, creator_id="c1", platform="douyin", homepage_url="https://example.test/u")
        upsert_video(conn, video_id="v1", creator_id="c1", platform="douyin", title="教育方法")
        add_asset(conn, video_id="v1", kind="video", path=tmp_path / "v1.mp4")
        conn.execute(
            """
            INSERT INTO transcript_segment (video_id, segment_index, start_ms, end_ms, text, model)
            VALUES
              ('v1', 0, 1000, 2000, '原始字幕讲学习方法', 'test'),
              ('v1', 1, 2000, 3000, '原始字幕讲反例', 'test')
            """
        )
        conn.execute(
            """
            INSERT INTO transcript_qwen_plus
              (video_id, item_index, paragraph_index, start_ms, end_ms, text)
            VALUES
              ('v1', 0, 0, 1000, 2200, '高质量口播稿认为教育要先建立反馈。')
            """
        )


def test_web_state_shows_creator_status(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    monkeypatch.setenv("DISTILL_UP_LLM_API_KEY", "test")
    monkeypatch.setattr(
        "distill_up.agent.chat",
        lambda *args, **kwargs: (
            json.dumps(
                {
                    "knowledge_map": "知识地图",
                    "viewpoint_system": "观点体系",
                    "argument_patterns": "论证结构",
                    "style_profile": "表达风格",
                    "topic_preferences": "选题偏好",
                    "safety_boundary": "安全边界",
                },
                ensure_ascii=False,
            ),
            object(),
        ),
    )
    build_agent("c1")
    state = get_state("c1")
    assert state["selected_creator_id"] == "c1"
    assert state["creators"][0]["platform"] == "douyin"
    assert state["creators"][0]["platform_name"] == "c1"
    assert state["status"]["videos"] == 1
    assert state["status"]["qwen_plus"] == 1
    assert state["status"]["chunks"] == 1
    assert state["status"]["cards"] == 1
    assert state["profile"]["knowledge_map"] == "知识地图"


def test_web_html_contains_operator_workflow() -> None:
    assert "UP 主工作台" in APP_HTML
    assert "内容资料库" in APP_HTML
    assert "Agent 生产台" in APP_HTML
    assert "完整构建：全部 chunk" in APP_HTML
    assert "全局字幕搜索" in APP_HTML
    assert "creatorSwitcher" in APP_HTML
    assert "library-workspace" in APP_HTML
    assert "生成视频标签" in APP_HTML
    assert "生成/更新金句库" in APP_HTML
    assert "DeepSeek 提炼金句" in APP_HTML
    assert "金句检索" in APP_HTML
    assert "/extract-quote-lines" in APP_HTML
    assert "/extract-quote-lines-deepseek" in APP_HTML
    assert "/tag-videos" in APP_HTML
    assert "/library-search" in APP_HTML
    assert "/api/creators/douyin-plan" in APP_HTML
    assert "/api/messages" in APP_HTML


def test_product_helpers_return_jobs_plan_and_videos(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    monkeypatch.setenv("DISTILL_UP_LLM_API_KEY", "test")
    monkeypatch.setattr("distill_up.product.build_agent", lambda *args, **kwargs: {"creator_id": "c1"})
    assert get_init_status()["checks"]["data_dir"]["ok"]
    handle = start_build_knowledge_job("c1", max_chunks=1)
    jobs = get_jobs("c1")
    assert jobs
    assert jobs[0]["id"] == handle.id
    video = get_creator_videos("c1")[0]
    assert video["qwen_plus_count"] == 1
    assert video["qwen_plus_segments"][0]["start_ms"] == 1000
    assert video["tiny_segments"][0]["text"] == "原始字幕讲学习方法"
    assert get_plan_items("c1") == []


def test_library_search_prefers_qwen_plus_timeline(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    rows = search_library_segments("c1", "反馈")
    assert len(rows) == 1
    assert rows[0]["video_id"] == "v1"
    assert rows[0]["transcript_source"] == "qwen_plus"
    assert rows[0]["start_ms"] == 1000


def test_video_tags_are_generated_from_transcript(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    result = tag_creator_videos("c1", force=True)
    tags = {row["tag"] for row in get_creator_tags("c1")}
    assert result["tagged_videos"] == 1
    assert "家庭教育" in tags
    assert "学习方法" in tags
    video = get_creator_videos("c1")[0]
    assert "家庭教育" in video["tags"]


def test_quote_lines_are_extracted_with_video_source(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    with session(tmp_path / "distill-up.sqlite3") as conn:
        conn.execute(
            """
            INSERT INTO transcript_qwen_plus
              (video_id, item_index, paragraph_index, start_ms, end_ms, text)
            VALUES
              ('v1', 1, 0, 2200, 4200, '真正的学习不是刷题，而是建立反馈。')
            """
        )
    tag_creator_videos("c1", force=True)
    result = extract_creator_quote_lines("c1", force=True)
    rows = get_creator_quote_lines("c1")
    assert result["quote_lines"] >= 1
    assert rows[0]["video_id"] == "v1"
    assert "不是刷题" in rows[0]["text"]


def test_deepseek_quote_lines_are_extracted_with_segment_source(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    monkeypatch.setenv("DISTILL_UP_LLM_API_KEY", "test")
    monkeypatch.setattr(
        "distill_up.product.chat",
        lambda *args, **kwargs: (
            json.dumps(
                {
                    "quotes": [
                        {
                            "text": "高质量口播稿认为教育要先建立反馈",
                            "segment_index": 0,
                            "score": 4.5,
                            "reason": "观点明确",
                            "tags": ["学习方法"],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            object(),
        ),
    )
    result = extract_creator_quote_lines_deepseek("c1", force=True)
    rows = get_creator_quote_lines("c1", source="deepseek")
    assert result["quote_lines"] == 1
    assert rows[0]["source"] == "deepseek"
    assert rows[0]["start_ms"] == 1000


def test_package_macos_universal_scaffold(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DISTILL_UP_HOME", str(tmp_path / "data"))
    output = package_macos_universal(tmp_path / "pkg")
    assert (output / "bin" / "distill-up").exists()
    assert (output / "START.command").exists()
    assert (output / "runtime" / "ffmpeg").exists()
    assert (output / "src" / "distill_up").exists()


def test_media_mime_type() -> None:
    assert _mime_type(Path("a.mp4")) == "video/mp4"
    assert _mime_type(Path("a.m4a")) == "audio/mp4"


def test_media_path_rebases_after_project_move(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DISTILL_UP_HOME", str(tmp_path / "data"))
    moved = tmp_path / "data" / "media" / "creator" / "video123" / "video123.mp4"
    moved.parent.mkdir(parents=True)
    moved.write_bytes(b"fake")
    old_path = Path("/Users/old/Documents/distill-up/data/media/creator/video123/video123.mp4")
    assert _resolve_media_path(old_path, video_id="video123") == moved.resolve()


def test_web_messages_returns_conversation_history(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    monkeypatch.setenv("DISTILL_UP_LLM_API_KEY", "test")
    monkeypatch.setattr(
        "distill_up.agent.chat",
        lambda *args, **kwargs: ("第一轮回答", object()),
    )
    build_agent("c1")
    answer = chat_agent("c1", "第一问", use_web=False)
    monkeypatch.setattr("distill_up.agent.chat", lambda *args, **kwargs: ("第二轮回答", object()))
    chat_agent("c1", "继续追问", conversation_id=answer.conversation_id, use_web=False)
    messages = get_conversation_messages(answer.conversation_id)
    assert [message["role"] for message in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[-1]["content"] == "第二轮回答"


def test_web_state_without_creators(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DISTILL_UP_HOME", str(tmp_path))
    state = get_state()
    assert state["creators"] == []
    assert state["selected_creator_id"] is None
    with session(tmp_path / "distill-up.sqlite3") as conn:
        assert conn.execute("SELECT count(*) FROM creator").fetchone()[0] == 0
