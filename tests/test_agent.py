import json
from pathlib import Path

from distill_up.agent import build_agent, chat_agent, create_content_project
from distill_up.db import add_asset, init_db, session, upsert_creator, upsert_video
from distill_up.indexer import hybrid_search_creator, index_creator
from distill_up.llm import load_llm_config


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
              ('v1', 0, 0, 1000, 2200, '高质量口播稿认为教育要先建立反馈。'),
              ('v1', 1, 0, 2200, 3000, '再通过反例说明不要只靠鸡血。')
            """
        )


def test_hybrid_index_prefers_qwen_plus(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    assert index_creator("c1") == 1
    rows = hybrid_search_creator("c1", "反馈", limit=3)
    assert rows
    assert rows[0]["transcript_source"] == "qwen_plus"
    assert "高质量口播稿" in rows[0]["text"]


def test_build_agent_writes_profile_and_cards(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "distill_up.agent.chat",
        lambda *args, **kwargs: (
            json.dumps(
                {
                    "knowledge_map": "教育反馈",
                    "viewpoint_system": "先反馈再激励",
                    "argument_patterns": "判断-反例-结论",
                    "style_profile": "口语清楚",
                    "topic_preferences": "教育",
                    "safety_boundary": "不冒充本人",
                },
                ensure_ascii=False,
            ),
            object(),
        ),
    )
    monkeypatch.setenv("DISTILL_UP_LLM_API_KEY", "test")
    summary = build_agent("c1")
    assert summary["knowledge_cards"] == 1
    with session(tmp_path / "distill-up.sqlite3") as conn:
        profile = conn.execute("SELECT * FROM creator_profile WHERE creator_id = 'c1'").fetchone()
        cards = conn.execute("SELECT count(*) FROM knowledge_card WHERE creator_id = 'c1'").fetchone()[0]
    assert profile["knowledge_map"] == "教育反馈"
    assert cards == 1


def test_chat_agent_persists_conversation_memory_and_project(tmp_path: Path, monkeypatch) -> None:
    seed_creator(tmp_path, monkeypatch)
    monkeypatch.setenv("DISTILL_UP_LLM_API_KEY", "test")
    monkeypatch.setattr(
        "distill_up.agent.chat",
        lambda *args, **kwargs: ("直接回答\n\n引用来源\n[本地-1] 教育方法 | 00:01-00:03 | chunk:1 | video_id:v1", object()),
    )
    build_agent("c1")
    answer = chat_agent("c1", "记住：我偏好批判性选题", use_web=False)
    project = create_content_project("c1", project_type="ideate", topic="家庭教育")
    assert answer.conversation_id
    assert answer.citations[0]["label"] == "本地-1"
    assert "直接回答" in project.content
    with session(tmp_path / "distill-up.sqlite3") as conn:
        message_count = conn.execute("SELECT count(*) FROM message").fetchone()[0]
        memory_count = conn.execute("SELECT count(*) FROM memory").fetchone()[0]
        project_count = conn.execute("SELECT count(*) FROM content_project").fetchone()[0]
        citation_count = conn.execute("SELECT count(*) FROM citation").fetchone()[0]
    assert message_count >= 4
    assert memory_count == 1
    assert project_count == 1
    assert citation_count >= 2


def test_deepseek_defaults_to_v4_models(monkeypatch) -> None:
    monkeypatch.delenv("DISTILL_UP_LLM_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    assert load_llm_config().model == "deepseek-v4-pro"
    assert load_llm_config(fast=True).model == "deepseek-v4-flash"
