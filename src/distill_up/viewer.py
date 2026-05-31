from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

from .config import ensure_paths
from .db import init_db, session


def export_viewer(creator_id: str) -> Path:
    paths = ensure_paths()
    init_db(paths.db_path)
    output_dir = paths.export_dir / creator_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "viewer.html"
    data = _load_viewer_data(creator_id)
    output.write_text(_render_html(data), encoding="utf-8")
    return output


def export_agent_web(creator_id: str) -> Path:
    paths = ensure_paths()
    init_db(paths.db_path)
    output_dir = paths.export_dir / creator_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "agent.html"
    data = _load_agent_web_data(creator_id)
    output.write_text(_render_agent_html(data), encoding="utf-8")
    return output


def _load_viewer_data(creator_id: str) -> dict:
    output_dir = ensure_paths().export_dir / creator_id
    with session() as conn:
        creator = conn.execute("SELECT * FROM creator WHERE id = ?", (creator_id,)).fetchone()
        if not creator:
            raise RuntimeError(f"Creator not found: {creator_id}")
        videos = conn.execute(
            """
            SELECT
              v.id,
              v.title,
              v.source_url,
              v.published_at,
              (
                SELECT a.path
                FROM asset a
                WHERE a.video_id = v.id AND a.kind = 'video'
                ORDER BY CASE WHEN substr(a.path, 1, 1) = '/' THEN 0 ELSE 1 END, a.id DESC
                LIMIT 1
              ) AS video_path,
              (
                SELECT a.path
                FROM asset a
                WHERE a.video_id = v.id AND a.kind = 'audio'
                ORDER BY CASE WHEN substr(a.path, 1, 1) = '/' THEN 0 ELSE 1 END, a.id DESC
                LIMIT 1
              ) AS audio_path,
              qwen.text AS qwen_text
            FROM video v
            LEFT JOIN transcript_alt qwen
              ON qwen.video_id = v.id
             AND qwen.provider = 'dashscope'
             AND qwen.model = 'qwen3-asr-flash'
            WHERE v.creator_id = ?
            ORDER BY CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC, v.created_at DESC
            """,
            (creator_id,),
        ).fetchall()
        payload = {"creator": dict(creator), "videos": []}
        for video in videos:
            segments = conn.execute(
                """
                SELECT id, segment_index, start_ms, end_ms, text
                FROM transcript_segment
                WHERE video_id = ?
                ORDER BY segment_index
                """,
                (video["id"],),
            ).fetchall()
            plus_segments = conn.execute(
                """
                SELECT id, segment_index, start_ms, end_ms, text, alignment_score, status
                FROM transcript_segment_plus
                WHERE video_id = ? AND source = 'tiny+qwen'
                ORDER BY segment_index
                """,
                (video["id"],),
            ).fetchall()
            qwen_plus_segments = conn.execute(
                """
                SELECT id, item_index, paragraph_index, start_ms, end_ms, text, alignment_score, status
                FROM transcript_qwen_plus
                WHERE video_id = ? AND source = 'qwen+tiny'
                ORDER BY item_index
                """,
                (video["id"],),
            ).fetchall()
            item = dict(video)
            if item.get("video_path"):
                item["video_path"] = str(Path(item["video_path"]).expanduser().resolve())
                item["video_url"] = _file_url(Path(item["video_path"]))
            else:
                item["video_url"] = ""
            if item.get("audio_path"):
                item["audio_path"] = str(Path(item["audio_path"]).expanduser().resolve())
                item["audio_url"] = _file_url(Path(item["audio_path"]))
            else:
                item["audio_url"] = ""
            qwen_path = output_dir / "qwen_asr" / f"{video['id']}.txt"
            if item.get("qwen_text"):
                item["qwen_text"] = str(item["qwen_text"])
                item["qwen_path"] = str(qwen_path.resolve())
                item["qwen_url"] = _file_url(qwen_path.resolve()) if qwen_path.exists() else ""
            else:
                item["qwen_text"] = ""
                item["qwen_path"] = ""
                item["qwen_url"] = ""
            item["segments"] = [dict(row) for row in segments]
            item["plus_segments"] = [dict(row) for row in plus_segments]
            item["qwen_plus_segments"] = [dict(row) for row in qwen_plus_segments]
            qwen_plus_path = output_dir / "qwen_plus" / f"{video['id']}.txt"
            if item["qwen_plus_segments"]:
                qwen_plus_path.parent.mkdir(parents=True, exist_ok=True)
                qwen_plus_path.write_text(_format_qwen_plus_text(item["qwen_plus_segments"]), encoding="utf-8")
                item["qwen_plus_path"] = str(qwen_plus_path.resolve())
                item["qwen_plus_url"] = _file_url(qwen_plus_path.resolve())
            else:
                item["qwen_plus_path"] = ""
                item["qwen_plus_url"] = ""
            payload["videos"].append(item)
        return payload


def _load_agent_web_data(creator_id: str) -> dict:
    with session() as conn:
        creator = conn.execute("SELECT * FROM creator WHERE id = ?", (creator_id,)).fetchone()
        if not creator:
            raise RuntimeError(f"Creator not found: {creator_id}")
        profile = conn.execute("SELECT * FROM creator_profile WHERE creator_id = ?", (creator_id,)).fetchone()
        cards = conn.execute(
            """
            SELECT id, title, card_type, summary, evidence, use_cases, citation_json, updated_at
            FROM knowledge_card
            WHERE creator_id = ?
            ORDER BY id DESC
            LIMIT 200
            """,
            (creator_id,),
        ).fetchall()
        projects = conn.execute(
            """
            SELECT id, project_type, topic, content, citation_json, created_at
            FROM content_project
            WHERE creator_id = ?
            ORDER BY id DESC
            LIMIT 50
            """,
            (creator_id,),
        ).fetchall()
        conversations = conn.execute(
            """
            SELECT c.id, c.title, c.summary, c.updated_at, count(m.id) AS message_count
            FROM conversation c
            LEFT JOIN message m ON m.conversation_id = c.id
            WHERE c.creator_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            LIMIT 50
            """,
            (creator_id,),
        ).fetchall()
        citations = conn.execute(
            """
            SELECT id, kind, label, title, url, video_id, chunk_id, start_ms, end_ms, created_at
            FROM citation
            WHERE creator_id = ?
            ORDER BY id DESC
            LIMIT 200
            """,
            (creator_id,),
        ).fetchall()
        counts = {
            "videos": conn.execute("SELECT count(*) FROM video WHERE creator_id = ?", (creator_id,)).fetchone()[0],
            "chunks": conn.execute(
                "SELECT count(*) FROM chunk c JOIN video v ON v.id = c.video_id WHERE v.creator_id = ?",
                (creator_id,),
            ).fetchone()[0],
            "cards": len(cards),
            "projects": len(projects),
            "conversations": len(conversations),
            "citations": len(citations),
        }
    return {
        "creator": dict(creator),
        "profile": dict(profile) if profile else {},
        "cards": [dict(row) for row in cards],
        "projects": [dict(row) for row in projects],
        "conversations": [dict(row) for row in conversations],
        "citations": [dict(row) for row in citations],
        "counts": counts,
    }


def _file_url(path: Path) -> str:
    return "file://" + quote(str(path), safe="/:")


def _format_qwen_plus_text(rows: list[dict]) -> str:
    paragraphs: list[str] = []
    current_index = None
    current_parts: list[str] = []
    for row in rows:
        paragraph_index = row.get("paragraph_index")
        if current_index is not None and paragraph_index != current_index:
            paragraphs.append("".join(current_parts))
            current_parts = []
        current_index = paragraph_index
        current_parts.append(str(row.get("text") or ""))
    if current_parts:
        paragraphs.append("".join(current_parts))
    return "\n\n".join(part for part in paragraphs if part).strip() + "\n"


def _render_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>distill-up viewer</title>
  <style>
    :root {{ color-scheme: light; --line: #d8dee9; --ink: #17202a; --muted: #64748b; --accent: #0f766e; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--ink); background: #f7f7f4; }}
    header {{ padding: 14px 18px; border-bottom: 1px solid var(--line); background: #ffffff; display: flex; gap: 12px; align-items: center; }}
    select, input, button {{ height: 34px; border: 1px solid var(--line); border-radius: 6px; background: #fff; padding: 0 10px; }}
    button.active-tab {{ background: #0f766e; border-color: #0f766e; color: #fff; }}
    main {{ display: grid; grid-template-columns: minmax(320px, 48vw) 1fr; height: calc(100vh - 63px); }}
    .player {{ padding: 16px; border-right: 1px solid var(--line); overflow: auto; }}
    video {{ width: 100%; max-height: 72vh; background: #111; border-radius: 6px; }}
    .meta {{ margin-top: 10px; color: var(--muted); font-size: 13px; overflow-wrap: anywhere; }}
    .transcript {{ overflow: auto; padding: 12px 14px 80px; }}
    .qwen {{ overflow: auto; padding: 18px 22px 80px; line-height: 1.75; }}
    .qwen h2 {{ margin: 0 0 10px; font-size: 18px; }}
    .qwen .path {{ color: var(--muted); font-size: 12px; overflow-wrap: anywhere; margin-bottom: 12px; }}
    .qwen pre {{ white-space: pre-wrap; font: inherit; margin: 0; }}
    .script-paragraph {{ margin: 0 0 16px; padding: 0 0 8px; border-bottom: 1px solid #e5e7eb; }}
    .script-paragraph:last-child {{ border-bottom: 0; }}
    .segment {{ width: 100%; text-align: left; display: grid; grid-template-columns: 72px 1fr; gap: 10px; border: 0; border-bottom: 1px solid #e5e7eb; background: transparent; height: auto; padding: 10px 8px; line-height: 1.55; cursor: pointer; }}
    .script-paragraph .segment {{ border-bottom: 0; padding: 7px 8px; }}
    .segment:hover {{ background: #edf7f4; }}
    .segment.active {{ background: #dff3ee; box-shadow: inset 3px 0 0 var(--accent); }}
    .segment.needs-review {{ background: #fff7ed; }}
    .segment.needs-review .time::after {{ content: " ?"; color: #c2410c; }}
    .time {{ color: var(--accent); font-variant-numeric: tabular-nums; font-size: 12px; padding-top: 3px; }}
    .text {{ white-space: pre-wrap; }}
    @media (max-width: 860px) {{
      main {{ grid-template-columns: 1fr; height: auto; }}
      .player {{ border-right: 0; border-bottom: 1px solid var(--line); position: sticky; top: 0; background: #f7f7f4; z-index: 2; }}
    }}
  </style>
</head>
<body>
  <header>
    <select id="videoSelect"></select>
    <input id="search" placeholder="搜索文本">
    <button id="tabPlus">tiny+ 时间轴</button>
    <button id="tabTiny">tiny 原始</button>
    <button id="tabQwenPlus" class="active-tab">Qwen+ 口播稿</button>
    <button id="tabQwen">Qwen 文本</button>
    <button id="copy">复制当前文本</button>
  </header>
  <main>
    <section class="player">
      <video id="video" controls></video>
      <audio id="audio"></audio>
      <div class="meta" id="meta"></div>
    </section>
    <section class="transcript" id="transcript"></section>
  </main>
  <script>
    const DATA = {payload};
    const videoEl = document.getElementById('video');
    const audioEl = document.getElementById('audio');
    const selectEl = document.getElementById('videoSelect');
    const transcriptEl = document.getElementById('transcript');
    const searchEl = document.getElementById('search');
    const metaEl = document.getElementById('meta');
    const copyEl = document.getElementById('copy');
    const tabPlusEl = document.getElementById('tabPlus');
    const tabTinyEl = document.getElementById('tabTiny');
    const tabQwenPlusEl = document.getElementById('tabQwenPlus');
    const tabQwenEl = document.getElementById('tabQwen');
    let currentVideo = null;
    let currentMode = 'qwenPlus';
    let syncing = false;

    function seconds(ms) {{ return Math.max(0, ms / 1000); }}
    function fmt(ms) {{
      const total = Math.floor(ms / 1000);
      const m = String(Math.floor(total / 60)).padStart(2, '0');
      const s = String(total % 60).padStart(2, '0');
      return `${{m}}:${{s}}`;
    }}
    function publishedTs(v) {{
      const n = Number(v.published_at || 0);
      return Number.isFinite(n) ? n : 0;
    }}
    function fmtDate(value) {{
      const n = Number(value || 0);
      if (!Number.isFinite(n) || n <= 0) return '未知时间';
      const ms = n > 1000000000000 ? n : n * 1000;
      const d = new Date(ms);
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, '0');
      const day = String(d.getDate()).padStart(2, '0');
      return `${{y}}-${{m}}-${{day}}`;
    }}
    function renderOptions() {{
      selectEl.innerHTML = '';
      DATA.videos.sort((a, b) => publishedTs(b) - publishedTs(a));
      DATA.videos.forEach((v, index) => {{
        const option = document.createElement('option');
        option.value = index;
        option.textContent = `${{fmtDate(v.published_at)}} | ${{v.title || v.id}}`;
        selectEl.appendChild(option);
      }});
    }}
    function renderVideo(index) {{
      currentVideo = DATA.videos[index];
      videoEl.src = currentVideo.video_url || '';
      audioEl.src = currentVideo.audio_url || '';
      metaEl.textContent = `${{fmtDate(currentVideo.published_at)}} | ${{currentVideo.title || currentVideo.id}} | ${{currentVideo.video_path || 'no local video path'}}`;
      renderPanel();
    }}
    function renderPanel() {{
      if (currentMode === 'qwenPlus' && !(currentVideo.qwen_plus_segments || []).length) currentMode = 'plus';
      if (currentMode === 'plus' && !(currentVideo.plus_segments || []).length) currentMode = 'tiny';
      tabPlusEl.classList.toggle('active-tab', currentMode === 'plus');
      tabTinyEl.classList.toggle('active-tab', currentMode === 'tiny');
      tabQwenPlusEl.classList.toggle('active-tab', currentMode === 'qwenPlus');
      tabQwenEl.classList.toggle('active-tab', currentMode === 'qwen');
      searchEl.placeholder = currentMode === 'qwen' ? '搜索 Qwen 文本' : '搜索时间轴字幕';
      if (currentMode === 'qwen') renderQwen();
      else if (currentMode === 'qwenPlus') renderQwenPlus();
      else renderTranscript();
    }}
    function renderTranscript() {{
      const q = searchEl.value.trim().toLowerCase();
      transcriptEl.innerHTML = '';
      transcriptEl.className = 'transcript';
      const sourceSegments = currentMode === 'plus' ? (currentVideo.plus_segments || []) : (currentVideo.segments || []);
      for (const seg of sourceSegments) {{
        if (q && !seg.text.toLowerCase().includes(q)) continue;
        const row = document.createElement('button');
        row.className = 'segment';
        if (seg.status === 'needs_review') row.classList.add('needs-review');
        row.dataset.start = seg.start_ms;
        row.dataset.end = seg.end_ms;
        row.innerHTML = `<span class="time">${{fmt(seg.start_ms)}}</span><span class="text"></span>`;
        row.querySelector('.text').textContent = seg.text;
        row.addEventListener('click', () => {{
          seekBoth(seconds(seg.start_ms));
          videoEl.play();
          if (audioEl.src) audioEl.play();
        }});
        transcriptEl.appendChild(row);
      }}
    }}
    function renderQwenPlus() {{
      const q = searchEl.value.trim().toLowerCase();
      transcriptEl.innerHTML = '';
      transcriptEl.className = 'transcript';
      const items = currentVideo.qwen_plus_segments || [];
      if (!items.length) {{
        const empty = document.createElement('div');
        empty.className = 'meta';
        empty.textContent = '当前视频还没有 Qwen+ 口播稿。';
        transcriptEl.appendChild(empty);
        return;
      }}
      const path = document.createElement('div');
      path.className = 'meta';
      path.textContent = currentVideo.qwen_plus_path || '';
      if (path.textContent) transcriptEl.appendChild(path);
      let currentParagraph = null;
      let block = null;
      for (const seg of items) {{
        if (q && !seg.text.toLowerCase().includes(q)) continue;
        if (seg.paragraph_index !== currentParagraph) {{
          currentParagraph = seg.paragraph_index;
          block = document.createElement('div');
          block.className = 'script-paragraph';
          transcriptEl.appendChild(block);
        }}
        const row = document.createElement('button');
        row.className = 'segment';
        if (seg.status === 'needs_review') row.classList.add('needs-review');
        row.dataset.start = seg.start_ms;
        row.dataset.end = seg.end_ms;
        row.innerHTML = `<span class="time">${{fmt(seg.start_ms)}}</span><span class="text"></span>`;
        row.querySelector('.text').textContent = seg.text;
        row.addEventListener('click', () => {{
          seekBoth(seconds(seg.start_ms));
          videoEl.play();
          if (audioEl.src) audioEl.play();
        }});
        block.appendChild(row);
      }}
    }}
    function renderQwen() {{
      const q = searchEl.value.trim().toLowerCase();
      const text = currentVideo.qwen_text || '';
      transcriptEl.innerHTML = '';
      transcriptEl.className = 'qwen';
      const title = document.createElement('h2');
      title.textContent = 'Qwen 识别文本';
      const path = document.createElement('div');
      path.className = 'path';
      path.textContent = currentVideo.qwen_path || '当前视频还没有 Qwen 文本文件';
      const pre = document.createElement('pre');
      pre.textContent = q && !text.toLowerCase().includes(q) ? '' : (text || '当前视频还没有 Qwen 识别文本。');
      transcriptEl.appendChild(title);
      transcriptEl.appendChild(path);
      transcriptEl.appendChild(pre);
    }}
    function highlight() {{
      const now = videoEl.currentTime * 1000;
      let active = null;
      let activeDistance = Number.POSITIVE_INFINITY;
      const rows = [...transcriptEl.querySelectorAll('.segment')];
      for (const row of rows) {{
        const start = Number(row.dataset.start);
        const end = Number(row.dataset.end);
        row.classList.remove('active');
        if (now >= start && now < end) {{
          const distance = Math.abs(now - start);
          if (distance < activeDistance) {{
            activeDistance = distance;
            active = row;
          }}
        }}
      }}
      if (active) {{
        active.classList.add('active');
        active.scrollIntoView({{ block: 'nearest' }});
      }}
    }}
    copyEl.addEventListener('click', async () => {{
      const text = currentMode === 'qwen'
        ? (currentVideo.qwen_text || '')
        : currentMode === 'qwenPlus'
          ? copyQwenPlusText()
          : [...transcriptEl.querySelectorAll('.text')].map(n => n.textContent).join('\\n');
      await navigator.clipboard.writeText(text);
    }});
    function copyQwenPlusText() {{
      const paragraphs = [];
      for (const block of transcriptEl.querySelectorAll('.script-paragraph')) {{
        const text = [...block.querySelectorAll('.text')].map(n => n.textContent).join('');
        if (text) paragraphs.push(text);
      }}
      return paragraphs.join('\\n\\n');
    }}
    selectEl.addEventListener('change', () => renderVideo(Number(selectEl.value)));
    searchEl.addEventListener('input', renderPanel);
    tabPlusEl.addEventListener('click', () => {{ currentMode = 'plus'; renderPanel(); }});
    tabTinyEl.addEventListener('click', () => {{ currentMode = 'tiny'; renderPanel(); }});
    tabQwenPlusEl.addEventListener('click', () => {{ currentMode = 'qwenPlus'; renderPanel(); }});
    tabQwenEl.addEventListener('click', () => {{ currentMode = 'qwen'; renderPanel(); }});
    videoEl.addEventListener('timeupdate', highlight);
    function seekBoth(time) {{
      syncing = true;
      videoEl.currentTime = time;
      if (audioEl.src) audioEl.currentTime = time;
      window.setTimeout(() => {{ syncing = false; }}, 120);
    }}
    videoEl.addEventListener('play', () => {{
      if (audioEl.src) {{
        audioEl.currentTime = videoEl.currentTime;
        audioEl.play();
      }}
    }});
    videoEl.addEventListener('pause', () => {{
      if (audioEl.src) audioEl.pause();
    }});
    videoEl.addEventListener('seeking', () => {{
      if (!syncing && audioEl.src) audioEl.currentTime = videoEl.currentTime;
    }});
    videoEl.addEventListener('ratechange', () => {{
      if (audioEl.src) audioEl.playbackRate = videoEl.playbackRate;
    }});
    videoEl.addEventListener('volumechange', () => {{
      if (audioEl.src) {{
        audioEl.volume = videoEl.volume;
        audioEl.muted = videoEl.muted;
      }}
    }});
    audioEl.addEventListener('timeupdate', () => {{
      if (!audioEl.src || videoEl.paused) return;
      if (Math.abs(audioEl.currentTime - videoEl.currentTime) > 0.35) {{
        audioEl.currentTime = videoEl.currentTime;
      }}
    }});
    renderOptions();
    if (DATA.videos.length) renderVideo(0);
  </script>
</body>
</html>
"""


def _render_agent_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>distill-up agent</title>
  <style>
    :root {{ --ink: #17202a; --muted: #64748b; --line: #d8dee9; --accent: #0f766e; --bg: #f7f7f4; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--ink); background: var(--bg); }}
    header {{ position: sticky; top: 0; z-index: 2; display: flex; gap: 10px; align-items: center; padding: 14px 18px; border-bottom: 1px solid var(--line); background: #fff; }}
    header strong {{ margin-right: auto; }}
    button, input {{ height: 34px; border: 1px solid var(--line); border-radius: 6px; background: #fff; padding: 0 10px; }}
    button.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 18px; }}
    .stats {{ display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr)); gap: 10px; margin-bottom: 16px; }}
    .stat, .item {{ background: #fff; border: 1px solid var(--line); border-radius: 6px; padding: 12px; }}
    .stat b {{ display: block; font-size: 22px; }}
    .muted {{ color: var(--muted); font-size: 13px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
    h2 {{ font-size: 18px; margin: 20px 0 10px; }}
    h3 {{ font-size: 15px; margin: 0 0 8px; }}
    pre {{ white-space: pre-wrap; font: inherit; margin: 8px 0 0; line-height: 1.6; }}
    .hidden {{ display: none; }}
    .tag {{ display: inline-block; color: var(--accent); font-size: 12px; margin-bottom: 6px; }}
    @media (max-width: 760px) {{ header {{ flex-wrap: wrap; }} .stats {{ grid-template-columns: repeat(2, 1fr); }} }}
  </style>
</head>
<body>
  <header>
    <strong id="creatorTitle"></strong>
    <input id="search" placeholder="搜索知识卡片/项目">
    <button data-tab="profile" class="active">档案</button>
    <button data-tab="cards">知识卡片</button>
    <button data-tab="citations">引用检索</button>
    <button data-tab="projects">内容项目</button>
    <button data-tab="conversations">会话</button>
  </header>
  <main>
    <section class="stats" id="stats"></section>
    <section id="profile"></section>
    <section id="cards" class="hidden"></section>
    <section id="citations" class="hidden"></section>
    <section id="projects" class="hidden"></section>
    <section id="conversations" class="hidden"></section>
  </main>
  <script>
    const DATA = {payload};
    const tabs = ['profile', 'cards', 'citations', 'projects', 'conversations'];
    const search = document.getElementById('search');
    document.getElementById('creatorTitle').textContent = DATA.creator.display_name || DATA.creator.handle || DATA.creator.id;
    document.getElementById('stats').innerHTML = Object.entries(DATA.counts).map(([k, v]) =>
      `<div class="stat"><span class="muted">${{k}}</span><b>${{v}}</b></div>`
    ).join('');
    function text(value) {{ return String(value || '').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}
    function renderProfile() {{
      const p = DATA.profile || {{}};
      document.getElementById('profile').innerHTML = `
        <h2>创作者档案</h2>
        <div class="grid">
          ${{['knowledge_map','viewpoint_system','argument_patterns','style_profile','topic_preferences','safety_boundary','agent_prompt'].map(key =>
            `<article class="item"><span class="tag">${{key}}</span><pre>${{text(p[key] || '尚未构建。运行 distill-up build-agent --creator ' + DATA.creator.id)}}</pre></article>`
          ).join('')}}
        </div>`;
    }}
    function renderCards() {{
      const q = search.value.trim().toLowerCase();
      const cards = DATA.cards.filter(c => !q || `${{c.title}} ${{c.summary}} ${{c.evidence}}`.toLowerCase().includes(q));
      document.getElementById('cards').innerHTML = '<h2>知识卡片</h2><div class="grid">' + cards.map(c =>
        `<article class="item"><span class="tag">${{text(c.card_type)}} #${{c.id}}</span><h3>${{text(c.title)}}</h3><p>${{text(c.summary)}}</p><pre>${{text(c.use_cases)}}</pre></article>`
      ).join('') + '</div>';
    }}
    function renderProjects() {{
      const q = search.value.trim().toLowerCase();
      const rows = DATA.projects.filter(p => !q || `${{p.topic}} ${{p.content}}`.toLowerCase().includes(q));
      document.getElementById('projects').innerHTML = '<h2>内容项目</h2>' + rows.map(p =>
        `<article class="item"><span class="tag">${{text(p.project_type)}} · ${{text(p.created_at)}}</span><h3>${{text(p.topic)}}</h3><pre>${{text(p.content)}}</pre></article>`
      ).join('');
    }}
    function renderCitations() {{
      const q = search.value.trim().toLowerCase();
      const rows = DATA.citations.filter(c => !q || `${{c.title}} ${{c.label}} ${{c.video_id}} ${{c.url}}`.toLowerCase().includes(q));
      document.getElementById('citations').innerHTML = '<h2>引用检索</h2>' + rows.map(c =>
        `<article class="item"><span class="tag">${{text(c.kind)}} · ${{text(c.label)}} · ${{text(c.created_at)}}</span><h3>${{text(c.title || c.video_id || c.url)}}</h3><p class="muted">chunk:${{text(c.chunk_id)}} · video:${{text(c.video_id)}} · ${{text(c.start_ms)}}-${{text(c.end_ms)}}</p><p>${{c.url ? `<a href="${{text(c.url)}}">${{text(c.url)}}</a>` : ''}}</p></article>`
      ).join('');
    }}
    function renderConversations() {{
      document.getElementById('conversations').innerHTML = '<h2>会话</h2>' + DATA.conversations.map(c =>
        `<article class="item"><span class="tag">${{text(c.updated_at)}} · ${{c.message_count}} messages</span><h3>${{text(c.title || c.id)}}</h3><p class="muted">${{text(c.id)}}</p><pre>${{text(c.summary)}}</pre></article>`
      ).join('');
    }}
    function show(tab) {{
      for (const id of tabs) document.getElementById(id).classList.toggle('hidden', id !== tab);
      for (const btn of document.querySelectorAll('button[data-tab]')) btn.classList.toggle('active', btn.dataset.tab === tab);
    }}
    for (const btn of document.querySelectorAll('button[data-tab]')) btn.addEventListener('click', () => show(btn.dataset.tab));
    search.addEventListener('input', () => {{ renderCards(); renderCitations(); renderProjects(); }});
    renderProfile(); renderCards(); renderCitations(); renderProjects(); renderConversations(); show('profile');
  </script>
</body>
</html>
"""
