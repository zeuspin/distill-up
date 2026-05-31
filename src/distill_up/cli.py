from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .agent import build_agent, chat_agent, create_content_project
from .aligner import align_qwen_timeline
from .browser import login_douyin
from .config import ensure_paths, load_env
from .crawler import crawl_douyin_plan
from .db import init_db, session
from .distill import distill_creator, export_agent as export_agent_file
from .douyin import ingest_creator, setup_jiji262_downloader
from .indexer import index_creator, search_creator
from .plan import discover_douyin_plan, export_plan_markdown
from .product import package_macos_universal
from .qwen_asr import EMPTY_AUDIO_MARKER, QWEN_ERROR_MARKER, TRANSCODE_ERROR_MARKER, transcribe_with_qwen
from .qwen_plus import align_qwen_script
from .transcribe import transcribe_creator
from .viewer import export_agent_web as export_agent_web_file
from .viewer import export_viewer as export_viewer_file
from .webapp import serve_web


console = Console()
app = typer.Typer(help="Local creator distillation toolkit.")
login_app = typer.Typer(help="Login commands.")
ingest_app = typer.Typer(help="Ingest commands.")
setup_app = typer.Typer(help="Setup helper commands.")
plan_app = typer.Typer(help="Crawl planning commands.")
crawl_app = typer.Typer(help="Controlled crawl execution commands.")
asr_app = typer.Typer(help="External ASR experiment commands.")
run_app = typer.Typer(help="End-to-end batch commands.")
status_app = typer.Typer(help="Progress and status commands.")
align_app = typer.Typer(help="Timeline alignment commands.")
package_app = typer.Typer(help="Packaging commands.")
app.add_typer(login_app, name="login")
app.add_typer(ingest_app, name="ingest")
app.add_typer(setup_app, name="setup")
app.add_typer(plan_app, name="plan")
app.add_typer(crawl_app, name="crawl")
app.add_typer(asr_app, name="asr")
app.add_typer(run_app, name="run")
app.add_typer(status_app, name="status")
app.add_typer(align_app, name="align")
app.add_typer(package_app, name="package")


@app.callback()
def main() -> None:
    load_env()
    paths = ensure_paths()
    init_db(paths.db_path)


@login_app.command("douyin")
def login_douyin_command() -> None:
    login_douyin()


@ingest_app.command("douyin")
def ingest_douyin_command(
    url: str = typer.Option(..., "--url", help="Douyin creator homepage URL."),
    limit: int = typer.Option(0, "--limit", help="0 means no limit."),
    rate_limit: float = typer.Option(6.0, "--rate-limit", help="Seconds to wait between downloader requests."),
) -> None:
    creator_id = ingest_creator(url=url, limit=limit, rate_limit=rate_limit)
    console.print(f"[green]Ingest complete for creator:[/] {creator_id}")


@setup_app.command("douyin-downloader")
def setup_douyin_downloader_command(
    update: bool = typer.Option(False, "--update", help="Pull latest changes if the downloader already exists."),
) -> None:
    path = setup_jiji262_downloader(update=update)
    console.print(f"[green]Douyin downloader ready:[/] {path}")


@plan_app.command("douyin")
def plan_douyin_command(
    url: str = typer.Option(..., "--url", help="Douyin creator homepage URL."),
    limit: int = typer.Option(0, "--limit", help="0 means collect all discoverable links."),
    rate_limit: float = typer.Option(6.0, "--rate-limit", help="Seconds between API page requests."),
    browser_fallback: bool = typer.Option(True, "--browser-fallback/--no-browser-fallback"),
    max_scrolls: int = typer.Option(260, "--max-scrolls", help="Browser fallback scroll rounds."),
) -> None:
    result = discover_douyin_plan(
        url=url,
        limit=limit,
        rate_limit=rate_limit,
        browser_fallback=browser_fallback,
        max_scrolls=max_scrolls,
    )
    console.print(
        f"[green]Plan updated:[/] creator={result.creator_id} discovered={result.discovered_count} "
        f"new={result.new_count} updated={result.updated_count}"
    )
    console.print(f"[green]Plan file:[/] {result.output_path}")


@plan_app.command("show")
def plan_show_command(creator: str = typer.Option(..., "--creator", help="Creator id.")) -> None:
    output = export_plan_markdown(creator)
    console.print(f"[green]Plan exported:[/] {output}")


@crawl_app.command("douyin-plan")
def crawl_douyin_plan_command(
    creator: str = typer.Option(..., "--creator", help="Creator id."),
    limit: int = typer.Option(3, "--limit", help="Number of planned videos to crawl; 0 means all."),
    delay_seconds: float = typer.Option(20.0, "--delay", help="Seconds to wait between videos."),
    model: str = typer.Option("medium", "--model", help="faster-whisper model name."),
    compute_type: str = typer.Option("int8", "--compute-type", help="faster-whisper compute type, e.g. int8 or float32."),
    start_index: int = typer.Option(1, "--start-index", help="1-based index in crawl_plan.md planned rows."),
    end_index: int | None = typer.Option(None, "--end-index", help="Inclusive 1-based end index before limit."),
) -> None:
    summary = crawl_douyin_plan(
        creator_id=creator,
        limit=limit,
        delay_seconds=delay_seconds,
        transcribe_model=model,
        compute_type=compute_type,
        start_index=start_index,
        end_index=end_index,
    )
    console.print(
        f"[green]Crawl complete:[/] attempted={summary.attempted} downloaded={summary.downloaded} "
        f"transcribed={summary.transcribed} failed={summary.failed}"
    )


@app.command()
def transcribe(
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
    model: str = typer.Option("medium", "--model", help="faster-whisper model name."),
    compute_type: str = typer.Option("int8", "--compute-type", help="faster-whisper compute type, e.g. int8 or float32."),
) -> None:
    count = transcribe_creator(creator, model_name=model, compute_type=compute_type)
    console.print(f"[green]Transcribed videos:[/] {count}")


@asr_app.command("qwen")
def qwen_asr_command(
    creator: str = typer.Option(..., "--creator", help="Creator id."),
    limit: int = typer.Option(3, "--limit", help="Number of downloaded audio files to submit; 0 means all."),
    video_id: str | None = typer.Option(None, "--video-id", help="Only submit one video id."),
    model: str = typer.Option("qwen3-asr-flash", "--model", help="DashScope Qwen ASR model."),
    max_audio_mb: int = typer.Option(10, "--max-audio-mb", help="Skip audio files larger than this size."),
    chunk_seconds: int = typer.Option(45, "--chunk-seconds", help="Split longer MP3 files before submitting."),
    overlap_seconds: int = typer.Option(0, "--overlap-seconds", help="Overlap seconds between Qwen ASR chunks."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-run existing Qwen transcripts."),
) -> None:
    try:
        results, output = transcribe_with_qwen(
            creator,
            limit=limit,
            video_id=video_id,
            model=model,
            max_audio_mb=max_audio_mb,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            overwrite=overwrite,
        )
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[green]Qwen ASR complete:[/] {len(results)} video(s)")
    console.print(f"[green]Compare file:[/] {output}")


@align_app.command("qwen-timeline")
def align_qwen_timeline_command(
    creator: str = typer.Option(..., "--creator", help="Creator id."),
    video_id: str | None = typer.Option(None, "--video-id", help="Only align one video id."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Regenerate existing tiny+ segments."),
) -> None:
    summary = align_qwen_timeline(creator, video_id=video_id, overwrite=overwrite)
    console.print(
        f"[green]tiny+ aligned:[/] processed={summary.processed} "
        f"skipped={summary.skipped} needs_review={summary.needs_review}"
    )


@align_app.command("qwen-script")
def align_qwen_script_command(
    creator: str = typer.Option(..., "--creator", help="Creator id."),
    video_id: str | None = typer.Option(None, "--video-id", help="Only align one video id."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Regenerate existing Qwen+ script rows."),
) -> None:
    summary = align_qwen_script(creator, video_id=video_id, overwrite=overwrite)
    console.print(
        f"[green]Qwen+ script aligned:[/] processed={summary.processed} "
        f"skipped={summary.skipped} needs_review={summary.needs_review}"
    )


@run_app.command("douyin-plan")
def run_douyin_plan_command(
    creator: str = typer.Option(..., "--creator", help="Creator id."),
    limit: int = typer.Option(10, "--limit", help="Number of planned videos to download this batch; must be greater than 0."),
    delay_seconds: float = typer.Option(20.0, "--delay", help="Seconds to wait between Douyin downloads."),
    start_index: int = typer.Option(1, "--start-index", help="1-based index in remaining planned rows."),
    end_index: int | None = typer.Option(None, "--end-index", help="Inclusive 1-based end index before limit."),
    tiny_model: str = typer.Option("tiny", "--tiny-model", help="faster-whisper model for timestamp subtitles."),
    compute_type: str = typer.Option("int8", "--compute-type", help="faster-whisper compute type."),
    qwen_model: str = typer.Option("qwen3-asr-flash", "--qwen-model", help="DashScope Qwen ASR model."),
    chunk_seconds: int = typer.Option(20, "--chunk-seconds", help="Split MP3 files before Qwen ASR."),
    overlap_seconds: int = typer.Option(5, "--overlap-seconds", help="Overlap seconds between Qwen ASR chunks."),
    max_audio_mb: int = typer.Option(30, "--max-audio-mb", help="Max source MP3 size when not chunking."),
) -> None:
    if limit < 1:
        raise typer.BadParameter("--limit must be greater than 0 for the end-to-end runner.")
    console.print(
        f"[cyan]Running end-to-end batch:[/] creator={creator} limit={limit} "
        f"delay={delay_seconds}s tiny={tiny_model}:{compute_type} qwen={qwen_model}"
    )
    _print_pipeline_status(creator)
    for batch_index in range(1, limit + 1):
        console.print(f"[cyan]Batch item {batch_index}/{limit}[/] download -> tiny -> Qwen -> tiny+ -> Qwen+ -> viewer")
        crawl_summary = crawl_douyin_plan(
            creator_id=creator,
            limit=1,
            delay_seconds=delay_seconds,
            transcribe_model=tiny_model,
            compute_type=compute_type,
            start_index=start_index,
            end_index=end_index,
            index_after=True,
        )
        console.print(
            f"[green]Crawl:[/] attempted={crawl_summary.attempted} downloaded={crawl_summary.downloaded} "
            f"transcribed={crawl_summary.transcribed} failed={crawl_summary.failed}"
        )
        if crawl_summary.attempted == 0:
            console.print("[yellow]No planned items left.[/]")
            break

        try:
            qwen_results, qwen_compare = transcribe_with_qwen(
                creator,
                limit=0,
                model=qwen_model,
                max_audio_mb=max_audio_mb,
                chunk_seconds=chunk_seconds,
                overlap_seconds=overlap_seconds,
            )
        except RuntimeError as exc:
            qwen_results = []
            qwen_compare = "not exported"
            console.print(f"[yellow]Qwen ASR warning:[/] {exc}")
        align_summary = align_qwen_timeline(creator)
        qwen_plus_summary = align_qwen_script(creator)
        viewer = export_viewer_file(creator)
        console.print(f"[green]Qwen ASR:[/] completed={len(qwen_results)} compare={qwen_compare}")
        console.print(
            f"[green]tiny+:[/] processed={align_summary.processed} "
            f"needs_review={align_summary.needs_review}"
        )
        console.print(
            f"[green]Qwen+:[/] processed={qwen_plus_summary.processed} "
            f"needs_review={qwen_plus_summary.needs_review}"
        )
        console.print(f"[green]Viewer exported:[/] {viewer}")
        _print_pipeline_status(creator)
        if batch_index < limit:
            time.sleep(max(delay_seconds, 0))


@status_app.command("douyin-plan")
def status_douyin_plan_command(
    creator: str = typer.Option(..., "--creator", help="Creator id."),
    latest: int = typer.Option(8, "--latest", help="Show latest downloaded videos."),
) -> None:
    _print_pipeline_status(creator, latest=latest)


@app.command("index")
def index_command(creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest.")) -> None:
    count = index_creator(creator)
    console.print(f"[green]Indexed chunks:[/] {count}")


@app.command("export-viewer")
def export_viewer_command(creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest.")) -> None:
    output = export_viewer_file(creator)
    console.print(f"[green]Viewer exported:[/] {output}")


@app.command()
def distill(creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest.")) -> None:
    ids = distill_creator(creator)
    console.print(f"[green]Distillation result ids:[/] {', '.join(map(str, ids))}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to search in the local knowledge base."),
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
    limit: int = typer.Option(8, "--limit"),
) -> None:
    rows = search_creator(creator, question, limit=limit)
    table = Table(title="Search results")
    table.add_column("Video")
    table.add_column("Time")
    table.add_column("Text")
    for row in rows:
        table.add_row(row["title"] or row["video_id"], _fmt_time(row["start_ms"]), row["text"][:240])
    console.print(table)


@app.command("export-agent")
def export_agent_command(creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest.")) -> None:
    output = export_agent_file(creator)
    console.print(f"[green]Agent exported:[/] {output}")


@app.command("export-agent-web")
def export_agent_web_command(creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest.")) -> None:
    output = export_agent_web_file(creator)
    console.print(f"[green]Agent web exported:[/] {output}")


@app.command("build-agent")
def build_agent_command(
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
    style_mode: str | None = typer.Option(None, "--style-mode", help="inspired or authorized_high_similarity."),
    max_chunks: int = typer.Option(120, "--max-chunks", help="Number of recent chunks used to build the profile/cards."),
) -> None:
    summary = build_agent(creator, style_mode=style_mode, max_chunks=max_chunks)
    console.print(
        f"[green]Agent built:[/] creator={summary['creator_id']} style={summary['style_mode']} "
        f"indexed_chunks={summary['indexed_chunks']} knowledge_cards={summary['knowledge_cards']}"
    )


@app.command("chat")
def chat_command(
    question: str | None = typer.Argument(None, help="Question. Omit to enter an interactive chat loop."),
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
    conversation: str | None = typer.Option(None, "--conversation", help="Conversation id to continue."),
    web: bool = typer.Option(False, "--web", help="Force configured web search for this turn."),
    limit: int = typer.Option(8, "--limit", help="Local context chunks."),
) -> None:
    if question:
        answer = chat_agent(creator, question, conversation_id=conversation, limit=limit, use_web=web)
        console.print(answer.content)
        console.print(f"\n[dim]conversation_id={answer.conversation_id}[/]")
        return

    console.print("[cyan]Interactive chat. Press Ctrl-D or enter /exit to quit.[/]")
    current_conversation = conversation
    while True:
        try:
            prompt = typer.prompt("you")
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if prompt.strip() in {"/exit", "/quit"}:
            break
        answer = chat_agent(creator, prompt, conversation_id=current_conversation, limit=limit, use_web=web)
        current_conversation = answer.conversation_id
        console.print(answer.content)
        console.print(f"[dim]conversation_id={current_conversation}[/]")


@app.command("ideate")
def ideate_command(
    topic: str = typer.Option(..., "--topic", help="Topic direction."),
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
) -> None:
    answer = create_content_project(creator, project_type="ideate", topic=topic)
    console.print(answer.content)


@app.command("script")
def script_command(
    topic: str = typer.Option(..., "--topic", help="Chosen topic."),
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
) -> None:
    answer = create_content_project(creator, project_type="script", topic=topic)
    console.print(answer.content)


@app.command("deck-outline")
def deck_outline_command(
    topic: str = typer.Option(..., "--topic", help="Chosen topic."),
    creator: str = typer.Option(..., "--creator", help="Creator id returned by ingest."),
) -> None:
    answer = create_content_project(creator, project_type="deck_outline", topic=topic)
    console.print(answer.content)


@app.command("web")
def web_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Host to bind."),
    port: int = typer.Option(8765, "--port", help="Port to bind. Use 0 for a random free port."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the local console in the browser."),
) -> None:
    console.print(f"[green]Starting distill-up web console:[/] http://{host}:{port}")
    serve_web(host=host, port=port, open_browser=open_browser)


@package_app.command("macos-universal")
def package_macos_universal_command(
    output: str | None = typer.Option(None, "--output", help="Output directory."),
) -> None:
    path = package_macos_universal(Path(output).expanduser().resolve() if output else None)
    console.print(f"[green]Package exported:[/] {path}")


def _print_pipeline_status(creator: str, latest: int = 5) -> None:
    paths = ensure_paths()
    with session(paths.db_path) as conn:
        plan_total = conn.execute(
            "SELECT count(*) FROM crawl_plan_item WHERE creator_id = ?",
            (creator,),
        ).fetchone()[0]
        plan_rows = conn.execute(
            """
            SELECT status, count(*) AS count
            FROM crawl_plan_item
            WHERE creator_id = ?
            GROUP BY status
            ORDER BY status
            """,
            (creator,),
        ).fetchall()
        video_count = conn.execute("SELECT count(*) FROM video WHERE creator_id = ?", (creator,)).fetchone()[0]
        audio_count = conn.execute(
            """
            SELECT count(DISTINCT a.video_id)
            FROM asset a
            JOIN video v ON v.id = a.video_id
            WHERE v.creator_id = ? AND a.kind = 'audio'
            """,
            (creator,),
        ).fetchone()[0]
        tiny_count = conn.execute(
            """
            SELECT count(DISTINCT ts.video_id)
            FROM transcript_segment ts
            JOIN video v ON v.id = ts.video_id
            WHERE v.creator_id = ?
            """,
            (creator,),
        ).fetchone()[0]
        qwen_count = conn.execute(
            """
            SELECT count(DISTINCT ta.video_id)
            FROM transcript_alt ta
            JOIN video v ON v.id = ta.video_id
            WHERE v.creator_id = ?
              AND ta.provider = 'dashscope'
              AND ta.model = 'qwen3-asr-flash'
            """,
            (creator,),
        ).fetchone()[0]
        tiny_plus_count = conn.execute(
            """
            SELECT count(DISTINCT tsp.video_id)
            FROM transcript_segment_plus tsp
            JOIN video v ON v.id = tsp.video_id
            WHERE v.creator_id = ? AND tsp.source = 'tiny+qwen'
            """,
            (creator,),
        ).fetchone()[0]
        qwen_plus_count = conn.execute(
            """
            SELECT count(DISTINCT tqp.video_id)
            FROM transcript_qwen_plus tqp
            JOIN video v ON v.id = tqp.video_id
            WHERE v.creator_id = ? AND tqp.source = 'qwen+tiny'
            """,
            (creator,),
        ).fetchone()[0]
        missing_tiny = conn.execute(
            """
            SELECT count(*) FROM (
              SELECT v.id
              FROM video v
              JOIN asset a ON a.video_id = v.id AND a.kind = 'audio'
              LEFT JOIN transcript_segment ts ON ts.video_id = v.id
              WHERE v.creator_id = ? AND ts.id IS NULL
              GROUP BY v.id
            )
            """,
            (creator,),
        ).fetchone()[0]
        missing_qwen = conn.execute(
            """
            SELECT count(*) FROM (
              SELECT v.id
              FROM video v
              JOIN asset a ON a.video_id = v.id AND a.kind = 'audio'
              LEFT JOIN transcript_alt ta
                ON ta.video_id = v.id
               AND ta.provider = 'dashscope'
               AND ta.model = 'qwen3-asr-flash'
              WHERE v.creator_id = ? AND ta.id IS NULL
              GROUP BY v.id
            )
            """,
            (creator,),
        ).fetchone()[0]
        missing_tiny_plus = conn.execute(
            """
            SELECT count(*) FROM (
              SELECT v.id
              FROM video v
              JOIN transcript_segment ts ON ts.video_id = v.id
              JOIN transcript_alt ta
                ON ta.video_id = v.id
               AND ta.provider = 'dashscope'
               AND ta.model = 'qwen3-asr-flash'
              LEFT JOIN transcript_segment_plus tsp
                ON tsp.video_id = v.id
               AND tsp.source = 'tiny+qwen'
              WHERE v.creator_id = ? AND tsp.id IS NULL
              GROUP BY v.id
            )
            """,
            (creator,),
        ).fetchone()[0]
        missing_qwen_plus = conn.execute(
            """
            SELECT count(*) FROM (
              SELECT v.id
              FROM video v
              JOIN transcript_segment ts ON ts.video_id = v.id
              JOIN transcript_alt ta
                ON ta.video_id = v.id
               AND ta.provider = 'dashscope'
               AND ta.model = 'qwen3-asr-flash'
              LEFT JOIN transcript_qwen_plus tqp
                ON tqp.video_id = v.id
               AND tqp.source = 'qwen+tiny'
              WHERE v.creator_id = ?
                AND ta.text NOT IN (?, ?, ?)
                AND tqp.id IS NULL
              GROUP BY v.id
            )
            """,
            (creator, EMPTY_AUDIO_MARKER, TRANSCODE_ERROR_MARKER, QWEN_ERROR_MARKER),
        ).fetchone()[0]
        needs_review = conn.execute(
            """
            SELECT count(*)
            FROM transcript_segment_plus tsp
            JOIN video v ON v.id = tsp.video_id
            WHERE v.creator_id = ?
              AND tsp.source = 'tiny+qwen'
              AND tsp.status = 'needs_review'
            """,
            (creator,),
        ).fetchone()[0]
        qwen_plus_needs_review = conn.execute(
            """
            SELECT count(*)
            FROM transcript_qwen_plus tqp
            JOIN video v ON v.id = tqp.video_id
            WHERE v.creator_id = ?
              AND tqp.source = 'qwen+tiny'
              AND tqp.status = 'needs_review'
            """,
            (creator,),
        ).fetchone()[0]
        latest_rows = conn.execute(
            """
            SELECT
              v.id,
              v.title,
              v.status,
              v.published_at,
              EXISTS(SELECT 1 FROM asset a WHERE a.video_id = v.id AND a.kind = 'audio') AS has_audio,
              (SELECT count(*) FROM transcript_segment ts WHERE ts.video_id = v.id) AS tiny_segments,
              (SELECT count(*) FROM transcript_segment_plus tsp
                WHERE tsp.video_id = v.id
                  AND tsp.source = 'tiny+qwen') AS tiny_plus_segments,
              (SELECT count(*) FROM transcript_qwen_plus tqp
                WHERE tqp.video_id = v.id
                  AND tqp.source = 'qwen+tiny') AS qwen_plus_items,
              (SELECT ta.text FROM transcript_alt ta
                WHERE ta.video_id = v.id
                  AND ta.provider = 'dashscope'
                  AND ta.model = 'qwen3-asr-flash') AS qwen_text
            FROM video v
            WHERE v.creator_id = ?
            ORDER BY CAST(COALESCE(v.published_at, '0') AS INTEGER) DESC, v.created_at DESC
            LIMIT ?
            """,
            (creator, latest),
        ).fetchall()

    summary = Table(title=f"Pipeline Status: {creator}")
    summary.add_column("Metric")
    summary.add_column("Count", justify="right")
    summary.add_row("plan_total", str(plan_total))
    summary.add_row("downloaded_videos", str(video_count))
    summary.add_row("audio_ready", str(audio_count))
    summary.add_row("tiny_ready", str(tiny_count))
    summary.add_row("qwen_ready", str(qwen_count))
    summary.add_row("tiny_plus_ready", str(tiny_plus_count))
    summary.add_row("qwen_plus_ready", str(qwen_plus_count))
    summary.add_row("missing_tiny", str(missing_tiny))
    summary.add_row("missing_qwen", str(missing_qwen))
    summary.add_row("missing_tiny_plus", str(missing_tiny_plus))
    summary.add_row("missing_qwen_plus", str(missing_qwen_plus))
    summary.add_row("tiny_plus_needs_review", str(needs_review))
    summary.add_row("qwen_plus_needs_review", str(qwen_plus_needs_review))
    console.print(summary)

    plan = Table(title="Plan Status")
    plan.add_column("Status")
    plan.add_column("Count", justify="right")
    for row in plan_rows:
        plan.add_row(row["status"], str(row["count"]))
    console.print(plan)

    latest_table = Table(title="Newest Downloaded Videos")
    latest_table.add_column("Published")
    latest_table.add_column("Video")
    latest_table.add_column("State")
    latest_table.add_column("tiny", justify="right")
    latest_table.add_column("Qwen", justify="right")
    latest_table.add_column("tiny+", justify="right")
    latest_table.add_column("Qwen+", justify="right")
    for row in latest_rows:
        latest_table.add_row(
            _fmt_published(row["published_at"]),
            f"{row['id']} {row['title'][:36]}",
            _derive_stage(
                row["has_audio"],
                row["tiny_segments"],
                row["qwen_text"],
                row["tiny_plus_segments"],
                row["qwen_plus_items"],
            ),
            str(row["tiny_segments"] or 0),
            _fmt_qwen_status(row["qwen_text"]),
            str(row["tiny_plus_segments"] or 0),
            str(row["qwen_plus_items"] or 0),
        )
    console.print(latest_table)

    viewer = paths.export_dir / creator / "viewer.html"
    if viewer.exists():
        mtime = datetime.fromtimestamp(viewer.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        console.print(f"[green]viewer:[/] {viewer}  updated={mtime}")


def _fmt_published(value: str | None) -> str:
    if not value:
        return "unknown"
    try:
        return datetime.fromtimestamp(int(float(value))).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError):
        return str(value)


def _fmt_qwen_status(text: str | None) -> str:
    if not text:
        return "0"
    if text in {EMPTY_AUDIO_MARKER, TRANSCODE_ERROR_MARKER, QWEN_ERROR_MARKER}:
        return "skip"
    return str(len(text))


def _derive_stage(
    has_audio: int,
    tiny_segments: int | None,
    qwen_text: str | None,
    tiny_plus_segments: int | None,
    qwen_plus_items: int | None,
) -> str:
    if not has_audio:
        return "no_audio"
    if not tiny_segments:
        return "need_tiny"
    if not qwen_text:
        return "need_qwen"
    if qwen_text in {EMPTY_AUDIO_MARKER, TRANSCODE_ERROR_MARKER, QWEN_ERROR_MARKER}:
        return "qwen_skip"
    if not tiny_plus_segments:
        return "need_tiny_plus"
    if not qwen_plus_items:
        return "need_qwen_plus"
    return "complete"


def _fmt_time(ms: int) -> str:
    total = int(ms / 1000)
    return f"{total // 60:02}:{total % 60:02}"


if __name__ == "__main__":
    app()
