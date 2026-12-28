"""CLI entry point for soccer-analyst."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from soccer_analyst.agent.graph import run_analyst
from soccer_analyst.availability import check_data_availability
from soccer_analyst.config import get_settings
from soccer_analyst.db import connect, list_tables_and_schemas
from soccer_analyst.ingest.pipeline import run_sync
from soccer_analyst.plotting import plot_match_shot_map

app = typer.Typer(help="Local-first soccer tactical analyst data layer and CLI.")
console = Console()


@app.command()
def sync(
    t1_source: Annotated[
        str | None,
        typer.Option("--t1-source", help="Tier 1 source: 'fpl' (default) or 'understat'."),
    ] = None,
    league: Annotated[
        str | None,
        typer.Option("--league", help="League (e.g., 'ENG-Premier League')."),
    ] = None,
    season: Annotated[
        str | None,
        typer.Option("--season", help="Season (e.g., '2627')."),
    ] = None,
    sb_comp: Annotated[
        int | None,
        typer.Option("--sb-comp", help="StatsBomb competition_id (default: 55 = UEFA Euro)."),
    ] = None,
    sb_season: Annotated[
        int | None,
        typer.Option("--sb-season", help="StatsBomb season_id (default: 282 = Euro 2024)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-fetch source data even if cached Parquet files exist."),
    ] = False,
    skip_download: Annotated[
        bool,
        typer.Option(
            "--skip-download",
            help="Rebuild DuckDB strictly from cached Parquet files under data/raw/.",
        ),
    ] = False,
    max_shot_matches: Annotated[
        int | None,
        typer.Option(
            "--max-shot-matches",
            min=0,
            help="Optional cap on most recent played matches to fetch Understat shots for.",
        ),
    ] = None,
    max_t2_matches: Annotated[
        int | None,
        typer.Option(
            "--max-t2-matches",
            min=0,
            help="Optional cap on Tier 2 StatsBomb matches to ingest.",
        ),
    ] = None,
) -> None:
    """Ingest Tier 1 (FPL / Understat) and Tier 2 (StatsBomb) data into local DuckDB."""
    settings = get_settings()
    result = run_sync(
        settings,
        t1_source=t1_source,
        t1_league=league,
        t1_season=season,
        t2_competition_id=sb_comp,
        t2_season_id=sb_season,
        force=force,
        skip_download=skip_download,
        max_shot_matches=max_shot_matches,
        max_t2_matches=max_t2_matches,
    )

    if result["fetched"]:
        t1 = result["tier1_target"]
        t2 = result["tier2_target"]
        console.print(
            f"[green]Cached[/green] Tier 1 ({t1['source']}) ({t1['league']} {t1['season']}) "
            f"and Tier 2 (comp={t2['competition_id']}, season={t2['season_id']}) "
            f"under {settings.raw_dir}."
        )

    table = Table(title=f"DuckDB Tables ({settings.db_path})")
    table.add_column("Table", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    for name, count in sorted(result["tables"].items()):
        table.add_row(name, f"{count:,}")
    console.print(table)


@app.command()
def tables() -> None:
    """List DuckDB tables, row counts, and column counts."""
    settings = get_settings()
    with connect(settings.db_path, read_only=True) as conn:
        info = list_tables_and_schemas(conn)

    table = Table(title=f"DuckDB Schema Summary ({settings.db_path})")
    table.add_column("Table", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("Columns", justify="right")
    for entry in info:
        table.add_row(entry["name"], f"{entry['row_count']:,}", str(len(entry["columns"])))
    console.print(table)


@app.command()
def availability(
    team: str = typer.Option("", "--team", help="Team name filter."),
    competition: str = typer.Option("", "--competition", help="Competition / league filter."),
    season: str = typer.Option("", "--season", help="Season filter (e.g., '2024', '2526')."),
) -> None:
    """Check Tier 1 (Understat) vs. Tier 2 (StatsBomb) data coverage."""
    settings = get_settings()
    with connect(settings.db_path, read_only=True) as conn:
        report = check_data_availability(
            conn, team=team, competition=competition, season=season
        )

    table = Table(title="Data Availability Report")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Query", f"team={team!r}, competition={competition!r}, season={season!r}")
    table.add_row("Recommended Tier", report.recommended_tier)
    table.add_row("Can Answer Spatial", str(report.can_answer_spatial))
    table.add_row(
        "Tier 1 (FPL / Understat)",
        f"available={report.tier1.available} | matches={report.tier1.match_count} | "
        f"player_rows={report.tier1.player_stat_rows} | shots={report.tier1.shot_count}",
    )
    table.add_row(
        "Tier 2 (StatsBomb)",
        f"available={report.tier2.available} | matches={report.tier2.match_count} | "
        f"events={report.tier2.event_count:,} | 360_matches={report.tier2.matches_with_360}",
    )
    console.print(table)
    console.print(report.summary)


@app.command("smoke-test")
def smoke_test(
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Output path for the smoke-test shot map PNG."),
    ] = None,
) -> None:
    """Verify DuckDB tables, availability routing, and export a sample mplsoccer shot map."""
    settings = get_settings()
    out_path = output or (settings.outputs_dir / "smoke_test_pitch.png")
    with connect(settings.db_path, read_only=True) as conn:
        schema_info = list_tables_and_schemas(conn)
        console.print(f"Loaded [cyan]{len(schema_info)}[/cyan] tables from {settings.db_path}")

        row = conn.execute(
            """
            SELECT match_id, home_team, away_team, home_score, away_score
            FROM t2_matches
            WHERE (LOWER(home_team) = 'spain' AND LOWER(away_team) = 'england')
               OR (LOWER(home_team) = 'england' AND LOWER(away_team) = 'spain')
            ORDER BY match_date DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT match_id, home_team, away_team, home_score, away_score FROM t2_matches LIMIT 1"
            ).fetchone()
        if row is None:
            raise typer.BadParameter("No matches found in t2_matches.")

        match_id, home_team, away_team, home_score, away_score = row
        saved = plot_match_shot_map(conn, int(match_id), out_path)
        size_kb = saved.stat().st_size / 1024.0
        console.print(
            f"[green]Exported[/green] {home_team} {home_score}-{away_score} {away_team} "
            f"shot map to {saved} ({size_kb:.1f} KB)"
        )


@app.command()
def ask(
    question: Annotated[
        str,
        typer.Argument(help="Factual or open-ended tactical soccer question."),
    ],
    max_iterations: Annotated[
        int,
        typer.Option(
            "--max-iterations",
            min=1,
            max=12,
            help="Max investigation loop iterations.",
        ),
    ] = 6,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override GEMINI_MODEL for this query."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Show SQL queries / Python code executed during each step.",
        ),
    ] = False,
) -> None:
    """Ask the LangGraph soccer tactical analyst agent a factual or tactical question."""
    settings = get_settings()

    def on_event(event: str, payload: dict[str, Any]) -> None:
        if event == "route":
            console.print(
                f"[bold cyan]Route:[/bold cyan] {payload['path']} "
                f"(needs_spatial={payload.get('needs_spatial')}) — {payload['reason']}"
            )
        elif event == "fast_sql":
            status = "[green]ok[/green]" if payload.get("ok") else "[red]err[/red]"
            console.print(f"  [dim]fast_sql attempt {payload['attempt']}:[/dim] {status}")
            if verbose:
                console.print(f"[dim]{payload.get('sql', '')}[/dim]")
        elif event == "availability_check":
            report = payload.get("report", {})
            if report.get("ok"):
                console.print(
                    f"  [cyan]Availability ({report.get('recommended_tier')}):[/cyan] "
                    f"{report.get('summary')}"
                )
            else:
                console.print(
                    f"  [yellow]Availability error:[/yellow] {report.get('error')}"
                )
        elif event == "hypothesize":
            console.print(
                f"\n[bold magenta]Iteration {payload['iteration']}/{payload['max_iterations']}[/bold magenta] "
                f"({payload['tool_name']}): {payload['hypothesis']}"
            )
        elif event == "execute":
            status = "[green]ok[/green]" if payload.get("ok") else "[red]err[/red]"
            console.print(
                f"  [dim]Executed {payload['tool_name']} in {payload['duration_ms']}ms:[/dim] {status}"
            )
            if verbose:
                args = payload.get("tool_args", {})
                snippet = args.get("query") or args.get("code") or args
                console.print(f"[dim]{snippet}[/dim]")
            for chart in payload.get("saved_charts") or []:
                console.print(f"  [green]Saved chart:[/green] {chart}")
        elif event == "inspect_and_pivot":
            console.print(
                f"  [bold]Verdict:[/bold] {payload['verdict']} -> "
                f"[bold]{payload['action']}[/bold] | {payload['key_finding']}"
            )
            if payload.get("action") == "pivot" and payload.get("next_angle"):
                console.print(f"  [dim]Next angle: {payload['next_angle']}[/dim]")

    try:
        result = run_analyst(
            question,
            settings=settings,
            max_iterations=max_iterations,
            model_override=model,
            on_event=on_event,
        )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print()
    console.print(Markdown(result.answer))
    if result.saved_charts:
        console.print("\n[bold green]Saved charts:[/bold green]")
        for chart_path in result.saved_charts:
            console.print(f"  - {chart_path}")
    console.print(f"\n[dim]Trace saved to: {result.trace_path}[/dim]")


if __name__ == "__main__":
    app()
