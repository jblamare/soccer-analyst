"""End-to-end DuckDB builder from cached Tier 1 (Understat) and Tier 2 (StatsBomb) Parquet."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from soccer_analyst.config import Settings
from soccer_analyst.db import connect
from soccer_analyst.ingest.tier1_fpl import FPL_FILES, fetch_fpl_premier_league
from soccer_analyst.ingest.tier1_understat import TIER1_FILES, fetch_understat_league
from soccer_analyst.ingest.tier2_statsbomb import TIER2_FILES, fetch_statsbomb_tournament

ALL_TIER1_FILES = {**TIER1_FILES, **FPL_FILES}
TIER1_TABLE_MAP = {key: f"t1_{key}" for key in ALL_TIER1_FILES}
TIER2_TABLE_MAP = {key: f"t2_{key}" for key in TIER2_FILES}


def _sql_quote_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_quote_list(paths: list[Path]) -> str:
    return "[" + ", ".join(_sql_quote_str(str(p)) for p in paths) + "]"


def _load_parquet_table(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    parquet_paths: list[Path],
) -> int:
    path_expr = _sql_quote_list(parquet_paths)
    conn.execute(
        f"CREATE OR REPLACE TABLE {table_name} AS "
        f"SELECT * FROM read_parquet({path_expr}, union_by_name=true)"
    )
    return int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])


def _read_metadata(folder: Path) -> dict[str, Any]:
    meta_path = folder / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def build_duckdb_from_cache(db_path: Path, raw_dir: Path) -> dict[str, int]:
    """Load all cached Tier 1 and Tier 2 Parquet files into DuckDB with provenance metadata."""
    raw_path = Path(raw_dir)
    t1_dirs: list[Path] = []
    for source_dir in ("fpl", "understat"):
        root = raw_path / source_dir
        if root.exists():
            t1_dirs.extend(sorted(p for p in root.glob("*") if p.is_dir()))
    t2_dirs = (
        sorted(p for p in (raw_path / "statsbomb").glob("*") if p.is_dir())
        if (raw_path / "statsbomb").exists()
        else []
    )

    table_counts: dict[str, int] = {}
    metadata_rows: list[tuple[int, str, str, str, str, int, str]] = []
    now_utc = datetime.now(UTC).isoformat()

    with connect(db_path, read_only=False) as conn:
        for key, table_name in TIER1_TABLE_MAP.items():
            fname = ALL_TIER1_FILES[key]
            files = [d / fname for d in t1_dirs if (d / fname).exists()]
            if not files:
                continue
            count = _load_parquet_table(conn, table_name, files)
            table_counts[table_name] = count
            for d in t1_dirs:
                if not (d / fname).exists():
                    continue
                meta = _read_metadata(d)
                default_source = d.parent.name
                metadata_rows.append(
                    (
                        1,
                        str(meta.get("source", default_source)),
                        str(meta.get("competition", d.name)),
                        str(meta.get("season", "")),
                        table_name,
                        count,
                        now_utc,
                    )
                )

        for key, table_name in TIER2_TABLE_MAP.items():
            fname = TIER2_FILES[key]
            files = [d / fname for d in t2_dirs if (d / fname).exists()]
            if not files:
                continue
            count = _load_parquet_table(conn, table_name, files)
            table_counts[table_name] = count
            for d in t2_dirs:
                if not (d / fname).exists():
                    continue
                meta = _read_metadata(d)
                metadata_rows.append(
                    (
                        2,
                        str(meta.get("source", "statsbomb_open_data")),
                        str(meta.get("competition", d.name)),
                        str(meta.get("season", "")),
                        table_name,
                        count,
                        now_utc,
                    )
                )

        conn.execute(
            """
            CREATE OR REPLACE TABLE ingest_metadata (
                tier INTEGER,
                source VARCHAR,
                competition VARCHAR,
                season VARCHAR,
                table_name VARCHAR,
                row_count BIGINT,
                ingested_at_utc VARCHAR
            )
            """
        )
        if metadata_rows:
            conn.executemany(
                """
                INSERT INTO ingest_metadata (
                    tier, source, competition, season, table_name, row_count, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                metadata_rows,
            )
        table_counts["ingest_metadata"] = len(metadata_rows)

    return table_counts


def run_sync(
    settings: Settings,
    *,
    t1_source: str | None = None,
    t1_league: str | None = None,
    t1_season: str | None = None,
    t2_competition_id: int | None = None,
    t2_season_id: int | None = None,
    force: bool = False,
    skip_download: bool = False,
    max_shot_matches: int | None = None,
    max_t2_matches: int | None = None,
) -> dict[str, Any]:
    """Run Tier 1 + Tier 2 caching and rebuild DuckDB."""
    source = (t1_source or settings.default_t1_source).strip().lower()
    league = t1_league or settings.default_t1_league
    season = t1_season or settings.default_t1_season
    comp_id = settings.default_t2_competition_id if t2_competition_id is None else t2_competition_id
    sb_season_id = settings.default_t2_season_id if t2_season_id is None else t2_season_id

    fetched: dict[str, dict[str, str]] = {}
    if not skip_download:
        if source == "fpl":
            t1_paths = fetch_fpl_premier_league(
                raw_dir=settings.raw_dir,
                season=season,
                force=force,
            )
        elif source == "understat":
            t1_paths = fetch_understat_league(
                league=league,
                season=season,
                raw_dir=settings.raw_dir,
                force=force,
                max_shot_matches=max_shot_matches,
            )
        else:
            raise ValueError(f"Unsupported Tier 1 source {source!r}; expected 'fpl' or 'understat'.")

        t2_paths = fetch_statsbomb_tournament(
            competition_id=comp_id,
            season_id=sb_season_id,
            raw_dir=settings.raw_dir,
            force=force,
            max_matches=max_t2_matches,
        )
        fetched = {
            "tier1": {k: str(v) for k, v in t1_paths.items()},
            "tier2": {k: str(v) for k, v in t2_paths.items()},
        }

    tables = build_duckdb_from_cache(settings.db_path, settings.raw_dir)
    return {
        "fetched": fetched,
        "tables": tables,
        "tier1_target": {"source": source, "league": league, "season": season},
        "tier2_target": {"competition_id": comp_id, "season_id": sb_season_id},
    }
