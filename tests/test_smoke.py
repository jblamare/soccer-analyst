"""Live smoke tests against the synced `data/soccer.duckdb` database."""

from __future__ import annotations

from pathlib import Path

import pytest

from soccer_analyst.availability import check_data_availability
from soccer_analyst.config import get_settings
from soccer_analyst.db import connect, list_tables_and_schemas
from soccer_analyst.plotting import plot_match_shot_map

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIGURED_DB = get_settings().db_path
_LIVE_DB = _CONFIGURED_DB if _CONFIGURED_DB.is_absolute() else _REPO_ROOT / _CONFIGURED_DB

pytestmark = pytest.mark.skipif(
    not _LIVE_DB.exists(),
    reason="Live data/soccer.duckdb not synced",
)


def test_live_db_tables_populated() -> None:
    expected_tables = [
        "ingest_metadata",
        "t1_matches",
        "t1_player_season_stats",
        "t1_team_season_stats",
        "t2_competitions",
        "t2_matches",
        "t2_lineups",
        "t2_events",
        "t2_frames_360",
        "t2_visible_areas",
    ]
    with connect(_LIVE_DB, read_only=True) as conn:
        table_info = {entry["name"]: entry for entry in list_tables_and_schemas(conn)}
        for name in expected_tables:
            assert name in table_info, f"Missing table: {name}"
            assert table_info[name]["row_count"] > 0, f"Empty table: {name}"


def test_live_data_availability() -> None:
    with connect(_LIVE_DB, read_only=True) as conn:
        t1_season_row = conn.execute(
            "SELECT DISTINCT season FROM t1_matches ORDER BY season DESC LIMIT 1"
        ).fetchone()
        assert t1_season_row is not None, "Expected at least one season in t1_matches"
        t1_season = str(t1_season_row[0])

        # 1. Tier 2 spatial hit: Spain at Euro 2024
        case_t2 = check_data_availability(conn, team="Spain", competition="Euro", season="2024")
        assert case_t2.tier2.available is True
        assert case_t2.can_answer_spatial is True
        assert case_t2.recommended_tier == "tier2_spatial"

        # 2. Tier 1 stats-only hit / Tier 2 spatial gap: Arsenal in Premier League
        case_t1 = check_data_availability(
            conn, team="Arsenal", competition="Premier League", season=t1_season
        )
        assert case_t1.tier1.available is True
        assert case_t1.tier2.available is False
        assert case_t1.can_answer_spatial is False
        assert case_t1.recommended_tier == "tier1_stats_only"

        # 3. Complete miss: Inter Miami in MLS 2024
        case_miss = check_data_availability(
            conn, team="Inter Miami", competition="MLS", season="2024"
        )
        assert case_miss.tier1.available is False
        assert case_miss.tier2.available is False
        assert case_miss.recommended_tier == "none"


def test_live_pitch_plot_export(tmp_path: Path) -> None:
    with connect(_LIVE_DB, read_only=True) as conn:
        match_row = conn.execute(
            """
            SELECT match_id
            FROM t2_matches
            WHERE (LOWER(home_team) = 'spain' AND LOWER(away_team) = 'england')
               OR (LOWER(home_team) = 'england' AND LOWER(away_team) = 'spain')
            ORDER BY match_date DESC
            LIMIT 1
            """
        ).fetchone()
        assert match_row is not None, "Could not find Spain vs England in t2_matches"

        out_path = tmp_path / "smoke_test_pitch.png"
        saved = plot_match_shot_map(conn, int(match_row[0]), out_path)

    assert saved == out_path
    assert saved.exists()
    assert saved.stat().st_size > 10_000
    assert saved.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
