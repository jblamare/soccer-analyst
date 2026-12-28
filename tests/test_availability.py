"""Offline unit tests for DuckDB schema listing and check_data_availability."""

from __future__ import annotations

from pathlib import Path

from soccer_analyst.availability import _season_tokens, check_data_availability
from soccer_analyst.db import connect, list_tables_and_schemas


def _seed_db(db_path: Path) -> None:
    with connect(db_path, read_only=False) as conn:
        conn.execute(
            """
            CREATE TABLE t1_matches (
                league VARCHAR, season VARCHAR, home_team VARCHAR, away_team VARCHAR
            );
            INSERT INTO t1_matches VALUES
                ('ENG-Premier League', '2526', 'Arsenal', 'Liverpool'),
                ('ENG-Premier League', '2526', 'Spain FC', 'Chelsea');

            CREATE TABLE t1_player_season_stats (
                league VARCHAR, season VARCHAR, team VARCHAR, player VARCHAR, minutes INT
            );
            INSERT INTO t1_player_season_stats VALUES
                ('ENG-Premier League', '2526', 'Arsenal', 'Bukayo Saka', 1200);

            CREATE TABLE t1_shots (
                league VARCHAR, season VARCHAR, team VARCHAR, xg DOUBLE
            );
            INSERT INTO t1_shots VALUES
                ('ENG-Premier League', '2526', 'Arsenal', 0.35);

            CREATE TABLE t2_matches (
                match_id BIGINT, competition VARCHAR, season VARCHAR,
                home_team VARCHAR, away_team VARCHAR, has_360 BOOLEAN
            );
            INSERT INTO t2_matches VALUES
                (3943043, 'UEFA Euro', '2024', 'Spain', 'England', true),
                (1001, 'ENG-Premier League', '2025/2026', 'Spain FC', 'Chelsea', false);

            CREATE TABLE t2_events (
                match_id BIGINT, event_id VARCHAR, type VARCHAR
            );
            INSERT INTO t2_events VALUES
                (3943043, 'e1', 'Pass'),
                (3943043, 'e2', 'Shot'),
                (1001, 'e3', 'Pass');
            """
        )


def test_season_tokens_normalization() -> None:
    toks_2526 = _season_tokens("2526")
    assert "2526" in toks_2526
    assert "2025" in toks_2526
    assert "2025-2026" in toks_2526

    toks_full = _season_tokens("2025-2026")
    assert "2526" in toks_full
    assert "2025" in toks_full


def test_list_tables_and_schemas(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_db(db_path)
    with connect(db_path, read_only=True) as conn:
        info = list_tables_and_schemas(conn)
    names = [entry["name"] for entry in info]
    assert names == [
        "t1_matches",
        "t1_player_season_stats",
        "t1_shots",
        "t2_events",
        "t2_matches",
    ]


def test_check_data_availability_all_four_states(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_db(db_path)
    with connect(db_path, read_only=True) as conn:
        both = check_data_availability(
            conn, team="Spain FC", competition="Premier League", season="2025-2026"
        )
        assert both.recommended_tier == "both"
        assert both.can_answer_spatial is True

        t2_only = check_data_availability(
            conn, team="Spain", competition="Euro", season="2024"
        )
        assert t2_only.recommended_tier == "tier2_spatial"
        assert t2_only.tier2.matches_with_360 == 1
        assert t2_only.tier2.event_count == 2
        assert t2_only.can_answer_spatial is True

        t1_only = check_data_availability(
            conn, team="Arsenal", competition="Premier League", season="2025-2026"
        )
        assert t1_only.recommended_tier == "tier1_stats_only"
        assert t1_only.tier1.match_count == 1
        assert t1_only.tier1.player_stat_rows == 1
        assert t1_only.tier1.shot_count == 1
        assert t1_only.can_answer_spatial is False

        miss = check_data_availability(conn, team="Inter Miami", competition="MLS", season="2024")
        assert miss.recommended_tier == "none"
        assert miss.can_answer_spatial is False
