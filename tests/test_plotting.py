"""Offline unit tests for mplsoccer shot map plotting."""

from __future__ import annotations

from pathlib import Path

from soccer_analyst.db import connect
from soccer_analyst.plotting import plot_match_shot_map


def test_plot_match_shot_map_writes_png(tmp_path: Path) -> None:
    db_path = tmp_path / "plot.duckdb"
    with connect(db_path, read_only=False) as conn:
        conn.execute(
            """
            CREATE TABLE t2_matches (
                match_id BIGINT, home_team VARCHAR, away_team VARCHAR,
                home_score INT, away_score INT, competition VARCHAR,
                season VARCHAR, competition_stage VARCHAR
            );
            INSERT INTO t2_matches VALUES
                (3943043, 'Spain', 'England', 2, 1, 'UEFA Euro', '2024', 'Final');

            CREATE TABLE t2_events (
                match_id BIGINT, index INT, minute INT, type VARCHAR,
                team VARCHAR, player VARCHAR, x DOUBLE, y DOUBLE,
                shot_statsbomb_xg DOUBLE, shot_outcome VARCHAR
            );
            INSERT INTO t2_events VALUES
                (3943043, 1, 47, 'Shot', 'Spain', 'Nico Williams', 110.0, 28.0, 0.22, 'Goal'),
                (3943043, 2, 73, 'Shot', 'England', 'Cole Palmer', 98.0, 42.0, 0.06, 'Goal'),
                (3943043, 3, 86, 'Shot', 'Spain', 'Mikel Oyarzabal', 112.0, 39.0, 0.45, 'Goal'),
                (3943043, 4, 20, 'Shot', 'England', 'Harry Kane', 102.0, 35.0, 0.12, 'Blocked');
            """
        )

    out_png = tmp_path / "shot_map.png"
    with connect(db_path, read_only=True) as conn:
        saved = plot_match_shot_map(conn, 3943043, out_png)

    assert saved == out_png
    assert saved.exists()
    assert saved.stat().st_size > 10_000
    assert saved.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
