"""Offline unit tests for agent tools (read-only SQL, schema, availability, Python sandbox)."""

from __future__ import annotations

from pathlib import Path

import pytest

from soccer_analyst.agent.tools import AgentToolbox, _validate_read_only_sql
from soccer_analyst.db import connect


def _seed_db(db_path: Path) -> None:
    with connect(db_path, read_only=False) as conn:
        conn.execute(
            """
            CREATE TABLE t1_matches (
                league VARCHAR, season VARCHAR, home_team VARCHAR, away_team VARCHAR
            );
            INSERT INTO t1_matches VALUES
                ('ENG-Premier League', '2627', 'Arsenal', 'Chelsea');

            CREATE TABLE t1_player_season_stats (
                league VARCHAR, season VARCHAR, team VARCHAR, player VARCHAR,
                web_name VARCHAR, minutes INT, xg DOUBLE
            );
            INSERT INTO t1_player_season_stats VALUES
                ('ENG-Premier League', '2627', 'Arsenal', 'Bukayo Saka', 'Saka', 1420, 7.35),
                ('ENG-Premier League', '2627', 'Arsenal', 'Declan Rice', 'Rice', 1500, 1.80),
                ('ENG-Premier League', '2627', 'Chelsea', 'Cole Palmer', 'Palmer', 1390, 8.10);

            CREATE TABLE t2_matches (
                match_id BIGINT, competition VARCHAR, season VARCHAR,
                home_team VARCHAR, away_team VARCHAR, home_score INT, away_score INT,
                has_360 BOOLEAN
            );
            INSERT INTO t2_matches VALUES
                (3943043, 'UEFA Euro', '2024', 'Spain', 'England', 2, 1, true);

            CREATE TABLE t2_events (
                match_id BIGINT, minute INT, type VARCHAR, team VARCHAR,
                player VARCHAR, x DOUBLE, y DOUBLE, end_x DOUBLE, end_y DOUBLE,
                pass_outcome VARCHAR, shot_statsbomb_xg DOUBLE, shot_outcome VARCHAR
            );
            INSERT INTO t2_events VALUES
                (3943043, 47, 'Shot', 'Spain', 'Nico Williams', 110.0, 28.0, 120.0, 38.0, NULL, 0.22, 'Goal'),
                (3943043, 73, 'Shot', 'England', 'Cole Palmer', 98.0, 42.0, 120.0, 37.0, NULL, 0.06, 'Goal'),
                (3943043, 62, 'Pass', 'Spain', 'Rodri', 55.0, 35.0, 72.0, 40.0, NULL, NULL, NULL);
            """
        )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t1_matches",
        "SELECT 1; ",
        "WITH cte AS (SELECT 1 AS x) SELECT * FROM cte",
        "DESCRIBE t1_matches",
        "SELECT '-- DROP TABLE x' AS txt -- DELETE FROM t1_matches\n",
        "SELECT /* CREATE TABLE foo (a int) */ 'INSERT INTO' AS s",
    ],
)
def test_validate_read_only_sql_allows_safe_queries(sql: str) -> None:
    cleaned = _validate_read_only_sql(sql)
    assert cleaned


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE t1_matches",
        "INSERT INTO t1_matches VALUES ('a', 'b', 'c', 'd')",
        "DELETE FROM t1_matches",
        "SELECT 1; DROP TABLE t1_matches",
        "COPY (SELECT 1) TO '/tmp/out.csv'",
        "ATTACH '/tmp/other.duckdb' AS other",
        "PRAGMA version",
    ],
)
def test_validate_read_only_sql_rejects_unsafe_queries(sql: str) -> None:
    with pytest.raises(ValueError):
        _validate_read_only_sql(sql)


def test_toolbox_sql_schema_and_availability(tmp_path: Path) -> None:
    db_path = tmp_path / "soccer.duckdb"
    _seed_db(db_path)
    toolbox = AgentToolbox(db_path=db_path, outputs_dir=tmp_path / "outputs")

    # list_tables_and_schemas
    schema = toolbox.list_tables_and_schemas(table_filter="t2_")
    assert schema["ok"] is True
    assert [t["name"] for t in schema["tables"]] == ["t2_events", "t2_matches"]

    # check_data_availability
    avail = toolbox.check_data_availability(team="Spain", competition="Euro", season="2024")
    assert avail["ok"] is True
    assert avail["can_answer_spatial"] is True
    assert avail["recommended_tier"] == "tier2_spatial"

    # run_sql with truncation
    res = toolbox.run_sql(
        "SELECT player, minutes, xg FROM t1_player_season_stats ORDER BY minutes DESC",
        max_rows=2,
    )
    assert res["ok"] is True
    assert res["shown_rows"] == 2
    assert res["truncated"] is True
    assert "Declan Rice" in res["table"]
    assert "truncated" in res["table"]

    # run_sql rejects mutation
    bad = toolbox.run_sql("DROP TABLE t1_matches")
    assert bad["ok"] is False
    assert "read-only" in bad["error"].lower()


def test_toolbox_run_python_with_mplsoccer_and_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "soccer.duckdb"
    outputs_dir = tmp_path / "outputs"
    _seed_db(db_path)
    toolbox = AgentToolbox(db_path=db_path, outputs_dir=outputs_dir, python_timeout=15)

    code = """
shots = conn.execute("SELECT x, y, shot_statsbomb_xg FROM t2_events WHERE type = 'Shot'").fetchdf()
print(f"shot_count={len(shots)}")
pitch = Pitch(pitch_type="statsbomb")
fig, ax = pitch.draw(figsize=(6, 4))
pitch.scatter(shots["x"], shots["y"], s=shots["shot_statsbomb_xg"] * 600, ax=ax)
save_chart("test_pitch.png")
"""
    res = toolbox.run_python(code)
    assert res["ok"] is True, res.get("stderr")
    assert "shot_count=2" in res["stdout"]
    assert len(res["saved_charts"]) == 1
    chart_path = Path(res["saved_charts"][0])
    assert chart_path.exists()
    assert chart_path.stat().st_size > 10_000

    # Empty code error
    empty = toolbox.run_python("   ")
    assert empty["ok"] is False

    # Runtime exception returns ok=False
    err = toolbox.run_python("raise RuntimeError('boom')")
    assert err["ok"] is False
    assert "boom" in err["stderr"]

    # Timeout returns ok=False
    timed_out = toolbox.run_python("import time\ntime.sleep(5)", timeout_seconds=1)
    assert timed_out["ok"] is False
    assert "timed out" in timed_out["error"].lower()
