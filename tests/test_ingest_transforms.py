"""Offline unit tests for Tier 1/Tier 2 ingestion transforms and DuckDB builder."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from soccer_analyst.db import connect
from soccer_analyst.ingest.pipeline import build_duckdb_from_cache
from soccer_analyst.ingest.tier1_fpl import (
    infer_fpl_season,
    normalize_fpl_bootstrap,
    normalize_fpl_fixtures,
)
from soccer_analyst.ingest.tier1_understat import normalize_understat_df
from soccer_analyst.ingest.tier2_statsbomb import (
    normalize_statsbomb_events,
    normalize_statsbomb_frames,
    normalize_statsbomb_lineups,
)


def test_normalize_understat_df_flattens_multiindex_and_headers(tmp_path: Path) -> None:
    index = pd.MultiIndex.from_tuples(
        [("ENG-Premier League", "2526", "Arsenal-Chelsea")],
        names=["league", "season", "game"],
    )
    cols = pd.MultiIndex.from_tuples(
        [("game_id", ""), ("home", "xG"), ("away", "xG"), ("meta", "tags")]
    )
    df = pd.DataFrame([[12345, 2.1, 0.9, ["open", "set"]]], index=index, columns=cols)

    norm = normalize_understat_df(df)
    assert list(norm.columns) == ["league", "season", "game", "game_id", "home_x_g", "away_x_g", "meta_tags"]
    assert norm["game_id"].iloc[0] == 12345
    assert json.loads(norm["meta_tags"].iloc[0]) == ["open", "set"]

    # Round-trip Parquet safety check
    out = tmp_path / "understat.parquet"
    norm.to_parquet(out, index=False)
    reloaded = pd.read_parquet(out)
    assert len(reloaded) == 1


def test_normalize_statsbomb_events_unpacks_coords_and_serializes_nested(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        [
            {
                "id": "e1",
                "index": 1,
                "period": 1,
                "minute": 10,
                "second": 5,
                "type": "Pass",
                "team": "Spain",
                "player": "Rodri",
                "player_id": 6765,
                "location": [45.0, 32.0],
                "pass_end_location": [68.5, 41.0],
                "carry_end_location": None,
                "shot_end_location": None,
                "tactics": {"formation": 433, "lineup": [{"id": 1}]},
                "related_events": ["e2"],
            },
            {
                "id": "e2",
                "index": 2,
                "period": 1,
                "minute": 10,
                "second": 8,
                "type": "Shot",
                "team": "Spain",
                "player": "Lamine Yamal",
                "player_id": 9999,
                "location": [105.0, 38.0],
                "pass_end_location": None,
                "carry_end_location": None,
                "shot_end_location": [120.0, 36.2, 1.4],
                "tactics": float("nan"),
                "related_events": None,
            },
        ]
    )

    norm = normalize_statsbomb_events(raw, match_id=3943043)
    assert norm["match_id"].tolist() == [3943043, 3943043]
    assert norm["event_id"].tolist() == ["e1", "e2"]
    assert norm["x"].tolist() == [45.0, 105.0]
    assert norm["y"].tolist() == [32.0, 38.0]
    assert norm["end_x"].tolist() == [68.5, 120.0]
    assert norm["end_y"].tolist() == [41.0, 36.2]
    assert pd.isna(norm["shot_end_z"].iloc[0])
    assert norm["shot_end_z"].iloc[1] == 1.4
    assert json.loads(norm["tactics"].iloc[0])["formation"] == 433
    assert pd.isna(norm["tactics"].iloc[1])

    out = tmp_path / "events.parquet"
    norm.to_parquet(out, index=False)
    reloaded = pd.read_parquet(out)
    assert len(reloaded) == 2


def test_normalize_statsbomb_frames_and_lineups() -> None:
    raw_frames = pd.DataFrame(
        [
            {
                "id": "e1",
                "teammate": True,
                "actor": True,
                "keeper": False,
                "location": [50.0, 40.0],
                "visible_area": [0.0, 0.0, 120.0, 80.0],
            },
            {
                "id": "e1",
                "teammate": False,
                "actor": False,
                "keeper": False,
                "location": [55.0, 42.0],
                "visible_area": [0.0, 0.0, 120.0, 80.0],
            },
        ]
    )
    frames, areas = normalize_statsbomb_frames(raw_frames, match_id=100)
    assert len(frames) == 2
    assert frames["x"].tolist() == [50.0, 55.0]
    assert len(areas) == 1
    assert json.loads(areas["visible_area_json"].iloc[0]) == [0.0, 0.0, 120.0, 80.0]

    lineups = {
        "Spain": pd.DataFrame(
            [
                {
                    "player_id": 6765,
                    "player_name": "Rodrigo Hernández Cascante",
                    "player_nickname": "Rodri",
                    "jersey_number": 16,
                    "country": "Spain",
                    "positions": [{"position": "Center Defensive Midfield", "start_reason": "Starting XI"}],
                    "cards": [],
                }
            ]
        )
    }
    lineup_df = normalize_statsbomb_lineups(lineups, match_id=100)
    assert len(lineup_df) == 1
    assert bool(lineup_df["started"].iloc[0]) is True
    assert lineup_df["starting_position"].iloc[0] == "Center Defensive Midfield"


def test_build_duckdb_from_cache(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    t1_dir = raw_dir / "understat" / "eng_premier_league_2526"
    t2_dir = raw_dir / "statsbomb" / "comp_55_season_282"
    t1_dir.mkdir(parents=True)
    t2_dir.mkdir(parents=True)

    pd.DataFrame([{"league": "ENG-Premier League", "season": "2526", "home_team": "Arsenal", "away_team": "Chelsea"}]).to_parquet(
        t1_dir / "matches.parquet", index=False
    )
    (t1_dir / "metadata.json").write_text(
        json.dumps({"source": "understat", "competition": "ENG-Premier League", "season": "2526"}),
        encoding="utf-8",
    )

    pd.DataFrame([{"match_id": 1, "home_team": "Spain", "away_team": "England", "competition": "UEFA Euro", "season": "2024", "has_360": True}]).to_parquet(
        t2_dir / "matches.parquet", index=False
    )
    (t2_dir / "metadata.json").write_text(
        json.dumps({"source": "statsbomb_open_data", "competition": "UEFA Euro", "season": "2024"}),
        encoding="utf-8",
    )

    db_path = tmp_path / "soccer.duckdb"
    counts = build_duckdb_from_cache(db_path, raw_dir)
    assert counts["t1_matches"] == 1
    assert counts["t2_matches"] == 1
    assert counts["ingest_metadata"] == 2

    with connect(db_path, read_only=True) as conn:
        meta = conn.execute("SELECT tier, source, competition FROM ingest_metadata ORDER BY tier").fetchall()
        assert meta == [(1, "understat", "ENG-Premier League"), (2, "statsbomb_open_data", "UEFA Euro")]


def test_normalize_fpl_and_build_duckdb(tmp_path: Path) -> None:
    bootstrap = {
        "teams": [
            {"id": 1, "name": "Arsenal"},
            {"id": 2, "name": "Liverpool"},
        ],
        "element_types": [
            {"id": 3, "singular_name_short": "MID"},
            {"id": 4, "singular_name_short": "FWD"},
        ],
        "elements": [
            {
                "id": 10,
                "first_name": "Bukayo",
                "second_name": "Saka",
                "web_name": "Saka",
                "team": 1,
                "element_type": 3,
                "minutes": 1450,
                "starts": 16,
                "goals_scored": 9,
                "assists": 7,
                "expected_goals": "7.45",
                "expected_assists": "6.12",
                "expected_goal_involvements": "13.57",
                "expected_goals_conceded": "12.30",
                "clean_sheets": 6,
                "saves": 0,
                "yellow_cards": 2,
                "red_cards": 0,
            }
        ],
    }
    fixtures = [
        {
            "id": 1,
            "event": 1,
            "kickoff_time": "2026-08-21T19:00:00Z",
            "finished": True,
            "team_h": 1,
            "team_a": 2,
            "team_h_score": 2,
            "team_a_score": 1,
        },
        {
            "id": 2,
            "event": 2,
            "kickoff_time": "2026-08-28T19:00:00Z",
            "finished": False,
            "team_h": 2,
            "team_a": 1,
            "team_h_score": None,
            "team_a_score": None,
        },
    ]

    assert infer_fpl_season(fixtures) == "2627"

    players_df, team_map = normalize_fpl_bootstrap(bootstrap, season="2627")
    assert len(players_df) == 1
    assert players_df["player"].iloc[0] == "Bukayo Saka"
    assert players_df["xg"].iloc[0] == 7.45
    assert players_df["position"].iloc[0] == "MID"

    matches_df, table_df = normalize_fpl_fixtures(fixtures, team_map, season="2627")
    assert len(matches_df) == 2
    assert pd.isna(matches_df["home_goals"].iloc[1])
    assert table_df["team"].tolist() == ["Arsenal", "Liverpool"]
    assert table_df["points"].tolist() == [3, 0]
    assert table_df["goal_diff"].tolist() == [1, -1]

    raw_dir = tmp_path / "raw"
    fpl_dir = raw_dir / "fpl" / "eng_premier_league_2627"
    fpl_dir.mkdir(parents=True)
    matches_df.to_parquet(fpl_dir / "matches.parquet", index=False)
    players_df.to_parquet(fpl_dir / "player_season_stats.parquet", index=False)
    table_df.to_parquet(fpl_dir / "team_season_stats.parquet", index=False)
    (fpl_dir / "metadata.json").write_text(
        json.dumps(
            {
                "tier": 1,
                "source": "fpl_premier_league",
                "competition": "ENG-Premier League",
                "season": "2627",
            }
        ),
        encoding="utf-8",
    )

    db_path = tmp_path / "fpl.duckdb"
    counts = build_duckdb_from_cache(db_path, raw_dir)
    assert counts["t1_matches"] == 2
    assert counts["t1_player_season_stats"] == 1
    assert counts["t1_team_season_stats"] == 2
    assert counts["ingest_metadata"] == 3
