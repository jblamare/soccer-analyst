"""Tier 1 ingestion from the official Premier League (FPL) JSON API, cached as Parquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"

FPL_FILES = {
    "matches": "matches.parquet",
    "player_season_stats": "player_season_stats.parquet",
    "team_season_stats": "team_season_stats.parquet",
}


def _to_float(value: Any) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _to_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def infer_fpl_season(fixtures: list[dict[str, Any]], fallback: str = "2627") -> str:
    """Infer short season label (e.g., '2627') from the earliest fixture kickoff date."""
    kickoffs = sorted(
        str(f["kickoff_time"]) for f in fixtures if f.get("kickoff_time")
    )
    if not kickoffs:
        return fallback
    year_str = kickoffs[0][:4]
    if not year_str.isdigit():
        return fallback
    start_year = int(year_str)
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def normalize_fpl_bootstrap(
    bootstrap: dict[str, Any],
    *,
    league: str = "ENG-Premier League",
    season: str = "2627",
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Normalize FPL bootstrap-static JSON into `(player_season_stats_df, team_id_to_name)`."""
    team_map: dict[int, str] = {
        int(t["id"]): str(t["name"]) for t in bootstrap.get("teams", [])
    }
    pos_map: dict[int, str] = {
        int(p["id"]): str(p["singular_name_short"])
        for p in bootstrap.get("element_types", [])
    }

    rows: list[dict[str, Any]] = []
    for elem in bootstrap.get("elements", []):
        first = str(elem.get("first_name") or "").strip()
        second = str(elem.get("second_name") or "").strip()
        full_name = f"{first} {second}".strip()
        rows.append(
            {
                "league": league,
                "season": season,
                "player_id": _to_int(elem.get("id")),
                "player": full_name,
                "web_name": str(elem.get("web_name") or "").strip(),
                "team": team_map.get(_to_int(elem.get("team")), ""),
                "position": pos_map.get(_to_int(elem.get("element_type")), ""),
                "minutes": _to_int(elem.get("minutes")),
                "starts": _to_int(elem.get("starts")),
                "goals": _to_int(elem.get("goals_scored")),
                "assists": _to_int(elem.get("assists")),
                "xg": _to_float(elem.get("expected_goals")),
                "xa": _to_float(elem.get("expected_assists")),
                "xgi": _to_float(elem.get("expected_goal_involvements")),
                "xgc": _to_float(elem.get("expected_goals_conceded")),
                "clean_sheets": _to_int(elem.get("clean_sheets")),
                "saves": _to_int(elem.get("saves")),
                "yellow_cards": _to_int(elem.get("yellow_cards")),
                "red_cards": _to_int(elem.get("red_cards")),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ("league", "season", "player", "web_name", "team", "position"):
            df[col] = df[col].astype("string")
        for col in ("xg", "xa", "xgi", "xgc"):
            df[col] = df[col].astype("float64")
    return df, team_map


def normalize_fpl_fixtures(
    fixtures: list[dict[str, Any]],
    team_map: dict[int, str],
    *,
    league: str = "ENG-Premier League",
    season: str = "2627",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize FPL fixtures JSON into `(matches_df, team_season_stats_df)`."""
    match_rows: list[dict[str, Any]] = []
    standings: dict[str, dict[str, int]] = {}

    def _ensure_team(name: str) -> dict[str, int]:
        if name not in standings:
            standings[name] = {
                "played": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "goals_for": 0,
                "goals_against": 0,
                "points": 0,
            }
        return standings[name]

    for fix in fixtures:
        home_team = team_map.get(_to_int(fix.get("team_h")), "")
        away_team = team_map.get(_to_int(fix.get("team_a")), "")
        finished = bool(fix.get("finished"))
        raw_h = fix.get("team_h_score")
        raw_a = fix.get("team_a_score")
        home_goals = int(raw_h) if raw_h is not None else None
        away_goals = int(raw_a) if raw_a is not None else None
        raw_gw = fix.get("event")
        gameweek = int(raw_gw) if raw_gw is not None else None

        match_rows.append(
            {
                "league": league,
                "season": season,
                "game_id": _to_int(fix.get("id")),
                "gameweek": gameweek,
                "date": fix.get("kickoff_time"),
                "finished": finished,
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": home_goals,
                "away_goals": away_goals,
            }
        )

        if finished and home_goals is not None and away_goals is not None:
            h_stat = _ensure_team(home_team)
            a_stat = _ensure_team(away_team)
            h_stat["played"] += 1
            a_stat["played"] += 1
            h_stat["goals_for"] += home_goals
            h_stat["goals_against"] += away_goals
            a_stat["goals_for"] += away_goals
            a_stat["goals_against"] += home_goals
            if home_goals > away_goals:
                h_stat["wins"] += 1
                h_stat["points"] += 3
                a_stat["losses"] += 1
            elif away_goals > home_goals:
                a_stat["wins"] += 1
                a_stat["points"] += 3
                h_stat["losses"] += 1
            else:
                h_stat["draws"] += 1
                a_stat["draws"] += 1
                h_stat["points"] += 1
                a_stat["points"] += 1

    matches_df = pd.DataFrame(match_rows)
    if not matches_df.empty:
        for col in ("league", "season", "date", "home_team", "away_team"):
            matches_df[col] = matches_df[col].astype("string")
        for col in ("gameweek", "home_goals", "away_goals"):
            matches_df[col] = pd.array(matches_df[col], dtype="Int64")
        matches_df["finished"] = matches_df["finished"].astype("boolean")

    table_rows = [
        {
            "league": league,
            "season": season,
            "team": team,
            **stats,
            "goal_diff": stats["goals_for"] - stats["goals_against"],
        }
        for team, stats in standings.items()
    ]
    team_stats_df = pd.DataFrame(table_rows)
    if not team_stats_df.empty:
        team_stats_df = team_stats_df[
            [
                "league",
                "season",
                "team",
                "played",
                "wins",
                "draws",
                "losses",
                "goals_for",
                "goals_against",
                "goal_diff",
                "points",
            ]
        ].sort_values(
            by=["points", "goal_diff", "goals_for", "team"],
            ascending=[False, False, False, True],
            kind="stable",
        ).reset_index(drop=True)
        for col in ("league", "season", "team"):
            team_stats_df[col] = team_stats_df[col].astype("string")

    return matches_df, team_stats_df


def fetch_fpl_premier_league(
    raw_dir: Path,
    *,
    season: str | None = None,
    force: bool = False,
    timeout: int = 20,
) -> dict[str, Path]:
    """Fetch Premier League fixtures, standings, and player season stats from the FPL API."""
    target_season = season
    if target_season:
        cache_dir = Path(raw_dir) / "fpl" / f"eng_premier_league_{target_season}"
        paths = {key: cache_dir / fname for key, fname in FPL_FILES.items()}
        if not force and all(p.exists() for p in paths.values()):
            return paths

    boot_resp = requests.get(FPL_BOOTSTRAP_URL, timeout=timeout)
    boot_resp.raise_for_status()
    bootstrap = boot_resp.json()

    fix_resp = requests.get(FPL_FIXTURES_URL, timeout=timeout)
    fix_resp.raise_for_status()
    fixtures = fix_resp.json()

    resolved_season = target_season or infer_fpl_season(fixtures)
    cache_dir = Path(raw_dir) / "fpl" / f"eng_premier_league_{resolved_season}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: cache_dir / fname for key, fname in FPL_FILES.items()}

    players_df, team_map = normalize_fpl_bootstrap(bootstrap, season=resolved_season)
    matches_df, team_stats_df = normalize_fpl_fixtures(
        fixtures, team_map, season=resolved_season
    )

    matches_df.to_parquet(paths["matches"], index=False)
    players_df.to_parquet(paths["player_season_stats"], index=False)
    team_stats_df.to_parquet(paths["team_season_stats"], index=False)

    meta = {
        "tier": 1,
        "source": "fpl_premier_league",
        "competition": "ENG-Premier League",
        "season": resolved_season,
        "match_count": len(matches_df),
        "finished_matches": int(matches_df["finished"].fillna(False).sum())
        if not matches_df.empty
        else 0,
        "player_count": len(players_df),
    }
    (cache_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return paths
