"""Tier 1 ingestion from Understat via `soccerdata`, cached locally as Parquet."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soccer_analyst.db import clean_col_name

TIER1_FILES = {
    "matches": "matches.parquet",
    "team_match_stats": "team_match_stats.parquet",
    "player_season_stats": "player_season_stats.parquet",
    "shots": "shots.parquet",
}


def slugify(value: str) -> str:
    """Convert a league or label string into a filesystem-safe slug."""
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _serialize_cell(value: Any) -> Any:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, dict, tuple, set)):
        return json.dumps(value, default=str)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _flatten_col(col: Any) -> str:
    if isinstance(col, tuple):
        parts = [str(p).strip() for p in col if p is not None and str(p).strip()]
        return clean_col_name("_".join(parts))
    return clean_col_name(str(col))


def normalize_understat_df(df: pd.DataFrame) -> pd.DataFrame:
    """Reset MultiIndex, flatten tuple headers, snake_case names, and stabilize types for Parquet."""
    out = df.copy()
    if isinstance(out.index, pd.MultiIndex) or out.index.name is not None:
        out = out.reset_index()
    else:
        out = out.reset_index(drop=True)

    # Deduplicate any colliding cleaned column names deterministically.
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for raw_col in out.columns:
        base = _flatten_col(raw_col)
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            new_cols.append(base)
    out.columns = new_cols

    for col in out.columns:
        series = out[col]
        if series.dtype == "object":
            # Keep mixed/nested object columns Parquet-safe (must run before is_string_dtype,
            # which can return True for object dtype in pandas).
            non_null = [
                v
                for v in series.tolist()
                if v is not None
                and (isinstance(v, (list, dict, tuple, set)) or not pd.isna(v))
            ]
            if non_null and all(isinstance(v, bool) for v in non_null):
                out[col] = pd.array(
                    [None if pd.isna(v) else bool(v) for v in series], dtype="boolean"
                )
            elif non_null and all(
                isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                for v in non_null
            ):
                out[col] = pd.to_numeric(series, errors="coerce")
            else:
                out[col] = pd.array(
                    [
                        None
                        if (
                            v is None
                            or (not isinstance(v, (list, dict, tuple, set)) and pd.isna(v))
                        )
                        else (
                            json.dumps(v, default=str)
                            if isinstance(v, (list, dict, tuple, set))
                            else str(v)
                        )
                        for v in series.tolist()
                    ],
                    dtype="string",
                )
        elif pd.api.types.is_string_dtype(series.dtype):
            out[col] = series.astype("string")
        elif pd.api.types.is_integer_dtype(series.dtype):
            out[col] = series.astype("Int64") if series.isna().any() else series
        elif pd.api.types.is_float_dtype(series.dtype):
            out[col] = series.astype("float64")
        elif pd.api.types.is_bool_dtype(series.dtype):
            out[col] = series.astype("boolean")
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            out[col] = series

    return out


def _select_played_match_ids(schedule_df: pd.DataFrame, max_shot_matches: int | None) -> list[int]:
    """Extract played Understat game IDs, optionally keeping the most recent N."""
    if "game_id" not in schedule_df.columns:
        return []

    df = schedule_df.copy()
    if "home_goals" in df.columns and "away_goals" in df.columns:
        played_mask = df["home_goals"].notna() & df["away_goals"].notna()
        df = df.loc[played_mask]
    elif "is_result" in df.columns:
        df = df.loc[df["is_result"].fillna(False).astype(bool)]

    if "date" in df.columns:
        df = df.sort_values("date", kind="stable")

    ids = pd.to_numeric(df["game_id"], errors="coerce").dropna().astype(int).tolist()
    if max_shot_matches is not None and max_shot_matches >= 0:
        ids = ids[-max_shot_matches:] if max_shot_matches > 0 else []
    return ids


def fetch_understat_league(
    league: str,
    season: str,
    raw_dir: Path,
    *,
    force: bool = False,
    max_shot_matches: int | None = None,
) -> dict[str, Path]:
    """Fetch Understat schedule, team match stats, player season stats, and shots into Parquet."""
    cache_dir = Path(raw_dir) / "understat" / f"{slugify(league)}_{slugify(season)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: cache_dir / fname for key, fname in TIER1_FILES.items()}

    if not force and all(p.exists() for p in paths.values()):
        return paths

    import os

    sd_data_dir = Path(raw_dir).resolve() / "soccerdata"
    sd_data_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SOCCERDATA_DIR", str(sd_data_dir))

    import soccerdata as sd

    understat = sd.Understat(
        leagues=league,
        seasons=season,
        data_dir=sd_data_dir / "data" / "Understat",
        no_cache=force,
    )

    matches_df = normalize_understat_df(understat.read_schedule())
    matches_df.to_parquet(paths["matches"], index=False)

    team_match_df = normalize_understat_df(understat.read_team_match_stats())
    team_match_df.to_parquet(paths["team_match_stats"], index=False)

    player_stats_df = normalize_understat_df(understat.read_player_season_stats())
    player_stats_df.to_parquet(paths["player_season_stats"], index=False)

    match_ids = _select_played_match_ids(matches_df, max_shot_matches=max_shot_matches)
    if match_ids:
        if max_shot_matches is None:
            raw_shots = understat.read_shot_events()
        else:
            raw_shots = understat.read_shot_events(match_id=match_ids)
        shots_df = normalize_understat_df(raw_shots)
    else:
        shots_df = pd.DataFrame(
            columns=["league", "season", "game", "game_id", "player", "team", "xg", "minute", "result"]
        )
    shots_df.to_parquet(paths["shots"], index=False)

    meta = {
        "tier": 1,
        "source": "understat",
        "competition": league,
        "season": season,
        "max_shot_matches": max_shot_matches,
    }
    (cache_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return paths
