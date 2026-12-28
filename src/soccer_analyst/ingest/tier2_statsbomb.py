"""Tier 2 ingestion from StatsBomb Open Data (`statsbombpy`), cached locally as Parquet."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soccer_analyst.db import clean_col_name

TIER2_FILES = {
    "competitions": "competitions.parquet",
    "matches": "matches.parquet",
    "lineups": "lineups.parquet",
    "events": "events.parquet",
    "frames_360": "frames_360.parquet",
    "visible_areas": "visible_areas.parquet",
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, dict, tuple, set, np.ndarray)):
        return False
    try:
        result = pd.isna(value)
        return bool(result) if not isinstance(result, np.ndarray) else False
    except TypeError:
        return False


def _to_json_or_none(value: Any) -> str | None:
    if _is_missing(value):
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def _unpack_coord(value: Any, index: int) -> float:
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) > index:
        coord = value[index]
        if not _is_missing(coord):
            return float(coord)
    return float("nan")


def _stabilize_dataframe_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Convert mixed/nested object columns to JSON strings so PyArrow writes cleanly."""
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if series.dtype != "object":
            continue
        values = series.tolist()
        non_null = [v for v in values if not _is_missing(v)]
        if not non_null:
            out[col] = pd.array([None] * len(values), dtype="string")
        elif all(isinstance(v, (bool, np.bool_)) for v in non_null):
            out[col] = pd.array([None if _is_missing(v) else bool(v) for v in values], dtype="boolean")
        elif all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
            for v in non_null
        ):
            out[col] = pd.to_numeric(series, errors="coerce")
        else:
            out[col] = pd.array(
                [
                    None
                    if _is_missing(v)
                    else (
                        json.dumps(v.tolist() if isinstance(v, np.ndarray) else v, default=str)
                        if isinstance(v, (list, dict, tuple, set, np.ndarray))
                        else str(v)
                    )
                    for v in values
                ],
                dtype="string",
            )
    return out


def normalize_statsbomb_events(df: pd.DataFrame, match_id: int) -> pd.DataFrame:
    """Normalize a single match's StatsBomb events dataframe with unpacked coordinates."""
    if df.empty:
        return pd.DataFrame(columns=["event_id", "match_id", "x", "y", "end_x", "end_y", "shot_end_z"])

    out = df.copy()
    out.columns = [clean_col_name(c) for c in out.columns]
    if "id" in out.columns and "event_id" not in out.columns:
        out = out.rename(columns={"id": "event_id"})
    out["match_id"] = int(match_id)

    # Unpack start location -> x, y
    if "location" in out.columns:
        locs = out["location"].tolist()
        out["x"] = [_unpack_coord(v, 0) for v in locs]
        out["y"] = [_unpack_coord(v, 1) for v in locs]
    else:
        out["x"] = np.nan
        out["y"] = np.nan

    # Unpack end location from pass/carry/shot -> end_x, end_y, shot_end_z
    n_rows = len(out)
    end_x = [float("nan")] * n_rows
    end_y = [float("nan")] * n_rows
    shot_end_z = [float("nan")] * n_rows

    pass_ends = out["pass_end_location"].tolist() if "pass_end_location" in out.columns else [None] * n_rows
    carry_ends = out["carry_end_location"].tolist() if "carry_end_location" in out.columns else [None] * n_rows
    shot_ends = out["shot_end_location"].tolist() if "shot_end_location" in out.columns else [None] * n_rows

    for i in range(n_rows):
        for candidate in (pass_ends[i], carry_ends[i], shot_ends[i]):
            if isinstance(candidate, (list, tuple, np.ndarray)) and len(candidate) >= 2:
                end_x[i] = _unpack_coord(candidate, 0)
                end_y[i] = _unpack_coord(candidate, 1)
                break
        if isinstance(shot_ends[i], (list, tuple, np.ndarray)) and len(shot_ends[i]) >= 3:
            shot_end_z[i] = _unpack_coord(shot_ends[i], 2)

    out["end_x"] = end_x
    out["end_y"] = end_y
    out["shot_end_z"] = shot_end_z

    # Ensure key columns exist with predictable dtypes
    for col in ("player_id", "possession", "index", "period", "minute", "second"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")

    return _stabilize_dataframe_for_parquet(out)


def normalize_statsbomb_frames(
    df: pd.DataFrame, match_id: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize StatsBomb 360 freeze frames into `(frames_360, visible_areas)` tables."""
    empty_frames = pd.DataFrame(
        columns=["match_id", "event_id", "teammate", "actor", "keeper", "x", "y"]
    )
    empty_areas = pd.DataFrame(columns=["match_id", "event_id", "visible_area_json"])

    if df is None or df.empty:
        return empty_frames, empty_areas

    raw = df.copy()
    raw.columns = [clean_col_name(c) for c in raw.columns]
    if "id" in raw.columns and "event_id" not in raw.columns:
        raw = raw.rename(columns={"id": "event_id"})

    locs = raw["location"].tolist() if "location" in raw.columns else [None] * len(raw)
    frames_df = pd.DataFrame(
        {
            "match_id": pd.Series([int(match_id)] * len(raw), dtype="Int64"),
            "event_id": raw["event_id"].astype("string") if "event_id" in raw.columns else pd.Series([None] * len(raw), dtype="string"),
            "teammate": raw["teammate"].astype("boolean") if "teammate" in raw.columns else pd.Series([None] * len(raw), dtype="boolean"),
            "actor": raw["actor"].astype("boolean") if "actor" in raw.columns else pd.Series([None] * len(raw), dtype="boolean"),
            "keeper": raw["keeper"].astype("boolean") if "keeper" in raw.columns else pd.Series([None] * len(raw), dtype="boolean"),
            "x": pd.Series([_unpack_coord(v, 0) for v in locs], dtype="float64"),
            "y": pd.Series([_unpack_coord(v, 1) for v in locs], dtype="float64"),
        }
    )

    if "visible_area" in raw.columns and "event_id" in raw.columns:
        areas_df = (
            raw[["event_id", "visible_area"]]
            .drop_duplicates(subset=["event_id"])
            .assign(
                match_id=int(match_id),
                event_id=lambda d: d["event_id"].astype("string"),
                visible_area_json=lambda d: pd.array(
                    [_to_json_or_none(v) for v in d["visible_area"].tolist()], dtype="string"
                ),
            )[["match_id", "event_id", "visible_area_json"]]
        )
        areas_df["match_id"] = areas_df["match_id"].astype("Int64")
    else:
        areas_df = empty_areas

    return frames_df, areas_df


def normalize_statsbomb_lineups(lineups: dict[str, pd.DataFrame], match_id: int) -> pd.DataFrame:
    """Flatten `sb.lineups(match_id)` dict into a tabular lineup dataframe."""
    rows: list[dict[str, Any]] = []
    for team_name, team_df in lineups.items():
        if team_df is None or team_df.empty:
            continue
        for rec in team_df.to_dict(orient="records"):
            positions = rec.get("positions")
            started = False
            starting_position: str | None = None
            if isinstance(positions, list):
                for pos in positions:
                    if isinstance(pos, dict) and pos.get("start_reason") == "Starting XI":
                        started = True
                        starting_position = pos.get("position")
                        break
            rows.append(
                {
                    "match_id": int(match_id),
                    "team": str(team_name),
                    "player_id": rec.get("player_id"),
                    "player_name": rec.get("player_name"),
                    "player_nickname": rec.get("player_nickname"),
                    "jersey_number": rec.get("jersey_number"),
                    "country": rec.get("country"),
                    "started": started,
                    "starting_position": starting_position,
                    "positions_json": _to_json_or_none(positions),
                    "cards_json": _to_json_or_none(rec.get("cards")),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "match_id",
                "team",
                "player_id",
                "player_name",
                "player_nickname",
                "jersey_number",
                "country",
                "started",
                "starting_position",
                "positions_json",
                "cards_json",
            ]
        )

    out = pd.DataFrame(rows)
    out["match_id"] = out["match_id"].astype("Int64")
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce").astype("Int64")
    out["jersey_number"] = pd.to_numeric(out["jersey_number"], errors="coerce").astype("Int64")
    out["started"] = out["started"].astype("boolean")
    return _stabilize_dataframe_for_parquet(out)


def fetch_statsbomb_tournament(
    competition_id: int,
    season_id: int,
    raw_dir: Path,
    *,
    force: bool = False,
    max_matches: int | None = None,
) -> dict[str, Path]:
    """Fetch a StatsBomb Open Data tournament (competitions, matches, lineups, events, 360)."""
    cache_dir = Path(raw_dir) / "statsbomb" / f"comp_{competition_id}_season_{season_id}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: cache_dir / fname for key, fname in TIER2_FILES.items()}

    if not force and all(p.exists() for p in paths.values()):
        return paths

    import requests
    from statsbombpy import sb
    from statsbombpy.api_client import NoAuthWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)

        all_comps = sb.competitions()
        all_comps.columns = [clean_col_name(c) for c in all_comps.columns]
        comp_df = all_comps[
            (all_comps["competition_id"] == competition_id)
            & (all_comps["season_id"] == season_id)
        ].copy()
        comp_df = _stabilize_dataframe_for_parquet(comp_df)
        comp_df.to_parquet(paths["competitions"], index=False)

        matches_df = sb.matches(competition_id=competition_id, season_id=season_id).copy()
        matches_df.columns = [clean_col_name(c) for c in matches_df.columns]
        if max_matches is not None and max_matches >= 0:
            matches_df = matches_df.head(max_matches).copy()

        match_ids = matches_df["match_id"].astype(int).tolist()

        lineup_parts: list[pd.DataFrame] = []
        event_parts: list[pd.DataFrame] = []
        frame_parts: list[pd.DataFrame] = []
        area_parts: list[pd.DataFrame] = []
        has_360_map: dict[int, bool] = {}

        for mid in match_ids:
            lineups = sb.lineups(match_id=mid)
            lineup_parts.append(normalize_statsbomb_lineups(lineups, match_id=mid))

            events = sb.events(match_id=mid)
            event_parts.append(normalize_statsbomb_events(events, match_id=mid))

            try:
                frames_raw = sb.frames(match_id=mid, fmt="dataframe")
            except (KeyError, ValueError, FileNotFoundError, OSError, requests.RequestException):
                frames_raw = pd.DataFrame()

            if frames_raw is not None and not frames_raw.empty:
                frames_norm, areas_norm = normalize_statsbomb_frames(frames_raw, match_id=mid)
                frame_parts.append(frames_norm)
                area_parts.append(areas_norm)
                has_360_map[mid] = True
            else:
                has_360_map[mid] = False

    matches_df["has_360"] = matches_df["match_id"].astype(int).map(has_360_map).fillna(False).astype("boolean")
    matches_df = _stabilize_dataframe_for_parquet(matches_df)
    matches_df.to_parquet(paths["matches"], index=False)

    lineups_all = (
        pd.concat([p for p in lineup_parts if not p.empty], ignore_index=True)
        if any(not p.empty for p in lineup_parts)
        else normalize_statsbomb_lineups({}, match_id=0)
    )
    lineups_all.to_parquet(paths["lineups"], index=False)

    events_all = (
        pd.concat([p for p in event_parts if not p.empty], ignore_index=True)
        if any(not p.empty for p in event_parts)
        else normalize_statsbomb_events(pd.DataFrame(), match_id=0)
    )
    events_all.to_parquet(paths["events"], index=False)

    empty_frames, empty_areas = normalize_statsbomb_frames(pd.DataFrame(), match_id=0)
    frames_all = (
        pd.concat([p for p in frame_parts if not p.empty], ignore_index=True)
        if any(not p.empty for p in frame_parts)
        else empty_frames
    )
    frames_all.to_parquet(paths["frames_360"], index=False)

    areas_all = (
        pd.concat([p for p in area_parts if not p.empty], ignore_index=True)
        if any(not p.empty for p in area_parts)
        else empty_areas
    )
    areas_all.to_parquet(paths["visible_areas"], index=False)

    competition_name = (
        str(comp_df["competition_name"].iloc[0]) if not comp_df.empty and "competition_name" in comp_df.columns else str(competition_id)
    )
    season_name = (
        str(comp_df["season_name"].iloc[0]) if not comp_df.empty and "season_name" in comp_df.columns else str(season_id)
    )
    meta = {
        "tier": 2,
        "source": "statsbomb_open_data",
        "competition_id": competition_id,
        "season_id": season_id,
        "competition": competition_name,
        "season": season_name,
        "match_count": len(match_ids),
        "matches_with_360": sum(1 for v in has_360_map.values() if v),
    }
    (cache_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return paths
