"""Data availability checks across Tier 1 (Understat) and Tier 2 (StatsBomb) tables."""

from __future__ import annotations

import re
from typing import Literal

import duckdb
from pydantic import BaseModel, Field


class Tier1Coverage(BaseModel):
    """Coverage summary for Tier 1 current-season aggregate/shot tables."""

    available: bool = False
    match_count: int = 0
    player_stat_rows: int = 0
    shot_count: int = 0
    matched_teams: list[str] = Field(default_factory=list)
    matched_competitions: list[str] = Field(default_factory=list)
    matched_seasons: list[str] = Field(default_factory=list)


class Tier2Coverage(BaseModel):
    """Coverage summary for Tier 2 StatsBomb event-level & 360 spatial tables."""

    available: bool = False
    match_count: int = 0
    event_count: int = 0
    matches_with_360: int = 0
    matched_teams: list[str] = Field(default_factory=list)
    matched_competitions: list[str] = Field(default_factory=list)
    matched_seasons: list[str] = Field(default_factory=list)


class DataAvailabilityReport(BaseModel):
    """Combined availability report used to route factual vs. spatial queries."""

    team_query: str = ""
    competition_query: str = ""
    season_query: str = ""
    tier1: Tier1Coverage = Field(default_factory=Tier1Coverage)
    tier2: Tier2Coverage = Field(default_factory=Tier2Coverage)
    can_answer_spatial: bool = False
    recommended_tier: Literal["both", "tier2_spatial", "tier1_stats_only", "none"] = "none"
    summary: str = ""


def _existing_tables(conn: duckdb.DuckDBPyConnection) -> set[str]:
    rows = conn.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'main' AND table_type = 'BASE TABLE'
        """
    ).fetchall()
    return {str(r[0]) for r in rows}


def _table_columns(conn: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    rows = conn.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'main' AND table_name = ?
        """,
        [table_name],
    ).fetchall()
    return {str(r[0]) for r in rows}


def _season_tokens(value: str) -> list[str]:
    """Generate normalized substring tokens for soccer season labels.

    Examples:
        "2025-2026" -> ["2025-2026", "2025", "2526"]
        "2526"      -> ["2526", "2025", "2025-2026", "2025/2026"]
        "2024"      -> ["2024"]
    """
    raw = value.strip().lower()
    if not raw:
        return []
    tokens: list[str] = [raw]
    m_full = re.fullmatch(r"(20\d{2})[-/](\d{2}|\d{4})", raw)
    if m_full:
        y1 = m_full.group(1)
        y2 = m_full.group(2)
        y2_short = y2[-2:]
        y2_full = y2 if len(y2) == 4 else f"20{y2_short}"
        tokens.extend([y1, f"{y1[-2:]}{y2_short}", f"{y1}/{y2_full}", f"{y1}-{y2_full}"])
    elif re.fullmatch(r"\d{4}", raw):
        first_two = int(raw[:2])
        last_two = int(raw[2:])
        if not raw.startswith(("19", "20")) and last_two == (first_two + 1) % 100:
            y1 = f"20{first_two:02d}"
            y2 = f"20{last_two:02d}"
            tokens.extend([y1, f"{y1}-{y2}", f"{y1}/{y2}", f"{y1}/{last_two:02d}"])
        else:
            y_int = int(raw)
            tokens.append(f"{raw[-2:]}{(y_int + 1) % 100:02d}")
    # Preserve order while deduplicating
    return list(dict.fromkeys(tokens))


def _season_predicate(col_expr: str, season_query: str) -> tuple[str, list[str]]:
    tokens = _season_tokens(season_query)
    if not tokens:
        return "", []
    clauses = [f"LOWER(CAST({col_expr} AS VARCHAR)) LIKE ?" for _ in tokens]
    params = [f"%{tok}%" for tok in tokens]
    return "(" + " OR ".join(clauses) + ")", params


def _competition_tokens(competition: str) -> list[str]:
    raw = competition.strip().lower()
    if not raw:
        return []
    tokens = [raw]
    # Normalize separator differences like "ENG-Premier League" vs "Premier League"
    simplified = re.sub(r"[^a-z0-9]+", " ", raw).strip()
    if simplified and simplified != raw:
        tokens.append(simplified)
    return list(dict.fromkeys(tokens))


def _competition_predicate(col_expr: str, competition_query: str) -> tuple[str, list[str]]:
    tokens = _competition_tokens(competition_query)
    if not tokens:
        return "", []
    clauses = [f"LOWER(CAST({col_expr} AS VARCHAR)) LIKE ?" for _ in tokens]
    params = [f"%{tok}%" for tok in tokens]
    return "(" + " OR ".join(clauses) + ")", params


def _check_tier1(
    conn: duckdb.DuckDBPyConnection,
    tables: set[str],
    team: str,
    competition: str,
    season: str,
) -> Tier1Coverage:
    if "t1_matches" not in tables:
        return Tier1Coverage()

    cols = _table_columns(conn, "t1_matches")
    where_clauses: list[str] = []
    params: list[str] = []

    if team.strip() and {"home_team", "away_team"}.issubset(cols):
        where_clauses.append(
            "(LOWER(CAST(home_team AS VARCHAR)) LIKE ? OR LOWER(CAST(away_team AS VARCHAR)) LIKE ?)"
        )
        t_pat = f"%{team.strip().lower()}%"
        params.extend([t_pat, t_pat])
    if competition.strip() and "league" in cols:
        clause, c_params = _competition_predicate("league", competition)
        if clause:
            where_clauses.append(clause)
            params.extend(c_params)
    if season.strip() and "season" in cols:
        clause, s_params = _season_predicate("season", season)
        if clause:
            where_clauses.append(clause)
            params.extend(s_params)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    matches_df = conn.execute(f"SELECT * FROM t1_matches {where_sql}", params).fetchdf()
    match_count = len(matches_df)

    matched_teams: set[str] = set()
    matched_comps: set[str] = set()
    matched_seasons: set[str] = set()
    if match_count > 0:
        if "home_team" in matches_df.columns:
            matched_teams.update(str(v) for v in matches_df["home_team"].dropna().unique())
        if "away_team" in matches_df.columns:
            matched_teams.update(str(v) for v in matches_df["away_team"].dropna().unique())
        if "league" in matches_df.columns:
            matched_comps.update(str(v) for v in matches_df["league"].dropna().unique())
        if "season" in matches_df.columns:
            matched_seasons.update(str(v) for v in matches_df["season"].dropna().unique())
        if team.strip():
            t_low = team.strip().lower()
            matched_teams = {t for t in matched_teams if t_low in t.lower()}

    player_stat_rows = 0
    if "t1_player_season_stats" in tables:
        p_cols = _table_columns(conn, "t1_player_season_stats")
        p_clauses: list[str] = []
        p_params: list[str] = []
        if team.strip() and "team" in p_cols:
            p_clauses.append("LOWER(CAST(team AS VARCHAR)) LIKE ?")
            p_params.append(f"%{team.strip().lower()}%")
        if competition.strip() and "league" in p_cols:
            clause, c_params = _competition_predicate("league", competition)
            if clause:
                p_clauses.append(clause)
                p_params.extend(c_params)
        if season.strip() and "season" in p_cols:
            clause, s_params = _season_predicate("season", season)
            if clause:
                p_clauses.append(clause)
                p_params.extend(s_params)
        p_where = f"WHERE {' AND '.join(p_clauses)}" if p_clauses else ""
        player_stat_rows = int(
            conn.execute(f"SELECT COUNT(*) FROM t1_player_season_stats {p_where}", p_params).fetchone()[0]
        )

    shot_count = 0
    if "t1_shots" in tables:
        s_cols = _table_columns(conn, "t1_shots")
        s_clauses: list[str] = []
        s_params: list[str] = []
        if team.strip() and "team" in s_cols:
            s_clauses.append("LOWER(CAST(team AS VARCHAR)) LIKE ?")
            s_params.append(f"%{team.strip().lower()}%")
        if competition.strip() and "league" in s_cols:
            clause, c_params = _competition_predicate("league", competition)
            if clause:
                s_clauses.append(clause)
                s_params.extend(c_params)
        if season.strip() and "season" in s_cols:
            clause, st_params = _season_predicate("season", season)
            if clause:
                s_clauses.append(clause)
                s_params.extend(st_params)
        s_where = f"WHERE {' AND '.join(s_clauses)}" if s_clauses else ""
        shot_count = int(conn.execute(f"SELECT COUNT(*) FROM t1_shots {s_where}", s_params).fetchone()[0])

    available = match_count > 0 or player_stat_rows > 0 or shot_count > 0
    return Tier1Coverage(
        available=available,
        match_count=match_count,
        player_stat_rows=player_stat_rows,
        shot_count=shot_count,
        matched_teams=sorted(matched_teams)[:10],
        matched_competitions=sorted(matched_comps),
        matched_seasons=sorted(matched_seasons),
    )


def _check_tier2(
    conn: duckdb.DuckDBPyConnection,
    tables: set[str],
    team: str,
    competition: str,
    season: str,
) -> Tier2Coverage:
    if "t2_matches" not in tables:
        return Tier2Coverage()

    cols = _table_columns(conn, "t2_matches")
    where_clauses: list[str] = []
    params: list[str] = []

    if team.strip() and {"home_team", "away_team"}.issubset(cols):
        where_clauses.append(
            "(LOWER(CAST(home_team AS VARCHAR)) LIKE ? OR LOWER(CAST(away_team AS VARCHAR)) LIKE ?)"
        )
        t_pat = f"%{team.strip().lower()}%"
        params.extend([t_pat, t_pat])
    if competition.strip() and "competition" in cols:
        clause, c_params = _competition_predicate("competition", competition)
        if clause:
            where_clauses.append(clause)
            params.extend(c_params)
    if season.strip() and "season" in cols:
        clause, s_params = _season_predicate("season", season)
        if clause:
            where_clauses.append(clause)
            params.extend(s_params)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    matches_df = conn.execute(f"SELECT * FROM t2_matches {where_sql}", params).fetchdf()
    match_count = len(matches_df)

    if match_count == 0:
        return Tier2Coverage()

    matched_teams: set[str] = set()
    if "home_team" in matches_df.columns:
        matched_teams.update(str(v) for v in matches_df["home_team"].dropna().unique())
    if "away_team" in matches_df.columns:
        matched_teams.update(str(v) for v in matches_df["away_team"].dropna().unique())
    if team.strip():
        t_low = team.strip().lower()
        matched_teams = {t for t in matched_teams if t_low in t.lower()}

    matched_comps = sorted(str(v) for v in matches_df["competition"].dropna().unique()) if "competition" in matches_df.columns else []
    matched_seasons = sorted(str(v) for v in matches_df["season"].dropna().unique()) if "season" in matches_df.columns else []
    matches_with_360 = (
        int(matches_df["has_360"].fillna(False).astype(bool).sum())
        if "has_360" in matches_df.columns
        else 0
    )

    event_count = 0
    if "t2_events" in tables and "match_id" in matches_df.columns:
        mids = [int(m) for m in matches_df["match_id"].dropna().tolist()]
        if mids:
            placeholders = ", ".join(["?"] * len(mids))
            event_count = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM t2_events WHERE match_id IN ({placeholders})", mids
                ).fetchone()[0]
            )

    return Tier2Coverage(
        available=True,
        match_count=match_count,
        event_count=event_count,
        matches_with_360=matches_with_360,
        matched_teams=sorted(matched_teams)[:10],
        matched_competitions=matched_comps,
        matched_seasons=matched_seasons,
    )


def check_data_availability(
    conn: duckdb.DuckDBPyConnection,
    team: str = "",
    competition: str = "",
    season: str = "",
) -> DataAvailabilityReport:
    """Check which Tier 1 and Tier 2 DuckDB tables cover the requested scope."""
    tables = _existing_tables(conn)
    tier1 = _check_tier1(conn, tables, team=team, competition=competition, season=season)
    tier2 = _check_tier2(conn, tables, team=team, competition=competition, season=season)

    if tier1.available and tier2.available:
        recommended: Literal["both", "tier2_spatial", "tier1_stats_only", "none"] = "both"
        summary = (
            f"Both tiers cover this scope: Tier 1 ({tier1.match_count} matches, "
            f"{tier1.player_stat_rows} player-stat rows, {tier1.shot_count} shots) and "
            f"Tier 2 ({tier2.match_count} matches, {tier2.event_count:,} events, "
            f"{tier2.matches_with_360} with 360 frames)."
        )
    elif tier2.available:
        recommended = "tier2_spatial"
        summary = (
            f"Tier 2 spatial/event data available ({tier2.match_count} matches, "
            f"{tier2.event_count:,} events, {tier2.matches_with_360} with 360 frames). "
            "No Tier 1 current-season aggregates match this scope."
        )
    elif tier1.available:
        recommended = "tier1_stats_only"
        summary = (
            f"Tier 1 stats/xG data available ({tier1.match_count} matches, "
            f"{tier1.player_stat_rows} player-stat rows, {tier1.shot_count} shots), "
            "but NO Tier 2 StatsBomb event/spatial data is available — pivot to shot/xG/season stats "
            "or report the spatial data gap."
        )
    else:
        recommended = "none"
        summary = "No Tier 1 or Tier 2 data found in DuckDB for this scope."

    return DataAvailabilityReport(
        team_query=team,
        competition_query=competition,
        season_query=season,
        tier1=tier1,
        tier2=tier2,
        can_answer_spatial=tier2.available,
        recommended_tier=recommended,
        summary=summary,
    )
