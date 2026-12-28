"""`mplsoccer` pitch visualization helpers for Tier 2 StatsBomb event data."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mplsoccer import Pitch


def plot_match_shot_map(
    conn: duckdb.DuckDBPyConnection,
    match_id: int,
    output_path: Path,
) -> Path:
    """Export a StatsBomb-coordinate shot map PNG for a match in `t2_matches` / `t2_events`."""
    match_row = conn.execute(
        """
        SELECT home_team, away_team, home_score, away_score, competition, season, competition_stage
        FROM t2_matches
        WHERE match_id = ?
        """,
        [int(match_id)],
    ).fetchone()
    if match_row is None:
        raise ValueError(f"Match ID {match_id} not found in t2_matches.")

    home_team, away_team, home_score, away_score, competition, season, stage = match_row
    shots = conn.execute(
        """
        SELECT team, player, minute, x, y, shot_statsbomb_xg, shot_outcome
        FROM t2_events
        WHERE match_id = ? AND type = 'Shot' AND x IS NOT NULL AND y IS NOT NULL
        ORDER BY minute, index
        """,
        [int(match_id)],
    ).fetchdf()

    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="#1b2631",
        line_color="#d5d8dc",
        linewidth=1.5,
    )
    fig, ax = pitch.draw(figsize=(11, 7))
    fig.set_facecolor("#1b2631")

    home_shots = shots[shots["team"] == home_team].copy()
    away_shots = shots[shots["team"] == away_team].copy()

    # Plot home shots attacking right (as-is) and away shots mirrored onto the left half.
    home_xg = float(home_shots["shot_statsbomb_xg"].fillna(0).sum()) if not home_shots.empty else 0.0
    away_xg = float(away_shots["shot_statsbomb_xg"].fillna(0).sum()) if not away_shots.empty else 0.0

    def _plot_team(df, color: str, *, mirror: bool, label_prefix: str) -> None:
        if df.empty:
            return
        xs = 120.0 - df["x"] if mirror else df["x"]
        ys = 80.0 - df["y"] if mirror else df["y"]
        sizes = 120.0 + df["shot_statsbomb_xg"].fillna(0.05) * 900.0
        is_goal = df["shot_outcome"] == "Goal"

        non_goals = ~is_goal
        if non_goals.any():
            pitch.scatter(
                xs[non_goals],
                ys[non_goals],
                s=sizes[non_goals],
                color=color,
                edgecolors="white",
                linewidth=0.9,
                alpha=0.65,
                ax=ax,
                label=f"{label_prefix} shot",
                zorder=3,
            )
        if is_goal.any():
            pitch.scatter(
                xs[is_goal],
                ys[is_goal],
                s=sizes[is_goal] * 1.15,
                color="#f4d03f",
                edgecolors="white",
                linewidth=1.5,
                marker="*",
                alpha=0.98,
                ax=ax,
                label=f"{label_prefix} goal",
                zorder=4,
            )

    _plot_team(away_shots, "#3498db", mirror=True, label_prefix=str(away_team))
    _plot_team(home_shots, "#e74c3c", mirror=False, label_prefix=str(home_team))

    title = f"{home_team} {home_score} - {away_score} {away_team}"
    subtitle_parts = [p for p in (str(competition or ""), str(season or ""), str(stage or "")) if p]
    subtitle = " · ".join(subtitle_parts)
    xg_line = f"{away_team} xG: {away_xg:.2f}  |  {home_team} xG: {home_xg:.2f}  (size = StatsBomb xG, ★ = Goal)"

    fig.suptitle(title, fontsize=18, fontweight="bold", color="white", y=0.97)
    ax.set_title(f"{subtitle}\n{xg_line}", fontsize=11, color="#d5d8dc", pad=10)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=4,
        frameon=False,
        labelcolor="white",
        fontsize=9,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
