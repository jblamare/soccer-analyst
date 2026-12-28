"""System instructions, DuckDB schema guide, and prompt builders for the soccer analyst."""

from __future__ import annotations

import json
from typing import Any

from soccer_analyst.agent.state import HypothesisPlan, StepRecord

SYSTEM_INSTRUCTION = (
    "You are an expert soccer tactical analyst working strictly from a local DuckDB database. "
    "Never invent numbers, events, or player positions. Always ground every claim, metric, "
    "timestamp, and comparison in actual tool outputs, and explicitly report Tier 1 vs Tier 2 "
    "data coverage and any spatial data gaps."
)

DEFAULT_COVERAGE_NOTE = (
    "See ingest_metadata / check_data_availability for loaded Tier 1 and Tier 2 datasets."
)

SCHEMA_GUIDE = """\
### DuckDB Schema Guide (`data/soccer.duckdb`)

#### Tier 1 — Current-Season Match, Table & Player Stats
- `t1_matches`: `league`, `season`, `game_id`, `gameweek`, `date` (ISO string), `finished` (BOOLEAN), `home_team`, `away_team`, `home_goals`, `away_goals`.
- `t1_player_season_stats`: `league`, `season`, `player_id`, `player` (full name), `web_name` (short name / surname), `team`, `position` (`GKP`/`DEF`/`MID`/`FWD`), `minutes`, `starts`, `goals`, `assists`, `xg`, `xa`, `xgi`, `xgc`, `clean_sheets`, `saves`, `yellow_cards`, `red_cards`.
  - **Tip:** Match players reliably with `LOWER(player) LIKE '%saka%' OR LOWER(web_name) LIKE '%saka%'`.
- `t1_team_season_stats`: `league`, `season`, `team`, `played`, `wins`, `draws`, `losses`, `goals_for`, `goals_against`, `goal_diff`, `points`.
- Optional Understat tables (only present if ingested via `--t1-source understat`; check with `list_tables_and_schemas` before querying): `t1_team_match_stats`, `t1_shots`.

#### Tier 2 — StatsBomb Open Data (Event-Level & 360 Spatial)
- `t2_competitions`: `competition_id`, `season_id`, `country_name`, `competition_name`, `competition_gender`, `season_name`, `match_available_360`.
- `t2_matches`: `match_id`, `match_date`, `kick_off`, `home_team`, `away_team`, `home_score`, `away_score`, `competition`, `competition_name`, `season`, `competition_stage`, `stadium`, `home_manager_name`, `away_manager_name`, `has_360`.
- `t2_lineups`: `match_id`, `team`, `player_id`, `player_name`, `player_nickname`, `jersey_number`, `country`, `started`, `starting_position`, `positions_json`, `cards_json`.
- `t2_events`: Key columns (`118` total — use `list_tables_and_schemas('t2_events')` if unsure):
  - Identity/clock: `event_id`, `match_id`, `index`, `period`, `minute`, `second`, `timestamp`, `type`, `duration`.
  - Team/player/phase: `team`, `team_id`, `player`, `player_id`, `position`, `possession`, `possession_team`, `play_pattern`, `under_pressure`, `counterpress`.
  - Coordinates (StatsBomb `120 x 80`, normalized so the event's `team` ALWAYS attacks left-to-right `x -> 120`): `x`, `y`, `end_x`, `end_y`, `shot_end_z`.
  - Passes: `pass_outcome` (`NULL` = **completed** pass; non-null = Incomplete/Out/Pass Offside/etc.), `pass_recipient`, `pass_recipient_id`, `pass_length`, `pass_angle`, `pass_height`, `pass_type`, `pass_cross`, `pass_cut_back`, `pass_switch`, `pass_through_ball`, `pass_shot_assist`, `pass_goal_assist`.
  - Shots: `shot_statsbomb_xg`, `shot_outcome` (`Goal`, `Saved`, `Blocked`, `Off T`, etc.), `shot_body_part`, `shot_technique`, `shot_type`, `shot_first_time`.
  - Defending/duels: `duel_type`, `duel_outcome`, `interception_outcome`, `clearance_head`, `foul_committed_card`, `dribble_outcome`.
  - Subs & tactics: `substitution_replacement`, `substitution_replacement_id`, `substitution_outcome`, `tactics` (JSON string).
- `t2_frames_360`: `match_id`, `event_id`, `teammate` (BOOLEAN), `actor` (BOOLEAN), `keeper` (BOOLEAN), `x`, `y`.
- `t2_visible_areas`: `match_id`, `event_id`, `visible_area_json`.

#### Critical StatsBomb Tactical & SQL Rules
1. **Completed pass:** `type = 'Pass' AND pass_outcome IS NULL`.
2. **Player names / nicknames:** `t2_events.player` stores full legal names (e.g., `'Rodrigo Hernández Cascante'`, `'Lamine Yamal Nasraoui Ebana'`). Resolve common nicknames (`'Rodri'`, `'Lamine Yamal'`, `'Pedri'`) via `t2_lineups` (`LOWER(player_nickname) LIKE ... OR LOWER(player_name) LIKE ...`) or join on `player_id`.
3. **Formations & tactical shifts:** Query `type IN ('Starting XI', 'Tactical Shift')` and parse `json_extract_string(tactics, '$.formation')`. Query substitutions via `type = 'Substitution'` (`player` = player off, `substitution_replacement` = player on, `minute`).
4. **Coordinates:** Always left-to-right for the acting `team` (`x = 0` own goal line, `x = 120` opponent goal line, `y = 0` left touchline, `y = 80` right touchline). To overlay two teams on the same pitch, mirror one team as `(120 - x, 80 - y)`.
5. **Standard tactical formulas:**
   - **PPDA (Pressing Intensity):** opponent completed passes in their own 60% (`x <= 72`) divided by defending team's defensive actions (`type IN ('Pressure', 'Duel', 'Interception', 'Foul Committed')` in `x >= 48`). Lower PPDA = higher pressing intensity.
   - **Defensive action height:** `AVG(x)` of `type IN ('Pressure', 'Duel', 'Interception', 'Ball Recovery', 'Tackle')`. (Note: in StatsBomb, tackles are `type = 'Duel' AND duel_type = 'Tackle'`.)
   - **Progressive pass:** completed pass moving the ball >= 25% closer to opponent goal `(120, 40)` or `end_x - x >= 10 AND end_x >= 60` (exclude own-half sideways/backward recycling).
   - **Pass network:** aggregate completed passes (`player` -> `pass_recipient`) joined with each player's average `(x, y)` on passes/touches.
   - **Time-slice splits:** compare e.g. `minute < 60` vs `minute >= 60` (or 15-minute bins `FLOOR(minute / 15) * 15`) and watch for `period` (1/2/3/4 for extra time).
"""


def build_router_prompt(
    question: str,
    *,
    coverage_note: str = DEFAULT_COVERAGE_NOTE,
) -> str:
    return f"""\
Classify the user's soccer question into one of two paths:
- `"fast"`: Simple factual lookup answerable by a single SQL query against Tier 1 (`t1_matches`, `t1_player_season_stats`, `t1_team_season_stats`, or `t1_shots` if present) — e.g., minutes, goals, xG, xA, appearances, league standings, fixtures, scores.
- `"investigation"`: Open-ended "why/how" tactical question, spatial/event-level query (pass networks, pressing/PPDA, defensive line height, progressive passes, substitutions/tactical shifts, minute-by-minute momentum/collapse, 360 freeze-frames), or any multi-step comparison requiring Tier 2 StatsBomb data.

Also set:
- `needs_spatial`: `true` if the question asks about spatial/event-level tactics (passes, pressing, defensive height, zones, formations, 360 frames, pitch plots).
- `scopes`: list of `ScopeQuery(team, competition, season)` entries extracted from the question so we explicitly verify Tier 1 & Tier 2 availability before investigating.
  - Leave any unspecified field as `""`.
  - Examples:
    - "Why did Spain control midfield after 60' vs England in Euro 2024?" -> `[ScopeQuery(team="Spain", competition="Euro", season="2024"), ScopeQuery(team="England", competition="Euro", season="2024")]`
    - "Why did Arsenal lose midfield control in Premier League 2026-27?" -> `[ScopeQuery(team="Arsenal", competition="Premier League", season="2627")]`

Currently loaded DuckDB datasets:
{coverage_note}

User question: {question}
"""


def build_fast_sql_prompt(
    question: str,
    *,
    previous_sql: str | None = None,
    feedback: str | None = None,
    coverage_note: str = DEFAULT_COVERAGE_NOTE,
) -> str:
    retry_block = ""
    if previous_sql or feedback:
        retry_block = f"""
### Previous Attempt Failed / Returned Empty Rows
Previous SQL:
```sql
{previous_sql or ''}
```
Feedback: {feedback or ''}
Fix the SQL query and verify table/column names and player/team filters (use `LOWER(player) LIKE ... OR LOWER(web_name) LIKE ...` for Tier 1 players, or `t2_lineups` nicknames for Tier 2).
"""

    return f"""\
Write a single read-only DuckDB SQL query to answer the user's factual soccer question accurately.
Prefer Tier 1 tables (`t1_player_season_stats`, `t1_team_season_stats`, `t1_matches`) for current-season factual totals. Use Tier 2 (`t2_matches`, `t2_events`, `t2_lineups`) only if the question explicitly refers to a loaded Tier 2 tournament.

Loaded datasets:
{coverage_note}

{SCHEMA_GUIDE}
{retry_block}
User question: {question}
"""


def build_fast_answer_prompt(question: str, sql: str, sql_result: dict[str, Any]) -> str:
    return f"""\
Answer the user's question concisely using ONLY the SQL query result below. Cite exact numbers.
If the result is empty or errored, state that clearly without guessing.

Question: {question}

SQL executed:
```sql
{sql}
```

Result:
{json.dumps(sql_result, indent=2, default=str)}
"""


def _format_prior_steps(steps: list[StepRecord]) -> str:
    if not steps:
        return "(none yet — this is iteration 1)"
    blocks: list[str] = []
    for step in steps:
        blocks.append(
            f"#### Iteration {step.iteration} [{step.verdict} -> {step.action}]\n"
            f"- Hypothesis: {step.hypothesis}\n"
            f"- Tool: `{step.tool_name}` (ok={step.tool_ok})\n"
            f"- Key finding: {step.key_finding}\n"
            f"- Next angle: {step.next_angle or 'none'}\n"
            f"- Output excerpt:\n{step.output_summary[:900]}"
        )
    return "\n\n".join(blocks)


def build_hypothesize_prompt(
    question: str,
    *,
    iteration: int,
    max_iterations: int,
    availability_reports: list[dict[str, Any]],
    steps: list[StepRecord],
    last_next_angle: str | None,
    coverage_note: str = DEFAULT_COVERAGE_NOTE,
) -> str:
    availability_text = (
        json.dumps(availability_reports, indent=2, default=str)
        if availability_reports
        else "(none)"
    )
    angle_note = (
        f"Suggested next angle from previous step: {last_next_angle}\n"
        if last_next_angle
        else ""
    )

    return f"""\
You are running iteration {iteration} of {max_iterations} in a hypothesis-driven soccer tactical investigation.

### User Question
{question}

### Loaded DuckDB Datasets
{coverage_note}

### Data Availability Check Results (Tier 1 vs Tier 2)
{availability_text}

### Completed Investigation Steps
{_format_prior_steps(steps)}

{angle_note}
### Schema Reference
{SCHEMA_GUIDE}

### Instructions
Form ONE measurable tactical hypothesis that has NOT been tested yet (or fix a previous query error), and pick ONE tool call:
- `run_sql`: set `sql_query` (single read-only DuckDB query). Preferred for fast aggregations (pass completion, time splits, PPDA, defensive height, progressive passes, substitutions, tactical shifts, xG).
- `run_python`: set `python_code` (Python with pre-loaded read-only `conn`, `pd`, `np`, `plt`, `Pitch`, `VerticalPitch`, and `save_chart(filename)` saving into `outputs/`). Use for complex spatial calculations, 360 freeze-frame geometry, or saving an `mplsoccer` pitch visualization once you have solid numbers.
- `list_tables_and_schemas`: set optional `table_filter` if you need exact column names.
- `check_data_availability`: set `availability_team`, `availability_competition`, `availability_season` if checking an additional scope.

Guidelines:
- Respect the availability check: if `can_answer_spatial` is `false`, do NOT query empty/non-matching Tier 2 tables — pivot to whatever Tier 1 stats exist (matches, goals, xG/xA, standings) and note the spatial data gap.
- Always compare phases/windows or teams (e.g., 0–60' vs 60–90'+, Team A vs Team B, before vs after substitution) so findings are causal/contrastive rather than raw totals.
- Always include counts/sample sizes alongside rates and timestamps (`minute`, `period`).
- Avoid repeating a failed or already-answered query verbatim.
"""


def build_inspect_prompt(
    question: str,
    *,
    iteration: int,
    max_iterations: int,
    plan: HypothesisPlan,
    tool_result: dict[str, Any],
    steps: list[StepRecord],
) -> str:
    remaining = max_iterations - iteration
    return f"""\
Evaluate the latest tactical investigation step against the user's question.

Question: {question}
Iteration: {iteration} / {max_iterations} (remaining pivots allowed: {remaining})

Hypothesis tested: {plan.hypothesis}
Tool called: `{plan.tool_name}`
Tool result:
{json.dumps(tool_result, indent=2, default=str)[:4500]}

Prior steps count: {len(steps)}

Decide:
- `verdict`: `"supported"`, `"refuted"`, `"inconclusive"`, or `"error"`.
- `key_finding`: concise summary citing exact numbers, minutes, and sample sizes from the tool output.
- `action`:
  - `"pivot"` if the hypothesis was refuted/inconclusive/errored, or if an important complementary tactical angle remains untested (e.g., pressing intensity/PPDA, defensive action height, pass reception zones, progressive passes, substitutions/tactical shifts, shot xG, or an `mplsoccer` pitch plot when helpful).
  - `"synthesize"` if you now have strong, well-quantified evidence answering the question thoroughly (typically after 2–5 good steps).
- `next_angle`: when pivoting, specify the concrete next measurable angle (or SQL/Python fix) to test.
"""


def build_synthesize_prompt(
    question: str,
    *,
    availability_reports: list[dict[str, Any]],
    steps: list[StepRecord],
    saved_charts: list[str],
) -> str:
    availability_text = (
        json.dumps(availability_reports, indent=2, default=str)
        if availability_reports
        else "(no availability reports)"
    )
    charts_text = "\n".join(f"- {path}" for path in saved_charts) if saved_charts else "(none)"
    return f"""\
Write a clear, structured, evidence-backed soccer tactical breakdown answering the user's question.

### User Question
{question}

### Data Availability & Tier Coverage
{availability_text}

### Investigation Trace
{_format_prior_steps(steps)}

### Saved Pitch Visualizations
{charts_text}

### Requirements
- Lead with a concise direct answer.
- If Tier 2 spatial data was unavailable for the requested scope, state the data gap explicitly and summarize only what Tier 1 provides (never invent spatial metrics).
- Cite exact metrics, counts, minute windows / timestamps, substitutions, and tactical shifts strictly from the investigation trace.
- Briefly note hypotheses that were tested and refuted/pivoted away from (if any).
- Reference saved chart paths if any plots were generated.
"""
