"""Offline unit & integration tests for the LangGraph soccer analyst agent and LLM client."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from soccer_analyst.agent.graph import run_analyst
from soccer_analyst.agent.llm import (
    GeminiLLMClient,
    create_llm_client,
    register_llm_provider,
)
from soccer_analyst.agent.state import (
    FastSQLPlan,
    HypothesisPlan,
    InspectionDecision,
    RouteDecision,
    ScopeQuery,
)
from soccer_analyst.config import Settings
from soccer_analyst.db import connect

T = TypeVar("T", bound=BaseModel)


class FakeLLMClient:
    """Deterministic LLMClient returning queued structured/text responses."""

    provider = "fake"
    model = "fake-model"

    def __init__(
        self,
        structured_responses: Sequence[BaseModel],
        text_responses: Sequence[str],
    ) -> None:
        self._structured = list(structured_responses)
        self._texts = list(text_responses)
        self.structured_prompts: list[str] = []
        self.text_prompts: list[str] = []

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        self.text_prompts.append(prompt)
        return self._texts.pop(0)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> T:
        self.structured_prompts.append(prompt)
        item = self._structured.pop(0)
        assert isinstance(item, schema), f"Expected {schema}, got {type(item)}"
        return item  # type: ignore[return-value]


def _seed_db(db_path: Path) -> None:
    with connect(db_path, read_only=False) as conn:
        conn.execute(
            """
            CREATE TABLE ingest_metadata (
                tier INT, source VARCHAR, competition VARCHAR, season VARCHAR,
                table_name VARCHAR, row_count BIGINT, ingested_at_utc VARCHAR
            );
            INSERT INTO ingest_metadata VALUES
                (1, 'fpl_premier_league', 'ENG-Premier League', '2627', 't1_player_season_stats', 1, '2026-12-28T00:00:00Z'),
                (2, 'statsbomb_open_data', 'UEFA Euro', '2024', 't2_matches', 1, '2026-12-28T00:00:00Z');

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
                ('ENG-Premier League', '2627', 'Arsenal', 'Bukayo Saka', 'Saka', 1420, 7.35);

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
                (3943043, 30, 'Pass', 'England', 'Declan Rice', 40.0, 40.0, 58.0, 38.0, NULL, NULL, NULL),
                (3943043, 65, 'Pass', 'England', 'Declan Rice', 35.0, 40.0, 48.0, 35.0, 'Incomplete', NULL, NULL),
                (3943043, 73, 'Shot', 'England', 'Cole Palmer', 98.0, 42.0, 120.0, 37.0, NULL, 0.06, 'Goal'),
                (3943043, 86, 'Shot', 'Spain', 'Mikel Oyarzabal', 112.0, 39.0, 120.0, 38.0, NULL, 0.45, 'Goal');
            """
        )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "soccer.duckdb",
        outputs_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
        llm_provider="fake",
    )


def _read_trace(trace_path: str) -> list[dict[str, Any]]:
    lines = Path(trace_path).read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def test_fast_path_with_sql_retry_and_trace(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_db(cfg.db_path)

    llm = FakeLLMClient(
        structured_responses=[
            RouteDecision(
                path="fast",
                needs_spatial=False,
                reason="Simple player season lookup",
                scopes=[ScopeQuery(team="Arsenal", competition="Premier League", season="2627")],
            ),
            # Attempt 1 intentionally hits a missing column to test auto-retry
            FastSQLPlan(sql="SELECT bad_col FROM t1_player_season_stats", explanation="bad"),
            # Attempt 2 succeeds
            FastSQLPlan(
                sql="SELECT player, minutes, xg FROM t1_player_season_stats WHERE LOWER(web_name) LIKE '%saka%'",
                explanation="Saka season minutes and xG",
            ),
        ],
        text_responses=["Bukayo Saka has 1,420 minutes and 7.35 xG."],
    )

    result = run_analyst("How many minutes and xG does Saka have?", settings=cfg, llm=llm)
    assert result.path == "fast"
    assert "7.35" in result.answer

    events = [r["event"] for r in _read_trace(result.trace_path)]
    assert events == ["run_start", "route", "fast_sql", "fast_sql", "synthesize", "run_end"]


def test_investigation_loop_pivots_plots_and_synthesizes(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_db(cfg.db_path)

    events_seen: list[str] = []
    llm = FakeLLMClient(
        structured_responses=[
            RouteDecision(
                path="investigation",
                needs_spatial=True,
                reason="Open-ended spatial tactical question",
                scopes=[ScopeQuery(team="England", competition="Euro", season="2024")],
            ),
            # Iteration 1: SQL check (refuted -> pivot)
            HypothesisPlan(
                hypothesis="England pass completion dropped after 60'",
                rationale="Compare before vs after minute 60",
                tool_name="run_sql",
                sql_query=(
                    "SELECT CASE WHEN minute < 60 THEN '0-59' ELSE '60+' END AS window, "
                    "COUNT(*) AS passes, "
                    "SUM(CASE WHEN pass_outcome IS NULL THEN 1 ELSE 0 END) AS completed "
                    "FROM t2_events WHERE team = 'England' AND type = 'Pass' GROUP BY 1"
                ),
            ),
            InspectionDecision(
                verdict="refuted",
                key_finding="Small sample; pivot to spatial shot map visualization",
                action="pivot",
                next_angle="Plot shot locations with mplsoccer",
            ),
            # Iteration 2: Python mplsoccer plot (supported -> synthesize)
            HypothesisPlan(
                hypothesis="Spain generated higher-quality shots inside the box",
                rationale="Plot and print shot xG",
                tool_name="run_python",
                python_code=(
                    "df = conn.execute(\"SELECT team, x, y, shot_statsbomb_xg FROM t2_events WHERE type='Shot'\").fetchdf()\n"
                    "print(df.to_string(index=False))\n"
                    "p = Pitch(pitch_type='statsbomb')\n"
                    "fig, ax = p.draw(figsize=(6, 4))\n"
                    "p.scatter(df['x'], df['y'], s=df['shot_statsbomb_xg']*500, ax=ax)\n"
                    "save_chart('inv_shot_map.png')\n"
                ),
            ),
            InspectionDecision(
                verdict="supported",
                key_finding="Spain shot xG 0.45 from x=112 vs England 0.06 from x=98",
                action="synthesize",
            ),
        ],
        text_responses=["Spain out-created England late (0.45 vs 0.06 xG)."],
    )

    result = run_analyst(
        "Why did England lose control after 60' vs Spain in Euro 2024?",
        settings=cfg,
        llm=llm,
        on_event=lambda name, _: events_seen.append(name),
    )

    assert result.path == "investigation"
    assert len(result.steps) == 2
    assert result.steps[0].verdict == "refuted"
    assert result.steps[1].verdict == "supported"
    assert len(result.saved_charts) == 1
    assert Path(result.saved_charts[0]).exists()
    assert result.availability_reports[0]["can_answer_spatial"] is True

    trace_events = [r["event"] for r in _read_trace(result.trace_path)]
    assert trace_events == [
        "run_start",
        "route",
        "availability_check",
        "hypothesize",
        "execute",
        "inspect_and_pivot",
        "hypothesize",
        "execute",
        "inspect_and_pivot",
        "synthesize",
        "run_end",
    ]
    assert "availability_check" in events_seen


def test_investigation_respects_max_iterations(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_db(cfg.db_path)

    llm = FakeLLMClient(
        structured_responses=[
            RouteDecision(
                path="investigation",
                needs_spatial=True,
                reason="Tactical loop",
                scopes=[ScopeQuery(team="Spain", competition="Euro", season="2024")],
            ),
            HypothesisPlan(
                hypothesis="H1",
                rationale="R1",
                tool_name="run_sql",
                sql_query="SELECT COUNT(*) AS n FROM t2_events",
            ),
            InspectionDecision(
                verdict="inconclusive",
                key_finding="Need more",
                action="pivot",
                next_angle="H2",
            ),
            HypothesisPlan(
                hypothesis="H2",
                rationale="R2",
                tool_name="run_sql",
                sql_query="SELECT COUNT(*) AS n FROM t2_matches",
            ),
            InspectionDecision(
                verdict="inconclusive",
                key_finding="Still want to pivot",
                action="pivot",
                next_angle="H3",
            ),
        ],
        text_responses=["Stopped cleanly at max_iterations=2."],
    )

    result = run_analyst("Test bound", settings=cfg, llm=llm, max_iterations=2)
    assert len(result.steps) == 2
    assert "max_iterations=2" in result.answer


def test_data_gap_short_circuits_investigation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_db(cfg.db_path)

    llm = FakeLLMClient(
        structured_responses=[
            RouteDecision(
                path="investigation",
                needs_spatial=True,
                reason="Spatial question on uncovered league",
                scopes=[ScopeQuery(team="Inter Miami", competition="MLS", season="2024")],
            ),
        ],
        text_responses=["No Tier 1 or Tier 2 data covers Inter Miami in MLS 2024."],
    )

    result = run_analyst("Show Inter Miami pass network in MLS 2024", settings=cfg, llm=llm)
    assert result.path == "investigation"
    assert len(result.steps) == 0
    assert result.availability_reports[0]["recommended_tier"] == "none"

    trace_events = [r["event"] for r in _read_trace(result.trace_path)]
    assert trace_events == ["run_start", "route", "availability_check", "synthesize", "run_end"]


def test_gemini_client_and_provider_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                # Non-thought text extraction
                return SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(thought=True, text="internal reasoning"),
                                    SimpleNamespace(thought=False, text="Final answer."),
                                ]
                            )
                        )
                    ],
                    text="ignored",
                )
            # Fenced JSON fallback when .parsed is None
            return SimpleNamespace(
                parsed=None,
                candidates=[],
                text='```json\n{"path": "fast", "needs_spatial": false, "reason": "ok", "scopes": []}\n```',
            )

    fake_sdk = SimpleNamespace(models=_FakeModels())
    client = GeminiLLMClient(model="gemini-test", client=fake_sdk)

    assert client.generate_text("hello") == "Final answer."
    decision = client.generate_structured("route me", RouteDecision)
    assert decision.path == "fast"
    assert decision.reason == "ok"

    # Missing API key raises ValueError
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_llm_client(Settings(llm_provider="gemini", gemini_api_key=None))

    # Unsupported provider raises ValueError
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        create_llm_client(Settings(llm_provider="unknown_xyz"))

    # Custom provider registration works
    sentinel = FakeLLMClient([], [])
    register_llm_provider("custom_test_provider", lambda _cfg, _model: sentinel)
    assert create_llm_client(Settings(llm_provider="custom_test_provider")) is sentinel
