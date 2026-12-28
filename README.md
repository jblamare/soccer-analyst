# soccer-analyst

Local-first hypothesis-driven soccer tactical analyst backed by a two-tier local DuckDB database (`data/soccer.duckdb`) with Parquet caching so reasoning loops never scrape live websites.

## Two-Tier Data Architecture

1. **Tier 1 — Current-Season Match & Player Stats (`t1_*`)**
   - Sources:
     - `fpl` (default): Official Premier League (FPL) JSON API cached under `data/raw/fpl/` (live fixtures, standings, and player season totals including minutes, goals, assists, xG, xA, xGI, xGC). Used while Understat is under maintenance.
     - `understat`: `soccerdata.Understat` cached under `data/raw/understat/` for Top 5 leagues + shot-level xG (when `understat.com` is online).
   - Tables: `t1_matches`, `t1_team_season_stats` (FPL standings), `t1_team_match_stats` (Understat), `t1_player_season_stats`, `t1_shots` (Understat).
   - Use for: schedules, league tables, team xG summaries, player season totals (minutes, goals, xG, xA), and shot-level xG.
2. **Tier 2 — Event-Level & Spatial Data (`t2_*`)**
   - Source: StatsBomb Open Data via `statsbombpy` (`hudl/open-data`, cached under `data/raw/statsbomb/`).
   - Tables: `t2_competitions`, `t2_matches`, `t2_lineups`, `t2_events`, `t2_frames_360`, `t2_visible_areas`.
   - Use for: pass networks, progressive passes, pressing intensity (PPDA), defensive line height, 360 freeze-frames, and pitch visualizations.
3. **Provenance**
   - `ingest_metadata` records source, competition, season, table name, row count, and ingestion timestamp.

## Agent Workflow

```mermaid
flowchart TD
    Q(["User Question"]) --> R["route_query (Scope & Freshness Router)"]

    R -->|"fast (Tier 1 lookup)"| FP["fast_path (Single SQL + 1 auto-retry)"]
    FP --> END_FAST(["Answer"])

    R -->|"investigation (tactical / spatial)"| AC["availability_check (check_data_availability)"]
    AC -->|"no matching data"| SYN["synthesize (Report findings or data gap)"]
    AC -->|"data available"| HYP["hypothesize (Propose measurable hypothesis)"]

    HYP --> EXE["execute (run_sql / run_python / schema / availability)"]
    EXE --> INS["inspect_and_pivot (Evaluate verdict & evidence)"]
    INS -->|"pivot & iteration < max_iterations (6)"| HYP
    INS -->|"synthesize or max iterations reached"| SYN
    SYN --> END_INV(["Structured Tactical Breakdown"])

    subgraph DATA ["Local Data & Outputs"]
        DB[("data/soccer.duckdb (t1_* FPL/Understat, t2_* StatsBomb + 360)")]
        PLOTS[/"outputs/*.png (mplsoccer pitch plots)"/]
        TRACE[/"traces/*.jsonl (Reasoning traces)"/]
    end

    FP -.->|"read-only SQL"| DB
    AC -.->|"read-only SQL"| DB
    EXE -.->|"read-only SQL / Python"| DB
    EXE -.->|"save_chart()"| PLOTS
    R -.-> TRACE
    FP -.-> TRACE
    EXE -.-> TRACE
    INS -.-> TRACE
    SYN -.-> TRACE
```

## Repository Layout

```text
soccer-analyst/
├── pyproject.toml
├── .python-version                  # 3.12 (soccerdata requires <3.14)
├── .env.example
├── .gitignore
├── README.md
├── src/soccer_analyst/
│   ├── __init__.py
│   ├── config.py                    # pydantic-settings (LLM + paths + defaults)
│   ├── db.py                        # DuckDB connection & schema inspection
│   ├── availability.py              # check_data_availability() across Tier 1 & 2
│   ├── plotting.py                  # mplsoccer pitch visualization helpers
│   ├── cli.py                       # Typer + Rich CLI (`soccer-analyst`)
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── tier1_fpl.py             # Official PL (FPL) API -> Parquet cache
│   │   ├── tier1_understat.py       # soccerdata.Understat -> Parquet cache
│   │   ├── tier2_statsbomb.py       # statsbombpy -> Parquet cache
│   │   └── pipeline.py              # Parquet cache -> DuckDB builder
│   └── agent/                       # LangGraph tactical analyst workflow
│       ├── __init__.py
│       ├── state.py                 # Pydantic schemas + AnalystState
│       ├── llm.py                   # Model-agnostic LLMClient + GeminiLLMClient + registry
│       ├── tools.py                 # Read-only SQL, availability, schema & mplsoccer Python
│       ├── prompts.py               # Grounded schema guide & prompt builders
│       ├── trace.py                 # Append-only JSONL reasoning traces
│       └── graph.py                 # Fast Path + availability routing + cyclic loop
├── tests/
│   ├── test_ingest_transforms.py
│   ├── test_availability.py
│   ├── test_plotting.py
│   ├── test_tools.py
│   ├── test_agent.py
│   └── test_smoke.py                # Live DB, availability & shot map smoke tests
├── data/                            # gitignored local cache + soccer.duckdb
├── outputs/                         # gitignored generated pitch plots
└── traces/                          # gitignored JSONL agent traces (Step 2)
```

## CLI Usage

```bash
# Sync Tier 1 (Premier League via FPL API) and Tier 2 (StatsBomb Euro 2024) into DuckDB
uv run soccer-analyst sync

# Or ingest Tier 1 from Understat via soccerdata (when understat.com is online)
uv run soccer-analyst sync --t1-source understat --league "ENG-Premier League" --season 2627

# Rebuild DuckDB strictly from cached Parquet files (offline)
uv run soccer-analyst sync --skip-download

# Inspect DuckDB tables and schemas
uv run soccer-analyst tables

# Check data availability across Tier 1 and Tier 2
uv run soccer-analyst availability --team Spain --competition Euro --season 2024

# Run smoke test and export outputs/smoke_test_pitch.png
uv run soccer-analyst smoke-test

# Ask a factual Tier 1 question (Fast Path)
uv run soccer-analyst ask "How many minutes and xG does Bukayo Saka have this season?"

# Ask a tactical/spatial Tier 2 question (Cyclic Investigation Loop)
uv run soccer-analyst ask "Why did England lose midfield control after the 60th minute against Spain in Euro 2024?" --verbose

# Ask about an uncovered match (reports data gap without hallucinating)
uv run soccer-analyst ask "Show Inter Miami's pass network in MLS 2024"
```

## Agent Configuration

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Optionally override `GEMINI_MODEL` (default `gemini-2.5-flash`) or register another provider via `register_llm_provider()` in `src/soccer_analyst/agent/llm.py`. Full reasoning traces are persisted as JSONL under `traces/`.
