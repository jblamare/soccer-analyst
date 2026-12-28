"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for soccer-analyst."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    llm_provider: str = Field(default="gemini", alias="LLM_PROVIDER")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    db_path: Path = Field(default=Path("data/soccer.duckdb"), alias="SOCCER_ANALYST_DB_PATH")
    raw_dir: Path = Field(default=Path("data/raw"), alias="SOCCER_ANALYST_RAW_DIR")
    outputs_dir: Path = Field(default=Path("outputs"), alias="SOCCER_ANALYST_OUTPUTS_DIR")
    traces_dir: Path = Field(default=Path("traces"), alias="SOCCER_ANALYST_TRACES_DIR")

    # Default ingestion targets
    default_t1_source: str = "fpl"  # "fpl" (live PL API) or "understat" (soccerdata)
    default_t1_league: str = "ENG-Premier League"
    default_t1_season: str = "2627"
    default_t2_competition_id: int = 55  # UEFA Euro
    default_t2_season_id: int = 282  # 2024


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
