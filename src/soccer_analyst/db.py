"""DuckDB connection, schema inspection, and column-name helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb


def clean_col_name(col: str) -> str:
    """Convert raw column headers into clean, SQL-safe snake_case identifiers."""
    stripped = str(col).strip()
    s = stripped.replace("#", "_num").replace("%", "_pct").replace("?", "")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    if s and s[0].isdigit():
        s = f"c_{s}"
    return s or "col"


def connect(db_path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection, creating parent directories for writable connections."""
    path = Path(db_path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        raise FileNotFoundError(
            f"Database not found at {path}. Run `soccer-analyst sync` first."
        )
    return duckdb.connect(str(path), read_only=read_only)


def list_tables_and_schemas(conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Return row counts and column metadata for every base table in the main schema."""
    table_names = [
        row[0]
        for row in conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        ).fetchall()
    ]
    tables: list[dict[str, Any]] = []
    for name in table_names:
        quoted = '"' + name.replace('"', '""') + '"'
        row_count = int(conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
        columns = [
            (col_name, col_type)
            for col_name, col_type in conn.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'main' AND table_name = ?
                ORDER BY ordinal_position
                """,
                [name],
            ).fetchall()
        ]
        tables.append(
            {
                "name": name,
                "row_count": row_count,
                "columns": columns,
            }
        )
    return tables
