"""Shared prompt templates and SQLite schema formatting utilities."""

import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given a database schema and a question, "
    "output ONLY the valid SQLite SQL query. No explanation, no markdown."
)

TEXT_TYPE_HINTS = ("TEXT", "CHAR", "CLOB")
DEFAULT_EXCLUDED_COL_HINTS = (
    "email",
    "phone",
    "mobile",
    "password",
    "passwd",
    "secret",
    "token",
    "ssn",
    "credit_card",
    "address",
)


def load_jsonl(path: str | Path) -> List[Dict]:
    """Read a JSONL file into a list of dictionaries."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_db_path(db_dir: str | Path, db_id: str) -> Path:
    """Return the expected SQLite file path for a Spider database ID."""
    return Path(db_dir) / db_id / f"{db_id}.sqlite"


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def extract_ddl_schema(db_path: str | Path) -> str:
    """Extract CREATE TABLE DDL statements from a SQLite database in read-only mode."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")

    conn = _connect_readonly(path)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL"
        ).fetchall()
        return "\n\n".join(row[0].strip().rstrip(";") + ";" for row in rows)
    finally:
        conn.close()


def collect_sample_values(
    db_path: str | Path,
    max_vals: int = 5,
    max_chars: int = 30,
    excluded_hints: Iterable[str] = DEFAULT_EXCLUDED_COL_HINTS,
) -> Dict[str, List[str]]:
    """Collect up to max_vals distinct non-empty text values per non-PK column."""
    path = Path(db_path)
    if not path.is_file():
        return {}

    hints = tuple(h.lower() for h in excluded_hints)
    samples: Dict[str, List[str]] = {}
    conn = _connect_readonly(path)
    try:
        cur = conn.cursor()
        tables = [
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        for table in tables:
            q_table = '"' + table.replace('"', '""') + '"'
            cols = cur.execute(f"PRAGMA table_info({q_table})").fetchall()
            for _, col_name, col_type, _, _, is_pk in cols:
                if is_pk:
                    continue
                low_col = col_name.lower()
                if any(h in low_col for h in hints):
                    continue
                upper_type = (col_type or "").upper()
                if not any(t in upper_type for t in TEXT_TYPE_HINTS):
                    continue
                q_col = '"' + col_name.replace('"', '""') + '"'
                rows = cur.execute(
                    f"SELECT DISTINCT {q_col} FROM {q_table} "
                    f"WHERE {q_col} IS NOT NULL AND TRIM(CAST({q_col} AS TEXT)) != '' "
                    f"LIMIT ?",
                    (max_vals,),
                ).fetchall()
                vals = [str(r[0]).replace("\n", " ")[:max_chars] for r in rows]
                if vals:
                    samples[f"{table}.{col_name}"] = vals
    finally:
        conn.close()
    return samples


def append_sample_values(
    ddl_schema: str,
    db_path: str | Path,
    max_vals: int = 5,
    max_chars: int = 30,
) -> str:
    """Append safe sample cell values as SQL comments below the DDL schema."""
    samples = collect_sample_values(db_path, max_vals=max_vals, max_chars=max_chars)
    if not samples:
        return ddl_schema

    lines = [ddl_schema.rstrip(), "", "-- Sample values (for literal grounding):"]
    for col_key, vals in samples.items():
        formatted = ", ".join(repr(v) for v in vals)
        lines.append(f"-- {col_key}: {formatted}")
    return "\n".join(lines)


def build_messages(
    schema: str,
    question: str,
    gold_sql: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build chat messages for inference or supervised fine-tuning."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
    ]
    if gold_sql is not None:
        messages.append({"role": "assistant", "content": gold_sql})
    return messages
