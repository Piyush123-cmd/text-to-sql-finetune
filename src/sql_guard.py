"""Read-only SQLite safety guard and SQL extraction utilities."""

import re
import sqlite3
import time
from typing import Any, List, Optional, Tuple

BLOCKED_KEYWORDS = (
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REPLACE|REINDEX)\b"
)


def extract_sql(raw_text: str) -> str:
    """Strip optional markdown code fences and leading language labels."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", raw_text, flags=re.IGNORECASE | re.DOTALL)
    sql = match.group(1) if match else raw_text
    return re.sub(r"^\s*sql\s*\n", "", sql, flags=re.IGNORECASE).strip()


def is_safe_readonly_sql(sql: str) -> Tuple[bool, str]:
    """Verify that a SQL string is a single read-only SELECT or WITH statement."""
    if not sql or not sql.strip():
        return False, "Empty SQL"

    cleaned = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
    cleaned = cleaned.strip().rstrip(";").strip()

    if not cleaned:
        return False, "Empty SQL after cleaning"
    if ";" in cleaned:
        return False, "Multiple statements not allowed"
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        return False, "Only SELECT/WITH queries are allowed"

    bad = re.search(BLOCKED_KEYWORDS, cleaned, flags=re.IGNORECASE)
    if bad:
        return False, f"Blocked keyword: {bad.group(1).upper()}"
    return True, "OK"


def execute_readonly_sql(
    db_path: str,
    sql: str,
    timeout_sec: float = 2.0,
) -> Tuple[bool, Optional[List[Tuple[Any, ...]]], Optional[str]]:
    """Execute a validated SQL query in SQLite read-only mode with a strict timeout."""
    ok, reason = is_safe_readonly_sql(sql)
    if not ok:
        return False, None, f"BLOCKED: {reason}"

    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        deadline = time.monotonic() + timeout_sec
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        rows = conn.execute(sql).fetchall()
        return True, rows, None
    except Exception as exc:
        return False, None, str(exc)
    finally:
        if conn is not None:
            conn.close()
