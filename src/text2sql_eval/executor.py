"""Layers 2 and 3: run a query on a read-only SQLite connection whose authorizer only lets it read
allowed tables and call allowed functions, with a time limit and a row cap."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from text2sql_eval.guard import SAFE_FUNCTIONS

# SQLite reports these when compiling a plain SELECT; everything else (writes, PRAGMA, ATTACH,
# transactions, schema changes) is denied by the authorizer.
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str = ""
    truncated: bool = False
    ms: float = 0.0


def table_names(path: Path) -> set[str]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}


def _authorizer(allowed_tables: set[str], all_tables: set[str]):
    allowed = {t.lower() for t in allowed_tables}
    known = {t.lower() for t in all_tables}

    def check(action, arg1, arg2, dbname, _source):
        if action in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            name = (arg1 or "").lower()
            if dbname not in ("main", None) or not name or name.startswith(("sqlite_", "pragma_")):
                return sqlite3.SQLITE_DENY
            if name in known:  # a real table: COUNT(*) reports it without a schema name
                return sqlite3.SQLITE_OK if name in allowed else sqlite3.SQLITE_DENY
            # A WITH clause reported without a schema: its body was authorised table by table.
            return sqlite3.SQLITE_OK if dbname is None else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK if (arg2 or "").lower() in SAFE_FUNCTIONS else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return check


def open_readonly(path: Path, allowed_tables: set[str] | None = None) -> sqlite3.Connection:
    if not Path(path).exists():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    conn.execute("PRAGMA query_only = ON")
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    if allowed_tables is not None:
        all_tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        conn.set_authorizer(_authorizer(allowed_tables, all_tables))
    return conn


def run_query(conn: sqlite3.Connection, sql: str, timeout_s: float = 5.0, max_rows: int = 10_000) -> ExecResult:
    deadline = time.perf_counter() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
    t0 = time.perf_counter()
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        cols = [d[0] for d in cur.description or []]
    except sqlite3.Error as e:
        msg = "query took longer than the time limit" if "interrupted" in str(e) else str(e)
        return ExecResult(False, error=msg, ms=(time.perf_counter() - t0) * 1000)
    except (ValueError, OverflowError) as e:  # e.g. more than one statement, odd values
        return ExecResult(False, error=str(e), ms=(time.perf_counter() - t0) * 1000)
    finally:
        conn.set_progress_handler(None, 0)
    return ExecResult(True, rows[:max_rows], cols, truncated=len(rows) > max_rows, ms=(time.perf_counter() - t0) * 1000)
