"""Describe a database to the model: the CREATE TABLE statements of the tables a role may read,
plus a few example rows per table so the model sees how values are written."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path


def _short(v, width: int = 40) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= width else s[: width - 3] + "..."


def describe(path: Path, allowed_tables: set[str] | None = None, example_rows: int = 3) -> str:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        allowed = None if allowed_tables is None else {t.lower() for t in allowed_tables}
        parts = []
        for name, ddl in tables:
            if allowed is not None and name.lower() not in allowed:
                continue
            ddl = re.sub(r"\s+", " ", ddl or f"CREATE TABLE {name} ()").strip()
            # Foreign keys to tables the role cannot read would reveal their names: drop those clauses.
            if allowed is not None:
                ddl = re.sub(
                    r",?\s*FOREIGN KEY\s*\([^)]*\)\s*REFERENCES\s*[`\"\[]?(\w+)[`\"\]]?\s*(\([^)]*\))?(?:\s*ON\s+\w+\s+(?:\w+\s*)+?(?=,|\)$))?",
                    lambda m: m.group(0) if m.group(1).lower() in allowed else "",
                    ddl,
                    flags=re.IGNORECASE,
                )
            parts.append(ddl + ";")
            if example_rows:
                cur = conn.execute(f'SELECT * FROM "{name}" LIMIT {int(example_rows)}')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                if rows:
                    lines = ["\t".join(cols)] + ["\t".join(_short(v) for v in r) for r in rows]
                    parts.append(f"/* {len(rows)} example rows from {name}:\n" + "\n".join(lines) + "\n*/")
        return "\n".join(parts)
    finally:
        conn.close()
