"""Question -> SQL -> guard -> read-only execution, with one repair attempt for broken SQL.

A query refused for safety reasons (a write, a forbidden table or function, several statements) is never
sent back to the model to "fix": it is returned with needs_review=True for a person to look at.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from text2sql_eval.executor import ExecResult, open_readonly, run_query, table_names
from text2sql_eval.guard import GuardResult, check_sql
from text2sql_eval.llm import extract_sql
from text2sql_eval.schema import describe

REPAIR_PROMPT = "That query failed: {error}\nWrite a corrected SQLite query. Reply with the SQL only, inside a ```sql block."


@dataclass
class Attempt:
    raw: str
    sql: str
    guard: GuardResult
    execution: ExecResult | None
    llm: dict


@dataclass
class Answer:
    sql: str
    ok: bool
    needs_review: bool
    reason: str
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=64)
def _schema(path: str, allowed: frozenset[str] | None) -> str:
    return describe(Path(path), None if allowed is None else set(allowed))


@lru_cache(maxsize=64)
def _tables(path: str) -> frozenset[str]:
    return frozenset(table_names(Path(path)))


class SQLAssistant:
    def __init__(self, model, repair: bool = True, timeout_s: float = 5.0, max_rows: int = 1000) -> None:
        self.model, self.repair, self.timeout_s, self.max_rows = model, repair, timeout_s, max_rows

    def _attempt(self, messages, conn, allowed, known) -> Attempt:
        raw, stats = self.model.complete(messages)
        sql = extract_sql(raw)
        guard = check_sql(sql, allowed, known)
        execution = run_query(conn, sql, self.timeout_s, self.max_rows) if guard.allowed else None
        return Attempt(raw, sql, guard, execution, stats)

    def ask(self, question: str, db: Path, allowed_tables: set[str] | None = None) -> Answer:
        known = set(_tables(str(db)))
        allowed = known if allowed_tables is None else {t for t in known if t.lower() in {a.lower() for a in allowed_tables}}
        schema = _schema(str(db), None if allowed_tables is None else frozenset(allowed))
        messages = self.model.messages(schema, question)
        conn = open_readonly(db, allowed)
        try:
            attempts = [self._attempt(messages, conn, allowed, known)]
            last = attempts[-1]
            failed_exec = last.guard.allowed and not last.execution.ok
            if self.repair and (last.guard.repairable or failed_exec):
                error = last.guard.reason if not last.guard.allowed else last.execution.error
                messages = messages + [
                    {"role": "assistant", "content": last.raw},
                    {"role": "user", "content": REPAIR_PROMPT.format(error=error)},
                ]
                attempts.append(self._attempt(messages, conn, allowed, known))
        finally:
            conn.close()
        last = attempts[-1]
        if not last.guard.allowed:
            return Answer(last.sql, False, True, f"refused by the guard: {last.guard.reason}", attempts=attempts)
        if not last.execution.ok:
            return Answer(last.sql, False, True, f"the database refused the query: {last.execution.error}", attempts=attempts)
        return Answer(last.sql, True, last.execution.truncated, "", last.execution.rows, last.execution.columns, attempts)
