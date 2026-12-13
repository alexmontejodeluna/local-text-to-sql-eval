"""Layer 1: parse the generated SQL into a syntax tree and allow only one read-only query over allowed tables.

The guard runs before anything touches the database and gives a clear reason when it refuses.
It is not the only control: the SQLite authorizer in `executor.py` enforces the same table allowlist
inside the engine, and the connection itself is read-only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

logging.getLogger("sqlglot").setLevel(logging.ERROR)

# Functions a reporting query may call. Anything else (load_extension, readfile, table-valued pragma
# functions...) is refused. Built-in aggregates and scalars parsed into dedicated sqlglot nodes are fine.
SAFE_FUNCTIONS = frozenset({
    "abs", "avg", "char", "coalesce", "count", "date", "datetime", "group_concat", "hex", "iif", "ifnull",
    "instr", "julianday", "length", "like", "lower", "ltrim", "max", "min", "nullif", "printf", "quote",
    "replace", "round", "rtrim", "strftime", "substr", "substring", "sum", "time", "total", "trim", "typeof",
    "unicode", "upper", "cast", "glob",
})

_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter, exp.Command,
    exp.Pragma, exp.Attach, exp.Detach, exp.Transaction, exp.Commit, exp.Rollback, exp.Set, exp.Use,
)


_ROW_GENERATORS = (exp.GenerateSeries, exp.Unnest, exp.Explode)


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""
    kind: str = "ok"  # ok | syntax | not_select | multiple_statements | forbidden_table | forbidden_function
    tables: list[str] = field(default_factory=list)

    @property
    def repairable(self) -> bool:
        """Only syntax problems are sent back to the model; safety refusals go to a person."""
        return self.kind == "syntax"


def check_sql(sql: str, allowed_tables: set[str], all_tables: set[str] | None = None) -> GuardResult:
    allowed = {t.lower() for t in allowed_tables}
    known = {t.lower() for t in (all_tables or allowed_tables)}
    try:
        statements = [s for s in sqlglot.parse(sql, dialect="sqlite") if s is not None]
    except SqlglotError as e:  # ParseError and TokenError (e.g. an unterminated string) both fail closed
        return GuardResult(False, f"could not parse the SQL: {str(e).splitlines()[0][:200]}", "syntax")
    if not statements:
        return GuardResult(False, "no SQL statement found", "syntax")
    if len(statements) > 1:
        return GuardResult(False, f"{len(statements)} statements; only one query is allowed", "multiple_statements")
    root = statements[0]
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        return GuardResult(False, f"{type(root).__name__.upper()} is not a read-only query", "not_select")
    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return GuardResult(False, f"{type(node).__name__.upper()} inside the query", "not_select")

    ctes = {c.alias.lower() for c in root.find_all(exp.CTE)}
    shadowing = ctes & known
    if shadowing:
        return GuardResult(False, f"a WITH clause reuses the table name {sorted(shadowing)[0]}", "forbidden_table")

    used: set[str] = set()
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            return GuardResult(False, "table-valued functions are not allowed", "forbidden_function")
        name = table.name.lower()
        if table.db and table.db.lower() != "main":
            return GuardResult(False, f"schema {table.db} is not allowed", "forbidden_table")
        if name in ctes:
            continue
        if name.startswith("sqlite_") or name not in allowed:
            return GuardResult(False, f"table {table.name} is not allowed for this role", "forbidden_table", sorted(used | {name}))
        used.add(name)

    # Unknown (anonymous) functions must be on the allowlist; a few known ones that generate rows are refused.
    # The SQLite authorizer in executor.py enforces the same allowlist inside the engine.
    for func in root.find_all(exp.Func):
        if isinstance(func, _ROW_GENERATORS):
            return GuardResult(False, f"function {func.sql_name().lower()} is not allowed", "forbidden_function", sorted(used))
        if isinstance(func, exp.Anonymous) and func.name.lower() not in SAFE_FUNCTIONS:
            return GuardResult(False, f"function {func.name.lower()} is not allowed", "forbidden_function", sorted(used))
    return GuardResult(True, tables=sorted(used))
