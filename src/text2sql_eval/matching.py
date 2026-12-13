"""Execution match: a generated query is correct when it returns the same rows as the gold query.

Rows are compared as multisets unless the gold query sorts its output, in which case order matters.
Column order may differ (up to 5 columns), integers equal to floats count as equal and floats are
rounded to 4 decimals. As in every execution-based metric, a wrong query can match by chance,
for example when the gold result is empty.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations

import sqlglot
from sqlglot import exp


def _norm(v):
    if isinstance(v, float):
        return int(v) if v.is_integer() else round(v, 4)
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return v


def _rows(rows, order=None):
    return [tuple(_norm(r[i]) for i in (order or range(len(r)))) for r in rows]


def gold_is_ordered(gold_sql: str) -> bool:
    try:
        root = sqlglot.parse_one(gold_sql, dialect="sqlite")
    except sqlglot.errors.ParseError:
        return "order by" in gold_sql.lower()
    return root.args.get("order") is not None


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if any(len(r) != width for r in pred):
        return False
    target = _rows(gold)
    orders = [None] if width > 5 else [None, *permutations(range(width))]
    for order in orders:
        candidate = _rows(pred, order)
        if (candidate == target) if ordered else (Counter(candidate) == Counter(target)):
            return True
    return False
