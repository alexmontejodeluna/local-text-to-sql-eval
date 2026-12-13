"""Spider difficulty levels (easy, medium, hard, extra), computed from the parsed gold SQL.

Adapted from the official Spider evaluation script (taoyds/spider, Apache-2.0), including its quirks,
so the split matches the published one for the dev set: 248 easy, 446 medium, 174 hard, 166 extra.
"""

from __future__ import annotations

_NONE_AGG = 0  # index of "none" in Spider's AGG_OPS
_LIKE = 9  # index of "like" in Spider's WHERE_OPS


def _has_agg(unit) -> bool:
    return unit[0] != _NONE_AGG


def _count_agg(units) -> int:
    return sum(1 for u in units if _has_agg(u))


def _nested(sql: dict) -> list[dict]:
    out = []
    for cond in sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]:
        if isinstance(cond[3], dict):
            out.append(cond[3])
        if isinstance(cond[4], dict):
            out.append(cond[4])
    for key in ("intersect", "except", "union"):
        if sql[key] is not None:
            out.append(sql[key])
    return out


def _component1(sql: dict) -> int:
    count = sum(bool(sql[k]) for k in ("where", "groupBy", "orderBy"))
    count += sql["limit"] is not None
    if sql["from"]["table_units"]:
        count += len(sql["from"]["table_units"]) - 1
    connectors = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]
    count += sum(1 for t in connectors if t == "or")
    conds = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    count += sum(1 for c in conds if c[1] == _LIKE)
    return count


def _others(sql: dict) -> int:
    agg = _count_agg(sql["select"][1]) + _count_agg(sql["where"][::2]) + _count_agg(sql["groupBy"])
    if sql["orderBy"]:
        agg += _count_agg([u[1] for u in sql["orderBy"][1] if u[1]] + [u[2] for u in sql["orderBy"][1] if u[2]])
    agg += _count_agg(sql["having"])
    return (agg > 1) + (len(sql["select"][1]) > 1) + (len(sql["where"]) > 1) + (len(sql["groupBy"]) > 1)


def eval_hardness(sql: dict) -> str:
    c1, c2, others = _component1(sql), len(_nested(sql)), _others(sql)
    if c1 <= 1 and others == 0 and c2 == 0:
        return "easy"
    if (others <= 2 and c1 <= 1 and c2 == 0) or (c1 <= 2 and others < 2 and c2 == 0):
        return "medium"
    if (others > 2 and c1 <= 2 and c2 == 0) or (2 < c1 <= 3 and others <= 2 and c2 == 0) or (c1 <= 1 and others == 0 and c2 <= 1):
        return "hard"
    return "extra"
