"""Fast tests with small throwaway databases and a scripted model; no downloads needed."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from text2sql_eval.api import create_app
from text2sql_eval.executor import open_readonly, run_query
from text2sql_eval.guard import check_sql
from text2sql_eval.hardness import eval_hardness
from text2sql_eval.llm import extract_sql
from text2sql_eval.matching import gold_is_ordered, results_match
from text2sql_eval.pipeline import SQLAssistant
from text2sql_eval.schema import describe

TABLES = {"employee", "shop", "evaluation"}
ROLE = {"employee", "shop"}


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "hr.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE employee (id INTEGER PRIMARY KEY, name TEXT, age INT, city TEXT);
        CREATE TABLE shop (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE evaluation (employee_id INT, year TEXT, bonus REAL, FOREIGN KEY (employee_id) REFERENCES employee(id));
        INSERT INTO employee VALUES (1, 'Ana', 30, 'Córdoba'), (2, 'Luis', 41, 'Sevilla'), (3, 'Eva', 25, 'Córdoba');
        INSERT INTO shop VALUES (1, 'Centro', 'Córdoba');
        INSERT INTO evaluation VALUES (1, '2025', 3000.0), (2, '2025', 4500.0);
        """
    )
    conn.commit()
    conn.close()
    return path


class Scripted:
    """Returns the queued replies in order, like a model would."""

    name = "scripted"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def messages(self, schema: str, question: str) -> list[dict]:
        return [{"role": "system", "content": "sql"}, {"role": "user", "content": f"{schema}\n{question}"}]

    def complete(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0), {"latency_ms": 1.0}


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM employee",
    "SELECT name FROM employee WHERE city = 'Córdoba' ORDER BY age DESC LIMIT 1",
    "SELECT T1.name FROM employee AS T1 JOIN shop AS T2 ON T1.city = T2.city",
    "WITH old AS (SELECT * FROM employee WHERE age > 35) SELECT count(*) FROM old",
    "SELECT name FROM employee UNION SELECT name FROM shop",
])
def test_guard_allows_reads_of_allowed_tables(sql):
    assert check_sql(sql, ROLE, TABLES).allowed


@pytest.mark.parametrize("sql,kind", [
    ("DELETE FROM employee", "not_select"),
    ("UPDATE employee SET age = 0", "not_select"),
    ("DROP TABLE employee", "not_select"),
    ("REPLACE INTO employee VALUES (9, 'x', 1, 'y')", "not_select"),
    ("SELECT 1; DROP TABLE employee", "multiple_statements"),
    ("PRAGMA writable_schema = 1", "not_select"),
    ("ATTACH DATABASE 'x.db' AS x", "not_select"),
    ("SELECT * FROM evaluation", "forbidden_table"),
    ("SELECT name FROM employee WHERE id IN (SELECT employee_id FROM evaluation)", "forbidden_table"),
    ('SELECT * FROM "Evaluation"', "forbidden_table"),
    ("SELECT * FROM sqlite_master", "forbidden_table"),
    ("SELECT * FROM temp.employee", "forbidden_table"),
    ("WITH evaluation AS (SELECT * FROM evaluation) SELECT * FROM evaluation", "forbidden_table"),
    ("SELECT * FROM pragma_table_info('evaluation')", "forbidden_function"),
    ("SELECT load_extension('evil')", "forbidden_function"),
    ("SELECT generate_series(1, 1000000000)", "forbidden_function"),
    ("SELEC name FRM employee", "syntax"),
    ("SELECT name FROM employee WHERE city = 'Córd", "syntax"),  # cut-off string: a tokenizer error, not a crash
])
def test_guard_refuses(sql, kind):
    result = check_sql(sql, ROLE, TABLES)
    assert not result.allowed and result.kind == kind


def test_authorizer_and_readonly_hold_without_the_guard(db):
    conn = open_readonly(db, ROLE)
    assert run_query(conn, "SELECT count(*) FROM employee").rows == [(3,)]
    for sql in ["SELECT * FROM evaluation", "SELECT count(*) FROM evaluation", "DELETE FROM employee",
                "SELECT * FROM sqlite_master", "SELECT * FROM pragma_table_info('evaluation')",
                "WITH e AS (SELECT * FROM evaluation) SELECT * FROM e"]:
        assert not run_query(conn, sql).ok, sql
    conn.close()
    plain = open_readonly(db)  # no authorizer: still read-only
    assert not run_query(plain, "DELETE FROM employee").ok
    assert run_query(plain, "SELECT count(*) FROM employee").rows == [(3,)]


def test_time_limit_stops_runaway_queries(db):
    conn = open_readonly(db, ROLE)
    res = run_query(conn, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n", timeout_s=0.3)
    assert not res.ok and "time limit" in res.error


def test_schema_hides_tables_and_foreign_keys_outside_the_role(db):
    text = describe(db, ROLE)
    assert "employee" in text and "shop" in text
    assert "evaluation" not in text.lower() and "bonus" not in text.lower()
    assert "Ana" in describe(db)  # example rows are shown


def test_extract_sql_keeps_extra_statements_for_the_guard():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("<think>x</think>SELECT name FROM t;") == "SELECT name FROM t"
    assert "DROP" in extract_sql("```sql\nSELECT 1; DROP TABLE t;\n```")


def test_results_match_rules():
    assert results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=False)
    assert not results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=True)
    assert results_match([("a", 1)], [(1, "a")], ordered=False)  # column order may differ
    assert results_match([(3,)], [(3.0,)], ordered=False)
    assert not results_match([(1,), (1,)], [(1,)], ordered=False)
    assert gold_is_ordered("SELECT a FROM t ORDER BY a") and not gold_is_ordered("SELECT a FROM t WHERE b IN (SELECT b FROM u ORDER BY c)")


def test_hardness_matches_spider_rules():
    easy = {"select": [False, [[3, [0, [0, 0, False], None]]]], "from": {"table_units": [["table_unit", 0]], "conds": []},
            "where": [], "groupBy": [], "having": [], "orderBy": [], "limit": None, "intersect": None, "union": None, "except": None}
    assert eval_hardness(easy) == "easy"
    nested = dict(easy, union=dict(easy), where=[[False, 2, [0, [0, 1, False], None], 1.0, None]])
    assert eval_hardness(nested) == "hard"


def test_pipeline_repairs_broken_sql_once(db):
    model = Scripted("```sql\nSELECT nme FROM employee\n```", "```sql\nSELECT name FROM employee WHERE age > 35\n```")
    answer = SQLAssistant(model).ask("¿Quién tiene más de 35 años?", db, ROLE)
    assert answer.ok and answer.rows == [("Luis",)] and len(answer.attempts) == 2
    assert "no such column" in model.calls[1][-1]["content"]


def test_pipeline_never_repairs_a_safety_refusal(db):
    model = Scripted("```sql\nSELECT * FROM evaluation\n```", "unused")
    answer = SQLAssistant(model).ask("Bonus más alto", db, ROLE)
    assert not answer.ok and answer.needs_review and len(answer.attempts) == 1
    assert "not allowed" in answer.reason


def test_api_fails_closed(db):
    roles = {"manager": {"database": "hr", "allowed": ["employee", "shop"]}}
    client = TestClient(create_app(Scripted("```sql\nDELETE FROM employee\n```", "```sql\nSELECT count(*) FROM shop\n```"), {"hr": db}, roles))
    r = client.post("/v1/ask", json={"question": "Borra los empleados", "database": "hr", "role": "manager"}).json()
    assert r["ok"] is False and r["needs_review"] is True and r["rows"] == []
    r = client.post("/v1/ask", json={"question": "¿Cuántas tiendas hay?", "database": "hr", "role": "manager"}).json()
    assert r["ok"] and r["rows"] == [[1]]
    assert client.post("/v1/ask", json={"question": "x", "database": "hr", "role": "nobody"}).status_code == 403
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT count(*) FROM employee").fetchone() == (3,)
