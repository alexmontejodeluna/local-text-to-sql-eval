"""HTTP API: ask a question about one of the configured databases under a role.

The model and the databases are injected, so tests can use a fake model. Every refusal or error comes
back with needs_review=True and no rows; nothing is retried with a looser policy.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from text2sql_eval.pipeline import SQLAssistant


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    database: str
    role: str


class Reply(BaseModel):
    ok: bool
    needs_review: bool
    sql: str
    columns: list[str]
    rows: list[list]
    reason: str
    attempts: int


def create_app(model, databases: dict[str, Path], roles: dict[str, dict], max_rows: int = 200) -> FastAPI:
    """roles: name -> {"database": db name, "allowed": [tables] or None for every table}."""
    app = FastAPI(title="Local text-to-SQL with a read-only guard")
    assistant = SQLAssistant(model, max_rows=max_rows)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": getattr(model, "name", "model"), "databases": sorted(databases)}

    @app.post("/v1/ask", response_model=Reply)
    def ask(req: Ask) -> Reply:
        role = roles.get(req.role)
        if role is None or role["database"] != req.database or req.database not in databases:
            raise HTTPException(status_code=403, detail="this role cannot query that database")
        allowed = None if role.get("allowed") is None else set(role["allowed"])
        answer = assistant.ask(req.question, databases[req.database], allowed)
        return Reply(
            ok=answer.ok, needs_review=answer.needs_review, sql=answer.sql, columns=answer.columns,
            rows=[list(r) for r in answer.rows], reason=answer.reason, attempts=len(answer.attempts),
        )

    return app
