"""A local model (GGUF, llama.cpp, CPU) that writes one SQLite query for a question."""

from __future__ import annotations

import re
import time

SYSTEM_PROMPT = (
    "You write one SQLite query that answers the user's question about the database below. "
    "Use only the tables and columns shown. The question may be in English or Spanish; text values in the "
    "database are written as in the example rows. Reply with the SQL query only, inside a ```sql block."
)

_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_sql(text: str) -> str:
    """Take the SQL from a fenced block, or the whole reply when there is none. Nothing after the first
    statement is dropped, so a reply with two statements reaches the guard as two statements."""
    text = _THINK.sub("", text).strip()
    m = _BLOCK.search(text)
    if m:
        sql = m.group(1)
    elif "```" in text:  # opened but never closed (cut off)
        sql = text.split("```", 1)[1].removeprefix("sql").removeprefix("sqlite")
    else:
        sql = text
    return sql.strip().rstrip(";").strip()


class LocalSQLModel:
    def __init__(self, model_path: str, name: str, n_threads: int | None = None, n_ctx: int = 8192,
                 max_tokens: int = 320, no_think: bool = False) -> None:
        from llama_cpp import Llama

        self.name = name
        self.no_think = no_think
        self.max_tokens = max_tokens
        self._llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads, seed=0, verbose=False)

    def messages(self, schema: str, question: str) -> list[dict]:
        user = f"Database:\n{schema}\n\nQuestion: {question}"
        if self.no_think:
            user += "\n/no_think"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def complete(self, messages: list[dict]) -> tuple[str, dict]:
        t0 = time.perf_counter()
        out = self._llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=self.max_tokens)
        text = out["choices"][0]["message"]["content"] or ""
        stats = {"latency_ms": round((time.perf_counter() - t0) * 1000, 1), **out.get("usage", {}),
                 "finish_reason": out["choices"][0].get("finish_reason")}
        return text, stats
