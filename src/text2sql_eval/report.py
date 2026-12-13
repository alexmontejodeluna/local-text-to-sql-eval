"""Collect the cached runs into results/metrics.json and the CSV files published with the repo."""

from __future__ import annotations

import csv
import json

from text2sql_eval.benchmark import CACHE, compare_languages, summarise_accuracy, summarise_safety
from text2sql_eval.data import RESULTS_DIR


def _load_accuracy() -> list[dict]:
    records = []
    for path in sorted(CACHE.glob("*_*.jsonl")):
        for line in path.read_text().splitlines():
            records.append(json.loads(line))
    return records


def write_report() -> dict:
    records = _load_accuracy()
    models = sorted({r["model"] for r in records})
    metrics = {"accuracy": summarise_accuracy(records), "languages": {}, "guard": None, "safety": {}}
    for m in models:
        cmp = compare_languages(records, m)
        metrics["languages"][m] = {k: v for k, v in cmp.items() if not k.endswith("_ids")}
        rows = {(r["id"], r["lang"]): r for r in records if r["model"] == m}
        with (RESULTS_DIR / f"spanish_misses_{m}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "db_id", "hardness", "question_en", "question_es", "gold_sql", "sql_en", "sql_es", "text_value_differs"])
            for i in cmp["only_english_ids"]:
                en, es = rows[(i, "en")], rows[(i, "es")]
                w.writerow([i, es["db_id"], es["hardness"], en["question"], es["question"], es["gold_sql"],
                            en["attempts"][-1]["sql"], es["attempts"][-1]["sql"], i in set(cmp["value_miss_ids"])])
        with (RESULTS_DIR / f"predictions_{m}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "lang", "db_id", "hardness", "question", "gold_sql", "sql_first", "correct_first",
                        "sql_final", "correct_final", "repaired", "error_final"])
            for r in sorted((r for r in records if r["model"] == m), key=lambda r: (r["lang"], r["id"])):
                a0, a1 = r["attempts"][0], r["attempts"][-1]
                w.writerow([r["id"], r["lang"], r["db_id"], r["hardness"], r["question"], r["gold_sql"], a0["sql"],
                            a0["correct"], a1["sql"], a1["correct"], r["repaired"], a1["guard_reason"] or a1["exec_error"]])
    guard = RESULTS_DIR / "guard_false_refusals.json"
    if guard.exists():
        g = json.loads(guard.read_text())
        metrics["guard"] = {k: v for k, v in g.items() if not isinstance(v, list)}
    for path in sorted(RESULTS_DIR.glob("safety_*.json")):
        model = path.stem.removeprefix("safety_")
        metrics["safety"][model] = summarise_safety(json.loads(path.read_text()))
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics
