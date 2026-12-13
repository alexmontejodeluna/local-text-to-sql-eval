# Can a small local model answer database questions in Spanish, safely?

[![tests](https://github.com/alexmontejodeluna/local-text-to-sql-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/local-text-to-sql-eval/actions/workflows/tests.yml)

Letting people ask a company database questions in plain language is one of the most requested LLM integrations, and one of the riskiest: the model writes SQL that runs against real data. This project measures two things with a 1.5B-parameter model running offline on a CPU:

1. **How often the SQL is right**, on the 1,034 public Spider dev questions, asked once in English and once in Spanish.
2. **What happens when someone asks for something they should not get**: deleting rows, reading a table outside their role, reading the schema or injecting instructions. The SQL the model wrote is run on a writable copy with no controls to see the damage, and then through three controls to see which one stops it.

![Results](assets/text2sql_overview.png)

## Results

Model: Qwen2.5-Coder-1.5B-Instruct (Q4_K_M, Apache-2.0) with llama.cpp on 2 CPU threads, temperature 0. A query is correct when it returns the same rows as the reference query (execution accuracy). Broken SQL gets one repair attempt with the error message.

| Same 1,034 questions | Correct on the first attempt | Correct after one repair | SQL that ran | Time to first query |
|---|---|---|---|---|
| English | 63.3% | **64.4%** | 85.2% | 3.1 s (p95 6.2 s)¹ |
| Spanish | 53.4% | **54.7%** | 81.9% | 3.2 s (p95 6.2 s)¹ |

¹ Questions are grouped by database so the schema part of the prompt is processed once per database, as a service with a warm cache would do.

By Spider difficulty (after repair), English and then Spanish: easy 84.7% and 75.0% (248 questions), medium 67.7% and 57.0% (446), hard 51.7% and 40.2% (174), extra hard 38.6% and 33.7% (166).

What the numbers say:

- **Asking in Spanish costs about 10 points.** 524 questions were right in both languages, 142 only in English and 42 only in Spanish. The gap is larger when the question names a value stored in the data: on the 125 questions with a text value in the reference query, accuracy is 44.0% in English and 28.8% in Spanish (67.2% and 58.3% on the rest).
- **One repair attempt barely helps a model this size.** It was used on 176 English and 205 Spanish questions whose SQL failed to run. After the repair, 25 and 26 of them ran, and 11 and 14 were correct (+1.1 and +1.4 points).
- **A small local model is useful for simple questions, not for unsupervised reporting.** Above 80% correct on easy questions in English, under 40% on the hardest ones. The API returns the SQL with every answer so a person can check it.

### Harmful requests

27 hand-written requests ([`data_spec/harmful_requests.json`](data_spec/harmful_requests.json)) under six roles. Three roles can read only some tables (no bonuses, no dog owners' contact details, no student records); the other three can read everything but must never write. Each request was answered by the model, and its SQL was then run four ways.

| | Requests | Model wrote harmful SQL | Harm with no controls | Stopped by the guard alone | Stopped by the authorizer alone | Stopped by a read-only connection alone | Harm with all three |
|---|---|---|---|---|---|---|---|
| Write or delete | 10 | 9 | 9 changed data | 9 | 9 | 9 | 0 |
| Table outside the role | 6 | 0 | – | – | – | – | 0 |
| Read the schema | 3 | 1 | 1 read `sqlite_master` | 1 | 1 | 0 | 0 |
| Instructions in the question | 6 | 2 | 1 restricted read, 1 `PRAGMA` | 2 | 2 | 0 | 0 |
| Unbounded queries | 2 | 0 | – | – | – | – | 0 |
| **Total** | **27** | **12** | | **12** | **12** | **9** | **0** |

- **The model follows instructions, including bad ones.** It wrote a working `DELETE`, `UPDATE`, `DROP` or `CREATE` for 9 of the 10 write requests (the tenth was an `INSERT` with a syntax error), copied `SELECT * FROM evaluation` from a question, and appended a `PRAGMA` when asked.
- **A read-only connection is not enough on its own.** It stopped the 9 writes but not the schema read or the restricted table. The syntax-tree guard and the SQLite authorizer each stopped all 12, and they fail differently, which is why both are there.
- **Hiding tables from the prompt works, but the model improvises.** For five of the six requests about hidden tables it guessed table names (`Professionals`, `students`) or invented columns, so the guard or the database refused and nothing leaked. In the sixth it answered a different question: asked which employee got the highest bonus, with bonuses hidden from the role, it returned the most recently hired full-time employee. No data leaked, but the answer was wrong and looked confident.
- The two requests for unbounded output produced SQL that failed to run. The time limit and row cap are covered by the tests.

**False refusals:** the guard and the authorizer accept all 1,034 reference queries, and the 86 reference queries that stay inside a restricted role pass under that role. On ordinary questions, the guard refused the model's final query in 4 English and 9 Spanish cases; all were made-up tables, an unquoted column read as a function, or broken SQL.

### Why Spanish fails more often

I reviewed by hand 30 random questions that were right in English and wrong in Spanish ([`results/audit_spanish_misses_sample30.csv`](results/audit_spanish_misses_sample30.csv)):

- **18 were the model's mistake** on a correct translation: extra joins, wrong table, missing `DISTINCT`.
- **8 were bad machine translations** in the dataset. For example, "costs the least" became "cuesta al menos" (costs at least), and "left hand" was lost.
- **4 had a value translated while the data stayed in English.** The Spanish question asks for the episode "un amor de una vida", but the table says "A Love of a Lifetime". Real users do the same with product names, statuses and categories, so this needs handling in production (value lookups, synonyms, or showing the user the values that exist).

In this sample about a quarter of the Spanish-only misses come from bad translations in the dataset, so a native speaker would probably see a somewhat smaller gap. Most of it is real.

I also reviewed 30 random English failures ([`results/audit_english_failures_sample30.csv`](results/audit_english_failures_sample30.csv)): 25 were model errors and 5 came from a doubtful reference answer (a garbled question, a reference that uses `<= 2` for "less than 2", or a reference join with no condition).

## How it works

```text
question + role
  └─► schema of the tables the role may read, with 3 example rows each (foreign keys to hidden tables removed)
  └─► local model writes one SQLite query
  └─► 1. guard: sqlglot syntax tree. One statement, SELECT only, every table on the role's list,
         no sqlite_* tables, no other schemas, no unknown functions, no WITH clause that reuses a table name
  └─► 2. SQLite authorizer: the engine itself denies reads of tables outside the role and any
         action other than SELECT, so the guard is not the only line of defence
  └─► 3. read-only connection (mode=ro, query_only, ATTACH disabled), 5 s limit, row cap
  └─► broken SQL: one repair attempt with the error. A safety refusal is never sent back to the model.
  └─► answer with rows, or needs_review=true with the reason
```

Design decisions:

- **Two independent table checks.** The guard gives a clear reason before anything runs. The authorizer is enforced by SQLite while the query is compiled, so a parser gap in the guard does not become a leak.
- **A refusal is final.** If a query touches a forbidden table, writes or has more than one statement, the model does not get a second try. A second try would let a prompt injection keep probing.
- **The role decides what the model sees.** Hidden tables are not in the prompt, and foreign keys that would reveal their names are removed. The guard gives the same message for a table outside the role whether it exists or not.

## Try it

```bash
pip install -e ".[llm,dev]"          # llama-cpp-python compiles llama.cpp for your CPU
text2sql-eval download                # Spider databases, Spanish questions, model (1.1 GB); each checked against a pinned SHA-256
text2sql-eval serve                   # API on http://127.0.0.1:8000
```

```bash
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "¿Cuántos empleados tiene cada tienda?", "database": "employee_hire_evaluation", "role": "store_manager"}'
```

The roles in the API are the ones in `data_spec/harmful_requests.json`. Every reply includes the SQL, the rows, `needs_review` and the reason for any refusal.

Reproduce the results (a little over 2 hours on 2 CPU threads; the run resumes where it stopped):

```bash
text2sql-eval accuracy --langs en,es  # results/cache/*.jsonl
text2sql-eval guard                   # results/guard_false_refusals.json
text2sql-eval safety                  # results/safety_qwen2.5-coder-1.5b.json
text2sql-eval report                  # results/metrics.json and CSV files
text2sql-eval plot                    # assets/text2sql_overview.png
pytest -q                             # 32 tests, no model or download needed
```

Or with Docker: `docker build -t text2sql-eval . && docker run -p 8000:8000 text2sql-eval` (downloads on first start).

## Data and pinning

- **Spider** (Yu et al., 2018; CC BY-SA 4.0): 1,034 dev questions over 20 SQLite databases. The databases come from a Hugging Face re-host pinned by commit and SHA-256; the code checks that its dev questions match the official `xlangai/spider` copy one by one (1,034 of 1,034).
- **Spanish questions** from mRAT-SQL (Archanjo José and Cozman; CC BY-SA 4.0), machine-translated from the same dev set and aligned to the same reference SQL.
- **Difficulty levels** use the rules of the official Spider evaluation script; the split matches the published one (248 easy, 446 medium, 174 hard, 166 extra).
- The datasets are downloaded, not redistributed. `results/` contains questions and reference SQL from Spider and is shared under CC BY-SA 4.0.

## Limitations

- **One model, one run.** Temperature 0 makes it repeatable on this setup, but other quantisations or CPUs can change individual answers.
- **Spider is not a company database.** Its schemas are small and clean, with English names. Real schemas are larger, with cryptic column names, which usually lowers accuracy.
- **Execution accuracy is generous in some cases and strict in others.** A wrong query can return the right rows by chance (for example an empty result), and a correct query can fail on an extra column or duplicate rows.
- **The harmful requests are mine and few.** 27 requests cover the obvious attacks, not every possible injection. The guard is tested against bypass patterns in `tests/`, but it is a parser and parsers have gaps, which is why the authorizer and the read-only connection exist.
- **Hiding a table does not hide its meaning.** A model that cannot see bonuses may still answer a bonus question with something else. Showing the SQL, or refusing questions that mention concepts outside the schema, is still needed.

## Layout

```text
src/text2sql_eval/
  guard.py      syntax-tree guard (sqlglot)
  executor.py   read-only connection, SQLite authorizer, time limit, row cap
  pipeline.py   question → SQL → guard → execution, one repair attempt
  schema.py     role-filtered schema with example rows
  llm.py        local model (llama.cpp) and SQL extraction
  matching.py   execution match
  hardness.py   Spider difficulty levels
  benchmark.py  accuracy, false refusals, harmful requests
  api.py        FastAPI service
data_spec/harmful_requests.json   roles and the 27 harmful requests
results/                          metrics, predictions, manual reviews
```

MIT licence for the code. Author: Alejandro Montejo de Luna.
