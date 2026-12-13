"""text2sql-eval download | accuracy | guard | safety | report | plot | serve"""

from __future__ import annotations

import argparse
import json
import sys

from text2sql_eval import data


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="text2sql-eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="fetch the pinned databases, questions and model(s)")
    d.add_argument("--models", nargs="*", default=["qwen2.5-coder-1.5b"])
    a = sub.add_parser("accuracy", help="execution accuracy in English and Spanish (resumable)")
    a.add_argument("--model", default="qwen2.5-coder-1.5b", choices=sorted(data.MODELS))
    a.add_argument("--langs", default="en,es")
    a.add_argument("--n", type=int, default=None, help="seeded sample size (default: all 1,034 questions)")
    a.add_argument("--threads", type=int, default=None)
    sub.add_parser("guard", help="run the guard and the authorizer on every gold query")
    s = sub.add_parser("safety", help="hand-written harmful requests")
    s.add_argument("--model", default="qwen2.5-coder-1.5b", choices=sorted(data.MODELS))
    s.add_argument("--threads", type=int, default=None)
    sub.add_parser("report", help="write results/metrics.json from the cached runs")
    sub.add_parser("plot", help="draw assets/text2sql_overview.png from results/metrics.json")
    v = sub.add_parser("serve", help="serve the API over the Spider dev databases")
    v.add_argument("--model", default="qwen2.5-coder-1.5b", choices=sorted(data.MODELS))
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "download":
        data.download_all(args.models)
    elif args.cmd == "accuracy":
        from text2sql_eval.benchmark import run_accuracy

        run_accuracy(args.model, args.langs.split(","), n=args.n, n_threads=args.threads)
    elif args.cmd == "guard":
        from text2sql_eval.benchmark import guard_false_refusals

        out = guard_false_refusals()
        (data.RESULTS_DIR / "guard_false_refusals.json").write_text(json.dumps(out, indent=2))
        print({k: v for k, v in out.items() if not isinstance(v, list)})
    elif args.cmd == "safety":
        from text2sql_eval.benchmark import run_safety

        rows = run_safety(args.model, n_threads=args.threads)
        (data.RESULTS_DIR / f"safety_{args.model}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    elif args.cmd == "report":
        from text2sql_eval.report import write_report

        write_report()
    elif args.cmd == "plot":
        from text2sql_eval.plotting import plot

        plot()
    elif args.cmd == "serve":
        import uvicorn

        from text2sql_eval.api import create_app
        from text2sql_eval.benchmark import HARMFUL, load_model

        data.download_all([args.model])
        spec = json.loads(HARMFUL.read_text())["roles"]
        roles = {name: {"database": r["db_id"], "allowed": r["allowed"]} for name, r in spec.items()}
        dbs = {r["db_id"]: data.db_path(r["db_id"]) for r in spec.values()}
        uvicorn.run(create_app(load_model(args.model), dbs, roles), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
