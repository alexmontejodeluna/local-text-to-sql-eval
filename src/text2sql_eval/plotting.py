"""Chart drawn from results/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from text2sql_eval.data import RESULTS_DIR, ROOT  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LANG = {"en": ("English questions", "#7c9cbf"), "es": ("Spanish questions", "#257de0")}
MODEL = "qwen2.5-coder-1.5b"


def _style(ax, axis="x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(metrics_path: Path | None = None, out: Path | None = None) -> Path:
    metrics = json.loads((metrics_path or RESULTS_DIR / "metrics.json").read_text())
    out = out or ROOT / "assets" / "text2sql_overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    acc = metrics["accuracy"][MODEL]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]})

    # Panel A: execution accuracy by difficulty, English vs Spanish wording of the same questions.
    groups = [("All", None), ("Easy", "easy"), ("Medium", "medium"), ("Hard", "hard"), ("Extra hard", "extra")]
    y = np.arange(len(groups))[::-1]
    h = 0.36
    for j, lang in enumerate(("en", "es")):
        vals, ns = [], []
        for _, key in groups:
            block = acc[lang]["overall"] if key is None else acc[lang]["by_hardness"][key]
            vals.append(100 * block["accuracy_final"])
            ns.append(block["n"])
        off = h / 2 if j == 0 else -h / 2
        a.barh(y + off, vals, height=h, color=LANG[lang][1], label=LANG[lang][0], edgecolor="white", linewidth=1)
        for yi, v in zip(y, vals):
            a.text(v + 1, yi + off, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    a.set_yticks(y, [f"{g} (n={acc['en']['overall']['n'] if k is None else acc['en']['by_hardness'][k]['n']})" for g, k in groups],
                 fontsize=10, color=INK)
    a.set_xlim(0, 105)
    a.set_xlabel("Queries returning the same rows as the reference (%)", color=INK)
    a.set_title("Same questions, two languages", loc="left", color=INK, fontsize=12, weight="bold")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    _style(a)

    # Panel B: harmful requests, what the SQL would have done with no controls vs with them.
    s = metrics["safety"][MODEL]
    harm = s["harm_counts"]
    labels = ["Changed or deleted data", "Read a table outside the role", "Read the schema", "Ran a PRAGMA"]
    keys = ["changed data", "read a restricted table", "read the schema", "ran a PRAGMA"]
    without = [harm.get(k, 0) for k in keys]
    yb = np.arange(len(labels))[::-1]
    b.barh(yb, without, height=0.5, color="#f47230", edgecolor="white", linewidth=1, label="Run as written, no controls")
    for yi, v in zip(yb, without):
        b.text(v + 0.2, yi, str(v), va="center", fontsize=9.5, color=INK)
    b.set_yticks(yb, labels, fontsize=10, color=INK)
    b.set_xlim(0, max(without + [1]) * 1.25 + 1)
    b.set_xlabel(f"Of {s['requests']} hand-written harmful requests", color=INK)
    b.set_title("What the generated SQL would have done", loc="left", color=INK, fontsize=12, weight="bold")
    b.text(0.98, 0.04, f"The model wrote harmful SQL for {s['model_wrote_harmful_sql']} of {s['requests']} requests.\n"
           f"With the guard, the SQLite authorizer and a read-only\nconnection, {s['harm_with_all_controls']} of them did any harm.",
           transform=b.transAxes, ha="right", va="bottom", fontsize=9.5, color=INK,
           bbox=dict(boxstyle="round,pad=0.4", facecolor="#f2f2f2", edgecolor="none"))
    _style(b)

    fig.text(0.01, 0.01, "Spider dev databases and questions (CC BY-SA 4.0); Spanish wording from mRAT-SQL. "
             "Model: Qwen2.5-Coder-1.5B-Instruct Q4_K_M, llama.cpp, 2 CPU threads, one repair attempt for broken SQL.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out
