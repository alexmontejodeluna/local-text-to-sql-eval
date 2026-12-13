"""Pinned public data: the Spider databases and questions (CC BY-SA 4.0), the Spanish translation of
the Spider dev questions from mRAT-SQL (CC BY-SA 4.0) and the local model (Apache-2.0)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from text2sql_eval.hardness import eval_hardness

ROOT = Path(os.environ.get("TEXT2SQL_HOME", Path.cwd()))
DATA_DIR, MODELS_DIR, RESULTS_DIR = ROOT / "data", ROOT / "models", ROOT / "results"
SEED = 2026


@dataclass(frozen=True)
class Pinned:
    name: str
    url: str
    sha256: str


# Spider SQLite databases re-hosted on Hugging Face; the archive checksum matches the one published with
# the re-host, and `verify_spider_questions` checks its dev questions against the official xlangai/spider copy.
SPIDER_ZIP = Pinned(
    "spider_data.zip",
    "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip",
    "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b",
)
SPIDER_OFFICIAL_DEV = Pinned(
    "spider_validation.parquet",
    "https://huggingface.co/datasets/xlangai/spider/resolve/0c350918f3f29ec754f1181c65cdce76cd6c133c/spider/validation-00000-of-00001.parquet",
    "c3e2a46303899a2d4afe3f6a3a62e59f8d589f241b3cbfb52356479b1f054888",
)
SPANISH_DEV = Pinned(
    "dev_es.json",
    "https://huggingface.co/datasets/Marchanjo/spider-es/resolve/a7727d4aabe6ec9926da703f922c0e55546b5838/dev.json",
    "ab8a59d0075fbc3ff5b3274b99120085ba305cd5cf6388f30ce45083c3f08b2a",
)
MODELS = {
    "qwen2.5-coder-1.5b": Pinned(
        "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/f86cb2c1fa58255f8052cc32aeede1b7482d4361/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046",
    ),
    "qwen3-1.7b": Pinned(
        "Qwen3-1.7B-Q8_0.gguf",
        "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf",
        "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(pinned: Pinned, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / pinned.name
    if target.exists() and _sha256(target) == pinned.sha256:
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(pinned.url) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    if _sha256(tmp) != pinned.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {pinned.name}")
    tmp.replace(target)
    return target


def download_all(models: list[str] | None = None) -> None:
    archive = fetch(SPIDER_ZIP, DATA_DIR)
    if not (DATA_DIR / "spider_data" / "dev.json").exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA_DIR)
    fetch(SPIDER_OFFICIAL_DEV, DATA_DIR)
    fetch(SPANISH_DEV, DATA_DIR)
    verify_spider_questions()
    for key in models or list(MODELS):
        fetch(MODELS[key], MODELS_DIR)


def verify_spider_questions() -> int:
    """The re-hosted dev split must match the official one question for question."""
    import pandas as pd

    dev = json.loads((DATA_DIR / "spider_data" / "dev.json").read_text())
    official = pd.read_parquet(DATA_DIR / SPIDER_OFFICIAL_DEV.name)
    same = sum(
        a["question"] == b.question and a["query"] == b.query and a["db_id"] == b.db_id
        for a, b in zip(dev, official.itertuples())
    )
    if same != len(dev) or len(dev) != len(official):
        raise RuntimeError(f"re-hosted dev split differs from the official one ({same}/{len(official)} match)")
    return same


def db_path(db_id: str) -> Path:
    return DATA_DIR / "spider_data" / "database" / db_id / f"{db_id}.sqlite"


def load_examples() -> list[dict]:
    """All 1,034 dev questions with the English and Spanish wording side by side (same gold SQL)."""
    en = json.loads((DATA_DIR / "spider_data" / "dev.json").read_text())
    es = json.loads((DATA_DIR / SPANISH_DEV.name).read_text())
    rows = []
    for i, (a, b) in enumerate(zip(en, es)):
        if a["query"] != b["query"] or a["db_id"] != b["db_id"]:
            raise RuntimeError(f"Spanish question {i} is not aligned with the English one")
        rows.append({
            "id": i, "db_id": a["db_id"], "gold_sql": a["query"], "hardness": eval_hardness(a["sql"]),
            "question_en": a["question"], "question_es": b["question"],
        })
    return rows


def sample(examples: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """Seeded sample, then sorted by database so the schema prefix of the prompt can be reused."""
    picked = random.Random(seed).sample(examples, n) if n < len(examples) else list(examples)
    return sorted(picked, key=lambda r: (r["db_id"], r["id"]))
