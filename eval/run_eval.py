"""Retrieval evaluation: does the right evidence show up in the top-k chunks?

Each line of golden.jsonl has a question and keywords that a correct supporting chunk must
contain. We report hit rate@k and MRR (mean reciprocal rank of the first supporting chunk).
This catches regressions when you change chunk size, embedding model, or sources, without
paying for LLM calls. Add `--generate` style answer checks later if you want end-to-end evals.
"""

from __future__ import annotations

import json
from pathlib import Path


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def first_supporting_rank(texts: list[str], keywords: list[str]) -> int | None:
    kws = [k.lower() for k in keywords]
    for rank, text in enumerate(texts, start=1):
        low = text.lower()
        if all(k in low for k in kws):
            return rank
    return None


def run(pipeline, golden_path: Path, k: int = 5) -> dict:
    rows = []
    for item in load_golden(golden_path):
        hits = pipeline.retrieve(item["question"], k)
        rank = first_supporting_rank([h.text for h in hits], item["expect_keywords"])
        rows.append(
            {
                "question": item["question"],
                "hit": rank is not None,
                "rank": rank,
                "top_titles": [h.metadata["title"] for h in hits[:3]],
            }
        )
    n = len(rows) or 1
    summary = {
        "questions": len(rows),
        f"hit_rate@{k}": round(sum(r["hit"] for r in rows) / n, 3),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        "misses": [r["question"] for r in rows if not r["hit"]],
    }
    return {"summary": summary, "rows": rows}
