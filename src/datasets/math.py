"""Omni-MATH loader and prompt.

Source: https://huggingface.co/datasets/KbsdJames/Omni-MATH (Apache-2.0 card).
Fields used: problem, answer, difficulty, domain, solution, source.
The solution text is kept for audit and is not shown to the student.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.selection import stratified_select

DATASET_NAME = "Omni-MATH"


def _as_domain_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return [text]
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        return [text] if text else []
    return []


def load_index(split_file: str = "test.jsonl", *, revision: str | None = None) -> list[dict]:
    path = Path(hf_hub_download("KbsdJames/Omni-MATH", split_file, repo_type="dataset", revision=revision))
    rows = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            raw = json.loads(line)
            difficulty = float(raw["difficulty"])
            problem_id = f"omni-{index:05d}"
            rows.append(
                {
                    "problem_id": problem_id,
                    "domain": "math",
                    "dataset": DATASET_NAME,
                    "difficulty": difficulty,
                    "group": int(difficulty),
                    "source_index": index,
                    "source": raw.get("source"),
                    "domain_tags": _as_domain_list(raw.get("domain")),
                    "problem": raw["problem"],
                    "answer": raw.get("answer") or "",
                    "solution": raw.get("solution") or "",
                }
            )
    return rows


def math_messages(problem: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": (
                "Solve the problem with a complete written solution. "
                "Put the final answer in \\boxed{}."
            ),
        },
        {"role": "user", "content": problem},
    ]


def select_math(rows: list[dict], n: int, seed: int) -> list[dict]:
    groups = sorted({row["group"] for row in rows})
    chosen = stratified_select(rows, n=n, seed=seed, group_order=groups)
    problems = []
    for row in chosen:
        problems.append(
            {
                "problem_id": row["problem_id"],
                "domain": "math",
                "dataset": DATASET_NAME,
                "difficulty": row["difficulty"],
                "group": row["group"],
                "messages": math_messages(row["problem"]),
                "gold": row["answer"],
                "meta": {
                    "source": row["source"],
                    "domain_tags": row["domain_tags"],
                    "source_index": row["source_index"],
                    "reference_solution": row["solution"],
                },
            }
        )
    return problems
