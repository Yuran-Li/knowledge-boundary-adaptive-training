"""Reviewed reference repairs for frozen K32 and guidance-matrix regrades."""
import os as _kbat_os

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.datasets.math import load_index
from src.graders.math_grade import GRADER_VERSION, grade_math_batch

DATASET_REVISION = "40ba231d8f16e29ecd40e6407e2c8640145a8f62"
REGRADE_VERSION = f"{GRADER_VERSION}-reference-v3"
REGRADE_DIR = "math_verify_0.9.0_boxed_reference_v3"
REVIEW_PATH = Path(_kbat_os.environ['KBAT_REFERENCE_REVIEW'])
REVIEW = json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
if REVIEW["dataset_revision"] != DATASET_REVISION:
    raise ValueError("Reference review belongs to a different dataset snapshot")
REFERENCE_REVIEW = {entry["problem_id"]: entry for entry in REVIEW["entries"]}

# Each replacement was checked against the full original reference and the
# problem. Restrict the fixes to these exact references. The strict parser
# can misread some other unwrapped formulas, such as geometric angles.
_fixes_blob = Path(_kbat_os.environ['KBAT_REFERENCE_FIXES']).read_bytes()
if __import__('hashlib').sha256(_fixes_blob).hexdigest() != '35fcf68cb9cf1c9dbb36838792ac49b30999840c14c4598a404df14ed4a9c89f':
    raise ValueError('Mismatched frozen reference fixes')
REFERENCE_FIXES = {k: tuple(v) for k, v in json.loads(_fixes_blob).items()}
REFERENCE_FIXES.update({
    problem_id: (entry["reference_original"], entry["reference_replacement"])
    for problem_id, entry in REFERENCE_REVIEW.items() if entry["status"] == "repaired"
})
ANSWER_TYPES = {
    problem_id: entry["answer_type"] for problem_id, entry in REFERENCE_REVIEW.items()
    if entry["status"] == "repaired" and entry.get("answer_type")
}


def load_regrade_golds() -> dict[str, str]:
    index = {row["problem_id"]: row for row in load_index(revision=DATASET_REVISION)}
    golds = {problem_id: row["answer"] for problem_id, row in index.items()}
    for problem_id, entry in REFERENCE_REVIEW.items():
        if golds[problem_id] != entry["reference_original"] or index[problem_id]["problem"] != entry["problem_original"]:
            raise ValueError(f"Dataset text for {problem_id} differs from the reviewed original")
    for problem_id, (original, replacement) in REFERENCE_FIXES.items():
        if golds[problem_id] != original:
            raise ValueError(f"Reference text for {problem_id} differs from the reviewed original")
        golds[problem_id] = replacement
    return golds


def regrade_batches(batches, golds: dict[str, str], config: dict):
    def grade(rows):
        items = []
        for row in rows:
            finish = row.get("finish_reason", (row.get("grading_details") or {}).get("finish_reason"))
            items.append({
                "gold": golds[row["problem_id"]],
                "prediction": row.get("raw_generation") or "",
                "source": "trace",
                "truncated": finish == "length",
                "answer_type": ANSWER_TYPES.get(row["problem_id"]),
            })
        grades = grade_math_batch(items, config)
        for row, result in zip(rows, grades, strict=True):
            if result["grading_status"] == "grading_error":
                raise RuntimeError(f"Math regrade failed for {row['problem_id']}: {result['grading_details']['error']}")
            details = result["grading_details"]
            details["grader_version"] = REGRADE_VERSION
            details["answer_type"] = ANSWER_TYPES.get(row["problem_id"])
            review = REFERENCE_REVIEW.get(row["problem_id"])
            if review:
                details["reference_review_status"] = review["status"]
                details["reference_review_reason"] = review["reason"]
                if review["status"] != "repaired" and result["is_correct"] is not None:
                    raise RuntimeError(f"Unresolved reference unexpectedly scored: {row['problem_id']}")
        return rows, grades

    # Each batch uses a separate interpreter. Limit concurrency and keep
    # output order independent of which interpreter finishes first.
    with ThreadPoolExecutor(max_workers=8) as executor:
        yield from executor.map(grade, batches)
