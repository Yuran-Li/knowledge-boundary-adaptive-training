"""Shared K8 and verl batch interface to the standalone pinned verifier."""
import os as _kbat_os
import json
import subprocess
from pathlib import Path

WORKER = Path(__file__).resolve().with_name("verify_worker.py")
PYTHON = _kbat_os.environ['KBAT_VERIFY_PYTHON']


def evaluate_batch(items):
    result = subprocess.run([PYTHON, "-IB", str(WORKER)], input=json.dumps(items),
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Math-Verify worker failed ({result.returncode}): {result.stderr}")
    values = json.loads(result.stdout)
    if len(values) != len(items):
        raise RuntimeError("Incomplete verifier batch")
    return values


def compute_score(data_sources, solution_strs, ground_truths, extra_infos):
    inputs = [dict(answer=gold, text=text) for gold, text in zip(ground_truths, solution_strs, strict=True)]
    results = evaluate_batch(inputs)
    scores = []
    for item, result in zip(extra_infos, results, strict=True):
        if result["score"] is None:
            raise ValueError(f"Unsupported gold for {item['id']}")
        scores.append(dict(question_id=item["id"], **result))
    return scores
