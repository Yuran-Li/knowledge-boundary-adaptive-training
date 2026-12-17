"""Math grading through Hugging Face Math-Verify 0.9.0.

The installed default of parse() is LatexExtractionConfig plus
ExprExtractionConfig, extraction_mode any_match, fallback_mode first_match.
That keeps the rightmost number, so a sum can become the constant 2. Omni-MATH
scores the last closed boxed answer, and Math-Verify exposes that choice as
boxed_match_priority=0 with unanchored expression matching turned off.

Predictions, greedy text, teacher text, candidate strings, and vote strings
all go through that one parse, then math_verify.verify. A reference that this
parser cannot read, or that collapses to a local number, is
ungradable_reference. Solvability stays unknown. Old score files are not
rewritten.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

GRADER_VERSION = "math-verify-0.9.0-boxed"
MATH_VERIFY_VERSION = "0.9.0"
LATEX2SYMPY_VERSION = "1.11.0"

_WORKER = r"""
import json
import sys

from math_verify import LatexExtractionConfig, parse, verify
from sympy import Number


VERSION = "math-verify-0.9.0-boxed"
# Upstream boxed extractor. Priority 0 prefers \boxed over later prose.
# try_extract_without_anchor=False blocks the bare-number fallback.
BOXED = [LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=False)]
STRUCTURAL = ("\\sum", "\\prod", "\\min", "\\max", "\\int", "\\lim")


def _parse_boxed(span, parsing_timeout):
    wrapped = span if "\\boxed" in span else "\\boxed{" + span + "}"
    try:
        parsed = parse(
            wrapped,
            extraction_config=BOXED,
            fallback_mode="no_fallback",
            extraction_mode="first_match",
            parsing_timeout=parsing_timeout,
        )
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    exprs = [item for item in parsed if not isinstance(item, str)]
    if not exprs:
        return None, "math_verify returned no expression"
    expr = exprs[0]
    if isinstance(expr, Number) and any(token in span for token in STRUCTURAL):
        return None, "expression collapsed to a local number"
    return expr, None


def _last_boxed(text):
    positions = []
    start = 0
    while True:
        found = text.find("boxed", start)
        if found < 0:
            break
        positions.append(found)
        start = found + 5
    if not positions:
        return None, "no_complete_answer"
    rest = text[positions[-1] + 5 :].lstrip()
    if not rest:
        return None, "truncated_formula"
    if rest[0] != "{":
        token = rest.split("$", 1)[0].split("\n", 1)[0].strip()
        if not token:
            return None, "truncated_formula"
        return token, "boxed"
    depth = 0
    chars = []
    for char in rest:
        if char == "{":
            if depth > 0:
                chars.append(char)
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars).strip(), "boxed"
            chars.append(char)
        elif depth > 0:
            chars.append(char)
    return None, "truncated_formula"


def _equivalent(gold_expr, pred_expr, verify_timeout):
    try:
        if verify(gold_expr, pred_expr, timeout_seconds=verify_timeout):
            return True
    except Exception:
        pass
    try:
        return bool(verify(pred_expr, gold_expr, timeout_seconds=verify_timeout))
    except Exception:
        return False


def _grade_one(item, parsing_timeout, verify_timeout):
    gold_text = str(item.get("gold") or "")
    prediction = str(item.get("prediction") or "")
    source = item.get("source") or "trace"
    truncated = item.get("truncated")
    if truncated is True:
        truncation_status = "truncated"
    elif truncated is False:
        truncation_status = "complete"
    else:
        truncation_status = "unknown"
    result = {
        "grading_status": "grading_error",
        "is_correct": None,
        "math_correct": None,
        "gold_parsed": False,
        "pred_parsed": False,
        "vote_key": None,
        "answer_span": None,
        "extraction_status": "no_complete_answer",
        "truncation_status": truncation_status,
        "error": None,
        "grader_version": VERSION,
    }
    answer_type = item.get("answer_type")
    parse_answer = _parse_boxed
    if answer_type:
        from src.graders.math_answer_types import parse_typed

        def parse_answer(text, timeout):
            return parse_typed(text, answer_type, _parse_boxed, timeout)

    gold_expr, gold_error = parse_answer(gold_text, parsing_timeout)
    if gold_expr is None:
        result["grading_status"] = "ungradable_reference"
        result["extraction_status"] = "ungradable_reference"
        result["error"] = gold_error or "reference did not parse"
        return result
    result["gold_parsed"] = True
    if source == "answer":
        span = prediction.strip()
        extraction_status = "bare_answer" if span else "no_complete_answer"
        if not span:
            span = None
    else:
        span, extraction_status = _last_boxed(prediction)
    result["answer_span"] = span
    result["extraction_status"] = extraction_status
    if span is None:
        result["grading_status"] = extraction_status
        result["is_correct"] = False
        return result
    pred_expr, pred_error = parse_answer(span, parsing_timeout)
    if pred_expr is None:
        result["grading_status"] = "unparsable"
        result["extraction_status"] = "unparsable"
        result["is_correct"] = False
        result["error"] = pred_error
        return result
    result["pred_parsed"] = True
    result["vote_key"] = str(pred_expr)
    try:
        math_correct = bool(_equivalent(gold_expr, pred_expr, verify_timeout))
    except Exception as exc:
        result["grading_status"] = "grading_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result["math_correct"] = math_correct
    result["is_correct"] = math_correct
    result["grading_status"] = "correct" if math_correct else "incorrect"
    return result


def _cluster(answers, parsing_timeout, verify_timeout):
    parsed = []
    failures = []
    for index, answer in enumerate(answers):
        if answer is None or str(answer).strip() == "":
            failures.append({"index": index, "status": "no_complete_answer"})
            continue
        expr, error = _parse_boxed(str(answer), parsing_timeout)
        if expr is None:
            failures.append({"index": index, "status": "unparsable", "error": error})
            continue
        parsed.append((index, expr))
    parent = list(range(len(parsed)))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left in range(len(parsed)):
        for right in range(left + 1, len(parsed)):
            if _equivalent(parsed[left][1], parsed[right][1], verify_timeout):
                parent[find(right)] = find(left)
    ids = [None] * len(answers)
    roots = {}
    next_id = 0
    for slot, (index, _expr) in enumerate(parsed):
        root = find(slot)
        if root not in roots:
            roots[root] = next_id
            next_id += 1
        ids[index] = roots[root]
    return {"ids": ids, "failures": failures, "n_parsed": len(parsed)}


def main():
    request = json.loads(sys.stdin.read())
    parsing_timeout = int(request.get("parsing_timeout", 5))
    verify_timeout = int(request.get("verify_timeout", 5))
    if request.get("op") == "cluster":
        groups = []
        for group in request.get("groups") or []:
            groups.append({
                "problem_id": group.get("problem_id"),
                **_cluster(group.get("answers") or [], parsing_timeout, verify_timeout),
            })
        json.dump({"groups": groups}, sys.stdout)
        return
    items = request.get("items")
    if items is None:
        items = [request]
    json.dump({"results": [_grade_one(item, parsing_timeout, verify_timeout) for item in items]}, sys.stdout)


if __name__ == "__main__":
    main()
"""


def vote_implies_pool(voted_correct: bool | None, pool_correct: list[bool]) -> bool:
    """A vote chosen from the pool is correct only when some pool answer is correct."""
    if voted_correct is True and not any(pool_correct):
        return False
    return True


def _run(payload: dict, config: dict, timeout_seconds: int) -> dict:
    python = config["math_verify_python"]
    payload = {
        "parsing_timeout": config.get("parsing_timeout", 5),
        "verify_timeout": config.get("verify_timeout", 5),
        **payload,
    }
    try:
        completed = subprocess.run(
            [python, "-c", _WORKER],
            cwd=Path(__file__).resolve().parents[2],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": "math_verify subprocess timeout"}
    if completed.returncode != 0 or not completed.stdout.strip():
        return {"error": (completed.stderr or "")[-1500:] or f"math_verify exited {completed.returncode}"}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"error": "math_verify returned non-json"}


def _public(parsed: dict) -> dict:
    if "grading_status" not in parsed:
        return {
            "extracted_output": "",
            "is_correct": None,
            "grading_status": "grading_error",
            "grading_details": {
                "error": parsed.get("error") or "empty grader response",
                "vote_key": None,
                "grader_version": GRADER_VERSION,
                "math_correct": None,
                "extraction_status": None,
                "truncation_status": "unknown",
                "gold_parsed": False,
                "pred_parsed": False,
            },
        }
    vote_key = parsed.get("vote_key")
    return {
        "extracted_output": vote_key or "",
        "is_correct": parsed.get("is_correct"),
        "grading_status": parsed.get("grading_status") or "grading_error",
        "grading_details": {
            "gold_parsed": bool(parsed.get("gold_parsed")),
            "pred_parsed": bool(parsed.get("pred_parsed")),
            "vote_key": vote_key,
            "answer_span": parsed.get("answer_span"),
            "math_correct": parsed.get("math_correct"),
            "extraction_status": parsed.get("extraction_status"),
            "truncation_status": parsed.get("truncation_status") or "unknown",
            "error": parsed.get("error"),
            "grader_version": GRADER_VERSION,
            "math_verify_version": MATH_VERIFY_VERSION,
            "extraction_config": {
                "library": "math_verify",
                "boxed_match_priority": 0,
                "try_extract_without_anchor": False,
                "fallback_mode": "no_fallback",
                "extraction_mode": "first_match",
                "equivalence": "math_verify.verify",
            },
        },
    }


def grade_math(gold: str, prediction: str, config: dict, source: str = "trace", truncated: bool | None = None) -> dict:
    response = _run(
        {
            "op": "grade",
            "items": [{
                "gold": gold,
                "prediction": prediction,
                "source": source,
                "truncated": truncated,
            }],
        },
        config,
        int(config.get("subprocess_timeout", 45)),
    )
    results = response.get("results") or []
    if not results:
        return _public(response)
    return _public(results[0])


def grade_math_batch(items: list[dict], config: dict) -> list[dict]:
    if not items:
        return []
    timeout_seconds = min(1800, max(int(config.get("subprocess_timeout", 45)), 12 * len(items)))
    response = _run({"op": "grade", "items": items}, config, timeout_seconds)
    results = response.get("results")
    if not results or len(results) != len(items):
        error = response.get("error") or "batch length mismatch"
        return [_public({"error": error}) for _ in items]
    return [_public(item) for item in results]


def cluster_answer_equivalence(groups: list[dict], config: dict) -> list[dict]:
    """Cluster answer strings with math_verify.verify. The reference is not used."""
    if not groups:
        return []
    answers = sum(len(group.get("answers") or []) for group in groups)
    timeout_seconds = min(1800, max(int(config.get("subprocess_timeout", 45)), 8 * max(answers, 1)))
    response = _run({"op": "cluster", "groups": groups}, config, timeout_seconds)
    if response.get("error"):
        raise RuntimeError(response["error"])
    return response.get("groups") or []
