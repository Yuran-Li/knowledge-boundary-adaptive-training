"""Opt-in parsers for reviewed numeric answer types."""

import re

from sympy import Expr, FiniteSet, Interval, Tuple
from sympy.core.relational import Relational


def parse_typed(span, answer_type, parse_boxed, timeout):
    text = span.strip().replace(r"\left", "").replace(r"\right", "")
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    if answer_type in {"percentage", "degrees"}:
        # These questions ask for a percentage. Bare values are percentage
        # points, so 37.5 and 37.5% agree, while 0.375 is a different answer.
        suffix = (r"(?:\\%|%|\\text\{\s*percent\s*\}|percent)" if answer_type == "percentage"
                  else r"(?:\^\s*(?:\{\\circ\}|\\circ)|°|\\text\{\s*degrees\s*\}|degrees)")
        text = re.sub(suffix + r"\s*$", "", text).strip()
        expr, error = parse_boxed(text, timeout)
        if expr is not None and expr.is_number is True:
            return expr, None
        return None, error or f"expected a numeric value in {answer_type}"
    if answer_type == "interval":
        text = re.sub(r"^a\s*\\in\s*", "", text)
        expr, error = parse_boxed(text, timeout)
        if isinstance(expr, Relational) and {str(s) for s in expr.free_symbols} == {"a"}:
            expr = expr.as_set()
        if isinstance(expr, Interval) and not expr.free_symbols:
            return expr, None
        return None, error or "expected a real interval"
    if answer_type in {"ordered_pair", "coordinate_pair"}:
        text = re.sub(r"^\(\s*p\s*,\s*q\s*\)\s*=\s*", "", text)
        if answer_type == "coordinate_pair":
            text = re.sub(r"^R\s*\(\s*x\s*,\s*y\s*\)\s*=\s*", "", text)
        if not (text.startswith("(") and text.endswith(")")):
            return None, "expected an ordered pair (p,q)"
        parts = text[1:-1].split(",")
        if len(parts) != 2:
            return None, "expected exactly two coordinates"
        values = []
        for part in parts:
            expr, error = parse_boxed(part.strip(), timeout)
            if expr is None:
                return None, error
            if answer_type == "ordered_pair" and expr.is_number is not True:
                return None, "expected a numeric coordinate"
            if answer_type == "coordinate_pair" and (
                not isinstance(expr, Expr) or not {str(s) for s in expr.free_symbols} <= {"x", "y", "n"}
            ):
                return None, "expected a coordinate expression in x, y, n"
            values.append(expr)
        return Tuple(*values), None
    if answer_type != "finite_set":
        raise ValueError(f"unknown answer type {answer_type}")
    text = re.sub(r"^[a-z]\s*(?:=|\\in)\s*", "", text)
    if text.startswith(r"\{") and text.endswith(r"\}"):
        text = text[2:-2].strip()
    text = re.sub(r"\\(?:quad|qquad|,|;|!)", " ", text)
    text = re.sub(r"\\text\{\s*(?:and|or)\s*\}", ",", text)
    text = re.sub(r"\b(?:and|or)\b", ",", text)
    # Split only top-level commas, preserving fractions and grouped radicals.
    parts = []
    stack = []
    start = 0
    closing = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(text):
        if char in "([{":
            stack.append(char)
        elif char in closing:
            if not stack or stack.pop() != closing[char]:
                return None, "unbalanced finite-set answer"
        elif char == "," and not stack:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    if stack or any(not part for part in parts):
        return None, "incomplete finite-set answer"
    values = []
    for part in parts:
        if part.count(r"\pm") > 1:
            return None, "ambiguous multiple plus-minus signs"
        variants = [part]
        if r"\pm" in part:
            variants = [part.replace(r"\pm", sign) for sign in ("+", "-")]
        for variant in variants:
            expr, error = parse_boxed(variant, timeout)
            if expr is None or expr.is_number is not True:
                return None, error or "expected a numeric set member"
            values.append(expr)
    return FiniteSet(*values), None
