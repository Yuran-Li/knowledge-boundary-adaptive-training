"""Run public Math-Verify functions in a dedicated interpreter process."""

from functools import lru_cache
from importlib.metadata import version


from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

VERSIONS = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
    "antlr4-python3-runtime": "4.13.2",
    "sympy": "1.14.0",
    "mpmath": "1.3.0",
}
assert {k: version(k) for k in VERSIONS} == VERSIONS
LATEX = LatexExtractionConfig(try_extract_without_anchor=False, boxed_match_priority=50)
PRED = (LATEX, ExprExtractionConfig(try_extract_without_anchor=False))
OPTIONS = dict(
    fallback_mode="no_fallback", extraction_mode="first_match", raise_on_error=True
)


@lru_cache(maxsize=1024)
def gold_value(label):
    # The dataset supplies an answer field outside LaTeX delimiters.
    label = label.strip()
    if not label:
        return []
    math_span = (
        label if label.startswith("$") and label.endswith("$") else "$" + label + "$"
    )
    return parse(math_span, extraction_config=(LatexExtractionConfig(),), **OPTIONS)


def evaluate(item):
    gold = gold_value(item["answer"])
    if not gold:
        return dict(grade="unsupported_gold", score=None)
    if "text" not in item:
        return dict(grade="supported_gold", score=None)
    pred = parse(item["text"], extraction_config=PRED, **OPTIONS)
    if not pred:
        return dict(grade="unparseable", score=0.0)
    ok = verify(gold, pred, strict=True, raise_on_error=True)
    return dict(grade="correct" if ok else "incorrect", score=float(ok))
