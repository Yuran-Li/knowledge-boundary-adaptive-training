"""CPU-only boxed-final grader. No Python expression evaluation or remote code."""

import re, importlib.metadata as meta
from math_verify import parse, verify, LatexExtractionConfig
from math_verify.errors import TimeoutException
from functools import lru_cache

assert (
    meta.version("math-verify") == "0.9.0"
    and meta.version("antlr4-python3-runtime") == "4.9.3"
)


def boxes(s):
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\b", s):
        n = re.match(r"\s*\{", s[m.end() :])
        if not n:
            return None
        start = m.end() + n.end()
        depth = 1
        for j in range(start, len(s)):
            if s[j] in "{}" and s[j - 1] != "\\":
                depth += 1 if s[j] == "{" else -1
            if depth == 0:
                break
        if depth:
            return None
        out.append(s[start:j].strip())
    return out


def clean(s):
    s = s.strip()
    for l, r in [("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")]:
        if s.startswith(l) and s.endswith(r):
            s = s[len(l) : -len(r)].strip()
    if re.fullmatch(r"\\(?:boxed|fbox)\s*\{.*\}", s, re.S):
        t = boxes(s)
        if t and len(t) == 1:
            s = t[0]
    return s.removeprefix(r"\$").strip()


def integer(x):
    if re.fullmatch(r"0*[0-9]{1,3}", x):
        return int(x.lstrip("0") or "0")


def aime(s):
    b = boxes(s)
    if b is None:
        return None, "malformed"
    # Recognize explicit final labels, never search unanchored numbers.
    values = b[:]
    label = r"(?i)\b(?:final\s+answer|the\s+answer|answer)\s*(?:is\b|[:=])\s*"
    for m in re.finditer(label, s):
        tail = s[m.end() :].split("\n", 1)[0].strip().strip("*").strip()
        if re.match(r"^(?:\$+|\\\[|\\\()?\s*\\(?:boxed|fbox)\b", tail):
            continue
        values.append(clean(tail.removesuffix(".").strip()))
    box = r"\\(?:boxed|fbox)\s*\{[^{}]*\}"
    if b and (
        re.search(
            box
            + r"(?:\$+|\\\]|\\\))?\s*(?:or\b|and\b|,|/|=)\s*(?:\$+|\\\(|\\text\s*\{)?\s*[+-]?[0-9]",
            s,
            re.I,
        )
        or re.search(r"\d\$?\s+(?:or|and)\s+\$?" + box, s, re.I)
    ):
        return None, "conflict"
    if not values:
        return None, "no_final"
    vals = [integer(clean(x)) for x in values]
    if None in vals:
        return None, "malformed"
    if len(set(vals)) != 1:
        return None, "conflict"
    return vals[0], "ok"


@lru_cache(8192)
def expr(s):
    if re.search(r"[\x00-\x09\x0b-\x0d\ufffd]", s):
        return []
    s = clean(s)
    if (
        not s
        or len(s) > 1024
        or re.search(
            r'__|["\x00-\x08\x0b\x0c]|\\(?:input|write|include|open|def)\b|\b(?:exec|eval|import|lambda)\b|\$|\\(?:boxed|fbox)\b',
            s,
        )
    ):
        return []
    if s.count("{") != s.count("}"):
        return []
    if re.fullmatch(r"-?[0-9]{1,256}", s):
        from sympy import Integer

        return [Integer(s)]
    return parse(
        "$" + s + "$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=4,
        raise_on_error=True,
    )


def equivalent(a, b):
    return bool(
        verify(
            a,
            b,
            strict=True,
            float_rounding=6,
            numeric_precision=15,
            timeout_seconds=4,
            raise_on_error=True,
        )
    )


def grade(bench, gold, text):
    if text is None:
        return dict(status="generation_missing", correct=None, parsed=False)
    try:
        if bench.startswith("AIME"):
            g = integer(gold)
            if g is None:
                return dict(status="reference_invalid", correct=None, parsed=False)
            a, status = aime(text)
            ok = a == g
        else:
            g = expr(gold)
            if not g:
                return dict(status="reference_invalid", correct=None, parsed=False)
            b = boxes(text)
            status = "ok"
            a = None
            ok = False
            if b is None:
                status = "malformed"
            elif not b:
                status = "no_final"
            else:
                a = expr(b[-1])
                if not a:
                    status = "malformed"
                else:
                    ok = equivalent(g, a)
        return dict(
            correct=bool(ok),
            status=("correct" if ok else "unequal") if status == "ok" else status,
            parsed=status == "ok",
        )
    except (TimeoutException, TimeoutError):
        return dict(status="timeout", correct=None, parsed=False)
    except Exception as e:
        return dict(
            status="tool_error", error=type(e).__name__, correct=None, parsed=False
        )
