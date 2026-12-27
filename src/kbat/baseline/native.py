"""Native-Minimal observes the actual math-verify winner, never searches later answers."""

import re
from functools import lru_cache
import math_verify as mv
from math_verify import parser
from latex2sympy2_extended.math_normalization import extract_boxed_content
from ..evaluation import verified as V

P = dict(
    fallback_mode="no_fallback",
    extraction_mode="any_match",
    parsing_timeout=3,
    raise_on_error=True,
)
Q = dict(strict=True, timeout_seconds=3, raise_on_error=True)


@lru_cache(30000)
def gold(s):
    s = s.strip()
    return mv.parse(
        s if s.startswith("$") and s.endswith("$") else "$" + s + "$",
        extraction_config=[mv.LatexExtractionConfig()],
        **P
    )


@lru_cache(50000)
def compare(v, targets):
    # Compare the same parsed expression, including every approved representation.
    results = []
    for t in targets:
        a = gold(t)
        if not a:
            results.append(None)
        else:
            results.append(bool(mv.verify(a, [v], **Q)))
    return results


def native(t, targets, selected):
    v = (
        gold(t)
        if selected
        else mv.parse(
            t,
            extraction_config=[mv.LatexExtractionConfig(), mv.ExprExtractionConfig()],
            **P
        )
    )
    if not v:
        return dict(auto=None, note="no_parse", candidate=[])
    slots = [compare(z, targets) for z in v]
    hits = [x for a in slots for x in a if x != None]
    y = any(hits) if hits else None
    return dict(
        auto=y,
        note="match" if y else "different" if y == False else "target_parse",
        candidate=[str(z) for z in v],
        compared=slots,
    )


def norm(s):
    return V.layout_final(s.strip()).strip()


@lru_cache(4096)
def options(q):
    opts = V.choices(q)
    if not opts and re.search(r"(?i)\b(?:choose|option|select|choice)\b", q):
        opts = V.choices(re.sub(r"(?<!\S)([A-E])\.\s+", r"(\1) ", q))

    def tidy(v):
        v = re.sub(r"(?:&\s*)?\\text\{\s*$", "", v).strip(" ,$")
        if v.startswith("}") and v.count("}") > v.count("{"):
            v = v[1:]
        return v.strip()

    return {k: tidy(v) for k, v in opts.items()}


def labelled(t):
    return V.letter(norm(t))


def relevant(r, native):
    if native["auto"] is None:
        return False
    g, aa = r["target"]
    return bool(
        options(r["q"]) or (aa and (not native["auto"] or any(map(labelled, [g, *aa]))))
    )


def surface(text, cached):
    """Observe successful native extraction only. Do not change priority, acceptance or value."""
    orig = parser.extract_match
    chosen = []

    def observe(m, typ):
        v, s = orig(m, typ)
        original_string = s
        if v is not None:
            parts = [
                (k, w)
                for k, w in m.groupdict().items()
                if w and re.match(r"(?:first|next\d+)_latex", k)
            ]
            if len(parts) == 1:
                k, w = parts[0]
                s = extract_boxed_content(
                    w,
                    mode=(
                        "last"
                        if k == "first_latexBoxed"
                        else typ.normalization_config.boxed
                    ),
                )
            if m.groupdict().get("first_percent") or m.groupdict().get("percent"):
                s += r"\%"
            chosen.append(s)
        return v, original_string

    # Wrap only the return observer, never alter the extractor's two native outputs.
    parser.extract_match = observe
    try:
        v = mv.parse(
            text,
            extraction_config=[mv.LatexExtractionConfig(), mv.ExprExtractionConfig()],
            **P
        )
    finally:
        parser.extract_match = orig
    if [str(t) for t in v] != cached["candidate"] or len(chosen) != 1:
        raise AssertionError("native candidate identity mismatch")
    return chosen[0]


def tag(v):
    return (
        "F"
        if v["note"] == "SCORER_ERROR"
        else "U" if v["auto"] is None else str(int(v["auto"]))
    )


def fmt(x):
    return norm(x).replace(r"\textdollar", "$").replace(r"\$", "$").strip()


def valuefmt(x):
    return fmt(V.valfmt(x)).strip(" .")


def choice_form(x):
    a = fmt(x)
    if labelled(a):
        return labelled(a), ""
    m = re.fullmatch(r"(?:\(([A-E])\)|([A-E])[):.]|([A-E])\s+)\s*[:.]*\s*(.*)", a, re.S)
    return ((m[1] or m[2] or m[3]), m[4].strip()) if m else ("", "")


@lru_cache(8192)
def content_match(value, targets):
    """For newly separated option contents only. Retain B80 verification."""
    if not targets:
        return None
    if any(valuefmt(value) == valuefmt(t) for t in targets):
        return True
    return native(value, targets, True)["auto"]


@lru_cache(2048)
def mapping(q, ts):
    choices = options(q)
    labels = {labelled(t) for t in ts} - {""}
    if not labels and choices:
        labels = {
            k for k, v in choices.items() if any(valuefmt(v) == valuefmt(t) for t in ts)
        }
    return choices, next(iter(labels)) if len(labels) == 1 else ""


def adapt(q, target, original, z):
    """No finish reason, layer, history, position or other candidates are inputs."""
    if original in ("F", "U") or z is None:
        return original, "native"
    g, aa = target
    ts = (g, *aa)
    opt, right = mapping(q, ts)
    letter, value = choice_form(z)
    if right and (opt or aa):
        if letter and (not opt or letter in opt):
            correct = right == letter
            if not value:
                return str(int(correct)), "letter"
            own = opt.get(letter, "")
            alternatives = [t for t in ts if not labelled(t)] if correct else []
            targets = tuple(dict.fromkeys(t for t in [own, *alternatives] if t))
            if targets:
                match = content_match(value, targets)
                if match is True:
                    return str(int(correct)), "letter_content"
                return "U", (
                    "choice_conflict" if match is False else "choice_content_unparsed"
                )
            if any(not labelled(t) and valuefmt(value) == valuefmt(t) for t in ts):
                return "U", "choice_conflict"
        if not letter and right in opt and valuefmt(z) == valuefmt(opt[right]):
            return "1", "option_value"
    if aa and any(fmt(z) == fmt(t) for t in aa):
        return "1", "approved_alias"
    return original, "native"
