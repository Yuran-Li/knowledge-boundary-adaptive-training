"""L2 local adapters, with targets read only by the evaluation scorer."""

import sys, re, math, signal, contextlib, io
from .core import archive, asset, inventory
from . import aime_int_v2 as ai

OLD = ["Omni", "MATH500", "AIME25", "AIME26"]
NEW = ["OlympiadBench", "MinervaMath"]
for name in inventory():
    if name.startswith("level2/raw/"):
        asset(name)
raw = archive() / "level2/raw"
sys.path.insert(0, str(raw))
if sys.argv[-1] == "new":
    sys.path.insert(0, str(raw / "dep"))
    from . import finalbox as ext

    class TimeoutException(Exception):
        pass

else:
    from ..evaluation import external as ext
    from math_verify.errors import TimeoutException
import sympy as sy
from sympy.parsing.latex import parse_latex
from official import AutoScoringJudge
from functools import lru_cache


class SafeJudge(AutoScoringJudge):
    def numerical_equal(self, x, y, include_percentage=False):
        return super().numerical_equal(x, y, include_percentage=False)

    def is_equal(self, x, y):
        if self.is_interval(x) or self.is_interval(y):
            if (
                not self.is_interval(x)
                or not self.is_interval(y)
                or x.count(",") != y.count(",")
            ):
                return False
            return self.interval_equal(x, y)
        return super().is_equal(x, y)


def answer(text, eos):
    label = list(
        re.finditer(r"(?i)(?:\bfinal\s+answer|\bthe\s+answer)\s*(?:is\b|[:=])\s*", text)
    )
    tail = text[label[-1].end() :] if label else text
    vals = ext.boxes(tail)
    if vals is None:
        return None, "malformed"
    if vals:
        end = tail.rfind("}")
        pos = max(tail.rfind("\\boxed"), tail.rfind("\\fbox"))
        start = tail.find("{", pos)
        depth = 1
        for i in range(start + 1, len(tail)):
            if tail[i - 1] != "\\":
                depth += int(tail[i] == "{") - int(tail[i] == "}")
            if depth == 0:
                end = i
                break
        suffix = tail[end + 1 :].strip()
        if re.search(
            r"(?i)\b(?:wrong|incorrect|retract|withdraw|instead|mistake|correction|discard|not correct)\b",
            suffix,
        ):
            return None, "withdrawn"
        if re.match(r"(?i)^[\s.$\\*()\[\]]*(?:or\b|and\b|[,=]\s*[-+\d]|but\b)", suffix):
            return None, "conflict"
        if (
            re.search(
                r"(?i)\b(?:intermediate|partial result|step\s+\d+)\b",
                tail[max(0, pos - 65) : pos],
            )
            and not label
        ):
            return None, "intermediate"
        if not label and len(re.findall(r"[a-zA-Z]{2,}", suffix)) > 10:
            return None, "nonterminal"
        if len(set(vals)) > 1:
            return None, "conflict"
        x = vals[-1]
    elif label:
        x = ext.clean(tail.strip().split("\n", 1)[0].strip(" *."))
        if re.search(r"(?i)\b(?:or|wrong|incorrect|withdraw|retract)\b", x):
            return None, "conflict"
    else:
        return None, "no_final"
    if (
        not x.strip()
        or re.search(
            r'(?i)\b(?:NaN|inf|eval|exec|import|open|system|globals)\b|__|["\x00-\x08]|\\(?:write|input|include)\b',
            x,
        )
        or len(x) > 1024
    ):
        return None, "invalid"
    return x, "ok"


def norm(s):
    s = (
        s.strip()
        .replace("$", "")
        .replace("−", "-")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\dfrac", "\\frac")
        .replace("\\tfrac", "\\frac")
    )
    s = re.sub(r"(?<=\d)\.(?=\s*/)", "", s)
    s = re.sub(
        r"\\(d{1,2}ot)\{([a-zA-Z])\}",
        lambda m: "D_{" + m[2] + ("1" if m[1] == "dot" else "2") + "}",
        s,
    )
    s = re.sub(r"(D_\{[A-Za-z][12])\}_\{([^{}]*)\}", r"\1\2}", s)
    s = re.sub(r"np\.arcsin\b", lambda _: r"\arcsin", s)
    return re.sub(r"\\(?:,|;|!|quad\b|qquad\b)", " ", s).strip()


def unit(s):
    s = re.sub(r"\\(?:text|mathrm|textrm)\s*\{([^{}]+)\}", r"\1", norm(s))
    return (
        re.sub(r"[\s~{}\\]", "", s)
        .lower()
        .replace("^circ", "°")
        .replace("minutes", "min")
        .replace("minute", "min")
        .replace("years", "year")
    )


UNITS = r"(?:kg|cm|mm|km|m|s|g|w|j|v|n|f|a|ev|hz|angstroms?|min(?:ute)?s?|years?|mol|mole|ergs?|rad|degrees?|°|%|pa|ft|k|h|hr|sec|ms|c|l|ohms?|amu|mev|kw|mj|nm|hertz|torr|atm|kcal|newtons?|joules?|watts?|meters?|centimeters?|seconds?)"


def parts(s):
    s = norm(s)
    m = re.search(
        r"(?i)(\^\{?\\circ\}?|\\?%|°|(?:\\(?:text|mathrm|textrm)\s*\{[^{}]{1,40}\}(?:\^\{?-?\d\}?)?)(?:\s*(?:/|\\cdot)\s*\\(?:mathrm|text)\{[^{}]+\}(?:\^\{?-?\d\}?)?)*|(?<=[\d}\s)])"
        + UNITS
        + r"(?:\^?\{?-?\d\}?)?(?:[ /.*]"
        + UNITS
        + r"(?:\^?\{?-?\d\}?)?)*)\s*$",
        s,
    )
    if m and m.start() > 0:
        return s[: m.start()].strip().rstrip("\\").strip(), unit(m.group(1))
    return s, ""


def numeric(s):
    s = norm(s).replace(" ", "")
    s = re.sub(r"(?<=\d)(?:\\times|\\cdot|[×*])10\^\{?([+-]?\d+)\}?$", r"e\1", s)
    if re.fullmatch(r"[+-]?(?:\d+(\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s):
        z = float(s)
    elif re.fullmatch(r"[-+*/0-9.{}()^\\a-z ]+", s) and not re.search(
        r"\d{8,}|\^\{?\d{4,}", s
    ):
        z = parse_latex(s, strict=True)
        if not z.is_number or z.is_real is False:
            raise ValueError()
        z = float(z.evalf())
    else:
        raise ValueError()
    if not math.isfinite(z):
        raise ValueError()
    return z


def form(x):
    if (
        "," in x
        and not any(c in x for c in "()[]")
        and not re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", x)
    ):
        return "list", tuple(symbolic(z) for z in x.split(","))
    try:
        return "number", numeric(x)
    except Exception:
        pass
    if "=" in x:
        l, r = norm(x).split("=")
        return "equation", symbolic(l) - symbolic(r)
    return "expression", symbolic(x)


def symbolic(x):
    x = norm(x)
    try:
        return parse_latex(x, strict=True)
    except Exception:
        raise ValueError()


def minerva(t, x):
    gold = t["answer"]
    kind, g = form(gold)
    if kind == "number":
        z, u = parts(x)
        if u and t.get("unit") and u != t["unit"]:
            return False
        if z.count("=") == 1:
            z = z.split("=")[-1]
        p = numeric(z)
        if "significant" in t and g and p:
            p = round(p, t["significant"] - 1 - math.floor(math.log10(abs(p))))
        if "decimals" in t:
            p = round(p, t["decimals"])
        if p == g or numeric(z) == g:
            return True
        if min(abs(p), abs(g), abs(p - g)) <= 1e-8:
            return abs(p - g) < 0.01 * (abs(g) + abs(p)) / 2
        return math.isclose(p, g, rel_tol=1e-5, abs_tol=1e-8)
    if kind == "expression" and x.count("=") == 1:
        x = x.split("=")[-1]
    pk, p = form(x)
    if "list" in (kind, pk):
        return (
            pk == kind
            and len(p) == len(g)
            and all(sy.simplify(u - v) == 0 for u, v in zip(p, g))
        )
    if kind == "equation" and pk != "equation":
        return False
    if sy.simplify(g - p) == 0:
        return True
    if kind == "equation":
        c = sy.simplify(g / p)
        return bool(c.is_number and c.is_finite and c.is_zero is False)
    return False


@lru_cache(1)
def oj():
    return SafeJudge()


def olymp(t, x):
    g = norm(t["final_answer"][0])
    p = norm(x)
    if t["unit"]:
        p, u = parts(p)
        if u and u != unit(t["unit"]):
            return False
    for l, r in [("\\{", "\\}"), ("{", "}")]:
        if p.startswith(l) and p.endswith(r) and "," in p:
            p = p[len(l) : -len(r)]
        if g.startswith(l) and g.endswith(r) and "," in g:
            g = g[len(l) : -len(r)]
    precision = float(t["error"] or 1e-8)
    if t["answer_type"] == "Numerical" and not t["is_multiple_answer"]:
        try:
            return abs(numeric(g) - numeric(p)) <= 1.01 * precision
        except Exception:
            pass
    with contextlib.redirect_stdout(io.StringIO()):
        return bool(oj().judge(g, p, precision))


def result(ok, why, parsed=False):
    return dict(correct=ok, status=why, parsed=parsed)


def one(b, t, text, eos):
    if b in OLD[:2]:
        return ext.grade(b, t, text)
    if b in OLD[2:]:
        return ai.grade(ai.extract(text, eos), t)
    if t.get("invalid"):
        return result(None, "reference_invalid")
    x, why = answer(text, eos)
    if not x:
        return result(False, why)
    try:
        ok = (olymp if b == NEW[0] else minerva)(t, x)
    except (
        ValueError,
        TypeError,
        sy.SympifyError,
        NotImplementedError,
        ArithmeticError,
    ):
        return result(False, "malformed")
    return result(bool(ok), "correct" if ok else "unequal", True)


def safe(row):
    try:
        signal.alarm(10)
        return one(*row)
    except (TimeoutException, TimeoutError):
        return result(None, "timeout")
    except Exception as exc:
        return result(None, "tool_error_" + type(exc).__name__)
    finally:
        signal.alarm(0)


def alarm(*_):
    raise TimeoutError()
