"""Formal400 terminal, judge, presentation checks and score_eval.inside."""

import re, json
from fractions import Fraction
from functools import lru_cache

BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")


def boxes(s):
    out = []
    for m in BOX.finditer(s):
        dep = 1
        for i in range(m.end(), len(s)):
            if s[i - 1] == "\\":
                continue
            dep += (s[i] == "{") - (s[i] == "}")
            if dep == 0:
                out.append((m.start(), i + 1, s[m.end() : i].strip()))
                break
            if i - m.end() > 2048:
                break
    return out


def variants(x):
    try:
        y = json.loads(x)
    except (TypeError, ValueError):
        return []
    if isinstance(y, (str, int, float)):
        y = [y]
    return (
        [str(z).strip() for z in y]
        if isinstance(y, list) and all(type(z) in (str, int, float) for z in y)
        else []
    )


def simple(z):
    z = (
        z.strip()
        .replace("−", "-")
        .replace(r"\dfrac", r"\frac")
        .replace(r"\tfrac", r"\frac")
    )
    if z.startswith("$") and z.endswith("$"):
        z = z[1:-1].strip()
    if len(z) > 250 or re.search(r"\d\s+\d", z):
        return None
    z = re.sub(r"\s+", "", z)
    m = re.fullmatch(r"\\(?:text|mathrm|mathbf)\{([-+.\d]+)\}", z)
    if m:
        z = m[1]
    try:
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", z):
            return Fraction(z)
        m = re.fullmatch(
            r"([+-]?)\\frac(?:\{([+-]?\d+)\}|(\d))(?:\{([+-]?\d+)\}|(\d))", z
        )
        if m:
            return (-1 if m[1] == "-" else 1) * Fraction(
                int(m[2] or m[3]), int(m[4] or m[5])
            )
        if re.fullmatch(r"[+-]?\d+/[+-]?\d+", z):
            a, b = z.split("/")
            return Fraction(int(a), int(b))
    except (ValueError, ZeroDivisionError):
        pass
    return None


def equiv(x, y):
    a, b = simple(x), simple(y)
    if a is not None and b is not None:
        return bool(a == b)
    if x.strip() == y.strip() and x.strip():
        return True
    return None


def target(v):
    if not v or any(not z for z in v) or not all(equiv(v[0], z) for z in v):
        return ""
    return v[0]


def deliver(t, r1=False):
    if r1 and (t.count("</think>") != 1 or "<think>" in t.split("</think>")[-1]):
        return "", 0, "no_clear_thought_boundary", ""
    z = t.rsplit("</think>", 1)[-1].strip()
    if not z:
        return "", 0, "empty_delivery", ""
    bs = boxes(z)
    n = len(bs)
    if len(BOX.findall(z)) != n:
        return "", n, "incomplete_box", z[-320:]
    if not n:
        return "", n, "unboxed", z[-320:]
    v = bs[-1][2]
    if not v:
        return "", n, "empty_box", z[-320:]
    if n > 1 and not all(equiv(v, b[2]) for b in bs):
        return v, n, "conflict", z[-320:]
    if not re.fullmatch(r"(?:\s|[.$*。!]|\\[)\]])*", z[bs[-1][1] :]):
        return v, n, "nonterminal", z[-320:]
    if n > 1:
        return v, n, "repeated", z[-320:]
    return v, n, "terminal", z[-320:]


def fmt_eq(x):
    z = x.strip().replace("−", "-")
    if z.startswith("$") and z.endswith("$") and z.count("$") == 2:
        z = z[1:-1].strip()
    z = re.sub(r"\\(?:left|right|displaystyle|textstyle)(?![a-zA-Z])", "", z)
    z = re.sub(r"\\[dt](frac|binom)(?![a-zA-Z])", r"\\\1", z)
    z = re.sub(r"\\(?:,|;|!| |quad\b|qquad\b)", " ", z)
    z = re.sub(
        r"\\(?:mathrm|text|textrm|textbf|mathbf|mbox)\{\s*([0-9A-Za-z.():%, -]+?)\s*\}",
        r"\1",
        z,
    )
    z = re.sub(r"\s*([{}+\-=_^,;:()*\[\]/<>!])\s*", r"\1", z.strip())
    z = re.sub(r"\\(sqrt|frac) (\d)(?!\d)", r"\\\1{\2}", z)
    z = re.sub(r"\\frac(\d)(\d)(?!\d)", r"\\frac{\1}{\2}", z)
    z = re.sub(r"\\sqrt(\d)(?!\d)", r"\\sqrt{\1}", z)
    z = (
        z.replace(r"\%", "%")
        .replace(r"\neq", r"\ne ")
        .replace(r"\leqslant", r"\leq")
        .replace(r"\geqslant", r"\geq")
    )
    return re.sub(" +", " ", z).strip()


def same(a, b):
    if not (a and b):
        return False
    x, y = fmt_eq(a), fmt_eq(b)
    if not x or not y:
        return False
    if x == y or equiv(x, y) == True:
        return True
    if x.lower() == y.lower() and x.lower() in (
        "yes",
        "no",
        "true",
        "false",
        "impossible",
        "even",
        "odd",
        "none",
    ):
        return True
    return bool(
        re.fullmatch(r"[A-E]", x)
        and y == "(" + x + ")"
        or re.fullmatch(r"[A-E]", y)
        and x == "(" + y + ")"
    )


def valfmt(z):
    z = z.strip()
    z = re.sub(r"(?<!\w)\\(?:qquad|quad)(?![A-Za-z])|\\[ ;,!]|\\\\", " ", z)
    z = z.strip(" \n\t$~")
    z = z[:-1] if z.endswith(".") else z
    z = z.strip(" \n\t$~")
    if re.fullmatch(r"-?[1-9]\d{0,2}(?:,\d{3})+", z):
        z = z.replace(",", "")
    z = fmt_eq(z)
    z = re.sub(r"(?<=[0-9])\s+(?=[a-zA-Z](?![a-zA-Z]))", "", z)
    return re.sub(r"\^\{([0-9a-z])\}", r"^\1", z)


@lru_cache(maxsize=30000)
def choices(q):
    if "<|im_start|>user\n" in q:
        q = q.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0]
    q = re.sub(
        r"\\(?:text(?:bf)?|mathrm|mathbf|textrm)\{\s*\(\s*([A-E])\s*\)(?:\s|\\ )*\}",
        r" (\1) ",
        q,
    )
    q = re.sub(r"(?m)^\s*([A-E])\.\s+", r"(\1) ", q)
    starts = list(re.finditer(r"\(([A-E])\)", q))
    if not starts:
        return {}
    # Require one continuous sequence of 3–5 fully labelled options at the end.
    pos = [i for i, x in enumerate(starts) if x[1] == "A"]
    if not pos:
        return {}
    starts = starts[pos[-1] :]
    if "".join(m[1] for m in starts) not in ("ABC", "ABCD", "ABCDE"):
        return {}
    opt = {}
    for i, m in enumerate(starts):
        z = q[m.end() : starts[i + 1].start() if i + 1 < len(starts) else None]
        if i == len(starts) - 1:
            z = re.sub(r"\n\s*\([^\n]{0,180}\b(?:19|20)\d\d\s*\)\s*$", "", z)
        w = valfmt(z)
        if not w or len(w) > 400:
            return {}
        opt[m[1]] = w
    if len(set(opt.values())) != len(opt):
        return {}
    return opt


def letter(z):
    m = re.fullmatch(r"(?:([A-E])|\(([A-E])\))", fmt_eq(z))
    return (m[1] or m[2]) if m else ""


def opt_eq(t, b, q):
    if not t or not b:
        return ""
    ch = choices(q)
    if not ch:
        return ""
    a = valfmt(t)
    w = valfmt(b)

    def label(z):
        k = letter(z)
        if k:
            return k if k in ch else ""
        m = re.fullmatch(r"\(([A-E])\)\s*[:.]?\s*(.+)", z)
        if m and m[1] in ch and same(m[2], ch[m[1]]):
            return m[1]
        hits = [k for k, v in ch.items() if same(z, v)]
        return hits[0] if len(hits) == 1 else ""

    ka = label(a)
    if ka and ka == label(w):
        return "question_option_" + ka
    return ""


def equivalent_presentation(u, t):
    if equiv(u, t) == True:
        return True
    # punctuation-delimited answer lists and ratios: ignore only spaces next to separators
    clean = lambda x: re.sub(r"\s*([,:])\s*", r"\1", x.strip())
    return bool(t and clean(u) == clean(t))


def adjudicate(text, t):
    bs = boxes(text)
    if not bs or len(bs) != len(BOX.findall(text)):
        return ""
    start, end, v = bs[-1]
    if not v or not equivalent_presentation(v, t):
        return ""
    suffix = text[end:]
    if not re.fullmatch(r"(?:\s|[.*$!。]|\\[)\]])*", suffix):
        return ""
    # If other boxes differ, require the last to be a separate explicit final line with no other result in that section.
    if all(equivalent_presentation(z, t) for _, _, z in bs):
        return "all_boxes_equal_and_terminal"
    part = text[bs[-2][1] : start]
    if re.search(
        r"(?i)(?:^|\n)[#*\s✅]*final answer\s*[:：]?[*\s$]*(?:\\\[)?\s*$", part
    ):
        return "explicit_final_section"
    return ""


def direct(v, t):
    v = re.sub(r"^\\(?:text|mathrm|textbf|mathbf)\{\s*([^{}]+?)\s*\}$", r"\1", v)
    if equivalent_presentation(v, t):
        return True
    if re.fullmatch("[A-E]", t) and v == "(" + t + ")":
        return True
    return False


def second(text, t, eos):
    a = adjudicate(text, t)
    if a:
        return a
    b = boxes(text)
    if not b or len(b) != len(BOX.findall(text)) or not eos:
        return ""
    if not all(direct(v, t) for _, _, v in b):
        return ""
    i, j, v = b[-1]
    rest = text[j:]
    if re.fullmatch(r"(?:\s|[.*$!。✅]|\\[)\]])*", rest):
        return "same_terminal_typography"
    if not re.search(
        r"(?i)(?:^|\n)[#*\s✅]*final answer\s*[:：]?[*\s$]*(?:\\\[)?\s*$", text[:i]
    ):
        return ""
    s = re.sub(r"^[\s*$✅.]+|[\s*$✅.]+$", "", rest)
    if re.fullmatch(
        r"(?i)(?:this is (?:the|a) (?:number|ratio|coefficient|point|value|minimum|maximum|sum|area|length|probability|general solution|total number|smallest|largest|answer|count|only|required|desired|exact|correct|final|result)\b)[^\n.!?]{0,145}",
        s,
    ) and not re.search(
        r"(?i)\b(?:not|wrong|incorrect|unless|except|but|however|if|instead)\b|=", s
    ):
        return "explicit_final_with_description"
    return ""


def prior(text, t, eos, q):
    why = second(text, t, eos)
    if why:
        return why
    b = boxes(text)
    if not eos or not b or len(BOX.findall(text)) != len(b) or not t:
        return ""
    i, j, v = b[-1]
    s = text[j:]
    final = bool(
        re.search(
            r"(?i)(?:^|\n)[#*\s✅]*(?:final (?:boxed )?answer|answer|correct (?:answer|choice)(?: is)?)\s*[:：]?[*\s$]*(?:\\\[)?\s*$",
            text[:i],
        )
    )
    clean = bool(re.fullmatch(r"(?:\s|[.*$!。✅]|\\[)\]])*", s))
    if not final and len(b) > 1 and not all(same(v, x[-1]) for x in b):
        return ""
    if clean and same(v, t):
        return "verified_typography"
    a = fmt_eq(t)
    w = fmt_eq(v)
    if clean and re.fullmatch(r"\(?[A-E]\)?", a):
        label = "(" + a.strip("()") + ")"
        if w.startswith(label) and w in fmt_eq(q) and fmt_eq(q).count(label) == 1:
            qs = fmt_eq(q).split(label)[1]
            rest = qs[len(w) - 3 :].strip()
            if len(w) > 3 and (not rest or re.match(r"\([A-E]\)|\\\\|[.$]", rest)):
                return "option_and_full_label"
    if (
        clean
        and "=" in a
        and a.count("=") == 1
        and re.fullmatch(r"[a-z](?:_\d)?", a.split("=")[0])
        and same(a.split("=")[1], v)
        and a.split("=")[0] in q
    ):
        return "target_lhs"
    if not final or not same(v, t):
        return ""
    # An unambiguous restatement naming the same number and count noun.
    rest = re.sub(r"[\s*$.!✅]+", " ", s).strip()
    if (
        re.fullmatch(r"[1-9]\d{0,7}", t)
        and re.fullmatch(
            r"(?i)(?:so,? |therefore,? |thus,? )?(?:there (?:are|were)(?: exactly| originally)?|the (?:answer|result|total) is) "
            + t
            + r" (?:[a-zA-Z -]+)",
            rest,
        )
        and not re.search(
            r"(?i)\b(?:not|except|but|if|only|instead|wrong|assume|assuming|possible that|unless|however|might|perhaps|less|more|about|approximately|at least|at most)\b",
            rest,
        )
    ):
        words = re.findall(r"[a-z]+", rest.lower().split(t)[-1])
        if any(
            z in q.lower().split() and z.endswith("s") and len(z) >= 4 for z in words
        ):
            return "count_confirmed_in_words"
    return ""


def confirmation(text, t, eos, q):
    why = prior(text, t, eos, q)
    if why:
        return why
    if not eos or not t:
        return ""
    b = boxes(text)
    if not b or len(b) != len(BOX.findall(text)):
        return ""
    i, j, v = b[-1]
    s = text[j:]
    if not v:
        return ""
    final = bool(
        re.search(
            r"(?i)(?:^|\n)[#*\s✅]*(?:final (?:boxed )?answer|answer|correct (?:answer|choice)(?: is)?)\s*[:：]?[*\s$]*(?:\\\[)?\s*$",
            text[:i],
        )
    )
    clean = bool(re.fullmatch(r"(?:\s|[.*$!。✅]|\\[)\]])*", s))
    if not final and len(b) > 1 and not all(same(v, x[-1]) for x in b):
        return ""
    if clean:
        o = opt_eq(t, v, q)
        if o:
            return o
        if re.sub(r"\^\{([0-9a-z])\}", r"^\1", fmt_eq(t)) == re.sub(
            r"\^\{([0-9a-z])\}", r"^\1", fmt_eq(v)
        ):
            return "exponent_braces"
    if not final:
        return ""
    if not same(v, t):
        if opt_eq(t, v, q):
            k = opt_eq(t, v, q)[-1]
            w = choices(q)[k]
            z = valfmt(s.strip(" .*✅$\n"))
            if same(z, w) and letter(v) == k:
                return "option_and_own_value_" + k
            if re.fullmatch(
                r"(?i)(?:the )?(?:correct )?(?:answer|option|choice) (?:is )?\(?"
                + k
                + r"\)?",
                z,
            ):
                return "option_reaffirmed_" + k
        return ""
    rest = re.sub(r"[\s*$✅]+", " ", s).strip(" .")
    if len(rest) > 210 or re.search(
        r"(?i)\b(?:not|except|but|if|instead|wrong|assume|assuming|unless|however|might|perhaps|incorrect|less than|more than|about|approximately|or|neither|invalid|impossible|only if)\b|[={}<>≈≠?!;]",
        rest,
    ):
        return ""
    units = {
        "mph": "miles per hour",
        "km": "kilomet(?:er|re)s?|km",
        "cm": "centimet(?:er|re)s?|cm",
        "kg": "kilograms?|kg",
        "dollars": "dollars",
        "minutes": "minutes",
        "years ago": "years ago",
        "kilometres": "kilometres",
        "kilometers": "kilometers",
        "degrees": "degrees",
        "hours": "hours",
        "seconds": "seconds",
    }
    u = fmt_eq(rest)
    if (
        u in units
        and re.search(r"\b(?:" + units[u] + r")\b", q, re.I)
        and (u != "degrees" or r"\circ" not in v)
        and simple(t) != None
    ):
        return "explicit_question_unit"
    if re.fullmatch(
        r"(?i)this is the (?:volume|least common multiple|greatest common (?:factor|divisor)|condition|price|minimum possible value|maximum possible value|distance|time|amount|cost|difference|expected number|total|smallest positive integer|greatest|percentage|number|value|sum|product|probability|area|perimeter|ratio|length)\b[a-zA-Z ,\-]+",
        rest,
    ):
        return "unambiguous_quantity_restatement"
    if not re.fullmatch(r"[1-9]\d{0,9}", t):
        return ""
    noun = r"(?:ways|choices|arrangements|integers|numbers|people|students|teams|trees|sides|days|hours|minutes|years|triangles|points|solutions|possibilities|games|sets|subsets|digits|dollars|books|boys|girls|men|women|balls|pairs|lockers|bullets|marbles|coins|apples|children|squares|dogs|cats)"
    if re.fullmatch(r"(?i)(?:(?:male|female) )?" + noun, rest) and re.search(
        r"\b" + re.escape(rest) + r"\b", q, re.I
    ):
        return "explicit_question_noun"
    clean_num = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", rest)
    if re.fullmatch(
        r"(?i)(?:(?:so|thus|therefore|hence),? )?(?:(?:there (?:are|were)|we have) (?:exactly )?)?"
        + t
        + r" (?:different |distinct |possible |male |female )?"
        + noun
        + r"(?: [a-zA-Z ,\'-]+)?",
        clean_num,
    ) and not re.search(
        r"(?i)\b(?:remaining|rejected|excluded|missing|incorrect|invalid|other|fewer|extra)\b",
        clean_num,
    ):
        n = re.search(noun, clean_num, re.I)[0]
        if re.search(r"\b" + n + r"\b", q, re.I):
            return "same_count_and_noun"
    return ""


def layout_final(s):
    a = fmt_eq(s)
    a = re.sub(
        r"\\(?:text|mathrm|textbf|mathbf|mbox|textnormal)\s*\{\s*([^{}]+?)\s*\}",
        r" \1 ",
        a,
    )
    a = re.sub(r"\\(?:quad|qquad)(?![a-z])|\\[, ;!]|~", " ", a)
    a = re.sub(r"\s*([(),=:+\-\[\]])\s*", r"\1", a)
    a = re.sub(r"\^\{([0-9a-z])\}", r"^\1", a)
    return re.sub(" +", " ", a).strip()


def standard_list(s):
    if re.search(r"(?<![\d.])[1-9]\d{0,2}(?:,\d{3})+(?!\d)", s):
        return ""
    s = re.sub(r"\s*,?\s*\b(?:and|or)\b\s*", ",", s)
    if not (
        re.fullmatch(r"-?\d+(?:,-?\d+)+", s)
        or re.fullmatch(r"\(-?\d+(?:,-?\d+)+\)(?:,\(-?\d+(?:,-?\d+)+\))+", s)
    ):
        return ""
    return s


def equivalent(t, u, q):
    a, b = layout_final(t), layout_final(u)
    if not (a and b):
        return ""
    if same(a, b):
        return "whole_layout"
    lab = letter(a)
    c = choices(q)
    if len(c) > 0:
        ans = opt_eq(a, b, q)
        if ans:
            return ans
        if lab in c and same(valfmt(b), c[lab]):
            return "whole_option_value"
    if standard_list(a) and standard_list(a) == standard_list(b):
        return "ordered_complete_list"
    m = re.fullmatch(r"([a-zA-Z]|[a-zA-Z]_\d)=(.+)", a)
    if (
        m
        and re.search(r"(?<![a-zA-Z])" + re.escape(m[1]) + r"(?![a-zA-Z])", q)
        and same(m[2], b)
    ):
        return "named_target"
    return ""


def explicit(t, text, q, eos):
    if not eos or not t:
        return ""
    bs = boxes(text)
    if not bs or len(BOX.findall(text)) != len(bs):
        return ""
    i, j, u = bs[-1]
    if not u:
        return ""
    suf = text[j:].replace("\\]", "").replace("\\)", "").strip(" *.✅$!。\n\t")
    if len(bs) > 1 and not all(equivalent(t, m[2], q) for m in bs):
        if not re.search(
            r"(?i)(?:^|\n)[#*\s✅]*(?:final (?:boxed )?answer|answer)\s*[:：]?[*\s$]*(?:\\\[)?\s*$",
            text[:i],
        ):
            return ""
    why = equivalent(t, u, q)
    if not why:
        return ""
    if not suf:
        return why
    s = re.sub(r"[*$✅]", "", suf)
    m = re.fullmatch(
        r"(?i)(?:(?:so|thus|therefore|hence),?\s+)?(?:the )?(?:correct )?(?:answer|choice|option)(?: is)?\s*[:：]?\s*\(?([A-E])\)?(?:\s*[:.]?\s+(.+))?",
        s,
    )
    if m and m[1].upper() in choices(q):
        lab = m[1].upper()
        if not (letter(t) == lab or opt_eq(t, lab, q)):
            return ""
        if m[2] and not same(valfmt(m[2]), choices(q)[lab]):
            return ""
        return "option_reaffirmation"
    return ""


def numeric(z):
    return (
        len(z) < 160
        and bool(
            re.fullmatch(
                r"(?:[0-9.{}()+*/^ -]|\\(?:d?frac|tfrac|sqrt|pi|cdot|times))+", z
            )
        )
        and not re.search(r"\d{20}|\^\s*\{?\d{3}|\^.*\^|\d\s+\d", z)
    )


def judge(pairs):
    result = []
    work = []
    ix = []
    for target, text in pairs:
        v, n, kind, _ = deliver(text)
        x = dict(value=v, nbox=n, extraction=kind, score=None, why=kind, parsed=False)
        if kind == "terminal":
            flag = equiv(v, target)
            if flag != None:
                x.update(
                    score=int(flag),
                    why="whole_exact" if flag else "distinct_rational",
                    parsed=True,
                )
            elif numeric(v) and numeric(target):
                work.append(dict(answer=target, text="\\boxed{" + v + "}"))
                ix.append(len(result))
            else:
                x.update(why="semantic_review")
        result.append(x)
    for start in range(0, len(work), 32):
        for j, y in zip(
            ix[start : start + 32], offline(work[start : start + 32]), strict=True
        ):
            result[j].update(
                why="mv080_" + y["grade"],
                score=y["score"] if y["grade"] in ("correct", "incorrect") else None,
                parsed=y["grade"] in ("correct", "incorrect"),
            )
    return result


def inside(inputs):
    graded = judge([(x["verified_gold"], y["text"]) for x, y in inputs])
    out = []
    for (x, y), g in zip(inputs, graded, strict=True):
        scores = []
        b = boxes(y["text"])
        values = [x["verified_gold"]] + x["aliases"]
        for t in values:
            why = confirmation(y["text"], t, y["eos"], x["problem"])
            if not why:
                why = explicit(t, y["text"], x["problem"], y["eos"])
            if why:
                scores.append(why)
        status = "adjudicate"
        ok = None
        if scores or g["score"] == 1:
            status = "correct"
            ok = True
        elif g["score"] == 0:
            status = "unequal"
            ok = False
        out.append(
            dict(
                status=status,
                correct=ok,
                parsed=ok != None,
                extracted=g["value"],
                boxes=g["nbox"],
                judge=g,
                confirmation=scores,
                review=ok == None
                or g["extraction"] != "terminal"
                and not scores
                or bool(g["why"].startswith("mv080_")),
            )
        )
    return out


def offline(items):
    from .mv import evaluate

    return [evaluate(x) for x in items]
