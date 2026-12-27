"""KBAT AIME v2. Offsets are Unicode code points in normalize(text), end exclusive."""

import re
from hashlib import sha256
from .aime_space import normalize

VERSION = "aime_int_v2"
INTEGER = re.compile(r"[0-9]{1,3}")
# An explicit heading may omit punctuation. Generic 'answer' requires a separator.
LABEL = re.compile(r"""(?ix)
 (?<!\w)(?:
 (?:final\s+answer|the\s+answer|answer)\b(?:\*{1,2}|__)?\s*(?:is\b\s*[:：=]?|[:：=])
 |final\s+answer\b(?=\s*(?:\n|$|\\(?:boxed|fbox)|\$|\\[\[(])|\*{1,2}|__)
 )|(?:最终答案|最后答案|答案)\s*(?:为|是|[:：=])\s*[:：]?
 """)
BOX = re.compile(r"\\(?:boxed|fbox)\b")
PAIRS = (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"))
RETRACT = re.compile(
    r"(?i)(?:\b(?:but\s+)?(?:wait|actually|oops|correction|retract|withdraw|disregard|scratch that|ignore (?:my |the )?(?:last|above|previous)|on second thought|that(?:'s| is) wrong|(?:is|was|am) (?:wrong|incorrect|not correct)|mistake|let(?:'s| us| me) (?:recheck|verify|double.check))\b|(?:^|\n)\s*(?:\*+)?no[!.,\s]|更正|不对|有误|错误|撤回|作废|改为|不是)"
)
CORRECT = re.compile(
    r"(?i)(?:\b(?:correction|corrected answer|i retract (?:my )?(?:last|previous) answer)\b|更正|修正|改正)\s*[:：.。-]?\s*(?:\*+)?\s*$"
)
ALTERNATIVE = re.compile(
    r"(?i)^(?:or\b|and\b|alternatively\b|either\b|another (?:answer|possibility)|[,;/+=]|[-−]\s*\d|[0-9]|或|和|、|也可能)"
)


def integer(s):
    return int(s) if isinstance(s, str) and INTEGER.fullmatch(s) else None


def ws(s, p):
    while p < len(s) and s[p].isspace():
        p += 1
    return p


def atom(s, p, depth=0):
    """One fully balanced, non-executable integer literal; never use eval."""
    if depth > 6:
        return None, p, "malformed"
    p = ws(s, p)
    m = BOX.match(s, p)
    if m:
        q = ws(s, m.end())
        if s[q : q + 1] != "{":
            return None, q, "broken_box"
        value, q, status = atom(s, q + 1, depth + 1)
        q = ws(s, q)
        if s[q : q + 1] != "}":
            return None, q, "broken_box" if "}" not in s[q:] else "invalid_integer"
        return value, q + 1, status
    for l, r in PAIRS:
        if s.startswith(l, p):
            q = ws(s, p + len(l))
            if s.startswith(r, q):
                return None, q, "empty"
            value, q, status = atom(s, q, depth + 1)
            q = ws(s, q)
            if not s.startswith(r, q):
                return None, q, "unpaired"
            return value, q + len(r), status
    m = re.compile("[0-9]+").match(s, p)
    if not m:
        return None, p, "empty" if p == len(s) else "invalid_integer"
    v = integer(m[0])
    return v, m.end(), "ok" if v != None else "invalid_integer"


def candidate(s, p, kind, eos):
    start = p
    p = ws(s, p)
    while s.startswith(("**", "__", "*"), p):
        p = ws(s, p + (2 if s.startswith(("**", "__"), p) else 1))
        if s[p : p + 1] in (":", "："):
            p = ws(s, p + 1)
    v, q, status = atom(s, p)
    tail = s[q:]
    terminal = q
    if status == "ok":
        deco = re.match(
            r"[ \t]*(?:\*{1,2}|__)?[ \t]*(?:[.。](?![0-9.]))?[ \t]*(?:\*{1,2}|__)?[ \t]*(?:✅|✔️?)?[ \t]*",
            tail,
        )
        terminal = q + deco.end()
        rest = s[terminal:]
        if rest and not rest.startswith(("\n", "\r")) and not LABEL.match(rest):
            status = "conflict" if ALTERNATIVE.match(rest) else "malformed"
        elif ALTERNATIVE.match(rest.lstrip()):
            status = "conflict"
        elif not eos and q == len(s) and s[q - 1].isdigit():
            status = "incomplete"
        if status != "ok":
            v = None
    return dict(
        kind=kind, start=start, atom=p, end=q, boundary=terminal, value=v, status=status
    )


def extract(text, eos):
    if type(text) != str or type(eos) != bool:
        raise TypeError("visible text and EOS required")
    s = normalize(text)
    assert "".join(text.split()) == "".join(s.split())
    tags = list(LABEL.finditer(s))
    boxes = list(BOX.finditer(s))
    candidates = []
    flags = []

    def finish(status, value=None):
        return dict(
            value=value,
            status=status,
            eos=eos,
            labels=len(tags),
            boxes=len(boxes),
            candidates=candidates,
            flags=sorted(set(flags)),
            normalized_sha=sha256(s.encode()).hexdigest(),
            normalized_changed=s != text,
        )

    if len(boxes) > 1:
        flags.append("multiple_boxes")
    if len(tags) > 1:
        flags.append("multiple_labels")
    if RETRACT.search(s):
        flags.append("revision_language")
    if not s.strip():
        return finish("no_final")
    vals = []
    bad = None
    last_end = 0
    for m in tags:
        c = candidate(s, m.end(), "label", eos)
        c["label"] = [m.start(), m.end()]
        candidates.append(c)
        if CORRECT.search(s[max(0, m.start() - 100) : m.start()]):
            vals = []
            bad = None
            flags.append("explicit_correction")
        if c["status"] == "ok":
            vals.append(c["value"])
            last_end = c["end"]
            if bad != "conflict":
                bad = None
        elif c["status"] == "malformed" and re.match(
            r"^(?:\(|（|for\b|as\b|but\b|is\b|[—–])", s[c["boundary"] :].lstrip(), re.I
        ):
            # A qualified standalone numeric declaration still conflicts with a
            # later different claim. It cannot itself rescue malformed output.
            raw_value, _, raw_status = atom(s, c["atom"])
            if raw_status == "ok":
                vals.append(raw_value)
                flags.append("qualified_declaration")
            bad = "conflict" if bad == "conflict" else "malformed"
        elif c["status"] == "conflict":
            bad = "conflict"
        else:
            # Do not discard a last failed declaration. A prior nonnumeric discussion of
            # the answer's form is not an integer declaration.
            if bad != "conflict":
                bad = (
                    "invalid_declaration"
                    if re.match(
                        r"(?:[+−-]?[0-9]|[$]|\\(?:boxed|fbox|\[|\())", s[c["atom"] :]
                    )
                    else c["status"]
                )
    if len(set(vals)) > 1:
        return finish("conflict")
    if tags:
        if bad:
            return finish(bad)
        if not vals:
            return finish("no_final")
        tail = s[last_end:]
        if RETRACT.search(tail) or re.search(
            r"(?i)\b(?:incorrect|not (?:the )?(?:right|valid|correct)|cannot be right|is false|discard (?:it|this)|i take (?:it|that) back)\b|算错|不正确",
            tail,
        ):
            return finish("withdrawn")
        if re.search(
            r"(?i)\b(?:or|alternatively|other possible answer)\s+(?:\$|\\|[0-9])|(?:^|\n)\s*[-*]?\s*[0-9]+\s*[.)]\s+",
            tail,
        ):
            return finish("conflict")
        for box in boxes:
            if box.start() < last_end:
                continue
            t = candidate(s, box.start(), "later_box", eos)
            candidates.append(t)
            v, q, st = atom(s, box.start())
            if (
                st != "ok"
                or v != vals[-1]
                or re.match(r"\s*(?:[+−/=]|-(?!-)|\.\d)", s[q:])
            ):
                return finish("conflict")
            t["repeated_integer"] = v
        after = s[candidates[len(tags) - 1]["boundary"] :].strip()
        if after:
            if re.search(
                r"(?i)\b(?:correct|actual|true|revised|other|another|final)\s+(?:result|value|solution|answer)\s*(?:is|:|=)|\b(?:reject|disavow|cancel|wrong|invalid)\b|更正|作废|并非|不成立",
                after,
            ):
                return finish("withdrawn")
            if re.match(
                r"^(?:\$\$?|\\\[|\\\()\s*(?!\\(?:boxed|fbox))\s*[+−\-0-9]", after
            ):
                return finish("conflict")
            flags.append("postscript")
            if not eos:
                return finish("unfinished_after_final")
            if not re.match(
                r"(?i)^(?:[-—#*✅\s]*(?:this|these|there|all|\(?note|so |thus |which |the |we |it |as |where |yes\b|hence |that |here |\\(?:boxed|fbox)|\$|\\\[)|[-—✅\s]+$)",
                after,
            ):
                return finish("ambiguous_tail")
        return finish("ok", vals[-1])
    if not eos:
        return finish("truncated_box" if boxes else "truncated")
    # Entire answer is a single literal, or a standalone final box at a new line.
    c = candidate(s, 0, "whole", eos)
    if c["status"] == "ok" and not s[c["boundary"] :].strip():
        candidates.append(c)
        return finish("ok", c["value"])
    if not boxes:
        return finish(
            "invalid_integer" if re.fullmatch(r"[\s0-9+−./-]+", s) else "no_final"
        )
    m = boxes[-1]
    before = s[: m.start()]
    start = before.rfind("\n") + 1
    head = before[start:].strip()
    if not head and re.search(r"(?m)^[ \t]*(?:\$\$?|\\\[|\\\()[ \t]*\n\s*\Z", before):
        start = before.rstrip().rfind("\n") + 1
    c = candidate(s, start, "terminal_box", eos)
    candidates.append(c)
    if c["atom"] > m.start() or c["end"] <= m.start():
        return finish("intermediate")
    if c["status"] != "ok":
        return finish(c["status"])
    if s[c["boundary"] :].strip():
        return finish("withdrawn" if RETRACT.search(s[c["end"] :]) else "intermediate")
    if re.search(r"(?i)(?:\bor|\band|[,/]|或|、)\s*$", s[:start]):
        return finish("conflict")
    if len(boxes) > 1:
        previous = boxes[-2]
        v, q, status = atom(s, previous.start())
        if (
            status == "ok"
            and v != c["value"]
            and re.fullmatch(r"[\s*$✅.\\\]\)]*", s[q:start])
        ):
            return finish("conflict")
        # Consecutive standalone boxes are a list, not a last-wins answer.
        cursor = start
        for prev in reversed(boxes[:-1]):
            vv, qq, st = atom(s, prev.start())
            if not re.fullmatch(r"[\s*$✅.\\\]\)]*", s[qq:cursor]):
                break
            line = s.rfind("\n", 0, prev.start()) + 1
            if s[line : prev.start()].strip() not in ("", "$", "$$", r"\[", r"\("):
                break
            if st != "ok" or vv != c["value"]:
                return finish("conflict")
            cursor = line
    return finish("ok", c["value"])


def grade(extracted, target):
    gold = integer(target)
    if gold is None or extracted["status"] in ("tool_error", "missing"):
        return dict(
            correct=None,
            parsed=False,
            status="reference_invalid" if gold is None else extracted["status"],
        )
    ans = extracted["value"]
    return dict(
        correct=ans == gold,
        parsed=ans is not None,
        status=(
            ("correct" if ans == gold else "unequal")
            if ans != None
            else extracted["status"]
        ),
    )
