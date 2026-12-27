import re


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
