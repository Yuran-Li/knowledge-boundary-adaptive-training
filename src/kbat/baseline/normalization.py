import re, unicodedata


def norm(q):
    q = (
        unicodedata.normalize("NFC", q)
        .replace(r"\dfrac", r"\frac")
        .replace(r"\tfrac", r"\frac")
    )
    q = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", q)
    q = re.sub(r"\\[,;!]|\\(?:quad|qquad)(?![A-Za-z])", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def loose(q):
    q = (
        re.sub(r"\\[()[\]]|[\s$]|\\(?:displaystyle|textstyle)\b", "", norm(q))
        .replace("−", "-")
        .replace("×", r"\times")
    )
    return q.lower()
