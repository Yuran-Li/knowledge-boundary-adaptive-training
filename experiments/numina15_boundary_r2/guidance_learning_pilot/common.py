import os as _kbat_os
import hashlib
import json
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
E = D.parent
sys.path[:0] = [str(E / "scripts"), str(E.parents[1])]
CFG = json.loads((E / "configs/protocol.json").read_text())
CFG['model'] = _kbat_os.environ['KBAT_MODEL']
SEEDS = tuple(range(2042, 2050))
CONDITIONS = ("C0", "S", "P", "R")


def read(name):
    return [json.loads(line) for line in (D / name).read_text().splitlines()]


def line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


def write(name, rows):
    dest = D / name
    tmp = dest.with_suffix(".partial")
    tmp.write_text("".join(map(line, rows)))
    tmp.replace(dest)


def digest(name):
    return hashlib.sha256((D / name).read_bytes()).hexdigest()


def questions():
    import random
    manifest = read("../manifests/training.jsonl")
    pool = [q for q in manifest if q["k8_correct"] == 0]
    assert len(manifest) == 2000 and len(pool) == len({q["id"] for q in pool}) == 500
    rows = read("sampled_questions.jsonl")
    assert rows == random.Random(42).sample(pool, 100)
    assert not set(SEEDS).intersection(CFG["seeds"])
    return rows


def hints():
    seal = json.loads((D / "freeze.json").read_text())
    assert all(digest(k) == v for k, v in seal.items())
    rows = read("guidance_manifest.jsonl")
    assert [r["id"] for r in rows] == [q["id"] for q in questions()]
    return {(r["id"],c):v for r in rows for c,v in r["texts"].items()
            if v and r["flags"][c]["verdict"] in ("ok","uncertain")}


def messages(q, condition, hint=None):
    from prompt import math_messages
    text = q["question"]
    if condition != "C0":
        assert hint and condition in CONDITIONS
        text += "\n\nAdditional guidance:\n\n" + hint
    return math_messages(text)
