"""KBAT-1024 data-only interface. No planning, routing, inference or device initialization."""

import hashlib, json
from pathlib import Path
from .core import private

DATA = "kbat_1024_three_strata/v1"
PIN = "65b4e0acb864cc9371fedd69a076abf59959f01755ad8d65cc114a4234f19512"


def _check(cond):
    if not cond:
        raise ValueError("invalid KBAT-1024 binding or data")


def _hash(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def dataset(cfg, root=None):
    """Same signature and return shape as src.kbat.mz.dataset for M1 and M1-F."""
    p = Path(root or private()).absolute() / "data/train" / DATA
    _check(
        p.resolve() == p
        and cfg["manifest_sha"] == PIN
        and cfg.get("dataset", DATA) == DATA
    )
    for name in ("manifest.json", "train.jsonl", "answers.jsonl", "order.json"):
        _check((p / name).is_file() and not (p / name).is_symlink())
    _check(_hash(p / "manifest.json") == PIN)
    m = json.loads((p / "manifest.json").read_bytes())
    files = m["files"]
    _check(m["dataset"] == DATA and all(_hash(p / k) == v for k, v in files.items()))
    rows = [json.loads(line) for line in (p / "train.jsonl").read_bytes().splitlines()]
    order = json.loads((p / "order.json").read_bytes())
    _check(len(rows) == len({r["id"] for r in rows}) == 1024)
    _check(
        all(
            set(r) == {"id", "problem", "verified_solution"}
            and all(type(z) == str and z.strip() for z in r.values())
            for r in rows
        )
    )
    _check(
        len(order) == 64
        and sorted(j for b in order for j in b["index"]) == list(range(1024))
    )
    for s, b in enumerate(order, 1):
        _check(b["step"] == s and b["epoch"] == 1 and len(b["index"]) == 16)
        _check(b["ids"] == [rows[j]["id"] for j in b["index"]])
    if cfg.get("guidance") == "none":
        rows = [dict(id=r["id"], problem=r["problem"]) for r in rows]
    return rows, order, files
