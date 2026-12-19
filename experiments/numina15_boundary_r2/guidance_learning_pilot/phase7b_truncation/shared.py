"""Frozen Phase 7B resources. No model or source cache writes."""

import hashlib, json, os, sys, fcntl, tempfile
from pathlib import Path
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
RUNS = Path(os.environ["KBAT_RUNS"])
ROOT = RUNS / "phase7b-truncation-recovery-20261218"
MODEL = Path(os.environ["KBAT_MODEL"])
C = (
    Path(os.environ["KBAT_HISTORY"])
    / PILOT.relative_to(PILOT.parents[2])
    / "phase5b_no_sft"
)
G = RUNS / "g2-aux-opsd-r2-20261218/outputs"
ARMS = {"C2": C, "G2": G}
DOMAINS = {"Zero": 500, "Mixed": 1000, "All-correct": 500, "Omni": 100}
SAMPLE = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=4096)
EOS = {151645, 151643}
BUDGETS = (4096, 5120, 6144, 7168, 8192)
sys.path[:0] = [
    str(HERE),
    str(PILOT / "phase2_learning_comparison_461"),
    str(PILOT.parents[2]),
]


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def adapter(a):
    return ARMS[a] / "formal" / a[0] / "round2_adapter"


def seed(q, j):
    return (
        int(hashlib.sha256(f"KBAT-7B-v1|{q}|{j}".encode()).hexdigest()[:8], 16)
        & 0x7FFFFFFF
    )


def save(p, obj, replace=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    tmp = Path(f.name)
    try:
        if replace:
            tmp.replace(p)
        else:
            os.link(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def check_end(ids, reason):
    assert 0 < len(ids) <= 4096 and reason in ("stop", "length")
    assert not EOS.intersection(ids[:-1])
    if reason == "length":
        assert len(ids) == 4096
    else:
        assert ids[-1] in EOS


def prefix(r):
    assert (
        r["finish_reason"] == "length"
        and len(r["token_ids"]) == 4096
        and r["token_ids"][-1] not in EOS
    )
    return r["prompt_ids"] + r["token_ids"]


def inputs(name, plan):
    p = ROOT / "inputs" / f"{name}.json"
    n, digest = plan["shards"][name]
    assert sha(p) == digest
    batch = read(p)
    assert len(batch) == n
    return batch


def full_text(tok, r, y, cap=8192):
    # Decode across the byte boundary. Streaming detokenization withholds an
    # incomplete UTF-8 codepoint at the end of a prefix.
    ids = y["ids"][: cap - 4096]
    text = decode(tok, r["token_ids"] + ids)
    if text.endswith("\ufffd"):
        for n in range(1, 5):
            short = decode(tok, (r["token_ids"] + ids)[:-n])
            if not short.endswith("\ufffd"):
                text = short
                break
    assert text.startswith(r["text"])
    return text


def verify_output(r, y):
    assert (y["id"], y["j"], y["seed"], y["arm"]) == (
        r["id"],
        r["sample_index"],
        seed(r["id"], r["sample_index"]),
        r["checkpoint"],
    )
    check_end(y["ids"], y["finish"])
    assert y["seed"] == r["continuation_seed"]
    assert y["prefix_sha"] == hashlib.sha256(bytes_ids(prefix(r))).hexdigest()


def bytes_ids(ids):
    import struct

    return struct.pack(f"<{len(ids)}I", *ids)
