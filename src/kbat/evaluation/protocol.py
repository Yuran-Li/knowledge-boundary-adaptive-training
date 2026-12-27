from ..common import ROOT, read, digest, sha, check, local, lines
from ..handoff import TOKENIZER, TEMPLATE

CONFIG = ROOT / "configs/eval"
DATA = "data/benchmarks"
SIZES = {
    "Verified400": (400, 16, 4096),
    "Omni": (1500, 8, 16384),
    "MATH500": (500, 8, 16384),
    "AIME25": (30, 32, 16384),
    "AIME26": (30, 32, 16384),
    "Legacy": (100, 8, 4096),
}


def config(name):
    if name in ["formal400", "full", "external"]:
        return read(CONFIG / (name + ".json"))
    check(name in SIZES or name == "pilot", "unknown benchmark")
    return read(CONFIG / "full.json") | dict(views=[name])


def roster(b, root=ROOT, pin=True):
    p = local(root, f"{DATA}/{b}/v1")
    m = local(p, "manifest.json")
    if pin:
        check(sha(m) == read(CONFIG / "pins.json")[b], "benchmark digest " + b)
    doc = read(m)
    for k, v in doc["files"].items():
        check(sha(local(p, k)) == v, "benchmark file " + k)
    targets = read(p / "targets.json")
    rows = list(lines(p / "roster.jsonl"))
    n, k, cap = SIZES[b]
    check(len(rows) == len({r["id"] for r in rows}) == len(targets) == n, "roster size")
    for r in rows:
        check(
            len(r["seeds"]) == len(set(r["seeds"])) == k
            and r["cap"] == cap
            and r["bench"] == b,
            "seed or length",
        )
        r["target"] = targets[r["id"]]
    return rows


def requests(r, cfg):
    engine = cfg["engine"]
    if r["bench"] == "Legacy":
        engine = engine | dict(maxlen=8192)
    proto = digest([engine, cfg["decoding"], TOKENIZER, TEMPLATE])
    for j, seed in enumerate(r["seeds"]):
        yield dict(
            prompt_token_ids=r["prompt"],
            seed=seed,
            cap=r["cap"],
            slot=digest([r["id"], j]),
            protocol=proto,
        )


def generation(model, x):
    return digest([model["weight_id"], x])


def score_key(key, output, r, cfg, limit=None):
    return digest(
        [
            key,
            output,
            r["target"],
            cfg["scorers"][r["bench"]],
            limit or r["cap"],
            "tokenizer-skip-special-held-utf8-v1",
        ]
    )


def validate(y, cap, *, gemma=False):
    stops = (106, 1) if gemma else (151645, 151643)
    t = y["token_ids"]
    e = t[-1] in stops
    check(
        0 < len(t) <= cap
        and min(t) >= 0
        and max(t) < (262208 if gemma else 151936)
        and not set(t[:-1]) & set(stops),
        "answer tokens",
    )
    check(
        y.get("eos", e) == e
        and (
            (e and y["finish_reason"] == "stop")
            or y["finish_reason"] == "length"
            and len(t) == cap
        ),
        "answer termination",
    )
    return e
