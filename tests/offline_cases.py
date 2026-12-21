import sys, concurrent.futures, collections
from pathlib import Path
from src.kbat.common import check, read, ROOT, js
from src.kbat.evaluation.cache import Cache
from src.kbat.evaluation.protocol import (
    config,
    roster,
    requests,
    generation,
)
from src.kbat.evaluation.runner import select
from src.kbat.evaluation.score import score
from src.kbat.evaluation.prefix import prefix
from src.kbat.handoff import snapshot


def run(tmp):
    from cpu_regression import run as regression

    result = regression(tmp)
    from research_options import exercise

    result["research"] = exercise(tmp)
    from src.kbat.devices import candidates
    from src.kbat.evaluation.runner import smoke_rows, check_generation_scope
    from types import SimpleNamespace
    from cpu_regression import rejects

    scope = SimpleNamespace(smoke=True, sandbox=tmp, prefix=None, approval=tmp / "keys")
    check_generation_scope(scope, ["B0"])
    for field, value in (
        ("sandbox", None),
        ("smoke", False),
        ("prefix", 4096),
        ("approval", None),
    ):
        bad = SimpleNamespace(**(vars(scope) | {field: value}))
        rejects(lambda: check_generation_scope(bad, ["B0"]), "explicit missing keys")
    rejects(
        lambda: check_generation_scope(scope, ["B1", "B2"]), "explicit missing keys"
    )
    check_generation_scope(
        SimpleNamespace(
            smoke=False, sandbox=None, prefix=None, approval=scope.approval
        ),
        ["B1"],
    )

    info = [["0", "GPU-A", "10", "49140", "48500", "0"]]
    check(candidates(info, [], {}).keys() == {"0"}, "idle device")
    check(not candidates(info, [("GPU-A", "123")], {}), "small process on GPU")
    check(not candidates([info[0][:-1] + ["1"]], [], {}), "busy GPU")
    check(not candidates(info, [], {"CUDA_VISIBLE_DEVICES": "1"}), "outside assignment")
    smoke = smoke_rows()
    cfg = config("full")
    check(len(smoke) == 12, "fixed smoke roster")
    for j, b in enumerate(("Verified400", "Omni", "MATH500")):
        check(
            [list(requests(r, cfg)) for r in smoke[4 * j : 4 * j + 4]]
            == [list(requests(r, cfg))[:2] for r in roster(b)[:4]],
            "smoke decoding",
        )
    result["smoke_requests"] = sum(len(r["seeds"]) for r in smoke)
    c = Cache()
    cfg = config("full")
    b1 = read(ROOT / "configs/baselines.json")["B1"]
    r = roster("MATH500")[0]
    x = next(requests(r, cfg))
    k = generation(b1, x)
    check(c.lookup(k, r, cfg)[0] == "hit", "positive")
    for name, new in [
        ("seed", x["seed"] + 1),
        ("prompt_token_ids", x["prompt_token_ids"] + [1]),
        ("cap", 8192),
    ]:
        status, _ = c.lookup(generation(b1, x | {name: new}), r, cfg)
        check(status == "missing", name)
        result[name] = dict(expected="missing", actual=status)
    cfg2 = cfg | {"scorers": {b: "new-rule" for b in cfg["scorers"]}}
    statuses = collections.Counter()
    for q in select(config("formal400")):
        for req in requests(q, cfg2):
            statuses[c.lookup(generation(b1, req), q, cfg2)[0]] += 1
    check(statuses == {"score_only": 21120}, "scorer-only")
    result["scorer_change"] = statuses
    check(c.lookup(k, r | {"target": "changed"}, cfg)[0] == "score_only", "gold")
    check(
        len(list(select(cfg | {"views": ["pilot", "MATH500"]}))) == 500,
        "subset overlap",
    )
    c.conflicts.add(k)
    check(c.lookup(k, r, cfg)[0] == "conflict" and not c.claim(k, "test"), "conflict")
    result["conflict"] = "rejected"
    c.close()
    ns = tmp / "concurrent"
    db = Cache(ns)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        owners = list(pool.map(lambda j: db.claim("unique", str(j)), range(8)))
    check(sum(owners) == 1, "atomic claim")
    db = Cache(ns)
    check(
        db.lookup("unique", r, cfg)[0] == "inflight"
        and not db.claim("unique", "other"),
        "restart",
    )
    db.finish(
        "unique",
        str(owners.index(True)),
        dict(token_ids=[1, 151645], text="a", finish_reason="length"),
        2,
    )
    check(not Cache(ns).claim("unique", "another"), "duplicate")
    result["atomic_claims"] = sum(owners)
    from src.kbat.evaluation.runner import stream

    queue = []
    loaded = []

    def submit(k, x):
        queue.append((k, x))
        check(len(queue) <= 32, "active requests")

    def receive():
        k, x = queue.pop()
        yield k, x["prompt_token_ids"], dict(
            token_ids=[32, 151645], text="A", finish_reason="stop"
        )

    jobs = [(f"toy-{j}", cfg, x) for j in range(35)]
    check(
        stream(db, jobs, "r", submit, receive, lambda: loaded.append(True)) == 35
        and loaded == [True],
        "stream",
    )
    check(
        stream(Cache(ns), jobs, "restart", submit, receive, lambda: None) == 0,
        "restart duplicate",
    )
    result["stream"] = dict(committed=35, reissued=0)
    db.register(["outside-a", "outside-b"], "external/job")
    check(
        Cache(ns).lookup("outside-a", r, cfg)[0] == "inflight"
        and not db.claim("outside-b", "restart"),
        "external reservation",
    )
    with db.transaction() as conn:
        conn.execute("update generation set content=? where key='toy-3'", (b"broken",))
    check(Cache(ns).lookup("toy-3", r, cfg)[0] == "conflict", "corrupt live output")
    result["damaged_live"] = "conflict"
    result["external"] = "inflight"

    expected = {"MATH500": 4000, "Omni": 12000, "Legacy": 800}
    legacy = read(ROOT / "configs/baselines.json")["O461"]
    old_cache = Cache()
    for b, n in expected.items():
        count = sum(
            old_cache.lookup(generation(legacy, x), r, cfg)[0] == "hit"
            for r in roster(b)
            for x in requests(r, cfg)
        )
        check(count == n, "legacy slots " + b)
    old_cache.close()
    result["old461"] = expected
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(snapshot() / "tokenizer.json"))
    check(
        prefix(tok, [32, 151645], 2)[1] and not prefix(tok, [32, 33, 151645], 2)[1],
        "EOS at limit",
    )
    check(prefix(tok, [32, 33, 151645], 1)[0] == "A", "prefix leakage")
    return result


def grades():

    c = Cache()
    cfg = config("full")
    m = read(ROOT / "configs/baselines.json")["B0"]
    result = {}
    for b in ["Verified400", "AIME25", "AIME26", "Omni", "MATH500", "Legacy"]:
        samples = []
        expected = []
        for r in roster(b):
            if b == "MATH500" and not r["pilot"]:
                continue
            if r.get("eligible", True) == False:
                continue
            for x in requests(r, cfg):
                state, z = c.lookup(generation(m, x), r, cfg)
                if state != "hit" or z["correct"] is None or z.get("review"):
                    continue
                y = c.answer(z)
                samples.append([r["target"], r["problem"], y["text"], z["eos"]])
                expected.append(z["raw_correct"])
                break
            if len(samples) == 3:
                break
        check(len(samples) == 3, "fixed grading samples")
        measured = score(b, samples)
        check(
            expected == [v["correct"] for v in measured],
            "regrade " + b + str(measured)[:200],
        )
        result[b] = dict(
            samples=len(samples),
            expected=expected,
            actual=[v["correct"] for v in measured],
        )
    c.close()
    cases = score(
        "AIME25",
        [
            ["2", "", s, True]
            for s in [
                "Answer:\n2",
                "2",
                "Answer: 2\nAnswer: 3",
                r"\boxed{002}",
                "Answer: 2\nmore",
            ]
        ],
    )
    check(
        [r["correct"] for r in cases] == [True, False, False, True, True],
        "AIME controls",
    )
    result["aime_regression"] = cases
    for b, g in [("Omni", "2"), ("Verified400", ["2", []])]:
        z = score(b, [[g, "", r"\boxed{\sqrt{4}}", True], [g, "", r"\boxed{3}", True]])
        if b == "Omni":
            check(z[0]["correct"] and z[1]["correct"] == False, "MV090")
        else:
            check(
                z[0]["judge"]["why"] == "mv080_correct"
                and z[0]["status"] == "pending_review"
                and z[1]["correct"] == False,
                "MV080",
            )
        result[b]["synthetic"] = z
    return result


if __name__ == "__main__":
    tmp = Path(sys.argv[1])
    print(js(dict(regression=run(tmp), scores=grades())))
