"""Additional slots use the existing transactional evaluation cache and scheduler."""

import os, sys, subprocess, tempfile, orjson, time, itertools
from pathlib import Path
from functools import lru_cache
from ..common import check, read, js, digest, sha, ROOT, write
from ..evaluation.cache import Cache
from ..evaluation.protocol import validate
from .core import G, cfg, asset, archive, tokenizer, integrity
from .prefix import prefix
from .evaluation import view_key, score_identity


@lru_cache
def references():
    p = archive().parent / "reference-v1.json"
    check(
        not p.is_symlink() and sha(p) == cfg("data.lock")["reference"],
        "external reference audit",
    )
    refs = read(p)["rows"]
    targets = read(asset("level2/targets.json"))
    check(
        len(refs) == 946
        and all(digest(targets[u]) == v["sha"] for u, v in refs.items()),
        "external reference targets",
    )
    return refs


def target_for(u, target):
    ref = references().get(u)
    return target | ref["options"] | dict(invalid=not ref["valid"]) if ref else target


class Live:
    def __init__(self, model):
        self.model = model
        self.cache = Cache(baseline=model)

    def existing(self, key, u, target, rule):
        db = self.cache
        check(key not in db.conflicts, "cache conflict")
        if key not in db.live:
            return None
        status, owner, content = db.live[key]
        check(status == "done", "inflight or unknown. Reconcile before dispatch")
        raw = orjson.loads(content)
        validate(raw, 8192, gemma=self.model == G)
        records = {}
        for cap in (4096, 8192):
            index = digest(
                [
                    key,
                    digest(content),
                    cap,
                    digest(target_for(u, target)),
                    rule,
                    "prefix-v1",
                ]
            )
            if index in db.scores:
                item = db.scores[index]
                r = item["row"]
                check(
                    r["key"] == key
                    and r["output"] == digest(content)
                    and r["budget"] == cap
                    and r["id"] == u
                    and r["ids_sha"] == digest(raw["token_ids"][:cap])
                    and item["identity"]
                    == score_identity(view_key(r), target_for(u, target), rule)
                    and item["checksum"] == digest(r),
                    "score cache",
                )
                records[cap] = item
        return records


def call(rows, new, folder):
    with tempfile.NamedTemporaryFile(dir=folder, mode="w") as f:
        f.write(js(rows))
        f.flush()
        p = subprocess.run(
            [
                sys.executable,
                "-IB",
                str(Path(__file__).with_name("worker.py")),
                f.name,
                "eval",
                "new" if new else "old",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=200,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                NVIDIA_VISIBLE_DEVICES="void",
                KBAT_APPROVED_SCORER=integrity(),
            ),
        )
        if p.returncode:
            raise RuntimeError(("local scorer exit", p.returncode))
        z = [orjson.loads(s) for s in p.stdout.splitlines()]
        check(
            len(z) == len(rows)
            and all(type(q["correct"]) in (bool, type(None)) for q in z),
            "scorer response",
        )
        return z


def attempts(rows, new, folder):
    pending = list(range(len(rows)))
    out = [None] * len(rows)
    for step in range(3):
        if not pending:
            break
        try:
            vals = call([rows[i] for i in pending], new, folder)
        except (subprocess.TimeoutExpired, RuntimeError, orjson.JSONDecodeError) as e:
            if len(pending) > 1:
                for i in pending:
                    out[i] = attempts([rows[i]], new, folder)[0]
                break
            if step == 2:
                out[pending[0]] = dict(
                    correct=None,
                    parsed=False,
                    status=(
                        "timeout"
                        if isinstance(e, subprocess.TimeoutExpired)
                        else "tool_error_subprocess"
                    ),
                    attempt=3,
                )
            continue
        for i, v in zip(pending, vals, strict=True):
            out[i] = v | dict(attempt=step + 1)
        pending = [
            i
            for i in pending
            if out[i]["correct"] is None and out[i]["status"] != "reference_invalid"
        ]
    return out


def dispatch(live, todo, mode, authorization):
    from ..evaluation.runner import generate
    from .execution import prepare

    model = live.model
    doc = todo[0][0]
    check(
        authorization and len({z[0]["weight_id"] for z in todo}) == 1,
        "one approved weight per execution",
    )
    folder = ROOT / "runs/eval/1024" / doc["weight_id"]
    folder.mkdir(exist_ok=True, parents=True)
    run = str(time.time_ns())
    protocol = cfg(model)["eval"]
    jobs = [
        (key, protocol, x)
        for _, _, _, _, _, key, x, _, _ in todo
        if key not in live.cache.live
    ]
    check(all(x["cap"] == 8192 for _, _, x in jobs), "missing historical 16K source")
    write(
        folder / (run + ".json"),
        dict(
            weight=doc["weight_id"],
            mode=mode,
            keys=[z[5] for z in todo],
            protocol=protocol,
            code=integrity(),
        ),
        True,
    )
    if jobs:
        prepare(model, folder, digest([doc["weight_id"], protocol, integrity()]))
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(
            ","
        )[0]
        generate(live.cache, doc, jobs, run)
    current = Live(model)
    tok = tokenizer(model)
    for group in itertools.batched(todo, 16):
        tasks = {}
        for d, a, b, u, j, key, x, target, rule in group:
            have = current.existing(key, u, target, rule)
            check(have is not None, "no completed generation")
            content = current.cache.live[key][2]
            cs = digest(content)
            ids = orjson.loads(content)["token_ids"]
            t = target_for(u, target)
            for cap in (4096, 8192):
                if cap in have:
                    continue
                text, eos, held = prefix(model, tok, ids, cap)
                visible = digest(
                    [
                        digest(ids[:cap]),
                        eos,
                        held,
                        digest(text.encode()),
                        digest(t),
                        rule,
                    ]
                )
                r = dict(
                    arm=a,
                    bench=b,
                    id=u,
                    draw=j,
                    seed=x["seed"],
                    budget=cap,
                    key=key,
                    output=cs,
                    ids_sha=digest(ids[:cap]),
                    tokens=min(len(ids), cap),
                    truncated=not eos,
                    eos=eos,
                    held=held,
                    visible=visible,
                )
                sk = score_identity(view_key(r), t, rule)
                idx = digest([key, cs, cap, digest(t), rule, "prefix-v1"])
                tasks.setdefault(u in references(), {}).setdefault(visible, []).append(
                    ([b, t, text, eos], r, rule, idx, sk)
                )
        for new, bucket in tasks.items():
            scores = attempts([v[0][0] for v in bucket.values()], new, folder)
            check(
                not all(v["status"] == "tool_error_subprocess" for v in scores),
                "systemic scorer failure",
            )
            for batch, v in zip(bucket.values(), scores, strict=True):
                for _, row, rule, idx, sk in batch:
                    result = row | v | dict(score_key=sk)
                    current.cache.put_score(
                        idx,
                        dict(
                            rule=rule, identity=sk, row=result, checksum=digest(result)
                        ),
                    )
