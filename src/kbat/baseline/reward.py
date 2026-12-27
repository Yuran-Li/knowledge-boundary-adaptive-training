"""Authenticated local reward receipts, asynchronous 4K diagnostics."""

import sys, os, concurrent.futures as ft, itertools, tempfile, time, json, subprocess as sp
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "src.kbat.baseline"
from ..common import digest, read, lines, sha, write, js, check
from .core import asset, cfg, private, tokenizer, integrity
from .routing import decision
from .loader import dataset
from .prefix import prefix

VERSION = "Native-Minimal"
check(
    os.environ.get("KBAT_APPROVED_SCORER") == integrity()
    and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
    "isolated CPU scorer only",
)
model = os.environ["KBAT_1024_MODEL"]
rule = cfg(model)["reward"]
tok = tokenizer(model)
data = private() / "data/train" / cfg("common")["dataset"]
targets = {
    x["id"]: [x["verified_gold"], x["aliases"]] for x in lines(data / "answers.jsonl")
}
ev = {x["id"]: x for x in lines(asset(model + "/evidence.jsonl"))}
rows, order, files = dataset(cfg("common"))
assert sha(data / "answers.jsonl") == files["answers.jsonl"]


def freeze(path, v):
    if path.exists():
        check(read(path) == v, "reward conflict")
    else:
        write(path, v, True)


def now():
    return time.time()


def path(d, i, b, kind):
    return d / f"{kind}{'-4k' if b==4096 else ''}-{i:03}.json"


def request(q, t, ids, b, fail=0):
    ids = ids[:b]
    text, eos, held = prefix(model, tok, ids, b)
    key = digest([rule, q, t, text, eos, held, digest(ids)])
    return [key, q, t, text, eos, held, digest(ids), fail]


def execute(group, cache):
    log = cache / "attempts"
    log.mkdir(exist_ok=True, parents=True)
    pending = group
    missing = []
    for attempt in range(3):
        if not pending:
            break
        need = []
        for a in pending:
            k = a[0]
            prior = log / f"{k}.{attempt}.json"
            if prior.exists():
                v = read(prior)
                assert v["rule"] == rule and v["visible"] == k
                if v["reward"] == "F" and attempt < 2:
                    missing.append(a)
                else:
                    freeze(cache / (k + ".json"), v)
            else:
                need.append(a)
        if need:
            with tempfile.NamedTemporaryFile(dir=cache, mode="w") as f:
                f.write(js(need))
                f.flush()
                result = sp.run(
                    [
                        sys.executable,
                        "-IBu",
                        str(Path(__file__).with_name("worker.py")),
                        f.name,
                        "train",
                        str(attempt),
                    ],
                    stdin=sp.DEVNULL,
                    stdout=sp.PIPE,
                    text=True,
                    timeout=900,
                    check=True,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES="",
                        NVIDIA_VISIBLE_DEVICES="void",
                        KBAT_APPROVED_SCORER=integrity(),
                    ),
                )
            results = [json.loads(z) for z in result.stdout.splitlines()]
            assert len(results) == len(need)
            for a, v in zip(need, results, strict=True):
                k = a[0]
                assert (
                    v["visible"] == k and v["rule"] == rule and v["attempt"] == attempt
                )
                freeze(log / f"{k}.{attempt}.json", v)
                if v["reward"] == "F" and attempt < 2:
                    missing.append(a)
                else:
                    freeze(cache / (k + ".json"), v)
        pending, missing = missing, []
    assert not pending


def grade(reqs, cache, workers):
    cache.mkdir(parents=True, exist_ok=True)
    todo = {a[0]: a for a in reqs if not (cache / (a[0] + ".json")).is_file()}
    with ft.ThreadPoolExecutor(workers) as pool:
        list(
            pool.map(
                lambda group: execute(group, cache),
                itertools.batched(todo.values(), 32),
            )
        )
    results = [read(cache / (a[0] + ".json")) for a in reqs]
    assert all(
        v["rule"] == rule
        and r[0] == v["visible"]
        and v["reward"] in ("1", "0", "U", "F")
        for r, v in zip(reqs, results, strict=True)
    )
    if all(v["reward"] == "F" for v in results):
        raise RuntimeError("systemic scorer failure")
    return results, len(todo)


def receipt(slots, arm):
    rewards = [x["reward"] for x in slots]
    assert len(rewards) == 128
    plans = [decision(rewards[j : j + 8], arm) for j in range(0, 128, 8)]
    selected = [
        8 * i + j for i, p in enumerate(plans) for j, m in enumerate(p.mask) if m
    ]
    return dict(
        version=VERSION,
        rule=rule,
        rewards=rewards,
        strict=[
            z["reward"] if z["eos"] or z["reward"] in ("F", "U") else "0" for z in slots
        ],
        actions=[p.action for p in plans],
        selected=selected,
        masks=[p.mask for p in plans],
        advantage=[p.advantage for p in plans],
        labels=[z["note"] for z in slots],
    )


def process(d, arm, i, req, b):
    start = time.time()
    doc = read(req)
    assert (
        doc["batch"] == order[i - 1]
        and doc["step"] == i
        and len(set(doc["keys"])) == 128
    )
    records = []
    tasks = []
    for j, k in enumerate(doc["keys"]):
        r = rows[doc["batch"]["index"][j // 8]]
        uid = r["id"]
        q = r["problem"]
        target = targets[uid]
        sample = read(d / "online" / f"step-{i:03}" / (k + ".json"))
        v = sample["record"]
        assert (
            digest(v) == sample["sha"]
            and v["key"] == k
            and v["adapter_sha"] == doc["fp"]
            and v["lora_id"] == i
        )
        assert (
            v["seed"] == 100000 + (i - 1) * 128 + j
            and v["prompt_sha"] == ev[uid]["prompt_sha"]
        )
        assert digest(q.encode()) == ev[uid]["raw"] and v["cap"] == 8192
        ids = v["token_ids"][:b]
        task = request(q, target, ids, b)
        tasks.append(task)
        visible, _, _, text, eos, held, ids_sha, _ = task
        assert ids and (eos or len(ids) == b)
        records.append(
            dict(
                key=k,
                output=sample["sha"],
                score_key=digest([visible, b, ids_sha]),
                id=uid,
                draw=j % 8,
                eos=eos,
                truncated=not eos,
                tokens=len(ids),
                held=held,
                ids_sha=ids_sha,
                text_sha=digest(text.encode()),
                budget=b,
            )
        )
    out = path(d, i, b, "auto")
    if not out.exists():
        results, count = grade(tasks, d / "reward_cache", 4 if b == 8192 else 2)
        slots = [x | z for x, z in zip(records, results, strict=True)]
        write(
            out,
            dict(
                request=digest(doc),
                slots=slots,
                seconds=time.time() - start,
                cache_hits=128 - count,
                time=now(),
            ),
            True,
        )
    auto = read(out)
    assert auto["request"] == digest(doc)
    for z, x, t in zip(auto["slots"], records, tasks, strict=True):
        assert (
            z == x | read(d / "reward_cache" / (t[0] + ".json")) and z["rule"] == rule
        )
    res = receipt(auto["slots"], arm)
    if b == 4096:
        longer = read(path(d, i, 8192, "auto"))["slots"]
        assert all(
            v["tokens"] != w["tokens"]
            or (v["visible"], v["reward"]) == (w["visible"], w["reward"])
            for v, w in zip(auto["slots"], longer)
        )
    dst = path(d, i, b, "graded")
    final = res | dict(request=digest(doc), auto=sha(out))
    if dst.exists():
        check(
            read(dst) == json.loads(js(final | dict(time=read(dst)["time"]))),
            "stale reward receipt",
        )
    else:
        write(dst, final | dict(time=now()), True)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    arm = sys.argv[2]
    step = int(sys.argv[3])
    budget = int(sys.argv[4])
    check(
        arm in cfg(model)["arms"].values()
        and budget in (4096, 8192)
        and 1 <= step <= 64,
        "score scope",
    )
    process(dest, arm, step, dest / f"score-{step:03}.json", budget)
